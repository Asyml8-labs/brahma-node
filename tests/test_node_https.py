# SPDX-License-Identifier: AGPL-3.0-only
"""Node HTTPS names (docs/node-https.md), the parts outside brahma-expertd: `brahma device https` and
`brahma device pair` through `brahma-expertd https` against a fake mothership, the settings the node
gives its devices hub, and the SQL store on a throwaway PostgreSQL. The name, the addresses, CSRs,
renewal timing, the manager's state and failures and the secure port are brahma-expertd's
(native/dataplane/src/devices/https.rs and its tests, with the vectors shared with the Edge Function
tests). No network: certificates come from a CA made here. tests/test_node_https_e2e.py runs the
real thing against Pebble.
"""
import base64
import datetime
import glob
import http.server
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import threading

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from brahma import config, controlclient, expertd, identity

ROOT = pathlib.Path(__file__).resolve().parents[1]
needs_bin = pytest.mark.skipif(controlclient.find_binary() is None, reason="brahma-expertd not built")


# -- certificates for tests -------------------------------------------------------------------------

class Ca:
    def __init__(self, name="Test CA"):
        self.key = ec.generate_private_key(ec.SECP256R1())
        subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
        now = datetime.datetime.now(datetime.timezone.utc)
        self.cert = (x509.CertificateBuilder().subject_name(subj).issuer_name(subj).public_key(self.key.public_key())
                     .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
                     .not_valid_after(now + datetime.timedelta(days=30))
                     .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
                     .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False,
                                                  data_encipherment=False, key_agreement=False, key_cert_sign=True,
                                                  crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
                     .add_extension(x509.SubjectKeyIdentifier.from_public_key(self.key.public_key()), critical=False)
                     .sign(self.key, hashes.SHA256()))
        self.pem = self.cert.public_bytes(serialization.Encoding.PEM)

    def issue(self, public_key, name, days=90.0, serial=None, start=None):
        start = start or datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)
        c = (x509.CertificateBuilder().subject_name(x509.Name([])).issuer_name(self.cert.subject)
             .public_key(public_key).serial_number(serial or x509.random_serial_number())
             .not_valid_before(start).not_valid_after(start + datetime.timedelta(days=days))
             .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=True)   # empty subject
             .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(self.key.public_key()), critical=False)
             .sign(self.key, hashes.SHA256()))
        return c.public_bytes(serialization.Encoding.PEM) + self.pem


class Mothership:
    """node-dns and node-cert over HTTP as the mothership answers them, issuing from a local CA;
    `fail` is the next node-cert answer's error body, when set."""

    def __init__(self, name: str):
        self.ca, self.name, self.fail, self.calls = Ca(), name, None, []
        ms = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fn = self.path.rsplit("/", 1)[-1]
                ms.calls.append((fn, body))
                ok = identity.verify(self.headers["x-brahma-node"], self.headers["x-brahma-sig"],
                                     b"mybrahma-request-v1\n" + fn.encode() + b"\nPOST\n" +
                                     self.headers["x-brahma-ts"].encode() + b"\n" +
                                     __import__("hashlib").sha256(json.dumps(body, separators=(",", ":")).encode())
                                     .hexdigest().encode())
                if not ok:
                    code, out = 401, {"error": "bad_signature"}
                elif fn == "node-dns":
                    code, out = 200, {"ok": True, "name": ms.name, "a": body["a"], "aaaa": body["aaaa"], "ttl": 60}
                elif ms.fail:
                    code, out = 502, ms.fail
                else:
                    pad = "=" * (-len(body["csr"]) % 4)
                    csr = x509.load_der_x509_csr(base64.urlsafe_b64decode(body["csr"] + pad))
                    code, out = 200, {"ok": True, "name": ms.name,
                                      "certificate": ms.ca.issue(csr.public_key(), ms.name).decode()}
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.srv.server_port}/functions/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


def _label(key_hex: str) -> str:
    """base32(SHA-256(public key)), lowercase, 26 characters (docs/node-https.md)."""
    import hashlib
    return base64.b32encode(hashlib.sha256(bytes.fromhex(key_hex)).digest()).decode().lower()[:26]


# -- the SQL store ---------------------------------------------------------------------------------------

def _pg_bin():
    for d in [os.environ.get("PG_BIN", "")] + sorted(glob.glob("/usr/lib/postgresql/*/bin"), reverse=True) + \
             sorted(glob.glob("/opt/homebrew/opt/postgresql@*/bin"), reverse=True) + ["/usr/local/bin", "/usr/bin"]:
        if d and os.path.exists(os.path.join(d, "initdb")) and os.path.exists(os.path.join(d, "pg_ctl")):
            return d
    return None


STUB = """
do $$ begin create role anon nologin; exception when duplicate_object then null; end $$;
do $$ begin create role authenticated nologin; exception when duplicate_object then null; end $$;
do $$ begin create role service_role nologin bypassrls; exception when duplicate_object then null; end $$;
create schema if not exists extensions;
"""


@pytest.fixture(scope="module")
def pg():
    bindir = _pg_bin()
    if not (ROOT / "supabase/ratelimit.sql").is_file():
        pytest.skip("the mothership's SQL is not in the public copy")
    if not bindir or os.name == "nt":
        pytest.skip("needs PostgreSQL server binaries")
    tmp = tempfile.mkdtemp(prefix="nhpg-")
    data, sock = os.path.join(tmp, "data"), os.path.join(tmp, "sock")
    os.makedirs(sock)
    run_as = []
    if os.geteuid() == 0:
        import pwd
        try:
            pw = pwd.getpwnam("postgres")
        except KeyError:
            pytest.skip("running as root without a postgres user")
        for p in (tmp, sock):
            os.chown(p, pw.pw_uid, pw.pw_gid)
        run_as = ["runuser", "-u", "postgres", "--"]
    port = str(55000 + os.getpid() % 1000)
    subprocess.run(run_as + [f"{bindir}/initdb", "-D", data, "-U", "postgres", "--auth=trust", "--no-locale", "-E", "UTF8"],
                   check=True, capture_output=True)
    subprocess.run(run_as + [f"{bindir}/pg_ctl", "start", "-D", data, "-w", "-l", os.path.join(tmp, "log"), "-o",
                             f"-k {sock} -p {port} -c listen_addresses='' -c fsync=off"], check=True, capture_output=True)
    env = {**os.environ, "PGHOST": sock, "PGPORT": port, "PGUSER": "postgres", "PGDATABASE": "postgres"}

    def sql(text):
        r = subprocess.run([f"{bindir}/psql", "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1"], input=text, text=True,
                           capture_output=True, env=env)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip()

    try:
        sql(STUB)
        for f in ("ratelimit.sql", "node_https.sql", "node_https.sql"):              # twice: it is idempotent
            sql((ROOT / "supabase" / f).read_text())
        yield sql
    finally:
        subprocess.run(run_as + [f"{bindir}/pg_ctl", "-D", data, "-m", "immediate", "stop"], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


def test_sql_store_accept_take_and_cert_records(pg):
    k = "ab" * 32
    call = lambda q: pg("set role service_role;\n" + q)  # noqa: E731
    assert call(f"select node_https_accept('{k}', 'node-dns', 100);") == "t"
    assert call(f"select node_https_accept('{k}', 'node-dns', 100);") == "f"        # the same request again
    assert call(f"select node_https_accept('{k}', 'node-dns', 99);") == "f"         # an older one
    assert call(f"select node_https_accept('{k}', 'node-cert', 100);") == "t"       # per function
    assert call(f"select node_https_accept('{k}', 'node-dns', 101);") == "t"
    out = [json.loads(call("select node_https_take('node-dns:key:x', 3600, 2);")) for _ in range(3)]
    assert [o["ok"] for o in out] == [True, True, False]
    assert out[0]["retry_after"] == 0 and 1 <= out[2]["retry_after"] <= 3600
    assert json.loads(call("select node_https_take('node-cert:key:x:week', 604800, 1);"))["ok"]
    assert call(f"select node_https_last_cert('{k}');") == ""
    call(f"select node_https_save_addresses('{k}', 'x.node.example', array['10.0.0.1'], array[]::text[]);")
    assert call(f"select node_https_last_cert('{k}');") == ""                       # addresses only, no certificate yet
    call(f"select node_https_save_cert('{k}', 'x.node.example', 'aki.serial', '2027-02-01T00:00:00Z');")
    rec = json.loads(call(f"select node_https_last_cert('{k}');"))
    assert rec["cert_id"] == "aki.serial"
    assert datetime.datetime.fromisoformat(rec["not_after"]) == datetime.datetime(2027, 2, 1, tzinfo=datetime.timezone.utc)
    # the functions' settings, out of Vault
    pg("create schema vault; create table vault.decrypted_secrets (name text, decrypted_secret text);"
       "create function vault.create_secret(s text, n text, d text) returns void language sql as "
       "$f$ insert into vault.decrypted_secrets values (n, s) $f$;")
    assert [call(f"select node_https_account_key('{k}');") for k in ("one", "two")] == ["one", "one"]   # the first one stays
    assert call("select node_https_config();") == ""
    pg("insert into vault.decrypted_secrets values ('OTHER', 'x'), ('NODE_HTTPS_CONFIG', '{\"NODE_DOMAIN\": \"node.example\"}');")
    assert json.loads(call("select node_https_config();")) == {"NODE_DOMAIN": "node.example"}
    # the API roles other than the service role cannot call them
    with pytest.raises(AssertionError):
        pg("set role anon;\nselect node_https_config();")
    with pytest.raises(AssertionError):
        pg("set role anon;\nselect node_https_account_key(null);")
    with pytest.raises(AssertionError):
        pg(f"set role anon;\nselect node_https_accept('{k}', 'node-dns', 500);")
    with pytest.raises(AssertionError):
        pg("set role anon;\nselect * from node_https.names;")


# -- the CLI ------------------------------------------------------------------------------------------

@needs_bin
def test_cli_https_status_and_pair_links(tmp_path, monkeypatch, capsys):
    import importlib
    from urllib.parse import unquote
    from brahma.devices import wire
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("BRAHMA_HOME", str(home))
    monkeypatch.setenv("BRAHMA_NODE_API", "")
    monkeypatch.delenv("BRAHMA_NODE_DOMAIN", raising=False)
    import brahma.cli as cli
    cli = importlib.reload(cli)
    cli.save_config({"node_id": 7, "mesh_key": "k", "host": "192.168.1.30", "lan": True, "devices_port": 47180,
                     "devices_bind": "192.168.1.30"})
    # off: pair prints the http link only; `device https` says how to turn it on
    cli.main(["device", "pair", "--name", "Phone"])
    out = capsys.readouterr().out
    assert "http://192.168.1.30:47180/brahma/host#link=" in out and "https://" not in out
    cli.main(["device", "https"])
    out = capsys.readouterr().out
    assert "State         off" in out and "node_api" in out
    with pytest.raises(SystemExit):
        cli.main(["device", "https", "--renew"])
    capsys.readouterr()
    # on: `device https --renew` publishes the address and gets a certificate (brahma-expertd https)
    name = _label(identity.load_or_create(str(home)).key) + ".node.example"
    ms = Mothership(name)
    try:
        cfg = json.load(open(cli.CONFIG))
        cfg.update({"node_api": ms.url, "node_domain": "node.example"})
        cli.save_config(cfg)
        cli.main(["device", "https", "--renew"])
        out = capsys.readouterr().out
        assert f"Name          {name}" in out and "State         ok" in out and "Last error    -" in out, out
        assert f"Secure page   https://{name}:47181/brahma/host" in out and "192.168.1.30" in out
        assert [c[0] for c in ms.calls] == ["node-dns", "node-cert"] and ms.calls[0][1]["a"] == ["192.168.1.30"]
        assert (home / "https" / "cert.pem").exists() and (home / "https" / "key.pem").exists()
        # pair prints the https link first and the http one as the fallback
        cli.main(["device", "pair", "--name", "Tablet"])
        out = capsys.readouterr().out.splitlines()
        i = next(k for k, line in enumerate(out) if line.startswith(f"https://{name}:47181/brahma/host#link="))
        assert "fallback" in out[i + 2] and out[i + 3].startswith("http://192.168.1.30:47180/brahma/host#link=")
        link = wire.parse_link(unquote(out[i].split("#link=", 1)[1]))
        assert link.name == "Tablet" and link.host == "192.168.1.30"
        # a failed renewal shows its error, and the certificate on disk stays
        ms.fail = {"error": "acme_error", "detail": "rateLimited: too many"}
        cli.main(["device", "https", "--renew"])                               # still ok: exits 0
        out = capsys.readouterr().out
        assert "Last error    the certificate authority refused: rateLimited" in out and "State         ok" in out
    finally:
        ms.close()
    # the node gets the settings from config.json
    argv = cli.node_argv({**cfg, "bind_host": "0.0.0.0", "port": 1, "data_dir": "d", "dashboard_port": 2,
                          "model_dir": "m", "cache_mb": 1, "devices_tls_port": 47999})
    joined = " ".join(argv)
    assert f"--node-api {ms.url}" in joined and "--node-domain node.example" in joined
    assert "--devices-tls-port 47999" in joined


def test_the_devices_hub_gets_secure_names_unless_they_are_off(tmp_path, monkeypatch):
    """What the node tells brahma-expertd (the control op `devices`): the secure name's settings,
    unless the mothership's URL is set to nothing."""
    from types import SimpleNamespace
    monkeypatch.setenv("BRAHMA_NODE_API", "")
    cfg = SimpleNamespace(node_api=None, identity_home=str(tmp_path / "id"), devices_tls_port=0, devices_port=47180,
                          devices_home=str(tmp_path), devices_bind=None, bind_host="0.0.0.0", host="192.168.1.30",
                          node_domain="node.example")
    srv = SimpleNamespace(node=SimpleNamespace(cfg=cfg, node_id=3))
    d = expertd.ExpertServer._devices(srv)
    assert d["port"] == 47180 and d["bind"] == "0.0.0.0" and d["home"] == str(tmp_path) and d["node_id"] == 3
    assert os.path.isfile(os.path.join(d["browser_dir"], "host.html")) and "https" not in d
    monkeypatch.setenv("BRAHMA_NODE_API", "https://mothership.example/functions/v1")
    cfg.devices_tls_port = 48000
    assert expertd.ExpertServer._devices(srv)["https"] == {
        "api": "https://mothership.example/functions/v1", "domain": "node.example", "tls_port": 48000,
        "identity_home": str(tmp_path / "id")}
    monkeypatch.delenv("BRAHMA_NODE_API")
    monkeypatch.delenv("BRAHMA_NODE_DOMAIN", raising=False)
    cfg.node_domain = None
    https = expertd.ExpertServer._devices(srv)["https"]
    assert (https["api"], https["domain"]) == (config.NODE_API, "node.mybrahma.app")   # Mybrahma's, when nothing is set
    cfg.node_api = ""
    assert "https" not in expertd.ExpertServer._devices(srv)
    cfg.devices_port = 0
    assert expertd.ExpertServer._devices(srv) is None                          # the devices port is off
