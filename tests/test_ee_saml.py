# SPDX-License-Identifier: AGPL-3.0-only
"""SAML single sign-on's command line (brahma/ee/saml.py, `brahma remote saml`): reading an IdP's
metadata and keeping the IdPs in the config. Sign-in itself (AuthnRequest, ACS, signature and
wrapping checks, replay) is served and tested in Rust (native/dataplane/src/auth/ee/saml.rs and
saml_tests.rs); the metadata reader the CLI uses is the same Rust code, through brahma._native."""
import datetime as dt
from xml.etree import ElementTree

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from brahma.ee import saml

BASE = "https://brahma.example.com"
SP = BASE + "/auth/saml/metadata"
IDP_ENTITY = "https://idp.example.org/saml"
P = "urn:oasis:names:tc:SAML:2.0:protocol"


def _keypair(cn):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1))
            .not_valid_after(now + dt.timedelta(days=365)).sign(key, hashes.SHA256()))
    return (key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
            cert.public_bytes(serialization.Encoding.PEM))


@pytest.fixture(scope="module")
def idp_keys():
    return _keypair("idp.example.org")


@pytest.fixture(scope="module")
def other_keys():
    return _keypair("attacker.example")


# ---- IdP metadata and the CLI ----

def idp_metadata(cert_pem, other_pem=None):
    b64 = "".join(l for l in cert_pem.decode().splitlines() if "-----" not in l)
    enc = ""
    if other_pem:
        ob64 = "".join(l for l in other_pem.decode().splitlines() if "-----" not in l)
        enc = (f'<md:KeyDescriptor use="encryption"><ds:KeyInfo><ds:X509Data><ds:X509Certificate>{ob64}'
               f'</ds:X509Certificate></ds:X509Data></ds:KeyInfo></md:KeyDescriptor>')
    return (f'<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" '
            f'xmlns:ds="http://www.w3.org/2000/09/xmldsig#" entityID="{IDP_ENTITY}">'
            f'<md:IDPSSODescriptor WantAuthnRequestsSigned="false" protocolSupportEnumeration="{P}">'
            f'<md:KeyDescriptor use="signing"><ds:KeyInfo><ds:X509Data><ds:X509Certificate>\n{b64}\n'
            f'</ds:X509Certificate></ds:X509Data></ds:KeyInfo></md:KeyDescriptor>{enc}'
            f'<md:SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST" Location="https://idp.example.org/post"/>'
            f'<md:SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect" Location="https://idp.example.org/sso"/>'
            f'</md:IDPSSODescriptor></md:EntityDescriptor>').encode()


def test_parse_idp_metadata(idp_keys, other_keys):
    md = saml.parse_idp_metadata(idp_metadata(idp_keys[1], other_keys[1]))
    assert md["entity_id"] == IDP_ENTITY and md["sso_url"] == "https://idp.example.org/sso"
    assert len(md["certs"]) == 1                                            # the encryption key is not a signing key
    assert x509.load_pem_x509_certificate(md["certs"][0].encode()).public_bytes(serialization.Encoding.PEM) == idp_keys[1]


def test_parse_idp_metadata_refusals():
    with pytest.raises(ValueError, match="DOCTYPE"):
        saml.parse_idp_metadata(b'<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]><x>&e;</x>')
    with pytest.raises(ValueError, match="IDPSSODescriptor"):
        saml.parse_idp_metadata(b'<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" entityID="x"/>')


def test_cli_add_list_metadata_remove(tmp_path, monkeypatch, capsys, idp_keys):
    from brahma.auth import config
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    config.save({"public_url": BASE})
    f = tmp_path / "idp.xml"
    f.write_bytes(idp_metadata(idp_keys[1]))
    assert saml.cli(["add", "--id", "okta", "--label", "Okta", "--metadata-file", str(f), "--no-auto-join",
                     "--email-attr", "mail"]) == 0
    entry = config.load()["saml"]["idps"][0]
    assert entry["entity_id"] == IDP_ENTITY and entry["auto_join"] is False and entry["email_attr"] == "mail"
    assert saml.usable(entry)
    assert SP in capsys.readouterr().out

    cert = tmp_path / "idp.pem"
    cert.write_bytes(idp_keys[1])
    assert saml.cli(["add", "--id", "adfs", "--label", "ADFS", "--entity-id", "urn:adfs", "--sso-url",
                     "https://adfs.example/sso", "--cert-file", str(cert)]) == 0
    assert [i["id"] for i in config.load()["saml"]["idps"]] == ["okta", "adfs"]

    assert saml.cli(["list"]) == 0
    out = capsys.readouterr().out
    assert "okta" in out and "adfs" in out and "auto-join: no" in out

    assert saml.cli(["metadata"]) == 0
    assert ElementTree.fromstring(capsys.readouterr().out).get("entityID") == SP

    assert saml.cli(["add", "--id", "Bad Id", "--label", "x", "--metadata-file", str(f)]) == 2
    assert saml.cli(["remove", "--id", "okta"]) == 0
    assert saml.cli(["remove", "--id", "adfs"]) == 0
    assert "saml" not in config.load()
    assert saml.cli(["remove", "--id", "adfs"]) == 2
