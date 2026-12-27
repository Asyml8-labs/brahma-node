# SPDX-License-Identifier: AGPL-3.0-only
"""Verifiable Credentials sign-in's command line (brahma/ee/vc, `brahma remote vc`): trusting,
listing and dropping issuers. Each entry is checked with the Rust code that reads it at sign-in
(brahma._native). The sign-in itself (OpenID4VP, dc+sd-jwt, jwt_vc_json, DIDs, status lists) is
served and tested in Rust: native/dataplane/src/auth/ee/vc/ and its *_tests.rs."""
import json

from cryptography.hazmat.primitives.asymmetric import ec

from brahma.auth import config, jose
from brahma.ee import vc

SD_ISS = "https://issuer.example"
VCT = "https://issuer.example/employee"
SD_ISSUER = ec.generate_private_key(ec.SECP256R1())


def test_cli_trust_list_untrust(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    jwk_file = tmp_path / "issuer.jwk"
    jwk_file.write_text(json.dumps({"keys": [jose.key_to_jwk(SD_ISSUER)]}))
    assert vc.cli(["trust", "--id", SD_ISS, "--label", "Badge", "--format", "dc+sd-jwt", "--type", VCT,
                   "--subject", "sub", "--jwk-file", str(jwk_file), "--auto-join"]) == 0
    saved = config.load()["vc"]["issuers"]
    assert saved == [{"id": SD_ISS, "label": "Badge", "formats": ["dc+sd-jwt"], "types": [VCT], "subject": "sub",
                      "auto_join": True, "keys": [jose.key_to_jwk(SD_ISSUER)]}]
    assert vc.cli(["list"]) == 0 and "Badge" in capsys.readouterr().out
    assert vc.cli(["trust", "--id", SD_ISS, "--format", "dc+sd-jwt"]) == 1          # no vct: refused
    assert "Not saved" in capsys.readouterr().err
    assert vc.cli(["untrust", "--id", SD_ISS]) == 0 and config.load()["vc"]["issuers"] == []
    assert vc.cli(["untrust", "--id", SD_ISS]) == 1


def test_cli_refuses_a_private_key_and_a_bad_issuer(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    private = tmp_path / "private.jwk"
    priv_jwk = {**jose.key_to_jwk(SD_ISSUER), "d": jose.b64e(SD_ISSUER.private_numbers().private_value.to_bytes(32, "big"))}
    private.write_text(json.dumps(priv_jwk))                                    # a private JWK, with "d"
    assert vc.cli(["trust", "--id", SD_ISS, "--format", "dc+sd-jwt", "--type", VCT, "--jwk-file", str(private)]) != 0
    assert "vc" not in config.load()
    capsys.readouterr()
    assert vc.cli(["trust", "--id", "", "--format", "jwt_vc_json", "--type", "EmployeeCredential"]) != 0
    assert "vc" not in config.load()
