# SPDX-License-Identifier: AGPL-3.0-only
"""Makes the signxml-signed SAML responses saml_tests.rs checks the Rust verifier against.

Run with signxml, lxml and cryptography installed, from this directory:  python make.py
Times are fixed (the tests pass `now`); keys are made fresh, so every run writes new files.
"""
import datetime as dt

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID
from lxml import etree
from signxml import XMLSigner

P, A = "urn:oasis:names:tc:SAML:2.0:protocol", "urn:oasis:names:tc:SAML:2.0:assertion"
BASE = "https://brahma.example.com"
SP, ACS, IDP = BASE + "/auth/saml/metadata", BASE + "/auth/saml/acs", "https://idp.example.org/saml"
REQ = "_fixturereq"
EXC = "http://www.w3.org/2001/10/xml-exc-c14n#"
INCL = "http://www.w3.org/TR/2001/REC-xml-c14n-20010315"
PH = '<ds:Signature xmlns:ds="http://www.w3.org/2000/09/xmldsig#" Id="placeholder"/>'


def keypair(key):
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "idp.example.org")])
    now = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now)
            .not_valid_after(now + dt.timedelta(days=3650)).sign(key, hashes.SHA256()))
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    return pem, cert.public_bytes(serialization.Encoding.PEM)


def assertion(ph=True, aid="_fixtureassertion"):
    return (f'<saml:Assertion xmlns:saml="{A}" ID="{aid}" Version="2.0" IssueInstant="2030-01-01T00:00:00Z">'
            f'<saml:Issuer>{IDP}</saml:Issuer>{PH if ph else ""}'
            f'<saml:Subject><saml:NameID Format="urn:oasis:names:tc:SAML:2.0:nameid-format:persistent">00u1abc</saml:NameID>'
            f'<saml:SubjectConfirmation Method="urn:oasis:names:tc:SAML:2.0:cm:bearer">'
            f'<saml:SubjectConfirmationData NotOnOrAfter="2030-01-01T00:05:00Z" Recipient="{ACS}" InResponseTo="{REQ}"/>'
            f'</saml:SubjectConfirmation></saml:Subject>'
            f'<saml:Conditions NotBefore="2029-12-31T23:59:00Z" NotOnOrAfter="2030-01-01T00:05:00.1234567Z">'
            f'<saml:AudienceRestriction><saml:Audience>{SP}</saml:Audience></saml:AudienceRestriction></saml:Conditions>'
            f'<saml:AttributeStatement>'
            f'<saml:Attribute Name="email"><saml:AttributeValue xmlns:xs="http://www.w3.org/2001/XMLSchema" '
            f'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:type="xs:string">ada@example.com</saml:AttributeValue></saml:Attribute>'
            f'<saml:Attribute Name="displayName"><saml:AttributeValue>Ada &amp; &#xE9; Lovelace</saml:AttributeValue></saml:Attribute>'
            f'</saml:AttributeStatement></saml:Assertion>')


def response(inner, ph=False):
    return (f'<samlp:Response xmlns:samlp="{P}" xmlns:saml="{A}" ID="_fixtureresponse" Version="2.0" '
            f'IssueInstant="2030-01-01T00:00:00Z" Destination="{ACS}" InResponseTo="{REQ}">'
            f'<saml:Issuer>{IDP}</saml:Issuer>{PH if ph else ""}<samlp:Status><samlp:StatusCode '
            f'Value="urn:oasis:names:tc:SAML:2.0:status:Success"/></samlp:Status>{inner}</samlp:Response>')


def sign(xml, keys, ref, c14n=EXC, alg="rsa-sha256", pretty=False):
    parser = etree.XMLParser(remove_blank_text=False)
    el = etree.fromstring(xml.encode(), parser)
    if pretty:
        el = etree.fromstring(etree.tostring(el, pretty_print=True), parser)
    s = XMLSigner(c14n_algorithm=c14n, signature_algorithm=alg)
    out = s.sign(el, key=keys[0], cert=keys[1].decode(), reference_uri="#" + ref, id_attribute="ID")
    return etree.tostring(out)


rsa_keys = keypair(rsa.generate_private_key(public_exponent=65537, key_size=2048))
ec_keys = keypair(ec.generate_private_key(ec.SECP256R1()))
open("idp_rsa.pem", "wb").write(rsa_keys[1])
open("idp_ec.pem", "wb").write(ec_keys[1])

# a signed assertion put into an unsigned response (Okta, Google)
a = sign(assertion(), rsa_keys, "_fixtureassertion").decode()
open("rsa_exc_assertion.xml", "w").write(response(a))
# the whole response signed (Entra ID can), whitespace and all
open("rsa_exc_response_pretty.xml", "wb").write(
    sign(response(assertion(ph=False), ph=True), rsa_keys, "_fixtureresponse", pretty=True))
# inclusive C14N 1.0, the assertion signed where it sits (its ancestors' namespaces are in the digest)
open("rsa_inclusive_in_place.xml", "wb").write(
    sign(response(assertion()), rsa_keys, "_fixtureassertion", c14n=INCL))
# ECDSA P-256
open("ec_exc_assertion.xml", "w").write(
    response(sign(assertion(), ec_keys, "_fixtureassertion", alg="ecdsa-sha256").decode()))
# SHA-512 RSA, exclusive with comments, and a comment slipped into the NameID after signing
x = response(sign(assertion(), rsa_keys, "_fixtureassertion", alg="rsa-sha512").decode())
open("rsa512_comment_in_nameid.xml", "w").write(x.replace(">00u1abc<", ">00u1<!-- x -->abc<"))
print("wrote 5 fixtures")
