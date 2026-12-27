# SPDX-License-Identifier: AGPL-3.0-only
"""Sign-in for a node that serves its chat and dashboard to a team (docs/sign-in.md).

On 127.0.0.1 nothing changes: the person at the machine is the owner and no one signs in
(dashboard.same_machine). A node can also listen on a public address over HTTPS (remote.py);
every request there needs a signed-in account, and an account is an owner or a member.

    methods.py    the types every sign-in method shares: Identity, Request, Response, Done
    store.py      accounts, sign-in identities, passkeys, invites and sessions (one 0600 file)
    config.py     the remote listener and the sign-in methods' settings
    flows.py      short-lived sign-in state (OAuth state, WebAuthn challenges), single use
    jose.py       JWS / JWK verification on the `cryptography` package
    oidc.py       Google and Microsoft (OpenID Connect, authorization code with PKCE)
    passkeys.py   WebAuthn passkeys
    web.py        the /auth routes, the sign-in, account and team pages, and the gate
    remote.py     the HTTPS listener

SAML and Verifiable Credentials are enterprise methods (brahma/ee): they load only with a
commercial license (brahma/licensing.py).

Accounts are kept behind AccountStore so a hosted Brahma service can use the same rules with a
database instead of the node's file.
"""
