# Sharing a node with a team: sign-in

This page is for the owner of a Brahma node who wants to serve its chat to a team over HTTPS, on
the LAN or the internet. It covers owners and members, the sign-in methods, invites, setup, the
security checks, the commands and troubleshooting.

## Contents

* [Local access and the team address](#local-access-and-the-team-address)
* [Owners and members](#owners-and-members)
* [Sign-in methods](#sign-in-methods)
* [Who can get in](#who-can-get-in)
* [Set it up](#set-it-up)
* [Service tokens: another server calling the chat](#service-tokens-another-server-calling-the-chat)
* [What is checked](#what-is-checked)
* [Rust auth Router (phase 5b)](#rust-auth-router-phase-5b)
* [Commands](#commands)
* [Troubleshooting](#troubleshooting)
* [Accounts for a hosted Brahma](#accounts-for-a-hosted-brahma)
* [Licenses (for maintainers)](#licenses-for-maintainers)

## Local access and the team address

By default a Brahma node's chat and dashboard answer only on the machine they run on, and no one
signs in. The default address is `http://127.0.0.1:8077`. `brahma init --dashboard-port` changes
the port. Every request there needs the launch key. It changes at every start of the node, but is
kept when the node restarts itself (for example after a model change), so open pages keep working.
`brahma open` gives it to the browser through a one-time link; without it a page is locked. Only
that link and the three installable-app files ([app.md](app.md#what-is-public)) need no key.

If another program already holds that port, the node takes a free port instead and prints:

```text
chat: http://127.0.0.1:<port>/chat (port 8077 is in use by another program)
```

The configured port appears in place of 8077. `brahma status` and `brahma open` then use the port
the node took.

A node can also serve its chat to a team over HTTPS, on the LAN or the internet. Everyone who
reaches it that way signs in, and each account is an **owner** or a **member**. On 127.0.0.1
nothing changes, except that the team page (`/team`) is served there too, without signing in
(the launch key is still needed).

## Owners and members

| | Owner | Member |
|---|---|---|
| Chat, with their own saved chats | yes | yes |
| Model picker | switch models | see the list |
| Dashboard, live view, explorer, operator page | yes | no |
| Settings, capabilities, connectors, cluster | yes | no |
| Camera, microphone (spoken input, room listening), spoken replies, connectors in a chat | on the machine itself (127.0.0.1); over the team address, spoken replies only | no (they belong to the node's machine and its owner's accounts) |
| Team page: invite, change roles, remove | yes | no |

### Saved chats

Each account's saved chats are its own (`~/.brahma/users/<account>/chats/`). The chats made
on the machine itself stay in `~/.brahma/chats/`. A member's prompts and replies are not
shown in the owner's live view. The live view shows that a run happened, not what was said.

### Prefix cache and read-ahead

The node's prefix cache holds the reused K/V of a chat's instructions, attachments and earlier
turns. It is set with `--prefix-cache-mb` (default 1024 on Apple Silicon, 512 elsewhere) and
works on real models only.

The cache is scoped by account and by the request's privacy mode (private or mesh):

* Requests made on the machine itself, with no one signed in, share one account scope, `owner`.
* Every signed-in account has its own scope, keyed by its account id.

One account's requests never start from another's cached prompt. So time to first token cannot
tell one account whether another sent a given prompt.

Read-ahead (`--read-ahead`, default on) stores its snapshots in the same scopes. The chat page
sends its draft to `POST /api/read_ahead`. The node prefills the part of the draft that more
typing cannot change into the prefix cache, under the account that is typing, in private mode
only.

`/api/read_ahead` is not a member route. Over the team address a signed-in member's draft is
refused (403) and is not read ahead. Only an owner's drafts and those typed on the machine itself
can be. The member's chat itself still works: its prompt is read when it is sent.

### Chat placement

With chat placement on (`--chat-placement`, default on), a member's chat, like the owner's, may
run on another of the owner's trusted LAN machines serving the same model when this node is busy.
The reply streams back to the same page. The prompt and reply text are then on that machine too
(in its memory, not in its saved chats), and its prefix cache keeps the same account scope.

`--chat-placement off` keeps every chat on the node the page talks to. That node then takes no
chats from the owner's other machines.

### Camera, microphone and connectors

The camera, microphone and connector routes accept only the machine's own loopback Host. Over the
team address they refuse everyone, owners included ([voice](voice.md), [vision](vision.md),
[connectors](connectors.md)). Use them at `http://127.0.0.1:8077` (the default dashboard port),
or on the port in the `chat:` line `brahma status` prints.

## Sign-in methods

| Method | Edition | What the person needs |
|---|---|---|
| Passkeys | Community (AGPL) | A phone, laptop or security key with a passkey: Face ID, Touch ID, Windows Hello, Android |
| Google | Community (AGPL) | A Google account or Google Workspace account |
| Microsoft | Community (AGPL) | A Microsoft work, school or personal account |
| SAML 2.0 single sign-on | Enterprise | An account at the company's identity provider (Okta, Entra ID, Google Workspace, OneLogin, …) |
| Verifiable Credentials | Enterprise | A digital wallet holding a credential from an issuer the owner trusts |

Enterprise methods live in `brahma/ee/`, which is under the commercial license, not the AGPL
([COMMERCIAL-LICENSE.md](../COMMERCIAL-LICENSE.md)). They load only when an installed license
names them (`brahma license install <file>`). Otherwise the team page says why they are held
back.

Status: the build as published carries no license authority key. It cannot accept any license
yet, so SAML and wallet sign-in cannot be turned on in it (see
[Licenses](#licenses-for-maintainers)).

## Who can get in

People get in only three ways:

1. **An invite link.** An owner makes one (`brahma remote invite`, or the team page). It works
   once, for one role, for up to 30 days. The person who opens it picks how they will sign in.
   The first one to finish signing in through it gets the account.
2. **An organisation the owner allowed.** These people join as members. The owner can allow:
   * Google Workspace domains (`--domain`, checked against Google's `hd` claim, not the email
     address);
   * Microsoft tenants (`--allow-tenant`);
   * a SAML identity provider (on by default for each IdP you add);
   * a wallet issuer marked `auto_join`.
3. **Someone who already has an account adds another sign-in method to it** (a passkey on
   another device, Google or Microsoft) from their account page (`/account`). Owners and members
   can both do this.

An email address never joins two sign-ins into one account. So someone who controls an address
at another provider cannot take over an account. Everyone else is refused with "No account on
this node uses that sign-in. Ask the node's owner for an invite link."

## Set it up

You need a host name that resolves to the node (for example `brahma.example.com`) and a TLS
certificate for it. Passkeys are bound to that host name: a passkey made for it works only there.
The certificate's key must be P-256, P-384, RSA or Ed25519. A P-521 key is refused by name,
because the TLS library the node uses (rustls) cannot sign with it.

Sign-in (passkeys, Google, Microsoft, and SAML and wallets with a license) is part of the node;
there is nothing more to install.

### 1. Serve the chat, invite the first owner, restart

Serve the chat:

```bash
brahma remote enable --public-url https://brahma.example.com --tls-cert /etc/letsencrypt/live/brahma.example.com/fullchain.pem --tls-key /etc/letsencrypt/live/brahma.example.com/privkey.pem
```

Make the first owner's invite:

```bash
brahma remote invite --role owner
```

Restart the node:

```bash
brahma stop && brahma start
```

When the node starts it prints `serving the chat to a team at <url> (sign-in required)`.

If the setup is bad (a missing certificate, a port in use), it prints
`the team listener did not start: <error type>: <message>` instead and keeps running on
127.0.0.1 only. Check with `brahma logs`. Unlike the 127.0.0.1 dashboard port, the team listener
port (8443, or the one `--listen` sets) does not move to a free port when another program holds
it. The listener does not start, and the rest of the node keeps running.

### 2. Sign in and invite people

Open the invite link on the device you'll sign in from. Create a passkey, or continue with Google
or Microsoft once they are set up.

After that, invite people from the **Team** page (`/team`). It also works at
`http://127.0.0.1:8077/team` on the node itself, without signing in (run `brahma open` first if
the page is locked). 8077 is the default
dashboard port; use the port `brahma status` prints if the node took another.

### Listener options

| Option | Default | What it does |
|---|---|---|
| `--listen ADDR:PORT` | `0.0.0.0:8443` | Where the team listener binds |
| `--name` | | The name people see on the sign-in page |
| `--public-url` | | Exactly what people open, port included |
| `--behind-proxy` | | Keep TLS at a reverse proxy instead (Caddy, nginx). The node listens on `127.0.0.1:8443`. |

The public URL must be exactly what people open, port included, because each request's `Host`
header must match it. With the default listener, either forward port 443 to 8443, or use
`--public-url https://brahma.example.com:8443`.

With `--behind-proxy`, the proxy must pass the original `Host` header and add `X-Forwarded-For`.

### Try it on one machine

To try it on one machine without a certificate, `--public-url http://team.localhost:8443` works,
because browsers treat `*.localhost` as secure. Plain http is refused for any other name.

Add `--listen 127.0.0.1:8443`, since the default `0.0.0.0:8443` would serve plain HTTP to the
LAN. Over plain http the session cookie is `brahma_session`, without the `__Host-` prefix or
`Secure`.

### Google

1. In Google Cloud Console, go to **APIs & Services → Credentials**. Create an **OAuth client
   ID** of type **Web application**.
2. Add the authorized redirect URI `https://brahma.example.com/auth/google/callback`.
3. Run `brahma remote google --client-id <id>`. It asks for the client secret, or use
   `--client-secret-file`. Add `--domain example.com` to let your Workspace join without invites.

### Microsoft

1. In the Entra admin center, go to **App registrations → New registration**, with a **Web**
   redirect URI of `https://brahma.example.com/auth/microsoft/callback`.
2. Under **Certificates & secrets**, make a client secret.
3. Run `brahma remote microsoft --client-id <application id>`.

| Option | Default | What it does |
|---|---|---|
| `--tenant` | `organizations` | Any work or school account. Use `common` to allow personal accounts too, or your tenant id for your organisation only. |
| `--allow-tenant <tenant id>` | | Lets that tenant join without invites |

### SAML (enterprise)

Add the identity provider:

```bash
brahma remote saml add --id okta --label "Okta" --metadata-url https://example.okta.com/app/…/sso/saml/metadata
```

Print the node's service-provider metadata to give your IdP:

```bash
brahma remote saml metadata
```

| Field | Value |
|---|---|
| entity ID | `https://brahma.example.com/auth/saml/metadata` |
| ACS | `https://brahma.example.com/auth/saml/acs` |

The IdP must sign the assertion or the response with SHA-256 or stronger. SHA-1 signatures are
refused. It must send a persistent NameID (a transient NameID is refused), or you use
`--name-id-attr` to name a stable attribute.

Not supported yet:

* encrypted assertions and sign-in started at the IdP (IdP-initiated), which are refused with a
  message saying so;
* signed AuthnRequests and single logout, which the node does not offer.

### Verifiable Credentials (enterprise)

<a id="wallet-sign-in-verifiable-credentials"></a>The node is a verifier: a person signs in by
presenting a credential from a digital wallet. The sign-in page shows a QR code to scan with a
phone wallet, and a link for a wallet on the same device. Brahma follows **OpenID for Verifiable
Presentations 1.0** and asks for credentials with a DCQL query. It knows three formats and accepts the first two:

| Format | Standard | What is checked |
|---|---|---|
| `dc+sd-jwt` | IETF SD-JWT VC | Issuer signature, disclosure digests, `vct`, and a key-binding JWT with this sign-in's nonce and audience |
| `jwt_vc_json` | W3C VC Data Model 1.1 and 2.0, secured as JWT | Issuer and holder signatures, nonce, audience, and that the holder is the credential's subject |
| `ldp_vc` | W3C VC Data Model with Data Integrity (`eddsa-rdfc-2022`, `ecdsa-rdfc-2019` P-256) | Proofs over RDFC-1.0 canonical data; the presentation's proof carries this sign-in's challenge and domain |

| Topic | Behaviour |
|---|---|
| Trusted issuers | Only the issuers you list are trusted. Keys are found through the keys you give, an `x5c` chain to a root you give, `did:key`, `did:jwk` or `did:web`, or the issuer's `/.well-known/jwt-vc-issuer`. |
| Revocation | Checked when a credential carries a status entry (IETF Token Status List or W3C Bitstring Status List). If the list can't be fetched, the sign-in is refused. |
| JSON-LD contexts | Never fetched from the network. The W3C contexts are bundled, and you can pin others with `brahma remote vc context`. |
| Request signing | The request to the wallet is signed with the node's TLS key (`x509_san_dns`) when its certificate names the host, which many wallets require. Otherwise it uses `redirect_uri`. With `client_id_prefix` `auto` or `x509_san_dns`, a P-521 TLS key is refused with a message that says which key types work. |

Trust an issuer:

```bash
brahma remote vc trust --id https://issuer.example.com --label "Example employee ID" --format dc+sd-jwt --type https://issuer.example.com/employee --subject employee_id
```

Not supported yet: `mso_mdoc` (ISO mobile documents), encrypted responses (`direct_post.jwt`),
Presentation Exchange, the browser Digital Credentials API, the `ecdsa-sd-2023` and `bbs-2023`
cryptosuites, and DID methods other than `key`, `jwk` and `web`.

## Service tokens: another server calling the chat

A service token lets a program on another machine use this node's chat without a browser or a
sign-in. The asyml8.com help bot uses one: its Edge Function sends each question to a node and
falls back to Claude when the node does not answer in time.

```sh
brahma remote token create help-bot          # prints the token once: bst_...
brahma remote token list
brahma remote token revoke help-bot          # by name or id; the next request with it is refused
```

The caller sends `Authorization: Bearer bst_...` on `POST <public url>/api/chat`, with the same
JSON body and the same server-sent events reply as the chat page. What the token can do:

- **One route.** `POST /api/chat` and nothing else. Any other path or method gets 403, including
  the chat page, saved chats, attachments, settings, the team page and every owner route.
- **A member's limits, and a few more.** The node treats the token as an account with the role
  `service`: the camera, the room's microphone (`ambient`), speaking the reply, voice input,
  connectors and attachments are taken out of the request, and mesh privacy mode needs the
  owner's `members_mesh`, as for members. Its prompts' cached K/V is kept apart from every
  account's (`prefix_cache.py` scopes by account).
- **No cookies.** A request with an `Authorization` header is judged by the token alone; a
  browser session that comes with it counts for nothing, so a wrong token is refused even next to
  an owner's cookie. The `Host` must still be the public host.
- **Stored as a hash**, in `accounts.json` (`service_tokens`), with a name, the time it was made,
  an expiry (`--days`, default 365, at most 3650) and when it was last used. At most 20 tokens; one
  per name.
- **Guessing is throttled.** A wrong token gets 401 and counts against its address: after 20 in
  5 minutes the address gets 429. Refusals and out-of-scope calls go to the sign-in log, without
  the token.

The node must be served to the internet (`brahma remote enable`) and reachable whenever the
caller needs it; the help bot's fallback covers the times it is not.

## What is checked

### Rust auth Router (phase 5b)

Sign-in is an axum Router in `native/dataplane` (`src/auth/`), served by the node's brahma-expertd
process on the team listener (`teamfront.rs`). The listener takes at most 256 connections at once
and 32 from one address (no per-address limit behind a proxy). It closes a connection whose TLS
handshake takes more than 10 seconds, or that sends nothing for 30 seconds. The node passes each
signed-in request on to the dashboard with the account it is for; a request cannot name an
account itself. `brahma remote ...` writes the settings and uses the same account store and
checks.

Verification: cargo test in native/dataplane (`cargo test -p brahma-dataplane`) runs the
signed-fixture verifier tests (valid, tampered, wrong key, expired, replayed), the
ported behaviour tests and the listener's tests (TLS, caps, timeouts, the account header).
`tests/test_auth.py` goes through the running listeners.

### Every remote request

A GET of the three installable-app files ([app.md](app.md#what-is-public)) is answered before the
Host and origin checks and needs no sign-in. For every other request:

* The `Host` is the public host.
* A POST, or an `/api/` or `/auth/` call, comes from the public origin (`Origin`,
  `Sec-Fetch-Site`). The exceptions are the POSTs an identity provider or wallet sends from its
  own site (`/auth/saml/acs`, `/auth/vc/response`, `/auth/vc/request/…`). Their own checks bind
  them to the sign-in instead.
* Every response carries `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`,
  `Referrer-Policy: same-origin`, `Cross-Origin-Opener-Policy: same-origin`, the dashboard's
  Content-Security-Policy and, over HTTPS, HSTS.
* The sign-in, account and team pages also carry a Content-Security-Policy with a per-page
  nonce.

### Sessions and sign-in steps

| Check | Behaviour |
|---|---|
| Session cookie | A 256-bit random cookie: `__Host-brahma_session`, `Secure`, `HttpOnly`, `SameSite=Lax`. Over plain http on a `*.localhost` name it is `brahma_session` without `Secure`. |
| Session length | 14 days, or it ends after 7 days idle. A new one is issued at each sign-in. The node keeps only a hash of it. The account page lists signed-in browsers and can sign them out. |
| Sign-in steps | Each step is bound to the browser that started it by a second random cookie, and can be used only once. A callback or link carried to another browser finds nothing. |
| Google and Microsoft | Authorization code with PKCE, plus a nonce. The ID token is RS256, signed by the provider's published key, with this client as audience and the expected issuer (for Microsoft, the token's own tenant). Its times are checked. |
| Passkeys | The WebAuthn origin and relying-party ID are checked, and user verification is required. Once a passkey has reported a non-zero signature counter, a sign-in whose counter does not go up is refused. Passkeys that report 0, as synced passkeys do, skip this check. |
| Rate limit | 40 sign-in attempts per address per 5 minutes, and 20 wrong service tokens |
| Service tokens | `Authorization: Bearer` reaches `POST /api/chat` only, as a member would (see [Service tokens](#service-tokens-another-server-calling-the-chat)). Cookies sent with it are ignored. |

### Logs and stored data

* Sign-in log: `~/.brahma/auth/signin.log` records sign-ins, refusals, failures and sign-outs.
  It also records the invites, role changes and removals made on the team page (not those made
  with `brahma remote`). Past 5 MB it moves to `signin.log.1` and a new file starts.
* Stored data: `~/.brahma/auth/` is `0700`, and its files `0600`. `config.json` holds the OAuth
  client secrets. `accounts.json` holds accounts, sign-in methods, and hashes of invites,
  sessions and service tokens.

## Commands

| Command | What it does |
|---|---|
| `brahma remote status` | What is set up |
| `brahma remote enable --public-url … (--tls-cert … --tls-key … \| --behind-proxy) [--listen ADDR:PORT] [--name …]` | Serve the chat to a team. `--listen` defaults to `0.0.0.0:8443`, or `127.0.0.1:8443` with `--behind-proxy`; `--name` is the name on the sign-in page |
| `brahma remote disable` | Answer only on this machine again |
| `brahma remote invite [--role owner\|member] [--days N] [--note …]` | A one-time invite link. `--role` defaults to `member`; `--days` defaults to 7 and must be at most 30 |
| `brahma remote users` / `role <id> owner\|member` / `remove <id>` | Accounts |
| `brahma remote token create <name> [--days N]` / `list` / `revoke <name or id>` | Service tokens for `POST /api/chat` from another server. `--days` defaults to 365 |
| `brahma remote google …` / `microsoft …` (`--off` to turn off) | OAuth sign-in |
| `brahma remote saml …` / `vc …` | Enterprise methods (need a license) |
| `brahma license status\|install <file>\|remove` | The commercial license |

When the changes apply:

* `enable`, `disable`, `google`, `microsoft`, `saml` and `vc` change `config.json`, which the
  node reads when it starts. They end with "Restart the node to apply it: brahma stop && brahma
  start".
* `invite`, `role`, `remove` and `token` change `accounts.json`, which the running node
  rereads, so they apply at once.

### Where the settings live

| File | Contents |
|---|---|
| `~/.brahma/auth/config.json` (`0600`) | `public_url`, `listen`, `tls_cert` and `tls_key` or `behind_proxy`, `name`, the `google` and `microsoft` client settings, and the enterprise `saml` and `vc` sections |
| `~/.brahma/auth/accounts.json` | Accounts, sign-in methods, and hashes of invites, sessions and service tokens |
| `~/.brahma/license.jws` | The commercial license, written by `brahma license install <file>` |

Two keys in `config.json` set session lifetimes. The commands do not set them, so edit the file:

| Key | Default | What it sets |
|---|---|---|
| `session_days` | 14 | How long a session lasts |
| `idle_days` | 7 | How long a session may sit idle |

## Troubleshooting

| What you see | Why, and what to do |
|---|---|
| "sign-in needs HTTPS (passkeys and secure cookies require it); plain http is accepted only for a *.localhost name" | `--public-url` is `http://` with a name other than `*.localhost`. Use `https://`. |
| "HTTPS needs --tls-cert and --tls-key, or --behind-proxy when a reverse proxy holds the certificate" | `enable` with an `https://` URL needs the certificate and key, or `--behind-proxy`. |
| "No account on this node uses that sign-in. Ask the node's owner for an invite link." | The person has no account, or signed in with a method not linked to theirs. An owner sends an invite, or allows their Workspace domain or Microsoft tenant. |
| "This invite has expired or was already used. Ask the node's owner for a new one." | Invites work once and expire after `--days`. Make a new one. |
| 403 "members can use the chat; this part of the node is for its owners" | A member opened an owner page. An owner can change the role: `brahma remote role <id> owner`. |
| 403 "this request did not come from this site's own pages" | The `Host` header was not the public URL's host and port (for example, people open `:8443` but the public URL has no port), or `Origin` or `Sec-Fetch-Site` showed the request came from another site. Behind a proxy, it must pass the original `Host` and `Origin` headers unchanged. |
| 429 "too many sign-in attempts; wait a few minutes" | More than 40 sign-in attempts from one address in 5 minutes. Behind a proxy, check that it adds `X-Forwarded-For`, or every client counts as the proxy's address. |
| "a node needs an owner: make someone else an owner first" | You tried to remove or demote the last owner. Make another account an owner first. |
| "SAML single sign-on is an enterprise feature: no commercial license is installed. …" (or "Wallet sign-in …") | `brahma remote saml` and `brahma remote vc` need a license naming that feature. The published build cannot accept one yet (see below). |
| No passkey button on the sign-in or account page, or "No sign-in method is set up on this node yet" | The node's environment lacks `webauthn`. Install the `[auth]` extra (see [Set it up](#set-it-up)) and restart the node. |
| "an invite lasts between a few minutes and 30 days" | `--days` was more than 30 (or not above 0). |
| `the team listener did not start: …` in the node log | The setup is bad (certificate, key, or listen address), or another program holds the listen port; this port is not moved to a free one. The node still answers on 127.0.0.1. Fix it with `brahma remote enable …` (for example a different `--listen` port) and restart. |

## Accounts for a hosted Brahma

The account rules (`native/dataplane/src/auth/web.rs`) sit on an `AccountStore` interface
(`auth/store.rs`). The node uses a file. A hosted Brahma service can use the same rules,
methods and pages with a database behind the same interface. That hosted store is not built yet.

## Licenses (for maintainers)

A license is an Ed25519-signed JWS that names the customer, the features (`saml`, `vc`) and an
expiry.

* `python scripts/license_tool.py keygen --out <file>` makes the authority key and prints its
  public JWK for `AUTHORITY_KEYS` in `brahma/licensing.py`.
* `license_tool.py issue` signs a license.
* Keep the private key offline.

The build as published has no authority key, so it can't accept any license until you add one.
