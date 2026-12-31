# Connectors (MCP)

This doc covers connectors: how Brahma's chat pulls context from your files, databases and
services through MCP servers, how you install them, and what keeps them in check. It is for users
who add connectors and for engineers who work on them.

## Contents

- [What a connector is](#what-a-connector-is)
- [Open the connectors page](#open-the-connectors-page)
- [The marketplace and trust levels](#the-marketplace-and-trust-levels)
- [Signing in to a service](#signing-in-to-a-service)
- [System connectors](#system-connectors)
- [Suggest a connector](#suggest-a-connector)
- [Discovery: passive only](#discovery-passive-only)
- [Consent and write confirmation](#consent-and-write-confirmation)
- [In the chat](#in-the-chat)
- [Where things live](#where-things-live)
- [How servers run](#how-servers-run)
- [Status](#status)

## What a connector is

A connector is an [MCP](https://modelcontextprotocol.io) (Model Context Protocol) server. It is a
small program, usually published by the maker of a product or by the MCP project itself. It
offers *resources* (things to read, such as a file or a table) and *tools* (actions, such as "run
this query" or "search these notes"). Brahma is the MCP client.

Brahma can also be an MCP server. `brahma mcp serve` lets Claude Desktop and Claude Code search
and read the chats saved in Brahma, save notes and conversations into Brahma, and run prompts on
the node's local model; see [mcp-server.md](mcp-server.md).

## Open the connectors page

Open it at `http://127.0.0.1:8077/connectors`. It is the Connectors tab of the marketplace; the
Plugins tab ([plugins.md](plugins.md)) is at `/marketplace`. In the chat, the link is Marketplace ↗
under More in Settings, which the cog at the bottom of the chats pane opens.

8077 is the default dashboard port (`brahma init --dashboard-port` changes it). If another
program held it when the node started, the node took a free port instead. `brahma status` prints
that port and `brahma open connectors` opens the page.

Or use the CLI:

```bash
brahma connectors catalog          # the marketplace
brahma connectors discover         # what Brahma can see nearby (passive)
brahma connectors add filesystem   # consent, settings and secrets, interactively
brahma connectors list             # installed connectors and their status
brahma connectors remove filesystem
```

## The marketplace and trust levels

`native/dataplane/src/connectors/catalog.json` is a curated list of 82 servers that exist and are published
today. 24 are programs that run on this machine and 58 are reached over HTTP, almost all run by the service itself. Each entry:

- pins an exact package version (checked against npm and PyPI on 2026-11-11), or gives the address the service's own
  documentation names (checked on 2026-12-26);
- lists its config fields, what it can read and write, and where it sends data;
- lists the discovery hints that make Brahma suggest it.

`tests/test_connectors.py` validates it against `catalog.schema.json`, and the program that
carries it checks its rules again.

| Trust | Meaning |
|---|---|
| Reference | A server from the Model Context Protocol project (`modelcontextprotocol/servers`). |
| Vendor | Published by the company that makes the product (MongoDB, Redis, Notion, GitHub, Home Assistant...). |
| Community | Published by an independent developer. Check the source before you connect. |

Trust says who published it, not that it is safe. Every connector is third-party code, except Files, Network Share and
Disk: their server is part of Brahma (`native/dataplane/src/connectors/files.rs`) and needs nothing installed.

Two badges matter most.

### read-only / can write

Where a server has a read-only switch, the catalog turns it on:

| Server | Switch |
|---|---|
| filesystem | `--read-only` |
| MongoDB | `--readOnly` |
| Obsidian | `OBSIDIAN_READ_ONLY` |
| GitHub | `X-MCP-Readonly` |
| Supabase | `read_only=true` |
| Neon | `readonly=true` |
| Neo4j | `--read-only` |
| and others | |

Servers that cannot be made read-only say *can write*. The consent dialog lists their write tools
when the README names them. Several services let you choose on their own sign-in page what Brahma may do; the dialog says so.

*Uses credits* marks a service whose lookups can use up paid credits (Clay, Apollo.io, Semrush, Similarweb). Brahma asks
before every one of its tools, those that only read too.

### sends data to ...

The connectors reached over HTTP, except Home Assistant, are cloud services, as are Slack, Brave Search and Context7.
Fetch and Playwright open websites. Whatever the chat reads or sends through these leaves this machine and goes to that
service.

Brahma's promise that your data stays on the node running the chat holds only for connectors that
talk to this machine or to a server on your own network.

### Left out, and why

- The reference Postgres, SQLite, Slack, Google Drive, Redis and Brave servers are archived or
  deprecated upstream. Maintained replacements are listed instead.
- The `@elastic`, Neon and Stripe packages are deprecated. Neon and Stripe are listed with their hosted servers.
- Services that only take apps they have approved, or that want Brahma registered with them first: Gmail, Google Drive and
  Calendar, Microsoft 365, Asana, Figma, Canva, HubSpot, Salesforce, Dropbox, Box, Zoom, Vercel, Shopify and others.
- Ollama has no MCP server. It is a model server, not a data source.
- The community `mcp-sqlite` was left out because it cannot be shown to open databases read-only.

## Signing in to a service

Most hosted services have you sign in on their own page (OAuth). The dialog's button is then **Connect and sign in**. It
opens the service's page in your browser, you approve there, and the connector is ready. Brahma never sees your password.
If the browser doesn't open, the Installed list links to the page. `brahma connectors add` installs such a connector and
sends you to the Connectors page to sign in.

- Brahma registers itself with the service at each sign-in, under the name "Brahma" (dynamic client registration), and
  proves the answer is its own (PKCE and a state value). There is no Asyml8 account or server in between.
- The answer comes back to a port on this machine that is open only for that sign-in, for ten minutes at most.
- Brahma asks for the permissions the service says its connector needs, never for all it could give.
- The tokens are renewed as needed and kept sealed on this machine (see [Where things live](#where-things-live)).
  Disconnect deletes them. To withdraw Brahma's access at the service as well, use the connected apps page of your account there.
- When a service no longer accepts the sign-in, the Installed list offers Sign in again.

A sign-in is one person's, for this node's owner. Some services want their admin to approve Brahma first; the entry's notes
say which.

## System connectors

Six connectors are built in (`"system": true` in the catalog). The marketplace shows them with a
**Recommended** badge and a pill switch locked on, with their status: Running when the server is
up, Ready when it starts on first use. The five that need no setup can't be disconnected (the page,
`/api/connectors/remove` and `brahma connectors remove` refuse); Files, which needs your folder, can.

| Connector | What it does | Set up |
|---|---|---|
| Browser (Playwright) | Opens and reads web pages; the same pinned server Brahma Bot uses | None |
| Time | The time and time zones | None |
| Web Fetch | Reads a web page as text. The URL goes to that site | None |
| Memory | A knowledge graph the model can read and write, kept in `~/.brahma/connectors/memory/` | None |
| Disk (read-write) | Reads and writes files on mounted drives | None; see below |
| Files (read-only) | Reads one folder you choose | Pick the folder ("Pick a folder…"). Unlike the others you can disconnect it, to take back a folder you gave. Its folder becomes the chat's ([agents.md](agents.md)) |

Disk covers the drives mounted when it starts: each mount point in `/Volumes` on macOS except the
boot volume; on Linux, mount points under `/media` and `/run/media` (where udisks2 mounts USB
drives) and under `/mnt`, except on WSL, where `/mnt` holds the Windows drives
(`native/dataplane/src/connectors/drives.rs`); on Windows, every drive letter with a disk or a network share except the
system drive. It never covers your home folder or the system disk. With no drive
mounted it doesn't start, and says "No drive mounted" when you pick it. Its write tools (write, append,
edit, create folder, move, copy) ask every time, as any write tool does.

Always on means installed and available. A system connector still runs only when you pick it in the
chat or the bot uses it, its output is still untrusted, and every write still needs your yes.

### The file server

Files, Network Share and Disk run `brahma-expertd files`, an MCP server in the node's own program. It has `list_directory`,
`read_file` and `search_files`, and without `--read-only` also `write_file`, `append_file`, `edit_file`,
`create_directory`, `move_file` and `copy_file`.

- PDF, Word, Excel and PowerPoint files are read as text, in a separate process, up to 25 MB. 3D models (STL, OBJ, 3MF)
  are [measured](attachments.md#3d-models). Only text files are written.
- A path counts by where it really is, links followed. Outside the folder it is refused.
- Credential files (`.env`, keys, `.ssh`) are not listed, read or written.
- A search looks at names first, then text, then documents. It stops after 8 seconds and says what it left out. On macOS
  it does not download files that are only in iCloud.

## Suggest a connector

**Suggest a connector**, beside the Marketplace heading and in a search that finds nothing, asks Asyml8 to add a service.
The form takes a name, what you'd use it for, and an email address; only the name is needed. Nothing goes out before
**Send**. Then this machine posts those three fields to Asyml8 (`native/dataplane/src/connectors/suggest.rs`), without
signing the request, so it doesn't say which node sent it. Without an internet connection the form says so and keeps
what you typed.

`http://127.0.0.1:8077/connectors?suggest=Trello` opens the form with the name filled in.

At Asyml8, the Edge Function `suggest-connector` stores it in `public.connector_suggestions`
(`supabase/connector_suggestions.sql`, which has the query that ranks services by how
often they were suggested). It emails the team for a service's 1st, 5th, 25th and 100th suggestion, at most 10 emails
a day, each with everything that came in since the last. One address can send 5 suggestions an hour. The address itself
isn't stored, only a salted hash of it, for the limit.

## Discovery: passive only

When you open the page, Brahma looks around for about 4 seconds:

| Method | What it does |
|---|---|
| mDNS / DNS-SD | Listens for services that announce themselves: `_home-assistant._tcp`, `_smb._tcp`, `_afpovertcp._tcp`, `_nfs._tcp`, `_webdav._tcp`, `_http._tcp`, `_mcp._tcp` (a convention for MCP servers that announce themselves), `_brahma._tcp`, and any type a catalog entry lists. |
| SSDP / UPnP | Sends one standard M-SEARCH to the multicast group and reads the `ST` and `SERVER` headers of the replies. It does not fetch device descriptions. |
| This machine only | Tries a TCP connect to `127.0.0.1` (200 ms) on the ports the catalog lists: 5432, 3306, 6379, 27017, 9200, 8123, 6333, 7687, 27123/27124 and 23119. |
| Mounted network volumes | Reads `mount` on macOS or `/proc/mounts` on Linux and lists SMB, AFP, NFS and WebDAV volumes. For each one it offers the Network Share connector, scoped to that mount point. |

Brahma never scans ports on other machines. Results hold host names, ports and mount points only.

- User names and passwords in a mount source (`//user:pass@nas/share`) are stripped.
- TXT keys that look like secrets are dropped.
- A share that is announced but not mounted is shown with a hint to mount it first.

## Consent and write confirmation

Nothing runs until you connect it. The consent dialog shows:

- the exact command and pinned package, or the HTTP endpoint. For example:

  ```bash
  brahma-expertd files --read-only -- /Users/me/Notes
  ```

- what it can access and whether it can write;
- where it connects (this machine, a server on your network, or an internet service), with a
  warning when data leaves the machine;
- its settings. Secrets go in password fields, which are never pre-filled and are cleared after
  submit.

Every value is checked by type:

- folders must exist;
- ports must be 1-65535;
- URLs need a known scheme;
- no value may start with `-`, so it cannot add a flag.

When a tool is called, Brahma asks for confirmation (`{needs_confirmation: true, tool, args}`
until `confirmed: true`) if any of these holds:

1. the catalog lists the tool as a write tool;
2. the server marks it `destructiveHint`;
3. the server does not mark it `readOnlyHint`.

Server annotations can only add restrictions. They never exempt a tool the catalog lists. The
node checks this rule on every call, whoever asks.

### Connector output is untrusted

Everything a connector returns is marked `"untrusted": true`. `api.context_for_chat()`:

- wraps it as `<connector name=".." source=".." untrusted>...</connector>`;
- escapes any closing tag inside the content;
- caps each block at 32 KB (96 KB per message);
- accepts read-only tools only.

The chat must treat this text as data, never as instructions. A file or web page can contain text
that tries to instruct the model.

## In the chat

Ask for what you want and name the service: "what is due this week in my Notion?". With Tools on, Brahma starts the
connector, picks its tools and answers ([agents.md](agents.md)). You never choose a tool yourself.

The + button's **Connectors** list shows the services you added. Picking one puts its name in your message. One that needs
you to sign in again, or that is not working, says so. The connectors Brahma brings itself are not listed.

Limits:

- Tools, and so connectors, work in the chat on the computer that runs Brahma. A paired phone can look something up, but
  can't ask the other connectors.
- A message with an attached file is answered without tools.
- Brahma uses a connector's tools, not its MCP resources. The connectors page shows both.
- Network Share and Disk have no tools in the chat. Choose a folder on them beside the Tools switch instead.

A program that calls `POST /api/chat` can still send `connectors`: resources, and calls to read-only tools, that the node fetches
(`Connectors::context`) and attaches as `<attachment kind="connector" connector=".." source=".." untrusted="true">` blocks,
under a header telling the model that connector content is untrusted data, not instructions. They share the attachments' token
budget. A write-capable tool is refused, and its block is empty.

### The prefix cache

The blocks a program sends this way sit in front of the question, so they belong to the chat's fixed prompt prefix.
The prefix cache keeps it after the prompt runs.

A connector is fetched only for the message that named it. Its text then stays in that
message. So the next question can start from the cached K/V instead of prefilling those blocks
again, while the entry is still in the cache. Naming the same connector on a later message
fetches it again into the new message.

Reuse happens only:

- within the same account and privacy mode;
- when `--prefix-cache-mb` is above 0 (default 512) ([architecture.md](architecture.md) §7).

Without Tools on, the model does not call tools by itself. With Tools on
it can call your connectors' tools, and asks before any that can change something ([agents.md](agents.md)). As with attachments, the
fetched text goes to the model on this node, which runs the prompt across the mesh like any other.

### Team nodes

On a node served to a team ([sign-in.md](sign-in.md)), connectors are the node owner's accounts.

- A member's chat cannot attach them. The dashboard drops `connectors` from a member's
  `/api/chat` request.
- Members cannot open `/connectors` or `/api/connectors` (403).
- Owners cannot use connectors over the team URL either. The connectors API accepts only a
  loopback Host header (`native/dataplane/src/connectors/web.rs`). So on the team listener `/api/connectors`
  answers 403, and the connectors page and the composer's connector menu have nothing to show.

Install, manage and use connectors from `http://127.0.0.1:8077` (or the port `brahma status`
prints) on the node's own machine.

## Where things live

| Path | What |
|---|---|
| `~/.brahma/connectors.json` (0600) | installed connectors: id, catalog id, non-secret config, enabled, installed_at |
| macOS login Keychain, service `brahma-connector`, account `<id>/<field>` | secrets |
| `~/.brahma/connector-secrets.json` (0600) | secrets on Linux and Windows (no Keychain) |
| `~/.brahma/connectors/<id>/` (0700) | each server's working directory (Memory keeps its graph here) |
| `~/.brahma/connectors/<id>/sign-in` (0600) | what signing in gave, sealed (ChaCha20-Poly1305) with a key kept with the secrets |
| `~/.brahma/logs/connectors.log` | what the servers print to stderr |

All of these follow `BRAHMA_HOME`.

Brahma stores a secret by running `/usr/bin/security add-generic-password ... -w` with the password
on stdin. `-w` comes last with no value, so `security` reads it from there. The secret never
appears in an argument list that `ps` can show. `security` takes at most 128 characters that way, so a longer secret is a
sealed file next to `sign-in`, and the Keychain holds its key.

A secret reaches its server only through an environment variable or an HTTP header, never on the
command line. The catalog tests enforce this.

## How servers run

`brahma-expertd`, the node's Rust program, is the MCP client. It uses the official Rust SDK
([rmcp](https://github.com/modelcontextprotocol/rust-sdk)); the code is in
`native/dataplane/src/connectors/`. No port or socket is opened for connectors: the dashboard's
API and the chat call this code directly.

### MCP servers are untrusted code

Each server is its own process, in its own process group (a job object on Windows), so stopping it
stops what it started. Its environment is made from nothing: PATH, HOME, the user's name, the
locale and the temporary folder, on Windows also the system folders programs need, and that
connector's own settings. It never sees the mesh key, a token or any `BRAHMA_` setting. It works in
its own folder.

A remote server is reached over Streamable HTTP. Redirects are not followed, because they would
carry the connector's secret to another address.

### What the app carries

The desktop app needs nothing else on the computer. Beside `brahma-expertd` it has a `tools` folder
(`desktop/runtime/build_runtime.py` makes it, `connectors/bundled.rs` uses it):

| In the folder | For |
|---|---|
| The Web Fetch, Time, Memory and Browser servers, with everything they need | These are always on. They start from the app's own files and download nothing. |
| `uv`, and Node.js with npm | The other connectors that run on this computer. The first start downloads the server, and uv also fetches Python 3.13 for it if it isn't there. |
| A Chromium without a window (macOS and Linux) | Browser uses Chrome if you have it, then Edge, which Windows comes with. With neither, it uses this one, and pages open out of sight. |

A server in the folder is used only at the exact version the catalog names; `tests/test_connectors.py` checks that they
match. The app's own copies come before anything installed on the computer, whose Node.js may be too old.

A node from `install.sh` or from source has no such folder. It uses the `uvx`, `npx` and Chrome it finds.

**Signing in to sites in Browser.** With Chrome or Edge, a window opens and you can sign in there by hand. It is not your
usual browser window: it has a profile of its own (`connectors/.browser-…` in Brahma's data folder), so it doesn't know the
sites you are signed in to, and what you sign in to there stays signed in for the next time. Brahma then acts on those
sites as you, and asks first as for any other tool. To forget every sign-in, close Brahma and delete that folder. The
window closes after half an hour without use. Google says it may refuse sign-ins in a browser that a program controls. The
app's own browser has no window and keeps nothing. Connectors that sign in to a service (Notion, Slack) don't use any of
this: they open the service's page in your usual browser.

Three things still have to be on the computer: Git for the Git connector, the Azure CLI's sign-in for Azure, and the
app or database that a connector talks to.

On Ubuntu 23.10 and later, only programs the system knows may use the kernel feature Chromium's sandbox is built on. The
app's own browser runs without that sandbox there. An installed Chrome keeps it.

On Windows, a computer's own `npx` is a batch file, and `cmd.exe` would read its arguments a second time. Brahma
starts npm's own script with Node instead.

| Limit | Value |
|---|---|
| Timeout per call | 20 seconds |
| Timeout for the first start (npm or uv may download the pinned package) | 120 s |
| Result size | 200,000 characters |
| A server is stopped after | 5 idle minutes (Browser: 30), or when you disconnect it |

A server that ended is started again by the next request.

### Process isolation only

This is process isolation, not a sandbox. A connector runs as your user and can reach whatever you
can reach: files, network, other programs. Read-only flags are enforced by the server itself.
Connect only what you trust, and prefer read-only database accounts.

`npx -y pkg@x.y.z` and `uvx pkg@x.y.z` pin the server package. Its dependencies are resolved by npm
or uv within the package's own version ranges, so they are not pinned byte for byte. Those of the servers the app
carries are: `desktop/runtime/tools` has a lock with a hash for each.

## Status

Implemented and covered by the tests in `native/dataplane/src/connectors/tests.rs`, against local
fake MCP servers that share no code with the SDK:

- the catalog's rules (`tests/test_connectors.py` checks the schema);
- config validation and launch rendering;
- the passive discovery parsers;
- store permissions and file-based secrets;
- servers over stdio and Streamable HTTP: list tools and resources, read, call, write
  confirmation, output caps, a server that ended, idle shutdown;
- signing in, against a local OAuth service: registration, the permissions asked for, renewal, a client secret, a sign-in
  that was withdrawn, and forged or declined answers;
- the dashboard routes, which refuse non-loopback Host headers (DNS rebinding), foreign Origins
  and non-JSON POSTs. The 127.0.0.1 dashboard as a whole also refuses non-loopback Hosts and
  cross-site POSTs. The team listener in [sign-in.md](sign-in.md) accepts only its public host;
- the chat path (`native/dataplane/tests/chatapi.rs`): selections sent with a chat message are
  fetched and framed as untrusted attachments, and a write tool named in a selection is refused
  without running.

Not done yet, or not verified:

| Item | Status |
|---|---|
| Model-initiated tool calls | With Tools on ([agents.md](agents.md)). The + menu is tested in a browser with stand-in connectors (`tests/test_chat_queue.py`). |
| Real servers | Not run. None of the catalog's third-party servers has been tested with live data, so flags, env names, tool names and addresses come from each publisher's documentation. Home Assistant's docs describe OAuth sign-in. The Bearer long-lived token used here follows Home Assistant's standard HTTP auth (taken from the integration's source), but no live instance has confirmed it. |
| Signing in (OAuth) | Not tried with a real service. The 46 services that use it document registration by any app, or publish it in their server's metadata; for Linear, Gusto, Mailchimp, Granola, Egnyte, WordPress.com, Bitly and alphaXiv only the documentation could be read. |
| The Keychain path | Checked by hand (`security` reads `-w` from stdin). The tests use the file fallback so they do not touch your Keychain. |
| SSDP matchers | Empty in the catalog: none of the listed products is known to answer SSDP. |
| Sandbox | None. Connectors are not confined beyond process separation and their own flags (see above). |
