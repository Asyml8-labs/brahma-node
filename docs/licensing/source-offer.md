# The source offer (AGPL section 13)

Section 13 of the AGPL-3.0 says that if you modify the program, your modified version must
prominently offer all users interacting with it remotely through a computer network an
opportunity to receive its Corresponding Source. A Brahma node makes that offer itself.

## What the node shows

* **A "Source" link on every page.** The shared navigation (`brahma/appnav.py`) puts it on the
  network, settings, live view, explorer, model graph, connectors, operator and dashboard pages.
  The chat page has it at the foot of the chats pane and in Settings > More, for owners and for
  members signed in over `brahma remote`. The link goes to the repository at the commit the node
  runs: `https://github.com/Asyml8-labs/brahma-node/tree/<commit>`.
* **`GET /source`**, JSON, for owners and members alike (it is in the member allowlist,
  `native/dataplane/src/auth/web.rs`):

```json
{
  "repository": "https://github.com/Asyml8-labs/brahma-node",
  "commit": "<40 hex characters, or null if unknown>",
  "commit_from": "git | source.json | BRAHMA_SOURCE_COMMIT | unknown",
  "modified": false,
  "url": "https://github.com/Asyml8-labs/brahma-node/tree/<commit>",
  "version": "0.4.0",
  "license": "AGPL-3.0-only",
  "license_name": "GNU Affero General Public License v3.0 only",
  "license_url": "https://www.gnu.org/licenses/agpl-3.0.html",
  "copyright": "Copyright (C) <year> <holder>",
  "enterprise": {"path": "brahma/ee/", "license": "LicenseRef-Brahma-Commercial", "note": "..."},
  "commercial_license": {"contact": "...", "terms": ".../COMMERCIAL-LICENSE.md"}
}
```

`python -m brahma.legal show` prints the same on the machine.

## How the node knows its commit

`brahma/legal.py` looks, in order, at:

1. `BRAHMA_SOURCE_COMMIT` (a 40-character commit) in the node's environment;
2. git, when the code runs from a checkout (`./install.sh --editable`); it also reports
   `"modified": true` when tracked files differ from that commit;
3. `BRAHMA_HOME/source.json`, which `install.sh` writes from the checkout it installed
   (`python -m brahma.legal record SRC OUT`).

With none of these, `commit` is null and the link goes to the repository's main page. The
answer is worked out once per process.

## If you run a modified Brahma

The link and `/source` point at the upstream repository by default. If you change the code and
let others use your node over a network, publish your changed source and set:

```bash
BRAHMA_SOURCE_URL=https://git.example.org/you/brahma   # where your modified source is
BRAHMA_SOURCE_COMMIT=<the commit you run>
```

The link then goes to `<BRAHMA_SOURCE_URL>/tree/<commit>`. `"modified": true` in `/source` is a
reminder that the running code differs from the commit it names. Whether a given setup meets
section 13 is for you and your counsel; the node only makes the offer easy to keep accurate.
