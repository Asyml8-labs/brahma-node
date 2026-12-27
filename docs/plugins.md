# Plugins (skill packs)

This doc covers plugins: text packs that change how Brahma's model works, starting with Ponytail.
It is for users who turn them on and for engineers who add one to the catalog or call them from
code. Connectors, the other half of the marketplace, are in [connectors.md](connectors.md).

## Contents

- [What a plugin is](#what-a-plugin-is)
- [Ponytail](#ponytail)
- [Where plugins apply](#where-plugins-apply)
- [System plugins](#system-plugins)
- [The marketplace page and the CLI](#the-marketplace-page-and-the-cli)
- [brahma review](#brahma-review)
- [The band](#the-band)
- [Pinning and hash checks](#pinning-and-hash-checks)
- [Where things live](#where-things-live)
- [Adding a plugin to the catalog](#adding-a-plugin-to-the-catalog)
- [Status](#status)

## What a plugin is

A plugin is a skill pack: Markdown text with rules the model follows (a mode) and slash commands
(skills). It runs no code, reads no files and opens no connections. It cannot add tools, change
write confirmation, or relax the rules for untrusted text from connectors, web pages or the camera.

The catalog is `native/dataplane/src/plugins/catalog.json`, built into the node, curated by Asyml8. Each entry pins its source to an
exact commit and lists the files Brahma takes from it.

## Ponytail

[Ponytail](https://github.com/DietrichGebert/ponytail) by Dietrich Gebert (MIT) is "lazy senior dev
mode": the smallest change that fully solves the task, reuse before new code, and never cutting
validation, security, error handling or tests. Brahma bundles version 5.3.3 at commit `ebd8654`.

| From Ponytail | In Brahma |
|---|---|
| `skills/ponytail/SKILL.md` | The Ponytail mode, levels lite, full (default) and ultra, filtered per level the way Ponytail's Claude Code hook does it |
| `skills/ponytail-review/SKILL.md` | `/ponytail-review`, and the review in `brahma review` |
| `skills/ponytail-audit/SKILL.md` | `/ponytail-audit` |
| `skills/ponytail-debt/SKILL.md` | `/ponytail-debt` |
| `LICENSE` | Shipped beside the pack |

Ponytail's hooks, status band, board and statusline are code for Claude Code, Cursor and other
hosts and are not included. Brahma's band ([below](#the-band)) is its own, after Ponytail's design.

Ponytail's published gains were measured in Claude Code on a hosted model. Nobody has measured
them on Brahma's local models yet.

## Where plugins apply

| Surface | What it is | Ponytail by default |
|---|---|---|
| `chat` | The chat page | Off. Turn it on in the marketplace, or type `/ponytail on` (or `lite`, `full`, `ultra`, `off`) in the chat. The switch covers all chats, and the level is one per plugin, so the bot and `brahma review` use it too |
| `bot` | mybrahma.bot ([bot.md](bot.md)) | Always on (system plugin) |
| `code` | `brahma review`, and Brahma Code ([code.md](code.md)): the rules in each task's prompt and the review of each task's diff before its commit | Always on (system plugin) |

In the chat, a mode's text goes in front of the conversation as part of the first system message,
inside `<plugin-mode id="...">`. It is part of the fixed prompt prefix, so the prefix cache keeps it
after the first message. Typing `/` in the composer lists the commands. When your text starts with
`/ponytail-review` (after any attached files), the node puts the command's text in front of that
message as it sends it. Your message itself keeps the command, so a saved chat and Continue still
use it, and the system message stays the same from turn to turn. A command inside an attached file
does nothing. The reply's footer names the plugins that ran.

Only messages from the chat page (`source` `chat`) get the chat's plugins. Calls from the bot, from
MCP clients and from `brahma review` don't, so each surface keeps its own switches. Layer mode
uses its own prompt and skips them.

In the bot, the rules follow the bot's own rules in its system prompt, marked as unable to override
them. On team nodes ([sign-in.md](sign-in.md)), members get the modes and commands the owner turned
on, but only the owner can change them, from this machine's dashboard.

## System plugins

Some plugins and connectors are built into Brahma: always on, they can't be turned off or removed,
and the marketplace shows them with a **Recommended** badge and a pill switch locked on.

| System plugin | Kind | Locked on for |
|---|---|---|
| Ponytail | skill pack | the bot and code (`brahma review`, Brahma Code); the chat stays your switch |
| Browser (Playwright) | connector | everything; the same Playwright server mybrahma.bot uses |
| Time | connector | everything |
| Web Fetch | connector | everything |
| Memory | connector | everything |
| Disk (read-write) | connector | everything; covers mounted drives only |
| Files (read-only) | connector | Recommended, but not locked: you pick its folder and can disconnect it |

The connectors are in [connectors.md](connectors.md#system-connectors). For a skill pack, the
catalog's `"system": true` and `"locked": [...]` set this. A locked surface is on whatever
`plugins.json` says, even when that file can't be read. A pack whose files fail their hash is still
skipped. Turning a locked surface off is refused by the marketplace page, `/api/plugins` and
`brahma plugins`.

## The marketplace page and the CLI

Open `http://127.0.0.1:8077/marketplace` (`brahma open marketplace`). It has two tabs: Plugins and
Connectors (`/connectors`). For each plugin it shows the publisher, trust, license, the pinned
commit as a link, switches per surface, the level, and the full text it adds to prompts.

```bash
brahma plugins                      # list: where each plugin is on
brahma plugins catalog              # with summaries and pinned commits
brahma plugins show ponytail        # the mode text at its current level, and its commands
brahma plugins enable ponytail chat # one surface, or all three without one
brahma plugins disable ponytail     # the chat only: bot and code are locked on
brahma plugins level ponytail ultra
brahma plugins install <id>         # a catalog plugin that isn't bundled
brahma plugins remove <id>
```

## brahma review

Every code change gets a Ponytail review:

```bash
brahma review                       # uncommitted changes, else the last commit
brahma review --staged
brahma review --base main           # main...HEAD
brahma review --diff change.patch   # or - for stdin
brahma review --tests "pytest -q"   # run the tests first; their counts go in the band
```

It runs on this machine's node in private mode. The model sees the diff with 20 lines of context
around each change, marked as untrusted data, and is told to say under `Not checked:` what that
hides. A diff over 120,000 characters is cut, and the review is told so.

Exit codes: 0 when the review ends `Verdict: Ship.` (or Ponytail's clean `Looks good. Ship.`), 1
when it asks for fixes, 2 when it has no verdict line, 3 when there was no review (the node is not
running, git failed, nothing to review, or no review plugin is on), with the reason on stderr.

## The band

The band shows what a task cost, in the columns Ponytail's band uses:

| Column | Where it comes from |
|---|---|
| Cost | $0.00 on your own devices. If you set a hosted price (USD per million tokens) on the marketplace page, it also shows what the same tokens would cost on a hosted API |
| Tokens | Prompt and output tokens from each reply's `done` event |
| Turns | Replies in this chat or task |
| Agent time | Time from send to the last token |
| Reuse | Coding only: existing functions the change calls, against new ones it defines. Definitions come from the revision the change is based on; tests, vendored and generated files don't count. Regex, not a parser |
| Tests | Coding only: pass and fail counts from the last test run (pytest, jest, vitest, cargo, node --test, TAP) |

The chat page shows it in the prompt bar, for the open chat. `brahma review` prints it under the
review. The code is `native/dataplane/src/plugins/band.rs`.

## Pinning and hash checks

`files_sha256` in the catalog is SHA-256 over the sorted lines `<sha256 of file>  <path>` (the
format `sha256sum` prints) for the listed files. Brahma checks it
whenever it reads a pack. A pack whose files don't match is skipped as if it were off, and the marketplace shows why.

`brahma plugins install` downloads the pinned commit's tarball from `codeload.github.com` and keeps
only the listed files. Refused, with nothing written: links, absolute paths, `..`, non-UTF-8 text, a
file over 64 KB, a pack over 512 KB, a download over 50 MB, and any hash mismatch. The tarball is
the whole repository at that commit (Ponytail 5.3.3's is 10.9 MB, mostly images), so the download
cap is well above the pack cap.

## Where things live

| Path | What |
|---|---|
| `native/dataplane/src/plugins/catalog.json` | The catalog; `catalog.schema.json` validates it in the tests |
| `native/dataplane/src/plugins/packs/<id>/` | Bundled packs, built into the node, with their license and a NOTICE.md |
| `~/.brahma/plugins.json` (0600) | Switches per surface, levels, installed packs, the band's hosted price. If it can't be read, every plugin is off until it is fixed or removed |
| `~/.brahma/plugins/<id>/<commit>/` (0700) | Installed packs that aren't bundled |

`BRAHMA_PLUGINS` points to another state file.

## Adding a plugin to the catalog

1. Read every file you list, at the commit you pin. Plugin text goes into prompts: anything in it
   that tells the model to skip checks, send data or change its tools keeps it out.
2. Add the entry: pinned commit, the file list, `files_sha256`, the mode file, commands, and
   defaults per surface.
3. Bundle it under `native/dataplane/src/plugins/packs/<id>/` with its license and a NOTICE.md, list its
   files in `BUNDLED` (`plugins/mod.rs`), and add it to the repository's NOTICE, or leave `bundled` false so users install it.
4. `cargo test -p brahma-dataplane --lib plugins::` checks the file list and the hash, and
   `pytest tests/test_plugins.py` the schema.

Updating a plugin means a new commit and a new hash in the catalog.

## Status

Covered by the Rust tests in `native/dataplane/src/plugins/tests.rs` and by `tests/test_plugins.py`: the catalog and schema, hash checks and refusal of changed
files, levels, switches and the fail-closed state file, commands per surface, the review messages,
the installer and each of its refusals (from local tarballs), the chat path end to end through
`/api/chat`, the bot's prompt, the API's site checks, the band and `brahma review`.

| Item | Status |
|---|---|
| Brahma's coding agents | Brahma Code ([code.md](code.md)) uses the `code` surface: Ponytail's rules in every task and its review before every commit |
| Download from GitHub | Covered by local tarballs only. The pinned files' hash was checked against a git clone of the commit |
| Ponytail's effect on local models | Not measured |
| Plugins that run code | Not supported. They wait for the sandbox in brahma-bot.md §8 |
| Paid listings | None |
