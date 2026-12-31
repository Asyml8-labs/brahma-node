# Tools and agents in the chat

This page is about the chat's tools: what the model can do on your computer, what it asks you first, and how
that is built. It is for people who use the chat with tools on and for engineers who work on `native/dataplane/src/agents`.

## Contents

- [What it can do](#what-it-can-do)
- [What it asks](#what-it-asks)
- [What it never does](#what-it-never-does)
- [Stop, undo and limits](#stop-undo-and-limits)
- [How it works](#how-it-works)
- [Routes](#routes)
- [Where things live](#where-things-live)
- [Known gaps](#known-gaps)

## What it can do

Tools are on from the start, for the messages that need them: one about your files or apps, one with a web address or
the name of a connector you added, and the ones that follow it in the same chat. The ordinary chat answers the rest,
with its facts, memory and layers. The switch by the composer turns Tools off, or on for every message. The folder is
your Documents until you pick another.

With Tools, the model answers as usual, or calls a tool, reads the result and goes on.

While the camera is on, a message goes with what it sees ([docs/vision.md](vision.md#when-a-frame-goes-into-a-prompt)),
and in Ambient mode with what was said on a call you have transcribed (`eyes` and `ambient` in the run request). Both are in front of your
message only, not repeated at each step. They choose no tools, and a web address in them is asked about like one from a file.

| Tool | What it does |
|---|---|
| `read_page` | Reads a public web page as text. https only |
| `list_files`, `read_file`, `search_files` | Look in the folder you chose |
| `write_file`, `edit_file` | Create and change text files in it |
| `delete_file` | Deletes a file in it |
| `run_command` | Runs a command in it, in the sandbox of [Brahma Code](code.md#the-sandbox): no network, no writes outside the folder |
| Your connectors' tools | Started when they are needed ([connectors.md](connectors.md)) |
| The computer's other apps | Look, press, type and scroll in them. [Computer use](computer-use.md) is on until you turn it off in Settings |
| `find_tools` | Looks for a tool that is not in the list yet |

PDF, Word, Excel and PowerPoint files are read and searched as text, in a separate process, up to 25 MB each. 3D
models (STL, OBJ, 3MF) are [measured](attachments.md#3d-models). Only text files are written. A search does
not download files that are only in iCloud, and says how many documents it could not open.

Web search comes with a connector. Parallel Search, Exa Search, Tavily Search and Firecrawl work without an account, up to a free limit;
Brave Search needs a key.

The model sees at most eight tools at a time, because a small model does worse with more. A connector is started
when your message names it ("in my Notion pages") or when the model searches for a tool that fits. The Files, Disk, Network
Share and Web Fetch connectors are not offered here. The tools above do their work, with the checks below.

### Looking something up

A question about something live (weather, news, scores, prices, directions, travel times, transit, places, flights) is asked about before
it is answered, with Tools on or off. The page decides this, not the model: it goes by the words of the question and the
connector catalog. The card names the service and shows the text that would go to it: your question as you wrote it, which
you can edit. You click, or reply with a plain "yes", or answer without it.

- The search is Parallel Search. When it doesn't answer, for example because its free limit is reached, the same text goes to
  Exa Search. Neither needs an account, and the card names both. A search connector with your own key comes before them. The
  first click also connects them.
- Every lookup asks, also for a question that goes on from one ("and tomorrow?") or answers what Brahma asked back ("Where from?"): the text then has the first question before it. Only the text in the card is sent (`Talk::searched` in `agents/loops.rs`). The model then answers from
  the results with no tools at all, so it can't put anything else from the chat into another search or a web address.
- Flights go to Kiwi.com. The model fills in the route and dates, and each search is shown to you before it is sent.
- No connector gives step-by-step transit directions or live service status. A search finds station and accessibility pages.

A reply that says it can't reach something, or sends you to another company's app for a live question, gets the next step under it: a
search, the page of a connector you named, the Tools switch for your files, or a link to the connectors without a promise that
one fits. In ambient mode, say "Brahma, yes" to the card, or click.

## What it asks

One table covers every tool and every agent (`native/dataplane/src/agents/permit.rs`):

| Kind | Asks |
|---|---|
| Read a web page whose address you wrote | Never |
| Read another web page | Once for each address in a reply, or once for each website |
| Look something up with a service open to anybody (web search, flights) | Every time, with the text that is sent |
| Look something up in an account or a server of yours | Never |
| Read files | Once for each folder |
| Create or change files | Once for each folder |
| Run a command in the sandbox | Once for each folder |
| Use another app on this computer | Once for each app |
| Send in your name | Every time |
| Delete | Every time |
| Spend money | Every time |
| Any other connector tool that isn't known to only read | Every time |

The question shows the change as a diff, or the whole command. "Always" is remembered for that folder and what is really
inside it: links are followed first. Settings lists what you allowed and takes it back, which counts at once,
also in a run that is going on.

"Always" for a web page is for its website: every page on that host, with or without `www.`, and no other host
beneath the same name (`google.com` does not cover `script.google.com`, where anybody can have a page). An address can
carry text from the chat to that site, and with Always you no longer see it first. The card says so. A page there that
leads to another website is not followed: the model has to ask for that address. A site with a port or a number for a name
is asked about every time, and so is a search with a public service.

A connector's tool only reads when the catalog does not list it as a write tool and its server marks it read-only
(`catalog::requires_confirmation`). Its name decides only which words the question uses.

Where there is no sandbox (Windows, or Linux without bubblewrap), a command asks every time and the question
says so. Hermes and OpenCode ask through the same table: where there is a sandbox they run inside one, so their
commands can be allowed for a folder too.

## What it never does

- **Take an answer from anything but you.** What a page, a file, a command or a connector returns reaches the model marked
  as untrusted data, and it can't close its frame or start a turn. An answer comes only from `POST /api/agent/answer`, which
  needs the dashboard's launch key and its own origin.
- **Read secrets.** `.env`, keys, credential files and `.git` are never read, listed, searched or changed, and the
  sandbox hides them from commands.
- **Leave the folder.** Paths and links that lead out are refused. The home folder itself, `~/.brahma` (which holds
  the permissions) and folders with sign-in keys can't be chosen.
- **Change its own rules**: `AGENTS.md`, `.brahma/` and `.kiro/` at the top of the folder.
- **Reach this computer or your network through a web address.** Every address a name resolves to must be public.
  The connection goes to an address that was checked, so a second DNS answer changes nothing. Each redirect is
  checked again. A page is capped at 2 MB and 30 seconds, and no cookies are sent.
- **Push, change git settings, use network tools or install packages** in a command (Brahma Code's list).

## Stop, undo and limits

- Stop ends a run within a second: the model stops writing and a command's processes end.
- Before a command runs in the sandbox, the folder is searched for files with keys and passwords, to hide them. Stop ends that
  too. In a large folder it is done once for each reply (1.4 million files take about 20 seconds on a Mac). After a minute Brahma gives
  up: the command is not run, and Brahma asks you to choose a smaller folder. Reading, listing and searching files still work there.
- A command that does nothing, such as `echo ok`, is not run unless you asked for it. Small models use one when they have no
  tool for a question. Brahma tells the model to answer in words, and the second time takes its tools away for that reply.
- Undo puts back the files the run's file tools changed, including deleted ones. A file that changed again since is left alone and
  named. What a command changed is not undone. A file over 100 MB is not changed, as it could not be put back.
- A run ends after 25 steps (80 once it works with the computer's apps; for Hermes and OpenCode, with computer use on), and it says so. A command has 10 minutes.
- When the model asks for the same step three times in a row, or four steps in a row bring nothing that an earlier one
  didn't, it gets no more tools and answers from what it has. If it still has no words, Brahma says what it tried.
- In one reply a page is read once and an unchanged file or folder is looked at once: asking again gives the model
  the earlier result. A step that changes something makes every look a new one.
- Pages that their scripts draw, such as Google Maps, can't be read: Brahma runs no scripts. The step says so, and after
  two such pages of a website the rest of it is left alone for that reply.
- A question that nobody answers for 30 minutes ends the run. Four runs can go at once.
- For Hermes and OpenCode, Undo covers what they changed in the folder, with the same rule for a file that changed again since.
- If Brahma itself dies, the run ends with a message, and Undo still works. For a Hermes or OpenCode run that was still
  going, it covers the files that were there before, and new ones the agent named, not new files a command made.

## How it works

The runs are inside `brahma-expertd`, the node's Rust program (`native/dataplane/src/agents`), one thread for each. What
a run starts (a command, Hermes, OpenCode, `brahma-hands`, a connector) is a program of its own, with an environment made
from nothing. It never sees the mesh key, a token or any `BRAHMA_` setting. When the node stops, the runs are stopped and
have 3 seconds to end their programs.

A run reaches the model at `/v1/chat/completions` on the dashboard's own port (`dashfront.rs`, `local_routes`). That
route needs the launch key in `~/.brahma/run/dashboard-<port>.json` (0600), so other users of the computer can't
use it, and it works with "Use Brahma in other apps" off. The team listener does not have it.

`loops.rs` sends the conversation and the tools, runs each call the model makes, one at a time, and sends the results back.
When the conversation outgrows the model's window, the oldest results are dropped.

## Routes

On the 127.0.0.1 dashboard only, with the connectors API's checks. The team listener refuses them. The phone listener lets
a paired phone start, follow and stop a search the owner agreed to on the card, and nothing else (`look_up` in
[brahma/phone.py](../brahma/phone.py)).

| Route | Body or query | Answer |
|---|---|---|
| `POST /api/agent/run` | `messages`, `model`, `agent`, `folder`, `eyes`, `ambient`, `speak`, `connector` (look it up with this one), `search` (send it this text) | `{run}` |
| `GET /api/agent/events` | `run`, `after` | `{events, next, done}`; waits up to 25 s |
| `POST /api/agent/answer` | `run`, `ask`, `choice` | `{ok}`. A choice the question didn't offer is refused (400) |
| `POST /api/agent/stop` | `run` | `{ok}` |
| `POST /api/agent/undo` | `run` | `{restored, kept}` |
| `GET /api/agent/agents` | | `{agents}` |
| `GET`, `POST /api/agent/permissions` | `op: "revoke"`, `kind`, `target` | `{grants}`, `{revoked}` |
| `GET`, `POST /api/agent/settings` | `on` | `{on}` |
| `GET`, `POST /api/agent/computer` | `on`, or `ask: true` for macOS to ask again | `{here, on, missing}`: the [computer use](computer-use.md) switch |

Events are `text`, `step`, `ask`, `answered`, `error` and `done`, and with `speak: true` also `say`: a sentence or so of the
text, cleaned for reading aloud. An `ask` lists the choices it takes: `always` is
there only for the kinds that are remembered. The `text` of `done` is every `text` event joined.

## Where things live

| Path | What |
|---|---|
| `~/.brahma/agents/permissions.json` (0600) | what you allowed |
| `~/.brahma/agents/settings.json` | the Tools and Computer use switches. One that was never touched is on; if the file can't be read, both are off |
| `~/.brahma/agents/runs/<id>/` (0700) | the last 20 runs: their events, and the files as they were before |

## Known gaps

- What it can do depends on the model. Marco-Nano, the small starter model, read a file and answered from it, but when
  asked to add a line to that file it only talked about it. It also writes some calls as plain text: those are read
  and asked about like any other call, and if one only repeats the last step it is asked once more, without tools.
- Hermes and OpenCode read pages with their own tools, which this check does not cover.
- If `brahma-expertd` is killed outright (not stopped), a command it was running ends with it: the Linux sandbox, a Windows
  job object or, on a Mac, a small process beside the command sees to that. On a Mac, a system program that had cut itself
  loose from the command can be missed.
