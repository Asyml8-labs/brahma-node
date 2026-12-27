# Hermes and OpenCode in Brahma's chat

You can hand a job to Hermes or OpenCode from Brahma's chat. The agent runs on your machine with the
model Brahma is running, works in the folder you pick, and asks you through Brahma before it acts.

The code is in `native/dataplane/src/agents`: `outside.rs` (find, set up and run an agent), `tree.rs`
(track its changes), `door.rs` (its way to the model) and `acp.rs` (the [Agent Client Protocol](https://agentclientprotocol.com), version 1, over
the agent's stdin and stdout).

## What you need

Brahma never installs an agent. If one can't run, the chat says why.

| Agent | Version | Also needs |
|---|---|---|
| OpenCode | 1.1 or later, below 2 (`npm install -g opencode-ai@1`) | A model that can use tools |
| Hermes | 0.19 or later, with its ACP part (`hermes-agent[acp]`) | A model that can use tools and remembers at least 64,000 tokens |

Brahma looks on the `PATH` and in the folders the usual installers use, because an app started from the
Mac's Dock gets a short `PATH`.

If a program is there but does not start, the chat says how it failed (its exit code or that it gave no
answer in 60 seconds) with the last line it printed, and the node's log has the same. Brahma tries again
the next time it looks.

Hermes from Homebrew, or from a git checkout without tags, doesn't know its own version number and says
`unknown` or `git.<commit>`. Brahma runs it, and shows no version. Older ones, which can't ask, always say
their number.

### Why not OpenCode 2

Homebrew installs OpenCode 2; OpenCode 1 comes from npm. We tried 2.5.1 and 2.6.7. With rules it can read,
2 does ask over the same protocol. Brahma still refuses it, because:

* A permission rule it can't read is dropped without a word, and its own default is to allow. In our test
  it then read, edited and ran a command with no question. The two settings that guard against this in
  OpenCode 1 (`OPENCODE_PERMISSION` and `OPENCODE_PURE`) are gone.
* Its new `execute` tool runs a small program. Its questions about the steps don't say what kind of step
  it is, so Brahma can't refuse a file with keys or one outside the folder.
* It starts a server on a port it picks itself. The Mac's sandbox could allow that only by opening every
  local port to it.

## The model

The agent gets no key of yours. Brahma opens a small local server for each run, called the door. It
passes on two requests, `GET /v1/models` and `POST /v1/chat/completions`, always to the model you
picked, and only with that run's own password. Unless you turned off [computer use](computer-use.md), it
also has `/mcp`, the computer's other apps as tools. It closes when the run ends.

## Your own settings stay as they are

Each run gets a private settings folder, deleted afterwards. Your own Hermes and OpenCode settings,
keys, plugins and memory are not read or changed. The project's own OpenCode settings are ignored too,
since they could allow everything.

* **OpenCode** is told to ask before every tool. Its sub-agents, skills and plugins are off.
* **Hermes** by itself asks only about commands it finds dangerous. A small plugin in the run's folder
  makes it ask about every command, file read and search, and leaves it seven tools. If the plugin does
  not load, Brahma refuses to run Hermes. From 0.22 a second process, Hermes's gateway, runs the tools:
  each run has its own in the private folder, never yours, and that is the one that must load the plugin.

Both stop after 25 steps, or 80 with computer use on.

## What it may do

| The agent wants to | Brahma |
|---|---|
| Read or search files | Asks as `read_files` |
| Change files in the folder | Asks as `write_files`; the step shows the change |
| Run a command | Asks as `run_commands`, with the whole command |
| Delete files, or run a plain delete command such as `rm` | Asks as `delete` |
| Look at the web (only without a sandbox) | Shows it as a step, and doesn't ask |
| Use another app on the computer | Asks once for each app ([computer-use.md](computer-use.md)) |
| Do something Brahma can't classify | Asks as `other`, every time |
| Change a file outside the folder | Refuses |
| Open a file that holds keys or passwords, such as `.env` | Refuses |
| Change `.git`, `.brahma`, `.kiro` or `AGENTS.md` | Refuses, and removes one that a command created |

Brahma's permission table decides which of these questions reach you. The agent only ever hears "yes,
once" or "no". What it writes is treated as text and can't grant a permission. Spotting a delete inside
a command is best effort: a script can delete files without saying so.

A job needs a folder. Your home folder, and any folder that holds keys, are refused.

If OpenCode finishes a file change without having asked, Brahma ends the run and says so.

### The sandbox

| System | Second guard |
|---|---|
| Linux with bubblewrap | The agent can write only in the folder and its private folder. It has no network except the door. Files with keys are hidden |
| macOS | The same limits through `sandbox-exec`, with only the door's port and the agent's own port open, and Unix sockets only in the private folder |
| Windows, or Linux without bubblewrap | None. The questions are the only guard, and each question about a command says so |

As with Brahma's own [coding agent](code.md), a command in the sandbox can still read other files on the
machine that are not known to hold keys.

## Stop

Stop asks the agent to end, waits 0.4 seconds, then ends it and everything it started. It also hangs up
on the model. On macOS a system program that detached itself less than a second earlier can be missed.

## Changed files and undo

Brahma compares the folder before and after the run, so it finds every change, including those made by
commands. `outside::run` returns:

```
{"text": "...",
 "changed": ["/full/path", ...],
 "undo": {"items": [{"path", "was": "file"|"missing"|"link"|"dir", "copy"?, "mode"?, "to"?}]}}
```

`outside::put_back(undo)` restores the files and returns the paths it could not restore. The copies are in
the run's own folder (`~/.brahma/agents/runs/<id>/outside/`) and go with it. `kept.jsonl` there lists them as
they are made, so a run whose node ended in the middle of it can be undone too.

The originals are copied before your yes reaches the agent: the files named in an edit, and the whole
folder before the first command. Limits:

* A file over 20 MB, or past 300 MB in all, is listed as changed but can't be put back.
* `.git`, `__pycache__`, `node_modules` and Python environments are not tracked.
* Your own edits in the folder during a run count as the agent's.
* A folder with more than 100,000 files is refused.

## Tests

`native/dataplane/tests/agents_outside.rs` drives a scripted agent, and the real ones when you name the folders that
hold them:

```
BRAHMA_TEST_AGENTS=/path/to/opencode/bin:/path/to/hermes/bin \
  cargo test --manifest-path native/Cargo.toml -p brahma-dataplane --test agents_outside
```

Checked on Linux on 2026-12-26 with OpenCode 1.19.6 and Hermes 0.19.0 and 0.22.4, with and without
bubblewrap, against a scripted model. On Windows Server 2022, OpenCode 1.19.6 and Hermes 0.19.0 do
the same small jobs, ask first and stop. No whole job was run on macOS yet, or with a real Brahma model.
