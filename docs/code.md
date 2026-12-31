# Brahma Code

Brahma Code is a coding agent that runs on your own node. Ask for a change in plain words in its
full-screen interface, or write down what a change must do (a spec) and let it do the spec's tasks
one at a time, each in a fresh conversation, each ending in one commit that you review. This page is
for owners who run it and engineers who change it.

This release has the full-screen interface and phases C1 and C2 of the design: steering, specs, the linter, the task runner, the
policy, the sandbox and the Ponytail review gate. Writing specs with the model, review gates between
phases, hooks, escalation, waves across nodes, the dashboard page and the MCP tools come later
([Status](#status)).

## Contents

- [Quick start](#quick-start)
- [The full-screen interface](#the-full-screen-interface)
- [Steering](#steering)
- [Specs](#specs)
- [The linter](#the-linter)
- [Running tasks](#running-tasks)
- [What the agent may do](#what-the-agent-may-do)
- [The sandbox](#the-sandbox)
- [Ponytail and the band](#ponytail-and-the-band)
- [Kiro projects](#kiro-projects)
- [Where things live](#where-things-live)
- [Status](#status)

## Quick start

```bash
brahma code                           # the full-screen interface, in this project
brahma code init                      # .brahma/steering/: product.md, tech.md, structure.md
brahma code new fix-login --bugfix    # .brahma/specs/fix-login/ from templates
brahma code lint fix-login            # check the spec
brahma code run fix-login             # do the next task: tests, review, one commit
brahma code run fix-login --all       # every task left, in order
brahma code status                    # specs, tasks, steering, commands, sandbox
```

`run` and the full-screen interface need the node running (`brahma start`): the model is this
machine's node, in private mode.

## The full-screen interface

In the Mybrahma app, press **Brahma Code** in the chat's left pane, under New chat. The tray menu (the menu
bar icon on macOS) has it too, and on a Mac so does the File menu at the top of the screen (Shift+Command+B).
It opens in your terminal and offers the projects you opened before.

In a terminal, `brahma code` in a git repository opens it. `install.sh` puts the command in `~/.local/bin`. The
app does not until you ask: on a Mac, choose File > Set Up the brahma Command once, then open a new Terminal
window. That writes `~/.local/bin/brahma`, and adds the directory to your PATH in `~/.zprofile` (for bash, your
bash login file) if it isn't there. The full path works without it:

```sh
/Applications/Mybrahma.app/Contents/Resources/runtime/python/bin/brahma-expertd code
```

Type what you want and press Enter. The model reads, searches, edits and runs the tests with the same
tools, policy and sandbox as a spec's task ([What the agent may do](#what-the-agent-may-do)), and each
step shows as it happens, a change as its diff. The conversation goes on until `/clear`. On a window of
100 columns or more, a panel beside it shows the spec you work on, the files changed, the last test run
and review, the sandbox, [the model's speed](#the-models-speed), and what the session used.

What it changes stays uncommitted until you say so:

| Command | What it does |
|---|---|
| `/diff` | What changed since the last commit |
| `/test` | The project's tests |
| `/commit [TITLE]` | The tests, then the [Ponytail review](#review), then one commit of the files Brahma Code changed, on the branch you are on. Failing tests or a review that asks for fixes stop it; your next message lets the model fix them. Without a title it takes your first request's first line |
| `/undo` | Puts back what the files held before the last request. It refuses when you changed one of them since |
| `/clear` | A new conversation. The changes stay |

The footer shows how much of the model's context the conversation takes. Before it is full, Brahma Code
leaves out the older part and says so: your request stays, with a list of the earlier ones and of the files
changed, and the latest steps. A long task of a spec is shortened the same way. `/clear` starts over.

If you had uncommitted changes of your own in a file it changed, `/commit` asks before it takes them too.

Specs work here as well: `/new NAME`, `/lint NAME`, `/specs`, and `/run NAME [TASK] [all]`, which is
`brahma code run`. `/init` and `/status` are the commands of the same name. `/model` lists the models on
this computer and switches between them, `/open PATH` goes to another project, and `/help` lists every
command and key. Tab completes a command, a spec's name and, after `@`, a file; the start of a file you
name goes with your request.

| Key | What it does |
|---|---|
| Shift+Tab | The next mode: edits run (at the start), [Auto](#auto), or edits ask. The footer names it, and it can change while the model works |
| Esc | Stops the work: the reply ends on the node, and a running test is killed |
| Alt+Enter, Ctrl+J | A new line |
| Up, Down | What you sent before |
| PgUp, PgDn, the wheel | Scroll. `/mouse` gives the mouse back to the terminal, to select text |
| Ctrl+C twice | Leave |

What you send while it works waits its turn. A question about a change or a command shows it in full
and takes `y`, `n` or, for an edit, `a` (always, for that file). It takes no answer until you have
stopped typing for a moment, so the end of a sentence can't approve anything.

`brahma code check` says whether the interface can open here: it draws a screen without showing it, and
looks at the terminal, the node and the sandbox. What a machine lacks is no failure. `NO_COLOR` turns
colors off, and `BRAHMA_ANIMATION=0` keeps the egg still.

### The model's speed

The panel's Speed is the last reply's, as the node measured it. The chat shows the same decode speed. The
node takes the times itself, so the screen and the network add nothing to them.

| Figure | What it is |
|---|---|
| Prefill | Tokens of the prompt that had to be read, divided by the time to the first token. Tokens the node still held from the turn before are not counted |
| Decode | Tokens written after the first, divided by the time their steps took |
| First token | From the node taking up the reply to its first token, a wait behind another chat included |
| Prompt, From cache | The prompt's tokens, and the share of them the node still held |

A short prompt, or one that is nearly all from the cache, gives a low prefill figure: there is little to
read at once. To compare two machines or programs, use the same model, precision, prompt and reply
length, and start from an empty cache (`/clear`).

### The power board

Under the footer, a window of at least 100 columns and 30 rows shows how strong this computer is and what
Brahma uses of it, every two seconds. From 60 columns and 20 rows it is one line.

| Figure | What it is |
|---|---|
| ⚡ | The score Mybrahma gives the computer, 10 at most, and its tier (how it is computed). The network counts once a speed test has run, on an activated computer |
| CPU | The share of all threads that the node and the programs it started keep busy |
| RAM | Their memory, a model's mapped files included |
| GPU | How busy it is, and its memory. Windows tells Brahma's part. On Linux and macOS it is every program's, and the board says "all apps" |
| Disk | What they read and write. The bar is a share of the disk's measured reading speed |
| Net | What all programs send and receive: no system tells it for one. The bar is a share of the last speed test |

A bar at 90% or more is red. "–" means the system gives no reading.

## Steering

Steering is the project's standing instructions: files in `.brahma/steering/`, plus `AGENTS.md` at
the root if there is one. `brahma code init` writes three foundation files from what the repository
shows (the README, the build files, the top-level folders). Read them and fill in what it couldn't
tell. It never overwrites a file.

Each file may start with front matter that says when it is used:

```markdown
---
inclusion: fileMatch
fileMatchPattern: "src/**/*.ts"
---
```

| `inclusion` | Used |
|---|---|
| `always` (or no front matter) | In every task's prompt, first. It stays the same from task to task, so the node's prefix cache keeps it |
| `fileMatch` | When a file the task names matches `fileMatchPattern` (one glob or a list) |
| `manual` | When the task text says `#name` (the file name, or `name:` in the front matter) |
| `auto` | Listed in the prompt by name and `description:`; the model reads it with `read_file` when it applies |

`#[[file:path]]` in a steering file puts that file's text in its place. The path must be inside the
project and not a secret file.

Each mode has a budget, counted as 4 characters a token: always 8,000, fileMatch 6,000, manual 6,000,
and 4,000 for each auto file. Steering over its budget is an error that names the files and sizes,
never a silent cut. `brahma code status` shows any.

`tech.md` also holds two lists the runner reads:

```markdown
## Commands

- test: `.venv/bin/python -m pytest -q`
- lint: `ruff check .`

## Protected paths

- `src/crypto/`
```

The test command is the one command that runs without asking (in the sandbox). Protected paths add
to the built-in list ([below](#what-the-agent-may-do)); steering can't remove any.

## Specs

A small project from the first note to the merge, with every file and command, is in the guide:
[a sample project](https://mybrahma.com/guide/#code-example).

A spec is a folder, `.brahma/specs/<name>/`, committed with the code it is about. Names are
lower-case letters, digits and dashes.

| Kind | Files | `brahma code new` |
|---|---|---|
| Feature | `requirements.md`, `design.md`, `tasks.md` | `NAME` (or `--design-first`, which starts with design.md) |
| Bugfix | `bugfix.md`, `design.md`, `tasks.md` | `NAME --bugfix` |
| Quick | `tasks.md` | `NAME --quick` |

**requirements.md** has one `### Requirement N: title` per requirement, a `**User Story:**` line, and
numbered acceptance criteria. Criterion 2 of requirement 1 is `1.2`. Criteria are in EARS form:

| Form | Pattern |
|---|---|
| Ubiquitous | `THE SYSTEM SHALL <response>` |
| Event | `WHEN <trigger> THE SYSTEM SHALL <response>` |
| Unwanted | `IF <condition> THEN THE SYSTEM SHALL <response>` |
| State | `WHILE <state> THE SYSTEM SHALL <response>` |
| Optional feature | `WHERE <feature> THE SYSTEM SHALL <response>` |

They combine in the order WHERE, WHILE, then WHEN or IF. "THE SYSTEM" can be any name of up to four
words (`THE review command SHALL ...`), and a comma or THEN may come before it.

**bugfix.md** has three numbered sections: `## Current behavior` (1.x, what happens now, free text),
`## Expected behavior` (2.x) and `## Unchanged behavior` (3.x), both in EARS form. The unchanged list
becomes regression tests, written and passing before the fix.

**design.md** has sections (Overview, Architecture, Components, Data flow, Error handling, Testing
strategy) and correctness properties. Each property names the criteria it checks:

```markdown
### Property 1: errors count as failures

Validates: 2.1, 2.2
```

**tasks.md** lists the tasks. Detail lines under a task name the criteria it meets, the tasks it
waits for, and the tests it runs at the end:

```markdown
- [ ] 1.1 Add regression tests for `test_counts` in `tests/test_band.py`
  - _Requirements: 3.1, 3.2_
  - _Tests: tests/test_band.py_
- [ ] 1.2 Count errors as failures in `src/band.py`
  - _Requirements: 2.1_
  - _After: 1.1_
- [ ]* 1.3 An optional task (skipped by --all)
```

A task with sub-tasks (`1` with `1.1` and `1.2`) is done when they are. Status is kept in
`tasks.state.json` beside the spec: status, commit, review verdict, test counts, node and tokens. A
task ticked `[x]` by hand counts as done too.

Brahma's own specs are in `.brahma/specs/` in this repository. `band-test-errors` is a real bug in
the band's test counts, kept as the spec for the manual test below.

## The linter

`brahma code lint NAME` checks a spec without a model and prints one line per finding:

| Code | Level | What |
|---|---|---|
| `not-ears`, `no-shall`, `weak-modal`, `no-system`, `no-response`, `empty-clause`, `clause-order`, `if-then`, `compound` | error | A criterion not in EARS form: no SHALL, `should` or `must` instead, a clause out of order, IF without THEN, two SHALLs |
| `placeholder` | error | A template's `<...>` still in a criterion or task |
| `numbering`, `no-criteria`, `task-dup`, `unknown-ref`, `task-cycle`, `property-validates`, `no-tasks` | error | Requirements or criteria numbered out of order, a task or property citing something that doesn't exist, tasks that wait for each other |
| `vague` | warning | Words a test can't check: fast, user-friendly, appropriate, etc., and/or and the like |
| `untested` | warning | A criterion no task or design property covers |
| `no-story`, `task-no-req`, `design-section` | warning | A requirement without a user story, a task citing no criteria, a missing design section |

It exits 1 when there is an error. `brahma code run` refuses a spec with errors.
`tests/fixtures/code/ears_criteria.json` holds 40 criteria, 20 good and 20 bad, that the tests check
it against.

## Running tasks

`brahma code run NAME [TASK] [--all] [--autopilot | --supervised]`

With no task, it does the next one: the first task not done whose `_After_` tasks are done.

1. The checkout must have no uncommitted changes to tracked files (changes under `.brahma/` and
   `.kiro/` are fine). The run creates the branch `code/NAME` from where you are and switches to it.
   When that branch exists already, switch to it yourself first: its spec and steering are the ones
   the run must read.
2. Each task starts a new conversation with this prompt, in this order: Brahma Code's rules, the
   code plugins' rules (Ponytail), `always` steering, the spec's files, the task with the text of the
   criteria it cites, manual and fileMatch steering, the list of auto steering, and up to six files the
   task names (as untrusted data). Nothing from an earlier task's conversation is carried over, only
   its commit.
3. The model calls one tool at a time. Every result goes back marked as untrusted data, and older
   results shrink to one line.
4. When the model replies without a tool call, the runner runs the tests: tech.md's test command,
   on the task's `_Tests_` paths if it names any. A failure goes back to the model with its output, up
   to 2 retries; then the task stops.
5. Passing tests get the Ponytail review ([below](#ponytail-and-the-band)). `Verdict: Ship.` commits
   the change. A review that asks for fixes goes back to the model once; if the next review asks
   again, the task stops.
6. The same tool call three times in a row, or 40 steps, ends the task.

The commit has only the files the agent changed: anything else you staged stays staged. Its message names the spec and task, the criteria,
the test counts, any protected paths changed, and ends with the trailer
`Reviewed-by: Ponytail (Ship)`. It is made with your git identity. Look at it with `git show`; nothing
is pushed.

A task that stops leaves its changes uncommitted (`git diff HEAD`) and records `stopped`. Keep, fix
or drop them before the next run.

**Autopilot** (the default) makes edits without asking: you review each task's commit. **Supervised**
shows each edit as a diff and asks: yes, always (that exact path, for this run), or no. A question shows up to 80 lines of the change, and
control characters in it are written out, so a file can't change what you see.
`--allow-path GLOB` allows paths up front.

The model is the node's, in private mode. Nothing goes to a peer or the mothership. Escalation to a
larger model comes in a later release, and in private mode only with an explicit flag for that run.

Each run writes a log, `~/.brahma/code/runs/<time>.jsonl` (0600, append-only): one line per step
(tool, arguments, refusal, error), the test results, the reviews in full, and the commit.

## What the agent may do

| Tier | Tools | Rule |
|---|---|---|
| Read | `list`, `read_file` (line ranges), `search` (ripgrep, else git grep), `git_status`, `git_diff`, `git_log` | Always run, inside the project only |
| Write | `edit` (exact text, once), `write_file`, `create`, `delete` | Inside the project, and not a path git ignores (it couldn't go in the commit). Autopilot runs them; supervised asks |
| Run | `run_tests`, `run` | `run_tests` runs tech.md's test command in the sandbox. `run` (any other command) asks every time, but for what [Auto](#auto) knows. Without a sandbox, both ask every time |
| Never | | Writes to `.git/`, `.brahma/`, `.kiro/` and `AGENTS.md`; anything outside the project (links are followed first); reading `.env`, key files and `.git/` internals; commands that push, change git settings, use the network or install packages |

The agent can't change its own rules: an edit to steering is refused and the model is told to put the
change it suggests in its final reply as a diff.

Paths are compared without regard to case, as macOS and Windows disks treat them: `.GIT/config` is
`.git/config`, and `.GITHUB/workflows/x.yml` is a protected path.

Protected paths ask every time, in every mode, Autopilot and Auto included, and an "always" answer doesn't
stick. They are named in the commit message. Built in: `.github/`, LICENSE, COPYING and NOTICE files,
CODEOWNERS, lockfiles (`*.lock`, `package-lock.json`, `pnpm-lock.yaml`, `go.sum`), installers
(`install.sh`, `install.ps1`, `installer/`), and agent setup files (`CLAUDE.md`, `.claude/`,
`.mcp.json`, `.cursor/`). Brahma's tech.md adds Brahma Code's own policy and sandbox, the trust and
crypto code, the plugin and model pins, and the mothership's infrastructure.

### Auto

In the full-screen interface, Shift+Tab or `/mode` turns Auto on. The footer then says `auto`. It lasts until you
change it or leave.

| Runs without asking | Asks |
|---|---|
| Reading, and edits, new files and deletions inside the project: `/undo` puts them back until you commit or leave | Protected paths |
| Commands that only read the project: `ls`, `cat`, `grep`, `rg`, `find`, `head`, `wc`, `sed -n 1,20p` and the like, and `git status`, `log`, `diff`, `show` and `blame` | Any other program, and an option Auto doesn't know, such as `find -delete` or `sort -o` |
| The usual tools that build or test the code: `cargo test`, `check`, `clippy` and `build`, `pytest`, `go test`, `npm test`, `tsc --noEmit`, `ruff check` and some more | Those tools when told to change files, such as `cargo clippy --fix` |
| Several of these joined with `&&`, `;` or a pipe, output sent to `/dev/null`, and a `cd` into a folder of the project at the start | Writing to a file with `>`, variables, `$(...)`, background commands, and paths outside the project |

Auto knows a command only when every word of it is known (`native/dataplane/src/code/shell.rs`), so what it can't tell
asks. The sandbox stands behind it. A command that only reads runs with the project read-only, so a wrong guess can't
change a file, and git's own files are hidden from it unless the command is git's. A change in git's history that holds a
secret file asks.

A build or a test runs the project's code, as `run_tests` does: it has no network and can't write outside the project, but
it can change files in the project, and `/undo` doesn't put those back. Commit your own work first if that matters.

Without a sandbox, which is every Windows computer, every command still asks. What is never done stays refused. Brahma Code
has no tool that sends or posts anything.

## The sandbox

| Platform | Sandbox | What it does |
|---|---|---|
| Linux | bubblewrap (`bwrap`) | The file system read-only except the project; a private `/tmp` and an empty `/run`; no network; `~/.brahma` and credential files and folders (`~/.ssh`, `~/.aws`, `~/.azure`, `~/.gnupg`, `~/.config/gcloud`, `~/.git-credentials`, `~/.npmrc` and others) hidden |
| macOS | `sandbox-exec` | Network denied; writes only to the project and the temporary folders; credential folders and `~/.brahma` unreadable |
| Windows, or neither works | None | Every test run and command asks first |

On both, `.git/` (and the real git folder of a worktree), `.brahma/`, `.kiro/` and `AGENTS.md` are
read-only: test code the agent wrote can't plant a git hook or setting, or change the agent's rules.
Secret files inside the project (`.env`, keys, credential files: what the tools never read), tracked
or not, are covered by an empty file on Linux and unreadable on macOS, so test code can't print them.
A `.pem` inside installed dependencies (`site-packages`, `dist-packages`, `.venv`, `venv`,
`node_modules`) is left alone: those are packages' CA bundles, such as certifi's, that HTTPS needs.
One of the read-only names that doesn't exist yet can't be mounted, so a command that creates it (with or without a
sandbox) is refused and what it created is removed; if it can't be removed, the run stops. Every git command Brahma Code runs outside the
sandbox has hooks, fsmonitor and external diff programs off, whatever the repository's config says.
The runner's own git commands read the agent's paths as literal names, so a file named `*` commits
only itself.

Commands also get a CPU-time cap and a 15-minute limit, and run without environment variables that
look like secrets (names with TOKEN, SECRET, PASSWORD, API_KEY and the like). `brahma code status`
says which sandbox this machine has. On Ubuntu 24.04 and later, bubblewrap needs unprivileged user
namespaces allowed for it (an AppArmor profile); without them it fails its first check and runs ask.

## Ponytail and the band

Ponytail ([plugins.md](plugins.md)) is a system plugin, always on for code:

- Its rules go into every task's system prompt right after Brahma Code's own, before steering.
- Each task's diff gets the same review `brahma review` runs (`Plugins::review` in
  `native/dataplane/src/plugins/mod.rs`), on the
  node's model with effort high. The reviewer also gets the task, its criteria and the files its
  `_Tests_` name, and is told that they passed. What the task doesn't ask for is a remark, not a reason
  for fixes. The verdict is in the commit's trailer and the review in the run log.

### Review

The Ponytail review is required for every change: a task ships only when its review verdict is
`Ship.`. When no review plugin is on for the `code` surface -- its files fail their hash check, or
the owner switches the pack off -- the run **fails closed**: a missing or disabled review plugin fails
the run and the task stops, so nothing ships. There is **no silent skip**. The `brahma code` run logs
the verdict and names the plugin (Ponytail) and the surface (`code`); a `failed` verdict is a stop,
not a pass, and the run never commits a task without the review.

After each task the CLI prints the band: tokens, turns, agent time, reuse (existing functions the
change calls against new ones it defines) and the test counts.

## Kiro projects

A project set up for Kiro works as it is. When there is no `.brahma/steering/`, Brahma Code reads
`.kiro/steering/`; a spec missing from `.brahma/specs/` is looked for in `.kiro/specs/`. Brahma Code
never writes to `.kiro/`: task state for such a spec is kept in `~/.brahma/code/state/`. Kiro hooks
(`.kiro/hooks/`) are never read or run.

Brahma Code is written from Kiro's public documentation only, not from its code or prompts.

## Where things live

| Path | What |
|---|---|
| `native/dataplane/src/code/` | The code, part of `brahma-expertd`: `steering.rs`, `spec.rs`, `ears.rs`, `scaffold.rs`, `policy.rs`, `sandbox.rs`, `paths.rs`, `tools.rs`, `agent.rs`, `room.rs`, `runner.rs`, `session.rs`, `cli.rs`, and the full-screen interface in `tui/`. Each has its own tests |
| `.brahma/steering/`, `.brahma/specs/` | A project's steering and specs, committed |
| `~/.brahma/code/runs/` (0700) | Run logs (0600) |
| `~/.brahma/code/projects.json` | The projects the full-screen interface offers |
| `~/.brahma/code/state/` | Task state for specs read from `.kiro/` |
| `native/dataplane/src/code/tests.rs` | A bugfix spec, and conversations, end to end with a scripted model |

## Status

| Item | Status |
|---|---|
| The full-screen interface | Built. Tested on Linux in a terminal with a stand-in model. Not run yet on macOS or Windows, or with a real model |
| C1: steering, parsers, linter, `init`, `new`, `lint`, `status` | Built and tested |
| C2: runner, tools, policy, sandbox, autopilot and supervised, run log, Ponytail rules and review, band | Built and tested with a scripted model. The bubblewrap sandbox is tested where it works; sandbox-exec is not tested yet |
| Manual test on a real model | Not run yet. On a node with a Qwen coder model: in this repository, set tech.md's test command to `cargo test --offline --manifest-path native/Cargo.toml -p brahma-dataplane --lib plugins::band` (the spec's code is Rust), run `brahma code run band-test-errors --all`, then `git show` each commit |
| C3: writing specs with the model; `approve` and the gates between requirements, design and tasks | Later |
| C4: hooks (`.brahma/hooks/`, hash-pinned trust, `brahma code hooks`); the escalation cascade | Later |
| C5: waves across worktrees and mesh nodes; the dashboard page; MCP tools | Later |
| C6: the eval gate on 20 closed issues | Later |
