# Computer use

This page is about letting the chat's agents work in the other apps on your computer: what they can do, what they
ask, what they can never touch, and how you stop them. It is for people who use the chat and for engineers who work on
`native/dataplane/src/agents/hands.rs` and `native/hands`.

## Contents

- [Setting it up](#setting-it-up)
- [What an agent can do](#what-an-agent-can-do)
- [What it asks](#what-it-asks)
- [What it never touches](#what-it-never-touches)
- [Taking the computer back](#taking-the-computer-back)
- [What the model sees](#what-the-model-sees)
- [How it works](#how-it-works)
- [Tried on](#tried-on)
- [Known gaps](#known-gaps)

## Setting it up

Computer use comes with the Mybrahma desktop app and is on from the start. Settings, under Tools and agents, has a switch that
turns it off, and it stays off. It works for Brahma's own agent, Hermes and OpenCode. With Tools on in the chat, ask for something
in an app: "In the Notes app, write a shopping list".

On means that an agent may ask you. It still can't look at an app before you say yes to that app
([what it asks](#what-it-asks)).

| System | What it needs |
|---|---|
| macOS | Mybrahma turned on under Privacy & Security, Accessibility. For pictures of a window, also under Screen & System Audio Recording. macOS asks about each the first time a chat needs it, once until Mybrahma starts again. Until it is on, the agent says what to turn on and where. Settings says what is still missing, and its button has macOS ask again |
| Windows | Nothing. An app that runs as administrator can't be used |
| Linux | A desktop with its accessibility service (AT-SPI) running, as GNOME and KDE have. libxkbcommon |

Hermes also needs its MCP part: `hermes-agent[acp,mcp]`.

## What an agent can do

| Tool | What it does |
|---|---|
| `list_apps` | Names the open apps |
| `open_app` | Opens an app |
| `look_at_app` | Reads an app's windows as text: each button, field and label with a number |
| `press` | Presses one of them |
| `type_text` | Types into a field |
| `press_keys` | Presses a key or a shortcut |
| `scroll` | Scrolls |
| `picture_of_app` | A picture of the app's window. Only for Brahma's own agent, with a model that sees pictures |

## What it asks

| The agent wants to | It asks |
|---|---|
| Name the open apps | Never |
| Use an app: look, press, type, scroll | Once for each app. "For this reply" ends with the reply. "Always allow this app" is kept, and Settings takes it back |
| Press something that sends, posts or submits | Every time |
| Press something that deletes | Every time |
| Press something that buys or pays | Every time |
| Press something without a name | Every time |
| Press a shortcut that isn't one of the usual ones (copy, paste, save and such), or a letter outside a text field | Every time |

"Always" belongs to that app's program file. A program that runs other people's apps, such as Python or Java, can't be
allowed for good.

## What it never touches

- **Terminals**, the one inside VS Code and editors made from it too. Commands go through `run_command` and its sandbox.
- **Password managers and wallets.** In any app, what is in a password field is not read, and only you type it.
- **The system's settings**, its security windows and its login screen.
- **Mybrahma itself**, also when its pages are open in a browser. An agent can't answer its own question.

## Taking the computer back

While an agent uses the computer, a small notice at the top of the screen names the agent and the app. These end its
run at once:

- the notice's Stop button,
- Ctrl+Shift+Backspace, anywhere (⌃⇧⌫ on a Mac), if the notice shows it,
- Stop in the chat,
- the switch in Settings.

The key works only while an agent uses the computer. The notice and the key are the desktop app's: with the app closed
and the node still running, use Stop in the chat. One chat uses the computer at a time.

## What the model sees

What an agent reads in an app goes to the model you chat with, like the rest of the chat. If that model is spread over
several of your devices, so is the work on that text. The steps in the chat show what was read, and are saved with the
run (`~/.brahma/agents/runs`, the last 20).

Text in an app is given to the model as untrusted data. A web page or a message could still try to mislead it. That is
why sending, deleting and paying are asked about every time, whatever you allowed.

A chat that uses no app costs almost nothing: `brahma-hands` is not started, and the model's list of tools grows by one line that
says apps can be used. The apps' tools, about 550 tokens, are added once your message is about an app or the model looks for them.

"Always allow this app" for a browser is the widest yes there is: every page you are signed in to can then be read
without another question. "For this reply" is the safer answer there.

## How it works

`brahma-hands` (`native/hands`) is a program of its own, started the first time a run uses an app and ended with the run. It reads apps through the
system's accessibility interface (AX on macOS, UI Automation on Windows, AT-SPI on Linux, with the xa11y crate) and
holds the list of what is never touched. It takes one JSON request a line:

| Op | Answer |
|---|---|
| `ready` | what the system does not allow yet. `ask` names what macOS should show its own question about: `control`, `pictures` |
| `plan` | what a call would do: its kind, the app, a title. Nothing has happened yet |
| `do` | does a plan, and says what came of it |

`hands.rs` sits between it and the agents. It asks for the plan, asks you, and only then does it. Brahma's own agent
calls it directly. Hermes and OpenCode reach it as an MCP server on the run's [door](agents-outside.md#the-model),
`/mcp`, with the run's own password. Their own question about these tools is off, because Brahma asks.

While a run uses the computer, `~/.brahma/run/computer.json` says who and which app. The desktop app
(`desktop/src-tauri/src/computer.rs`) shows the notice while that file is fresh, and stops the run by making
`computer.stop` beside it.

`GET /api/agent/computer` gives `{here, on, missing}`. `POST` with `on` turns it on or off, and with `ask: true` has macOS ask
again about what is missing.

## Tried on

| System | State |
|---|---|
| Linux, X11 | Brahma's agent, Hermes 0.19 and OpenCode 1.19 each worked in a GTK app, and Chrome was read and pressed. The notice, its button and the key worked |
| Linux, Wayland | Not tried |
| macOS | Compiled only |
| Windows | Compiled only |

## Known gaps

- It works with what an app tells the system's accessibility interface. A game or a drawing app that tells nothing
  can't be used, and there is no clicking at a place in a picture.
- Buttons that send, delete or pay are known by their words, in the larger languages. In a language that isn't on the list, such a
  button counts as using the app.
- Terminals inside other editors, such as JetBrains', and the console of a browser's developer tools are not known. Enter is asked
  about there, as everywhere.
- A password manager that is part of a browser, or an extension in it, belongs to the browser. What it shows as plain text can be read.
- Ctrl+V pastes what you copied last, so an agent can then read it.
- Undo in the chat does not undo what was done in an app.
- On Wayland the notice may not stay on top, and the key is not there.
