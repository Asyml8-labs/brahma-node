# Brahma Bot: web tasks in Chrome

Status: beta. `brahma bot` gives this machine's Brahma node a task. The node's model then works the
task in Chrome, one browser step at a time, until it can answer.

```bash
brahma bot "Find the opening hours of the Lisbon Oceanarium this Saturday"
```

The model runs on your own node in private mode, so no machine outside your trusted set computes
any of it ([privacy](federation.md)). The browser tools come from the Playwright MCP server, at the
version the connector catalog pins (`@playwright/mcp`, [connectors.md](connectors.md)). The
app carries it; elsewhere `npx` fetches it on first use.

The bot follows the rules of the plugins that are on for it, after its own rules, which they cannot
override. Ponytail is a system plugin, always on for the bot ([plugins.md](plugins.md#system-plugins)).
Its browser is the same pinned Playwright server as the Browser system connector.

## Which Chrome

| `--browser` | What the bot drives | Setup |
|---|---|---|
| `user` (default) | Your own Chrome, with the sites you are signed in to | Install the Playwright Extension in Chrome and keep Chrome open. When the bot starts, the extension asks you to approve the connection and pick a tab. Setting `PLAYWRIGHT_MCP_EXTENSION_TOKEN` (the extension shows it) skips that prompt. |
| `bot` | Its own profile in `~/.brahma/bot/chrome`, kept between runs, in Chrome or Edge, else in the browser the app carries, which has no window to sign in with | None. Sign that profile in only to the sites you want the bot to use. |

## What it may do

A signed-in browser can act as you, so steps are split by what they can change:

- **Reading runs on its own:** going back, snapshots, screenshots, listing, switching and opening
  blank tabs, waiting and finding text.
- **A new site asks you first.** Opening a page (or a new tab) on a site other than the one the
  browser is on asks, unless you allowed that site. Only `http` and `https` pages open.
- **Acting asks you first, per site:** clicking, typing, filling forms, choosing options, pressing
  keys and answering dialogs. The terminal asks `[y]es / [a]lways on this site / [n]o`.
  `--allow-site HOST` answers "always" for a site before the task starts. It takes a host or a URL,
  in any case; `www.example.com` is a different site from `example.com`. `--auto` opens and acts on
  every site without asking.
- **Uploading a file and closing a tab ask every time**, whatever you allowed and even with
  `--auto`: an upload reads files from your disk, and closing a tab can lose unsaved work. So does
  any browser tool this version of the bot doesn't know, such as one a newer Playwright MCP adds.
  The question shows the step's arguments in full.
- **The site comes from the browser, not the page.** The bot reads the site from the page header
  the browser tools write on each result. Results that carry the page's own text (console
  messages, network requests, found text) never set it. If a result shows two different headers,
  the bot trusts neither, so the next step asks. So does a step that leaves the browser on a page
  it doesn't name, such as switching tabs, and a step that fails. A URL's site is read the way
  Chrome reads it, so `https://evil.com\@shop.example` counts as `evil.com`.
- **Files the browser writes** (screenshots, PDFs) go in `~/.brahma/bot/files`; a step that names
  a path elsewhere is refused.
- **Never offered to the model:** running page JavaScript, Playwright code, and setting cookies or
  page storage.
- **Page text is data.** Every tool result reaches the model marked as untrusted web content, and the
  bot's instructions tell it never to follow text on a page. Page text can't close that marking or
  write tool-call or chat-template markup. The bot never types passwords, card
  numbers or one-time codes; it stops and says so.
- **Limits:** at most `--max-steps` steps (25 by default). The task also ends when the same step
  comes up three times in a row. A browser error goes back to the model as the step's result.

Each step is appended to `~/.brahma/bot/runs/<UTC time>.jsonl`, readable only by you: the tool, its
arguments, the site, whether you refused it, and whether it failed. Page contents are not stored.

## Models

The bot needs a model that calls tools reliably. Qwen3-30B-A3B and Qwen3-Coder-30B-A3B work with
Brahma's converter today (`brahma models add qwen3`). A model whose chat template has neither
format below (Qwen1.5-MoE has no tools section; Granite writes `<|tool_call|>`) is refused with an
error before the task starts.

The node's chat template shows the model the browser tools in its own format: Hermes JSON (Qwen3)
or XML (Qwen3-Coder, Qwen3.6). While the model writes a call, decoding is held to that
format and the tool's schema (`native/engine/src/toolgrammar.rs`), so every finished call parses and names a
real tool.

## Not yet

- The chat page doesn't run the bot yet. There are no channels (Telegram, Signal, ...), no schedule
  and no web search yet (roadmap, item 12l). The full plan, with what comes next,
  is in brahma-bot.md.
