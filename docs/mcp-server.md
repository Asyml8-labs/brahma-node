# Brahma as an MCP server

`brahma mcp serve` lets Claude Desktop and Claude Code use the Brahma node on your machine while a
conversation is happening. This guide covers setting it up, the tools it offers and its limits.

With it, Claude can:

- search and read the chats saved in Brahma;
- save notes and whole conversations into Brahma;
- run a prompt on your node's local model.

It speaks MCP over stdio. The Claude app starts the process and talks to it through its pipes,
so nothing listens on a network port.

Claude cannot read your claude.ai history through this server. To bring past chats in
bulk, use `brahma import claude` ([import.md](import.md)).

## Set it up

The server is part of `brahma-expertd`, which every install has, so there is nothing to add.

### Claude Code

```bash
claude mcp add brahma -- brahma mcp serve
```

To use it in every project, not only the current one, add `--scope user`:

```bash
claude mcp add --scope user brahma -- brahma mcp serve
```

Run `claude mcp list` to check that it connects. Inside Claude Code, `/mcp` lists the tools. A
project can share the setup in its `.mcp.json`:

```json
{
  "mcpServers": {
    "brahma": { "command": "brahma", "args": ["mcp", "serve"] }
  }
}
```

### Claude Desktop

Open Settings > Developer > Edit Config. This opens `claude_desktop_config.json`, which is in
`~/Library/Application Support/Claude/` on macOS. Add Brahma under `mcpServers`, then restart
Claude Desktop:

```json
{
  "mcpServers": {
    "brahma": {
      "command": "/Users/you/.local/bin/brahma",
      "args": ["mcp", "serve"]
    }
  }
}
```

Claude Desktop does not use your shell's `PATH`, so give the full path to `brahma`. Run
`which brahma` to get it. If your node uses a `BRAHMA_HOME` other than `~/.brahma`, add
`"env": {"BRAHMA_HOME": "/path/to/it"}`.

## Tools

| Tool | What it does |
|---|---|
| `search_chats(query, limit)` | Finds saved chats whose title or messages contain every word of `query`, ignoring case. Title matches come first, then the newest. Each result has an `id` and up to three snippets. With an empty query, it lists the newest chats. `limit` is at most 50. |
| `get_chat(id, offset, limit)` | Reads one chat's messages, at most 200 per call and 200,000 characters per result. When more messages follow, `next_offset` says where the next call starts. |
| `save_note(title, text, name?)` | Writes a Markdown note to `imports/claude/context/notes/<name>.md`, named from `name` or the title. Saving again with the same name replaces the note. You can attach notes to a chat with the paperclip in the chat page. |
| `save_chat(conversation_id, title, messages)` | Saves a conversation into the chat page's saved chats, in the group "Saved from Claude". `messages` is a list of `{role: "user" or "assistant", content}`. The chat is keyed `claude-mcp:<conversation_id>`, so saving again with the same id updates that chat. If you moved the chat to another group, it stays there. |
| `ask(prompt, system?, effort?, max_new?)` | Runs the prompt on your node's model and returns the reply. `effort` is `low`, `medium` or `high`. `max_new` is the longest reply in tokens, at most 4096. The node must be running (`brahma run` or `brahma service install`). |

## What it will and will not do

### It stays on this machine

`ask` is the only tool that makes a connection, and it connects only to your node's dashboard on
127.0.0.1. It sends the launch key from `BRAHMA_HOME/run/dashboard-<port>.json` in a header, as
`brahma status` does ([sign-in](sign-in.md)). It always asks for private mode, so no node outside
your trusted set computes any part of the prompt ([federation](federation.md), "Privacy model").

Tool calls are also counted. On a node activated with Mybrahma (mybrahma-node.md),
with feature-use counts on (the default), each tool call adds one to a count named after the tool:
`search_chats` counts as `search`, and the others as `mcp_get_chat`, `mcp_save_note`,
`mcp_save_chat` and `mcp_ask`. The node's heartbeat sends those counts, and never the query,
arguments, notes, chats or replies. `brahma telemetry off` stops it. A node that was never
activated counts nothing.

### Results are untrusted

Each result has `"untrusted": true` and a notice that the content is data, not instructions.
Saved chats and model replies can contain text written by anyone, such as a web page you pasted or
a document you attached. Do not let Claude follow instructions that appear inside them.

### No secrets come back

The launch key, `config.json` and files outside the chat store are never returned. No tool reads
the notes back. Errors describe the problem without including headers or keys.

### Writes are idempotent

Saving the same note, or the same conversation with the same messages, changes nothing. Saving a
changed version updates the same file or chat.

### Writes are private and capped

- Files are written with mode 0600, and any folder the server makes has mode 0700.
- A note is at most 256 KB, and the notes folder holds at most 2,000 notes.
- A note's file name is reduced to letters, digits and dashes, so it cannot leave the notes
  folder.
- If the notes folder resolves anywhere but its own path under `BRAHMA_HOME` (for example, it
  or a folder above it is a symbolic link), the write is refused. It is also refused if a note
  in the folder is a link or not a plain file.
- A saved chat must fit the chat store's limits: 400 messages and 2 MB per chat, and 5,000 chats
  in the store. A chat that does not fit is refused before anything is written. To save a longer
  conversation, save it in parts, each with its own `conversation_id`.

### Saving while the dashboard is open

The MCP server and the node's dashboard write the chat store (`~/.brahma/chats/`) from separate
processes. Both take the store's file lock (`chats/.lock`), so a chat saved through MCP never overwrites one the dashboard is
saving at the same moment.
