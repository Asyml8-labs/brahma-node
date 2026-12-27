# Import your Claude or ChatGPT history

Brahma can add your chats with Claude or ChatGPT, and the context you gave them, to its own. A new app asks
once, on the empty chat page. After that it is in **Settings > Bring your chats**: get the export, then choose
the `.zip` file. `brahma import` does the same from a terminal, and also reads Claude Code's sessions. The
export is read on this machine and nothing in it is sent anywhere. The page's own copy is deleted once read.

```bash
brahma import claude ~/Downloads/data-2026-11-19.zip     # claude.ai and the Claude apps
brahma import claude --code                              # Claude Code on this machine
brahma import claude --code --claude-dir /path/to/.claude   # Claude Code's folder somewhere else
brahma import claude ~/Downloads/data-2026-11-19.zip --code --dry-run   # counts only, writes nothing
brahma import claude ~/Downloads/data-2026-11-19.zip --no-chats   # write the archive and context folder only
brahma import chatgpt ~/Downloads/chatgpt-export.zip     # ChatGPT
```

## What it reads

| Source | How to get it | What is read |
|---|---|---|
| claude.ai, Claude desktop and mobile | claude.ai > Settings > Privacy > **Export data**. Claude emails you a download link for a `.zip`. Pass the `.zip` or the folder it unpacks to. | `conversations.json`, `projects.json`, `memories.json`. Your account details (`users.json`) are not read. |
| Claude Code (`--code`) | Already on this machine | Session transcripts in `~/.claude/projects/*/*.jsonl` (or in `CLAUDE_CONFIG_DIR`, or the folder `--claude-dir` names), memory files in `projects/*/memory/*.md`, the `CLAUDE.md` in that same Claude Code folder, and the `CLAUDE.md` and `CLAUDE.local.md` of each folder a session ran in |
| ChatGPT | chatgpt.com > Settings > Data controls > **Export data**. OpenAI emails you a download link for a `.zip`, sometimes a day later. | `conversations.json`, or the numbered `conversations-000.json` files of a large export. Of a conversation with several branches, the one ChatGPT shows. Your custom instructions. |

Claude has no API for reading your chat history, so the claude.ai part needs the export. Your
desktop and mobile chats are on claude.ai, so the same export includes them.

Only text is imported. Thinking, tool calls, tool results and file bytes are left out. In a Claude
Code transcript, tool results hold file contents and command output, which can include secrets.
System reminders and slash-command output are left out too. When claude.ai extracted text from an
attachment, that text is kept and folded into your message, the same way the chat page folds in
files. The chat shows what you typed, and the names of files with no text are listed.
Consecutive messages of yours that Claude stored separately are joined into one, and the chat still
shows everything you typed.

## Where it goes

Everything goes under `BRAHMA_HOME`, which is `~/.brahma` unless you set it.

- **Chats** are added to the chat page's saved chats (`chats.json`), in the collapsed groups
  **Claude** and **Claude Code**, with their original dates. When you import again, the same chats
  are updated in place: a chat you renamed on claude.ai gets the new name, and a chat you moved to
  another group stays there. A chat you continued in Brahma after importing it is left as it is,
  unless the export holds a later change to that conversation, which then replaces it.
- **Context** goes in `imports/claude/context/`, as Markdown: each project's instructions and
  documents (`projects/<name>-<id>/`, the name plus the first 8 characters of the project's id),
  your memories (`memories.md`), Claude Code memory files
  (`code-memory/`) and `CLAUDE.md` files (`claude-md/`). Brahma has no memory store of its own, so
  attach these files to a chat with the paperclip when you want the model to have that context.
- **Facts** go in the node's [knowledge store](knowledge.md): the plain statements in the chats, such as
  "Lisbon is a city", read by the same rules as those of a finished chat. None are kept while the store is
  turned off in Settings. Layer mode ([layer-cake.md](layer-cake.md)) draws on them.
- **An archive** goes in `imports/claude/chats/`: every conversation in full, as Markdown, one
  file per conversation in the subfolders `claude.ai/` and `claude-code/`. Importing again replaces
  a file written under an earlier title.

ChatGPT's chats go in the group **ChatGPT**, and its files in `imports/chatgpt/`.

Until chats have been imported, a new node loads the experts of the coding suggestion first, because it knows
nothing yet of what its owner does.

Files are written with mode 0600, in folders with mode 0700.

## Limits

The chat store holds 500 chats, and each chat holds at most 400 messages and 2 MB. Longer
conversations are split into parts titled "… (part 2 of 3)". A single message longer than 400,000
characters is cut to that length in the chat. A message that still does not fit the 2 MB chat
limit as saved is cut shorter (non-ASCII text takes 6 bytes or more per character there). The cut
message ends with a note giving the number of characters cut and pointing to
`BRAHMA_HOME/imports/claude/chats`. When the store is full, the newest conversations are imported
first, and the command says how many did not fit. The archive always has every conversation in
full.

A small local model cannot use all of a long imported conversation as context. To carry one
forward, start a new chat and attach the parts you need from the archive.
