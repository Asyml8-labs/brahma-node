// SPDX-License-Identifier: AGPL-3.0-only
//! Brahma Code: a spec-driven coding agent on this machine's node (docs/code.md).
//!
//! A clean-room port of the spec workflow Kiro documents publicly (steering, specs with
//! requirements, design and tasks): written fresh from that documentation, never from Kiro's code
//! or prompts.
//!
//!   steering  standing instructions (.brahma/steering/, AGENTS.md; .kiro/steering/ read-only)
//!   spec      requirements or bugfix, design, tasks, and task state
//!   ears      the spec linter
//!   scaffold  `init` and `new`
//!   paths     containment, secret files, globs, git
//!   policy    which tool calls run: read, write, run and never tiers, protected paths
//!   shell     which shell commands only read, for Auto
//!   sandbox   bubblewrap or sandbox-exec, network off
//!   tools     the coding tools
//!   agent     one tool call, the tests, the review: what a task and a conversation share
//!   runner    one task, one fresh conversation, tests, the Ponytail review, one commit
//!   session   a conversation: requests in plain words, undo, commit
//!   tui       the full-screen interface
//!   cli       `brahma code ...`

mod agent;
pub mod cli;
mod ears;
pub(crate) mod paths;
pub(crate) mod policy;
mod room;
mod runner;
pub(crate) mod sandbox;
mod scaffold;
mod session;
mod shell;
mod spec;
mod steering;
pub(crate) mod tools;
mod tui;

#[cfg(test)]
mod tests;
