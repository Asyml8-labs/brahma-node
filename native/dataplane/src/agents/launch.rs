// SPDX-License-Identifier: AGPL-3.0-only
//! A command that leads its own session, started without a fork of this process.
//!
//! The engine holds a model: tens of gigabytes in tens of thousands of memory regions. A fork copies
//! that map, which stops every thread for seconds when memory is short, and macOS's allocator can end
//! the process in it ("Unlock of an os_unfair_lock not owned by current thread"). A Rust `Command` with
//! a `pre_exec` always forks; without one it uses posix_spawn, which copies nothing. So this program is
//! started a second time, as `brahma-expertd agent-start`, and that small process does what has to be
//! done between the two before it becomes the command.

use std::io;
use std::os::unix::process::CommandExt as _;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

/// The brahma-expertd that runs this code. Tests and Python hold no model, and fork.
static PROGRAM: OnceLock<PathBuf> = OnceLock::new();

/// `main` says that this process is brahma-expertd.
pub fn from_this_program() {
    let _ = PROGRAM.set(super::tree::this_program());
}

/// What the command gets besides its own session.
#[derive(Clone, Copy, Default)]
pub(crate) struct Own {
    /// seconds of processor time, 0 for no limit
    pub cpu: u64,
    /// what it prints on both streams stays in order, on stdout
    pub one_stream: bool,
}

impl Own {
    /// Only system calls that are safe between a fork and an exec.
    fn take(self) -> io::Result<()> {
        // SAFETY: plain system calls on this process and its own streams
        unsafe {
            if self.cpu > 0 {
                let limit = libc::rlimit {
                    rlim_cur: self.cpu as libc::rlim_t,
                    rlim_max: self.cpu as libc::rlim_t + 5,
                };
                libc::setrlimit(libc::RLIMIT_CPU, &limit);
            }
            if libc::setsid() < 0 || self.one_stream && libc::dup2(1, 2) < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

/// `program` as a command that leads its own session and has `own`; the caller adds the arguments.
pub(crate) fn command(program: &std::ffi::OsStr, own: Own) -> Command {
    let Some(this) = PROGRAM.get() else {
        let mut cmd = Command::new(program);
        // SAFETY: `take` makes only async-signal-safe calls
        unsafe { cmd.pre_exec(move || own.take()) };
        return cmd;
    };
    let mut cmd = Command::new(this);
    let one = if own.one_stream { "1" } else { "2" };
    cmd.args(["agent-start", &own.cpu.to_string(), one])
        .arg(program);
    cmd
}

/// `brahma-expertd agent-start CPU STREAMS PROGRAM ARGS...`: becomes PROGRAM. The exit code, when it
/// can't.
pub fn start(args: &[std::ffi::OsString]) -> i32 {
    let [cpu, streams, program, args @ ..] = args else {
        eprintln!("usage: brahma-expertd agent-start CPU STREAMS PROGRAM ARGS...");
        return 2;
    };
    let own = Own {
        cpu: cpu.to_str().and_then(|c| c.parse().ok()).unwrap_or(0),
        one_stream: streams == "1",
    };
    let why = match own.take() {
        Ok(()) => Command::new(program).args(args).exec(),
        Err(e) => e,
    };
    eprintln!("could not start {}: {why}", program.to_string_lossy());
    127
}
