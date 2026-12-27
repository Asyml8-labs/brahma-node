// SPDX-License-Identifier: AGPL-3.0-only
//! An agent's process and all it starts, ended together.
//!
//! In the Linux sandbox the PID namespace ends them. On Windows a job object does. Elsewhere an
//! agent's commands get process groups of their own and may outlive their parent. So each process
//! under the agent, or with this run's mark in its environment, is noted while it runs, and each
//! one is ended. (macOS hides the environment of its own programs: one of those that detached
//! itself within a second can be missed.)
//!
//! All that is this process's to do, and it may be killed. The sandbox and the job object end their
//! processes then too; for the rest, and for the run's folder, there is `watch`.

use std::ffi::OsString;
use std::io;
#[cfg(unix)]
use std::io::{BufRead as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

pub(crate) const MARK: &str = "BRAHMA_RUN";

pub(super) struct Pipes {
    pub stdin: ChildStdin,
    pub stdout: ChildStdout,
    pub stderr: ChildStderr,
}

/// Dropping it ends them all.
pub(super) struct Tree {
    child: Child,
    ended: Option<ExitStatus>,
    mark: String,
    #[cfg(windows)]
    job: Option<job::Job>,
    #[cfg(unix)]
    seen: seen::Seen,
}

impl Tree {
    pub fn start(
        argv: &[String],
        env: &[(OsString, OsString)],
        cwd: &Path,
        _own_namespace: bool,
    ) -> io::Result<(Tree, Pipes)> {
        let (program, args) = argv.split_first().ok_or(io::ErrorKind::InvalidInput)?;
        let mark = crate::auth::token_hex(8);
        #[cfg(unix)]
        let mut cmd = super::launch::command(program.as_ref(), Default::default());
        #[cfg(windows)]
        let mut cmd = Command::new(program);
        cmd.args(args).current_dir(cwd).env_clear();
        cmd.envs(env.iter().map(|(k, v)| (k, v))).env(MARK, &mark);
        cmd.stdin(Stdio::piped());
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            use windows_sys::Win32::System::Threading as t;
            cmd.creation_flags(t::CREATE_NO_WINDOW | t::CREATE_NEW_PROCESS_GROUP);
        }
        let mut child = cmd.spawn()?;
        let pipes = (child.stdin.take(), child.stdout.take(), child.stderr.take());
        let tree = Tree {
            #[cfg(windows)]
            job: job::Job::of(&child),
            #[cfg(unix)]
            seen: seen::Seen {
                on: !_own_namespace,
                root: Some(child.id()),
                mark: format!("{MARK}={mark}"),
                pids: Default::default(),
                looked: None,
            },
            child,
            ended: None,
            mark,
        };
        let (Some(stdin), Some(stdout), Some(stderr)) = pipes else {
            return Err(io::ErrorKind::BrokenPipe.into());
        };
        let pipes = Pipes {
            stdin,
            stdout,
            stderr,
        };
        Ok((tree, pipes))
    }

    /// What `watch` is told of it.
    pub fn told(&self) -> String {
        format!("{} {}", self.child.id(), self.mark)
    }

    /// Remember the processes under the agent now, at most once per `every`.
    #[cfg(unix)]
    pub fn look(&mut self, every: Duration, most: Duration) {
        self.seen.look(every, most);
    }

    #[cfg(windows)]
    pub fn look(&mut self, _every: Duration, _most: Duration) {}

    /// The agent's exit code (a signal as its negative number), once it has ended.
    pub fn wait(&mut self, most: Duration) -> Option<i32> {
        let end = Instant::now() + most;
        while self.ended.is_none() {
            self.ended = self.child.try_wait().ok().flatten();
            if self.ended.is_none() {
                if Instant::now() >= end {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        let status = self.ended?;
        #[cfg(unix)]
        let signal = std::os::unix::process::ExitStatusExt::signal(&status);
        #[cfg(windows)]
        let signal = None;
        status.code().or(signal.map(|s: i32| -s))
    }

    #[cfg(unix)]
    fn kill(&mut self) {
        let end = Instant::now() + Duration::from_secs(1);
        // again, for one started between the list and the kill
        while Instant::now() < end {
            self.seen.look(Duration::ZERO, Duration::from_millis(800));
            self.seen.kill();
            if self.ended.is_none() {
                // SAFETY: a plain system call. An agent that isn't reaped yet still has its group
                unsafe { libc::killpg(self.child.id() as libc::pid_t, libc::SIGKILL) };
            }
            if !self.seen.on || self.seen.pids.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[cfg(windows)]
    fn kill(&mut self) {
        if let Some(job) = self.job.take() {
            job.end();
        } else if self.wait(Duration::ZERO).is_none() {
            let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
            let kill = Path::new(&root).join("System32").join("taskkill.exe");
            let pid = self.child.id().to_string();
            let _ = Command::new(kill).args(["/F", "/T", "/PID", &pid]).output();
        }
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        self.kill();
        let _ = self.child.kill();
        self.wait(Duration::from_secs(1));
    }
}

/// What ends one command of Brahma's own agent, and all it started, when it is dropped and also when
/// this process is killed.
pub(crate) struct Beside {
    #[cfg(windows)]
    _job: Option<job::Job>,
    #[cfg(unix)]
    watch: Option<Child>,
}

impl Beside {
    /// `program` is this one; `mark` is in the command's environment, as MARK.
    #[cfg(unix)]
    pub fn of(program: &Path, command: &Child, mark: &str) -> Beside {
        let started = beside(program, None).and_then(|(watch, mut to)| {
            to.write_all(format!("{} {mark}\n", command.id()).as_bytes())?;
            Ok(watch)
        });
        if let Err(e) = &started {
            log::warn!("agents: nothing watches over a command: {e}");
        }
        Beside {
            watch: started.ok(),
        }
    }

    #[cfg(windows)]
    pub fn of(_program: &Path, command: &Child, _mark: &str) -> Beside {
        Beside {
            _job: job::Job::of(command),
        }
    }
}

#[cfg(unix)]
impl Drop for Beside {
    fn drop(&mut self) {
        if let Some(mut watch) = self.watch.take() {
            // its stdin closes, and it looks around once: not waited for
            let _ = std::thread::Builder::new().spawn(move || watch.wait());
        }
    }
}

/// This program, for its `agent-relay` and `agent-watch`.
pub(crate) fn this_program() -> PathBuf {
    let program = std::env::current_exe().unwrap_or_default();
    // Linux says so of a program that an update replaced; the new one is at the same place
    let name = program.to_str().and_then(|p| p.strip_suffix(" (deleted)"));
    name.map(PathBuf::from).unwrap_or(program)
}

/// Start `program agent-watch [FOLDER]`, and what tells it of the agent.
#[cfg(unix)]
pub(super) fn beside(program: &Path, folder: Option<&Path>) -> io::Result<(Child, std::fs::File)> {
    use std::os::{fd::AsFd as _, unix::process::CommandExt as _};
    let mut cmd = Command::new(program);
    cmd.arg("agent-watch").args(folder).env_clear();
    cmd.stdin(Stdio::piped()).stdout(Stdio::null());
    // not in this process's group, which may be ended as a whole
    let child = cmd.stderr(Stdio::null()).process_group(0).spawn()?;
    let to = child.stdin.as_ref().map(|i| i.as_fd().try_clone_to_owned());
    Ok((child, to.ok_or(io::ErrorKind::BrokenPipe)??.into()))
}

/// `brahma-expertd agent-watch [FOLDER]`, a process beside each run, or beside one command. Its stdin
/// ends with that, or with the process that runs it, however that ends: then what is left of the
/// agent it was told of is ended, and the run's private folder goes. The exit code.
#[cfg(unix)]
pub(super) fn watch(folder: Option<&Path>) -> i32 {
    let (mut from, mut told) = (io::stdin().lock(), String::new());
    let _ = from.read_line(&mut told);
    let agent = told.trim().split_once(' ');
    let agent = agent.and_then(|(pid, mark)| Some((pid.parse().ok()?, mark)));
    let seen = agent.map(|(pid, mark)| seen::Seen::of(pid, format!("{MARK}={mark}")));
    let _ = io::copy(&mut from, &mut io::sink());
    if let Some(mut seen) = seen {
        let end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < end {
            seen.look(Duration::ZERO, Duration::from_secs(2));
            if seen.pids.is_empty() {
                break;
            }
            seen.kill();
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    match folder.map_or(Ok(()), std::fs::remove_dir_all) {
        Ok(()) => 0,
        Err(e) => i32::from(e.kind() != io::ErrorKind::NotFound),
    }
}

#[cfg(unix)]
mod seen {
    use super::*;
    use std::collections::{HashMap, HashSet};
    use std::io::Read as _;

    /// Every live process: its parent, when it started, and whether it has the run's mark.
    type Now = HashMap<u32, (u32, String, bool)>;

    pub(super) struct Seen {
        pub on: bool,
        /// the agent, for the process that started it, which ends and reaps it itself
        pub root: Option<u32>,
        pub mark: String,
        /// pid -> when it started, so a pid used again is left alone
        pub pids: HashMap<u32, String>,
        pub looked: Option<Instant>,
    }

    impl Seen {
        /// `agent` as another process sees it: one more to end.
        pub fn of(agent: u32, mark: String) -> Seen {
            let now = list(&mark, Duration::from_secs(5)).unwrap_or_default();
            Seen {
                on: true,
                root: None,
                pids: now
                    .get(&agent)
                    .map(|n| (agent, n.1.clone()))
                    .into_iter()
                    .collect(),
                mark,
                looked: None,
            }
        }

        pub fn kill(&self) {
            for pid in self.pids.keys() {
                // SAFETY: a plain system call
                unsafe { libc::kill(*pid as libc::pid_t, libc::SIGKILL) };
            }
        }

        pub fn look(&mut self, every: Duration, most: Duration) {
            if !self.on || self.looked.is_some_and(|t| t.elapsed() < every) {
                return;
            }
            self.looked = Some(Instant::now());
            let Some(now) = list(&self.mark, most) else {
                return;
            };
            self.pids
                .retain(|p, start| now.get(p).is_some_and(|n| n.1 == *start));
            let marked = now.iter().filter(|(_, n)| n.2).map(|(p, _)| *p);
            let mut tree: HashSet<u32> = marked.chain(self.pids.keys().copied()).collect();
            tree.extend(self.root);
            loop {
                let under = |(p, n): &(&u32, &(u32, String, bool))| {
                    tree.contains(&n.0) && !tree.contains(*p)
                };
                let more: Vec<u32> = now.iter().filter(under).map(|(p, _)| *p).collect();
                if more.is_empty() {
                    break;
                }
                tree.extend(more);
            }
            tree.retain(|p| Some(*p) != self.root);
            for p in tree {
                if let Some(n) = now.get(&p) {
                    self.pids.insert(p, n.1.clone());
                }
            }
        }
    }

    /// A slim Linux has no ps.
    fn list(mark: &str, most: Duration) -> Option<Now> {
        match cfg!(target_os = "linux") {
            true => Some(proc(mark)),
            false => ps(most).map(|out| rows(&out, mark)),
        }
    }

    fn proc(mark: &str) -> Now {
        let mut now = Now::new();
        for e in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
            let pid = e.file_name().to_str().and_then(|n| n.parse().ok());
            let Some(pid) = pid else {
                continue;
            };
            // one that ended is gone
            let Ok(stat) = std::fs::read(e.path().join("stat")) else {
                continue;
            };
            let stat = String::from_utf8_lossy(&stat);
            // the name before the last ) may hold anything
            let Some((_, stat)) = stat.rsplit_once(')') else {
                continue;
            };
            // from the third field on: state, parent; the start time is the 22nd
            let stat: Vec<&str> = stat.split_whitespace().collect();
            let parent = stat.get(1).and_then(|p| p.parse().ok());
            let (Some(state), Some(parent), Some(start)) = (stat.first(), parent, stat.get(19))
            else {
                continue;
            };
            if *state != "Z" {
                let env = std::fs::read(e.path().join("environ")).unwrap_or_default();
                let marked = env.split(|b| *b == 0).any(|v| v == mark.as_bytes());
                now.insert(pid, (parent, start.to_string(), marked));
            }
        }
        now
    }

    /// Every process with its environment, or None when that took longer than `most`.
    fn ps(most: Duration) -> Option<String> {
        let mut child = Command::new("/bin/ps")
            .args(["-axww", "-E", "-o", "pid=,ppid=,stat=,lstart=,command="])
            .env_clear()
            .env("LC_ALL", "C")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let (tx, rx) = std::sync::mpsc::channel();
        if let Some(mut out) = child.stdout.take() {
            std::thread::spawn(move || {
                let mut all = Vec::new();
                let _ = out.read_to_end(&mut all);
                let _ = tx.send(all);
            });
        }
        let all = rx.recv_timeout(most).ok();
        let _ = child.kill();
        let _ = child.wait();
        all.map(|b| String::from_utf8_lossy(&b).into_owned())
    }

    /// What `ps` printed: the start time is five words.
    pub(super) fn rows(out: &str, mark: &str) -> Now {
        let row = |line: &str| {
            let mut words = line.split_whitespace();
            let (pid, parent) = (words.next()?.parse().ok()?, words.next()?.parse().ok()?);
            let live = !words.next()?.starts_with('Z');
            let start: Vec<&str> = words.by_ref().take(5).collect();
            let named = words.next().is_some();
            let row = (parent, start.join(" "), line.contains(mark));
            (live && named).then_some((pid, row))
        };
        out.lines().filter_map(row).collect()
    }
}

#[cfg(windows)]
mod job {
    use std::os::windows::io::AsRawHandle as _;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects as j;

    /// A job object whose processes end when its handle closes.
    pub(super) struct Job(HANDLE);

    // SAFETY: a job's handle may be used from any thread
    unsafe impl Send for Job {}

    impl Job {
        pub fn of(child: &std::process::Child) -> Option<Job> {
            // SAFETY: plain system calls with a struct that lives through them; zeros are a
            // valid value of it
            unsafe {
                let job = j::CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let job = Job(job);
                let mut info: j::JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = j::JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let set = j::SetInformationJobObject(
                    job.0,
                    j::JobObjectExtendedLimitInformation,
                    std::ptr::addr_of!(info).cast(),
                    std::mem::size_of_val(&info) as u32,
                );
                let ok = set != 0 && j::AssignProcessToJobObject(job.0, child.as_raw_handle()) != 0;
                ok.then_some(job)
            }
        }

        pub fn end(self) {
            // SAFETY: the handle is ours until the drop
            unsafe { j::TerminateJobObject(self.0, 1) };
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            // SAFETY: ours, and closed once
            unsafe { CloseHandle(self.0) };
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn what_ps_prints() {
        let out = "    1     0 Ss   Fri Dec 25 10:00:00 2026     /sbin/launchd\n\
                   \x20 812     1 S    Fri Dec 25 10:00:01 2026     sh -c x HOME=/ BRAHMA_RUN=ab\n\
                   \x20 813   812 Z    Fri Dec 25 10:00:02 2026     (sleep)\n\
                   bad line\n";
        let got = seen::rows(out, "BRAHMA_RUN=ab");
        assert_eq!(got.len(), 2);
        assert_eq!(got[&812], (1, "Fri Dec 25 10:00:01 2026".into(), true));
        assert!(!got[&1].2);
    }

    /// The watcher sees the same when this process is killed: its stdin closes.
    #[test]
    fn what_a_command_started_ends_with_what_watched_it() {
        let me = std::env::current_exe().unwrap();
        let mut beside_me = me.ancestors().map(|d| d.join("brahma-expertd"));
        let Some(program) = beside_me.find(|p| p.is_file()) else {
            eprintln!("skipped: brahma-expertd is not built");
            return;
        };
        let mark = crate::auth::token_hex(8);
        let line = "sleep 60 & (trap '' HUP; sleep 60 & exec sleep 60) & echo up; wait";
        let mut child = Command::new("sh")
            .args(["-c", line])
            .env(MARK, &mark)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let beside = Beside::of(&program, &child, &mark);
        let mut up = [0; 3];
        let mut out = child.stdout.take().unwrap();
        io::Read::read_exact(&mut out, &mut up).unwrap();
        assert!(child.try_wait().unwrap().is_none());
        drop(beside);
        // the last of them closes it
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(io::Read::read(&mut out, &mut up)));
        let closed = rx.recv_timeout(Duration::from_secs(20)).unwrap();
        assert_eq!(closed.unwrap(), 0);
        child.wait().unwrap();
    }
}
