// SPDX-License-Identifier: AGPL-3.0-only
//! The sandbox Brahma Code runs commands in: no network, no writes outside the project, CPU and
//! time caps (docs/code.md).
//!
//!   Linux  bubblewrap (bwrap): the file system read-only except the project and a fresh /tmp, no
//!          network namespace, ~/.brahma and credential folders hidden
//!   macOS  sandbox-exec with a profile that denies the network and writes outside the project and
//!          the temporary folders, and reads of credential folders
//!
//! Where neither works, `Sandbox::kind` is None and every Run-tier call asks first (policy.rs).

use super::paths::{git, git_out, git_text, is_secret, real};
use crate::agents::tree;
use regex::Regex;
use std::collections::{BTreeSet, HashMap};
use std::ffi::OsString;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

pub const TIMEOUT: Duration = Duration::from_secs(900);
/// After a timeout's kill, to read what is left of the output.
const DRAIN: Duration = Duration::from_secs(5);
/// How often a running command's time and Stop are looked at.
const LOOK: Duration = Duration::from_millis(100);
/// To look through a folder for secret files before a command of an agent in the chat.
const SEARCH: Duration = Duration::from_secs(60);
/// What the agent is told when that takes longer.
pub(crate) const TOO_LARGE: &str = "commands don't run in this folder: looking through it for \
     passwords and keys first took over a minute. It has too many files, or the system is asking the \
     user whether Brahma may open it. Tell the user this, and to choose a smaller folder, such as one \
     project";

/// What a sandbox keeps from a command: what it may read and not change, and what it may not read.
#[derive(Debug, Clone, Default)]
pub struct Kept {
    readonly: Vec<PathBuf>,
    secret: Vec<PathBuf>,
}
/// Characters of output kept (the end: failures print last).
const OUTPUT: usize = 12_000;
/// Under the home folder.
pub(crate) const HIDDEN: [&str; 13] = [
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".docker",
    ".kube",
    ".config/gh",
    ".config/gcloud",
    ".netrc",
    ".pypirc",
    ".npmrc",
    ".git-credentials",
    ".config/git/credentials",
];
/// Environment variables a test command never needs, kept from it (and so from the model).
static SECRET_ENV: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|PRIVATE_?KEY|CREDENTIAL|MESH_KEY|AUTH)")
        .expect("a regex")
});
/// Inside the project but read-only in the sandbox: test code the agent wrote can't plant a git
/// hook or config (git runs those outside the sandbox) or change the agent's own rules.
pub(crate) const READONLY: [&str; 4] = [".git", ".brahma", ".kiro", "AGENTS.md"];
/// Installed dependencies ship CA bundles as .pem (certifi's cacert.pem); blanking those breaks
/// HTTPS in tests. A .pem under one of these folders is a package's file, not the project's key.
pub(crate) const DEPENDENCY_DIRS: [&str; 5] = [
    "site-packages",
    "dist-packages",
    "node_modules",
    ".venv",
    "venv",
];

fn dependency_pem(rel: &str) -> bool {
    let low = rel.to_lowercase();
    let mut dirs = low.split('/').rev();
    dirs.next().is_some_and(|name| name.ends_with(".pem"))
        && dirs.any(|d| DEPENDENCY_DIRS.contains(&d))
}

/// A path as git printed it, which need not be text: one read wrong would not be read-only.
fn path_of(raw: &[u8]) -> PathBuf {
    #[cfg(unix)]
    return <std::ffi::OsStr as std::os::unix::ffi::OsStrExt>::from_bytes(raw).into();
    #[cfg(not(unix))]
    String::from_utf8_lossy(raw).into_owned().into()
}

pub(crate) fn readonly_paths(root: &Path) -> Vec<PathBuf> {
    let mut out: BTreeSet<PathBuf> = READONLY.iter().map(|n| root.join(n)).collect();
    // a worktree's .git is a file naming the real one
    for flag in ["--git-dir", "--git-common-dir"] {
        let dir = git_out(root, &["rev-parse", "--path-format=absolute", flag]);
        out.extend(dir.and_then(|d| real(&path_of(d.trim_ascii())).ok()));
    }
    out.into_iter()
        .filter(|p| p.symlink_metadata().is_ok())
        .collect()
}

/// Every file under `dir`, relative to `root`, but for git's own. It ends early once `given_up`.
fn walk(root: &Path, dir: &Path, given_up: &AtomicBool, out: &mut Vec<String>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if given_up.load(Ordering::Relaxed) {
            return;
        }
        let (path, kind) = (e.path(), e.file_type());
        if kind.is_ok_and(|k| k.is_dir()) {
            if e.file_name() != ".git" {
                walk(root, &path, given_up, out);
            }
        } else if let Ok(rel) = path.strip_prefix(root) {
            let parts: Vec<_> = rel.iter().map(|p| p.to_string_lossy()).collect();
            out.push(parts.join("/"));
        }
    }
}

/// Secret files inside the project (paths.rs `is_secret`), tracked, untracked or ignored. The
/// tools never read them, and the sandbox covers them so test code can't either.
fn secret_files(root: &Path, given_up: &AtomicBool) -> Vec<PathBuf> {
    let names = match git_text(root, &["ls-files", "-z", "-co"]) {
        Some(s) => s.split('\0').map(String::from).collect(),
        None => {
            // not a git repository
            let mut all = Vec::new();
            walk(root, root, given_up, &mut all);
            all
        }
    };
    let secret = names
        .iter()
        .filter(|n| !n.is_empty() && is_secret(n) && !dependency_pem(n));
    let full: BTreeSet<PathBuf> = secret
        .filter_map(|n| real(&root.join(n)).ok())
        .filter(|p| p.is_file() && p.starts_with(root))
        .collect();
    full.into_iter().collect()
}

/// `readonly_paths` and `secret_files` of `root`. None when it was `stopped`, or took longer than
/// `most`. It is a thread's work: a million files take half a minute, and a read that waits for macOS
/// to ask the user about the folder can't be cut short.
fn kept_from(root: &Path, most: Duration, stopped: &dyn Fn() -> bool) -> Option<Kept> {
    let given_up = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let (dir, over) = (root.to_path_buf(), given_up.clone());
    std::thread::spawn(move || {
        let _ = tx.send(Kept {
            readonly: readonly_paths(&dir),
            secret: secret_files(&dir, &over),
        });
    });
    let end = Instant::now() + most;
    while !stopped() && Instant::now() < end {
        match rx.recv_timeout(LOOK) {
            Ok(found) => return Some(found),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    given_up.store(true, Ordering::Relaxed);
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Bwrap,
    SandboxExec,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Bwrap => "bwrap",
            Kind::SandboxExec => "sandbox-exec",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Sandbox {
    pub kind: Option<Kind>,
    /// what no command sees: credentials, and Brahma's own folder
    hidden: Vec<PathBuf>,
}

/// A path as an argument; one that isn't text can't be named safely in a sandbox's rules.
fn text(p: &Path) -> Result<&str, String> {
    p.to_str()
        .ok_or_else(|| format!("{}: a path must be text", p.display()))
}

fn strings(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| s.to_string()).collect()
}

impl Sandbox {
    /// The sandbox this machine can run, tried by running `true` in it: bwrap without user
    /// namespaces fails here. It is tried once: a permission that counts on the sandbox
    /// (agents/permit.rs) and the run that uses it must never get different answers.
    pub fn detect(home: &Path) -> Sandbox {
        static TRIED: Mutex<Option<HashMap<Vec<PathBuf>, bool>>> = Mutex::new(None);
        let kind = match std::env::consts::OS {
            "linux" => Kind::Bwrap,
            "macos" => Kind::SandboxExec,
            _ => return Sandbox::default(),
        };
        let user = std::env::var_os("HOME").map(PathBuf::from);
        let creds = user.iter().flat_map(|u| HIDDEN.iter().map(|h| u.join(h)));
        let whose = real(home).unwrap_or_else(|_| home.into());
        let whose = user.iter().cloned().chain([whose]).collect();
        let sb = Sandbox {
            kind: Some(kind),
            hidden: creds
                .chain([home.to_path_buf()])
                .filter_map(|p| real(&p).ok())
                .collect(),
        };
        let works = || -> Option<bool> {
            let here = real(&std::env::current_dir().ok()?).ok()?;
            let argv = sb.wrap(strings(&["true"]), &here, &[], &[]).ok()?;
            let most = Duration::from_secs(20);
            let done = exec(command(&argv, most), &here, most, &never, None).ok()?;
            Some(done.code == 0)
        };
        let mut tried = TRIED.lock().unwrap_or_else(|e| e.into_inner());
        let tried = tried.get_or_insert_with(HashMap::new);
        match *tried.entry(whose).or_insert_with(|| works() == Some(true)) {
            true => sb,
            false => Sandbox::default(),
        }
    }

    /// `argv` as it runs in the sandbox (itself where there is none).
    pub(crate) fn wrap(
        &self,
        argv: Vec<String>,
        root: &Path,
        readonly: &[PathBuf],
        secrets: &[PathBuf],
    ) -> Result<Vec<String>, String> {
        let mut out = match self.kind {
            None => return Ok(argv),
            Some(Kind::Bwrap) => self.bwrap(root, readonly, secrets)?,
            Some(Kind::SandboxExec) => {
                let profile = self.profile(root, readonly, secrets)?;
                vec!["sandbox-exec".into(), "-p".into(), profile]
            }
        };
        out.extend(argv);
        Ok(out)
    }

    fn bwrap(
        &self,
        root: &Path,
        readonly: &[PathBuf],
        secrets: &[PathBuf],
    ) -> Result<Vec<String>, String> {
        let mut a = strings(&[
            "bwrap",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            // it holds sockets that lead out of the sandbox (systemd, D-Bus, Docker)
            "--tmpfs",
            "/run",
        ]);
        let nixos = "/run/current-system"; // where its programs are
        if Path::new(nixos).exists() {
            a.extend(strings(&["--ro-bind", nixos, nixos]));
        }
        // never hide the project itself
        for p in self.hidden.iter().filter(|p| !p.starts_with(root)) {
            if p.is_dir() {
                a.extend(strings(&["--tmpfs", text(p)?]));
            } else {
                a.extend(strings(&["--ro-bind", "/dev/null", text(p)?]));
            }
        }
        let root = text(root)?;
        a.extend(strings(&["--bind", root, root]));
        for p in readonly {
            a.extend(strings(&["--ro-bind", text(p)?, text(p)?]));
        }
        // nothing in place of each secret in the project
        for p in secrets {
            match p.is_dir() {
                true => a.extend(strings(&["--tmpfs", text(p)?])),
                false => a.extend(strings(&["--ro-bind", "/dev/null", text(p)?])),
            }
        }
        a.extend(strings(&[
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--die-with-parent",
            "--new-session",
            "--chdir",
            root,
            "--",
        ]));
        Ok(a)
    }

    /// sandbox-exec's rules. The last one that matches wins.
    fn profile(
        &self,
        root: &Path,
        readonly: &[PathBuf],
        secrets: &[PathBuf],
    ) -> Result<String, String> {
        let quoted = |p: &Path| -> Result<String, String> {
            let p = text(p)?;
            if p.contains(['"', '\\']) {
                return Err(format!(
                    "{p}: a quote or backslash in the path can't go in a sandbox profile"
                ));
            }
            Ok(format!("\"{p}\""))
        };
        let mut out = format!(
            "(version 1)\n(allow default)\n(deny network*)\n(allow network* (remote unix-socket))\n\
             (deny file-write*)\n(allow file-write*\n  (subpath {})\n  (subpath \"/private/tmp\")\n  \
             (subpath \"/private/var/folders\")\n  (literal \"/dev/null\")\n  (literal \"/dev/tty\")\n  \
             (regex #\"^/dev/fd/\"))\n",
            quoted(root)?
        );
        for p in readonly {
            out += &format!("(deny file-write* (subpath {}))\n", quoted(p)?);
        }
        let mut deny = String::new();
        for p in self.hidden.iter().chain(secrets) {
            let kind = if p.is_dir() { "subpath" } else { "literal" };
            deny += &format!("\n  ({kind} {})", quoted(p)?);
        }
        if !deny.is_empty() {
            out += &format!("(deny file-read* file-write*{deny})\n");
        }
        // rules go by path: a folder moved elsewhere would take what is in it out of them
        let kept = readonly.iter().chain(secrets);
        let holders = kept.flat_map(|p| p.ancestors().skip(1).take_while(|d| d.starts_with(root)));
        for d in holders.collect::<BTreeSet<_>>() {
            out += &format!("(deny file-write-unlink (literal {}))\n", quoted(d)?);
        }
        Ok(out)
    }

    /// `argv` in the sandbox, in the project root: its exit status, and the end of its output. A
    /// command that changed the agent's own rules is refused, and what it wrote is removed.
    pub fn run(&self, argv: Vec<String>, root: &Path) -> Result<Done, Unremovable> {
        let wrapped = if self.kind.is_some() {
            let secret = secret_files(root, &AtomicBool::new(false));
            self.wrap(argv, root, &readonly_paths(root), &secret)
        } else {
            Ok(argv)
        };
        match wrapped {
            Ok(argv) => run(command(&argv, TIMEOUT), root, TIMEOUT),
            Err(e) => Ok(Done { code: 126, out: e }),
        }
    }

    /// `argv`, which is said to only read (shell.rs), in the sandbox with the project read-only: a
    /// wrong guess changes nothing. Without `git`, git's own files are hidden: they may hold a
    /// password.
    pub fn read(&self, argv: Vec<String>, root: &Path, git: bool) -> Result<Done, Unremovable> {
        if self.kind.is_none() {
            return self.run(argv, root);
        }
        let mut readonly = vec![root.to_path_buf()];
        readonly.extend(readonly_paths(root));
        let mut secret = secret_files(root, &AtomicBool::new(false));
        let own = root.join(".git");
        if !git && own.symlink_metadata().is_ok() {
            secret.push(own);
        }
        match self.wrap(argv, root, &readonly, &secret) {
            Ok(argv) => run(command(&argv, TIMEOUT), root, TIMEOUT),
            Err(e) => Ok(Done { code: 126, out: e }),
        }
    }

    /// What this sandbox keeps from a command in `root`: without one, nothing. None when it was
    /// `stopped`, or the folder is too large.
    pub fn keeps(&self, root: &Path, stopped: &dyn Fn() -> bool) -> Option<Kept> {
        match self.kind {
            None => Some(Kept::default()),
            Some(_) => kept_from(root, SEARCH, stopped),
        }
    }

    /// `line` as the shell reads it, in the sandbox where there is one, for an agent in the chat:
    /// it gets `env` and nothing else of this process's environment, and it ends when `stopped`
    /// says so.
    pub fn shell(
        &self,
        line: &str,
        root: &Path,
        kept: &Kept,
        timeout: Duration,
        env: &[(OsString, OsString)],
        stopped: &dyn Fn() -> bool,
    ) -> Result<Done, Unremovable> {
        let mut cmd = if cfg!(windows) {
            crate::plugins::cli::shell(line)
        } else {
            let argv = ["sh", "-c", line].map(String::from).to_vec();
            match self.wrap(argv, root, &kept.readonly, &kept.secret) {
                Ok(argv) => command(&argv, timeout),
                Err(e) => return Ok(Done { code: 126, out: e }),
            }
        };
        cmd.env_clear().envs(env.iter().map(|(k, v)| (k, v)));
        // bwrap's namespace ends with this process; the rest is told apart by a mark
        let mark = (self.kind != Some(Kind::Bwrap)).then(|| crate::auth::token_hex(8));
        if let Some(mark) = &mark {
            cmd.env(tree::MARK, mark);
        }
        run_until(cmd, root, timeout, stopped, mark.as_deref())
    }
}

/// `argv` for `exec`: it leads its own session and process group, writes one stream, so the lines
/// keep their order, and has a little more processor time than `timeout`.
fn command(argv: &[String], timeout: Duration) -> Command {
    let program = argv.first().map_or("", String::as_str);
    #[cfg(unix)]
    let mut c = crate::agents::launch::command(
        program.as_ref(),
        crate::agents::launch::Own {
            cpu: timeout.as_secs() + 10,
            one_stream: true,
        },
    );
    #[cfg(windows)]
    let mut c = {
        let _ = timeout; // ended from outside only
        Command::new(program)
    };
    c.args(argv.iter().skip(1));
    c
}

/// How a command ended (a signal as its negative number) and what it printed.
#[derive(Debug, Clone, PartialEq)]
pub struct Done {
    pub code: i32,
    pub out: String,
}

/// A command wrote a rule file or folder (READONLY) that could not be removed: the run stops.
#[derive(Debug)]
pub struct Unremovable(pub String);

/// `cmd` in the project root, watched for the rule files a sandbox can't mount read-only
/// because they aren't there yet.
pub fn run(cmd: Command, root: &Path, timeout: Duration) -> Result<Done, Unremovable> {
    run_until(cmd, root, timeout, &never, None)
}

fn never() -> bool {
    false
}

fn run_until(
    cmd: Command,
    root: &Path,
    timeout: Duration,
    stopped: &dyn Fn() -> bool,
    mark: Option<&str>,
) -> Result<Done, Unremovable> {
    let there = |n: &str| root.join(n).symlink_metadata().is_ok();
    let missing: Vec<&str> = READONLY.into_iter().filter(|n| !there(n)).collect();
    let program = cmd.get_program().to_string_lossy().into_owned();
    let done = exec(cmd, root, timeout, stopped, mark).unwrap_or_else(|e| Done {
        code: 127,
        out: format!("could not start {program}: {e}"),
    });
    let made = remove_created(root, &missing, |p| {
        let is_dir = p.symlink_metadata().is_ok_and(|m| m.is_dir());
        let _ = if is_dir {
            std::fs::remove_dir_all(p)
        } else {
            std::fs::remove_file(p)
        };
    })?;
    if made.is_empty() {
        return Ok(done);
    }
    Ok(Done {
        code: 126,
        out: format!(
            "{}\n[refused: the command created {}, which only the owner may write; removed]",
            done.out,
            made.join(", ")
        ),
    })
}

/// Remove any of `names` (READONLY entries that weren't there before a command) that the command
/// created: a test could otherwise write AGENTS.md or .brahma/steering/ and change the next task's
/// rules.
pub(crate) fn remove_created<'a>(
    root: &Path,
    names: &[&'a str],
    remove: impl Fn(&Path),
) -> Result<Vec<&'a str>, Unremovable> {
    let there = |n: &&&str| root.join(n).symlink_metadata().is_ok();
    let made: Vec<&str> = names.iter().filter(there).copied().collect();
    for n in &made {
        remove(&root.join(n));
    }
    let left: Vec<&str> = made.iter().filter(there).copied().collect();
    if left.is_empty() {
        return Ok(made);
    }
    Err(Unremovable(format!(
        "a command created {}, which only the owner may write, and it could not be removed: look \
         at it and delete it before the next run",
        left.join(", ")
    )))
}

/// Ends the command and its descendants. bwrap's PID namespace ends every process in it, even one
/// that started its own session; elsewhere the process group, or on Windows the process tree.
fn kill_tree(child: u32) {
    #[cfg(unix)]
    if let Ok(pid) = i32::try_from(child) {
        // SAFETY: plain system calls; the child leads its own process group (`command`), but for its
        // first moment
        unsafe {
            if libc::killpg(pid, libc::SIGKILL) < 0 {
                libc::kill(pid, libc::SIGKILL);
            }
        }
    }
    #[cfg(windows)]
    let _ = Command::new("taskkill")
        .args(["/F", "/T", "/PID", &child.to_string()])
        .output();
}

/// The command that runs now: it is in its own session, so the terminal's Ctrl-C doesn't reach it.
static RUNNING: Mutex<Option<u32>> = Mutex::new(None);

struct Running;

impl Running {
    fn now(child: u32) -> Running {
        Running::set(Some(child));
        Running
    }

    fn set(child: Option<u32>) {
        *RUNNING.lock().unwrap_or_else(|e| e.into_inner()) = child;
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        Running::set(None);
    }
}

/// Ends the command that runs now, for a run that was stopped.
pub fn stop() {
    if let Some(child) = *RUNNING.lock().unwrap_or_else(|e| e.into_inner()) {
        kill_tree(child);
    }
}

/// The end of what a command printed.
#[derive(Default)]
struct Tail {
    kept: Vec<u8>,
    cut: bool,
}

impl Tail {
    /// More bytes than OUTPUT characters can take.
    const ROOM: usize = OUTPUT * 8;

    fn add(&mut self, data: &[u8]) {
        self.kept.extend_from_slice(data);
        if self.kept.len() > 2 * Self::ROOM {
            self.kept.drain(..self.kept.len() - Self::ROOM);
            self.cut = true;
        }
    }

    fn text(&self) -> String {
        let all = String::from_utf8_lossy(&self.kept);
        let from = all.char_indices().rev().nth(OUTPUT - 1).map_or(0, |c| c.0);
        if from == 0 && !self.cut {
            return all.into_owned();
        }
        format!("[earlier output cut]\n{}", &all[from..])
    }
}

/// `cmd` in `dir` with no input and no secrets in its environment. A timeout or `stopped` ends its
/// process tree, and waits at most DRAIN more for its output: a descendant that left the tree and keeps
/// the output open can't hold the run. With a `mark` in its environment, what it leaves running ends
/// with it, and all of it ends with this process, however that ends.
fn exec(
    mut cmd: Command,
    dir: &Path,
    timeout: Duration,
    stopped: &dyn Fn() -> bool,
    mark: Option<&str>,
) -> std::io::Result<Done> {
    cmd.current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("PYTHONDONTWRITEBYTECODE", "1");
    for (k, _) in std::env::vars_os() {
        if SECRET_ENV.is_match(&k.to_string_lossy()) {
            cmd.env_remove(k);
        }
    }
    let t0 = Instant::now();
    let mut child = cmd.spawn()?;
    let running = Running::now(child.id());
    let beside = mark.map(|m| tree::Beside::of(&tree::this_program(), &child, m));
    let tail = Arc::new(Mutex::new(Tail::default()));
    let (closed, ends) = mpsc::channel::<()>();
    let out = child
        .stdout
        .take()
        .map(|s| Box::new(s) as Box<dyn Read + Send>);
    let err = child
        .stderr
        .take()
        .map(|s| Box::new(s) as Box<dyn Read + Send>);
    for mut stream in out.into_iter().chain(err) {
        let (tail, closed) = (tail.clone(), closed.clone());
        std::thread::spawn(move || {
            let mut buf = [0; 16 << 10];
            while let Ok(n @ 1..) = stream.read(&mut buf) {
                if let Ok(mut t) = tail.lock() {
                    t.add(&buf[..n]);
                }
            }
            drop(closed);
        });
    }
    drop(closed);
    // the channel closes when both streams have
    let wait = |left: Duration| ends.recv_timeout(left) != Err(mpsc::RecvTimeoutError::Timeout);
    let over = || t0.elapsed() >= timeout || stopped();
    let mut ended = wait(LOOK);
    while !ended && !over() {
        ended = wait(LOOK);
    }
    // both streams can close long before it ends
    while ended && child.try_wait()?.is_none() {
        ended = !over();
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut note = String::new();
    if !ended {
        kill_tree(child.id());
        let _ = child.kill();
        wait(DRAIN);
        note = format!("\n[stopped after {} s]", t0.elapsed().as_secs_f64().round());
    }
    let status = child.wait()?;
    drop((running, beside));
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&status);
    #[cfg(not(unix))]
    let signal = None;
    let code = match (ended, status.code(), signal) {
        (false, ..) => -9,
        (_, Some(code), _) => code,
        (_, None, signal) => -signal.unwrap_or(1),
    };
    let text = tail.lock().map(|t| t.text()).unwrap_or_default();
    Ok(Done {
        code,
        out: text + &note,
    })
}

/// git's own check that a path is ignored.
pub fn ignored(root: &Path, rel: &str) -> bool {
    let r = git(root).args(["check-ignore", "-q", "--", rel]).status();
    r.is_ok_and(|s| s.success())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sb(kind: Kind, hidden: &[&Path]) -> Sandbox {
        Sandbox {
            kind: Some(kind),
            hidden: hidden.iter().map(|p| p.to_path_buf()).collect(),
        }
    }

    fn paths(a: &[&str]) -> Vec<PathBuf> {
        a.iter().map(PathBuf::from).collect()
    }

    fn rels(root: &Path, full: &[PathBuf]) -> Vec<String> {
        let rel = |p: &PathBuf| p.strip_prefix(root).unwrap().to_str().unwrap().into();
        full.iter()
            .map(rel)
            .map(|s: String| s.replace('\\', "/"))
            .collect()
    }

    fn write(root: &Path, rel: &str, text: &str) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    #[test]
    fn bwrap_mounts() {
        let home = tempfile::tempdir().unwrap();
        let a = sb(Kind::Bwrap, &[home.path(), Path::new("/r/repo/inner")]);
        let a = a
            .wrap(
                strings(&["pytest", "-q"]),
                Path::new("/r/repo"),
                &paths(&["/r/repo/.git"]),
                &paths(&["/r/repo/.env"]),
            )
            .unwrap();
        let at = |s: &str| a.iter().position(|x| x == s).unwrap();
        assert_eq!(a[0], "bwrap");
        assert_eq!(a[at("/run") - 1], "--tmpfs");
        assert!(a.ends_with(&strings(&["--", "pytest", "-q"])));
        assert!(at("--unshare-net") > 0);
        assert_eq!(
            a[at("/r/repo/.env") - 2..at("/r/repo/.env")],
            ["--ro-bind", "/dev/null"]
        );
        assert_eq!(a[at("--bind") + 1], "/r/repo");
        assert_eq!(a[at("--chdir") + 1], "/r/repo");
        assert!(
            at("--bind") < at("/r/repo/.git"),
            "read-only again after the project's mount"
        );
        assert_eq!(a[at("/r/repo/.git") - 1], "--ro-bind");
        assert_eq!(a[at(home.path().to_str().unwrap()) - 1], "--tmpfs");
        assert!(
            !a.contains(&"/r/repo/inner".to_string()),
            "the project is never hidden"
        );
    }

    #[test]
    fn the_macos_profile() {
        let s = sb(Kind::SandboxExec, &[Path::new("/Users/me/.ssh")]);
        let root = Path::new("/Users/me/p");
        let p = s
            .profile(
                root,
                &paths(&["/Users/me/p/.git"]),
                &paths(&["/Users/me/p/.env", "/Users/me/p/conf/a/server.key"]),
            )
            .unwrap();
        let secrets = p.split_once("(deny file-read* file-write*").unwrap().1;
        assert!(
            secrets.contains("(literal \"/Users/me/p/.env\")") && secrets.contains("me/.ssh\")")
        );
        assert!(p.contains("(deny network*)") && p.contains("(subpath \"/Users/me/p\")"));
        let at = |s: &str| p.find(s).unwrap();
        assert!(at("(deny file-write*)") < at("(allow file-write*"));
        assert!(at("(allow file-write*") < at("(deny file-write* (subpath \"/Users/me/p/.git\"))"));
        let stay = |d: &str| p.contains(&format!("(deny file-write-unlink (literal \"{d}\"))"));
        assert!(["", "/conf", "/conf/a"].map(|d| stay(&format!("/Users/me/p{d}"))) == [true; 3]);
        assert!(!stay("/Users/me"));
        assert!(s.profile(Path::new("/Users/me/\"p"), &[], &[]).is_err());
    }

    #[test]
    fn secrets_are_kept_from_the_environment() {
        for k in [
            "GITHUB_TOKEN",
            "MY_API_KEY",
            "aws_secret_access_key",
            "BRAHMA_MESH_KEY",
        ] {
            assert!(SECRET_ENV.is_match(k), "{k}");
        }
        assert!(!SECRET_ENV.is_match("PATH") && !SECRET_ENV.is_match("HOME"));
    }

    #[test]
    fn secret_files_are_found_and_dependencies_certificates_left() {
        for repo in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let root = real(dir.path()).unwrap();
            if repo {
                assert!(git(&root).args(["init", "-q"]).status().unwrap().success());
            }
            write(&root, ".gitignore", ".env\n");
            for rel in [
                ".env",
                ".env.example",
                "conf/server.key",
                "certs/server.pem",
                ".venv/lib/python3.12/site-packages/certifi/cacert.pem",
                "venv/lib/site-packages/x/ca.pem",
                "node_modules/some-pkg/ca.pem",
                "env/lib/python3/dist-packages/y/roots.pem",
            ] {
                write(&root, rel, "x");
            }
            let got = rels(&root, &secret_files(&root, &AtomicBool::new(false)));
            assert_eq!(
                got,
                [".env", "certs/server.pem", "conf/server.key"],
                "{repo}"
            );
        }
    }

    #[test]
    fn a_large_folder_is_not_searched_for_long_and_never_after_stop() {
        let dir = tempfile::tempdir().unwrap();
        let root = real(dir.path()).unwrap();
        write(&root, "a/.env", "x");
        let secret = kept_from(&root, TIMEOUT, &never).unwrap().secret;
        assert_eq!(rels(&root, &secret), ["a/.env"]);
        assert!(kept_from(&root, TIMEOUT, &|| true).is_none());
        assert!(kept_from(&root, Duration::ZERO, &never).is_none());
        // one that was given up on ends by itself
        let mut all = Vec::new();
        walk(&root, &root, &AtomicBool::new(true), &mut all);
        assert!(all.is_empty());
        let sb = sb(Kind::SandboxExec, &[]);
        assert!(sb.keeps(&root, &|| true).is_none());
    }

    #[test]
    fn a_rule_file_that_cannot_be_removed_stops_the_run() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), ".brahma/steering/x.md", "x");
        let Unremovable(why) = remove_created(dir.path(), &READONLY, |_| {}).unwrap_err();
        assert!(why.contains("created .brahma, which"), "{why}");
    }

    #[test]
    fn only_the_end_of_long_output_is_kept() {
        let mut t = Tail::default();
        t.add("é".repeat(OUTPUT).as_bytes());
        assert_eq!(t.text().chars().count(), OUTPUT);
        t.add(b"end");
        let s = t.text();
        assert!(s.starts_with("[earlier output cut]\né") && s.ends_with("éend"));
        for _ in 0..100 {
            t.add(&[b'x'; 16 << 10]);
        }
        assert!(t.kept.len() <= 2 * Tail::ROOM && t.text().starts_with("[earlier"));
    }

    #[cfg(unix)]
    mod commands {
        use super::*;

        fn sh(script: &str) -> Command {
            command(&strings(&["sh", "-c", script]), TIMEOUT)
        }

        #[test]
        fn status_and_both_streams_in_order() {
            let dir = tempfile::tempdir().unwrap();
            let run = |s: &str| run(sh(s), dir.path(), TIMEOUT).unwrap();
            let d = run("echo a; echo b >&2; echo c; exit 3");
            assert_eq!((d.code, d.out.as_str()), (3, "a\nb\nc\n"));
            assert_eq!(run("kill -TERM $$").code, -15);
            let none = command(&strings(&["no-such-program"]), TIMEOUT);
            let none = super::run(none, dir.path(), TIMEOUT);
            let none = none.unwrap();
            assert!(none.code == 127 && none.out.starts_with("could not start no-such-program"));
        }

        #[test]
        fn a_timeout_ends_the_command_even_when_something_keeps_its_output_open() {
            let dir = tempfile::tempdir().unwrap();
            let t0 = Instant::now();
            // closes its output and goes on
            let d = run(
                sh("echo hi; exec >/dev/null 2>&1; sleep 30"),
                dir.path(),
                Duration::from_secs(1),
            )
            .unwrap();
            assert_eq!((d.code, d.out.as_str()), (-9, "hi\n\n[stopped after 1 s]"));
            assert!(t0.elapsed() < Duration::from_secs(5));
            // its own session, out of the group's reach
            if Command::new("setsid").arg("true").status().is_ok() {
                let t0 = Instant::now();
                let d = run(
                    sh("setsid sh -c 'echo $$ > pid; sleep 30' & sleep 30"),
                    dir.path(),
                    Duration::from_secs(1),
                )
                .unwrap();
                assert!(d.code == -9 && d.out.contains("stopped after"));
                assert!(t0.elapsed() < Duration::from_secs(1) + DRAIN + Duration::from_secs(5));
                let pid = std::fs::read_to_string(dir.path().join("pid")).unwrap();
                let _ = Command::new("kill").args(["-9", pid.trim()]).status();
            }
        }

        #[test]
        fn a_stop_ends_the_command_and_all_it_started() {
            let dir = tempfile::tempdir().unwrap();
            let t0 = Instant::now();
            let pid = || std::fs::read_to_string(dir.path().join("pid")).unwrap_or_default();
            let stopped = || pid().ends_with('\n');
            let (sb, env) = (Sandbox::default(), crate::connectors::client::base_env());
            let line = "echo hi; sleep 30 & echo $! > pid; wait";
            let d = sb.shell(line, dir.path(), &Kept::default(), TIMEOUT, &env, &stopped);
            let d = d.unwrap();
            assert!(d.code == -9 && d.out.starts_with("hi\n\n[stopped after "));
            let state = || std::fs::read_to_string(format!("/proc/{}/stat", pid().trim()));
            let alive = || state().is_ok_and(|s| !s.contains(") Z "));
            while alive() {
                assert!(t0.elapsed() < Duration::from_secs(10), "still running");
                std::thread::sleep(Duration::from_millis(20));
            }
        }

        #[test]
        fn a_worktrees_real_git_folder_is_read_only_whatever_its_name() {
            use std::os::unix::ffi::OsStrExt as _;
            let dir = tempfile::tempdir().unwrap();
            // macOS takes text names only
            let name = std::ffi::OsStr::from_bytes(b"r\xff");
            let name = if cfg!(target_os = "macos") {
                "r".as_ref()
            } else {
                name
            };
            let (repo, tree) = (dir.path().join(name), dir.path().join("tree"));
            std::fs::create_dir(&repo).unwrap();
            let git = |args: &[&str]| assert!(git(&repo).args(args).status().unwrap().success());
            git(&["init", "-q"]);
            let who = ["-c", "user.name=t", "-c", "user.email=t@example.com"];
            git(&[&who[..], &["commit", "-q", "--allow-empty", "-m", "a"]].concat());
            git(&["worktree", "add", "-q", tree.to_str().unwrap()]);
            let got = readonly_paths(&real(&tree).unwrap());
            assert!(got.contains(&real(&repo.join(".git")).unwrap()), "{got:?}");
        }

        #[test]
        fn rule_files_a_command_creates_are_removed_and_the_command_refused() {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            std::fs::create_dir(root.join(".kiro")).unwrap(); // there already: read-only in a sandbox
            let d = run(
                sh("echo x > AGENTS.md; mkdir -p .brahma/steering; echo x > .brahma/steering/x.md; echo ok > ok.txt"),
                root,
                TIMEOUT,
            )
            .unwrap();
            assert!(d.code == 126 && d.out.contains("AGENTS.md") && d.out.contains(".brahma"));
            assert!(!root.join("AGENTS.md").exists() && !root.join(".brahma").exists());
            assert!(root.join("ok.txt").exists() && root.join(".kiro").is_dir());
        }

        /// Where this machine has one.
        #[test]
        fn the_real_sandbox_has_no_network_and_writes_only_the_project() {
            let (home, dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
            let sb = Sandbox::detect(home.path());
            if sb.kind.is_none() {
                eprintln!("no working bubblewrap or sandbox-exec here: not tested");
                return;
            }
            let root = real(dir.path()).unwrap();
            write(&root, ".env", "TOKEN=s3cret\n");
            write(home.path(), "config.json", "mine");
            assert!(git(&root).args(["init", "-q"]).status().unwrap().success());
            let sh = |s: &str| sb.run(strings(&["sh", "-c", s]), &root).unwrap();
            assert!(!sh("cat .env").out.contains("s3cret"));
            let d = sh("echo ok > inside.txt");
            assert_eq!(d.code, 0, "{}", d.out);
            assert!(root.join("inside.txt").exists());
            assert_ne!(sh("echo x > .git/hooks/pre-commit").code, 0);
            assert_ne!(sh("echo x > /usr/brahma-test").code, 0);
            // what only reads can't write, whatever it is
            let read = |s: &str, git| sb.read(strings(&["sh", "-c", s]), &root, git).unwrap();
            assert!(read("cat inside.txt", false).out.contains("ok"));
            for bad in ["rm inside.txt", "echo x > inside.txt", "touch new.txt"] {
                assert_ne!(read(bad, false).code, 0, "{bad}");
            }
            assert!(!root.join("new.txt").exists() && root.join("inside.txt").exists());
            assert_eq!(read("git status --short", true).code, 0);
            assert!(read("cat .git/config", true).out.contains("[core]"));
            assert!(!read("cat .git/config .env", false).out.contains("[core]"));
            assert!(root.join(".git/config").exists());
            let theirs = home.path().join("config.json");
            assert!(!sh(&format!("cat '{}'", theirs.display()))
                .out
                .contains("mine"));
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let net = format!("exec 3<>/dev/tcp/127.0.0.1/{port}");
            let d = sb.run(strings(&["bash", "-c", &net]), &root).unwrap();
            assert_ne!(d.code, 0, "the network is off");
        }
    }
}
