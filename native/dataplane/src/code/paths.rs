// SPDX-License-Identifier: AGPL-3.0-only
//! Paths inside a project for Brahma Code: containment, secret files, globs, and git.
//!
//! Every path a tool, steering file or spec names is resolved here. A path is used only when its
//! real location (symlinks followed) is inside the project root. Secret files (.env, keys, .git
//! internals) are never read.

use regex::Regex;
use std::collections::VecDeque;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;

const NO_HOOKS: &str = if cfg!(windows) {
    "core.hooksPath=NUL"
} else {
    "core.hooksPath=/dev/null"
};
/// For `git diff` and `git show`: no external diff or textconv program.
pub const DIFF: [&str; 2] = ["--no-ext-diff", "--no-textconv"];

/// git in the project, as Brahma Code always runs it outside the sandbox: no hooks and no fsmonitor
/// program, whatever the repository's config says.
pub fn git(root: &Path) -> Command {
    let mut c = Command::new("git");
    c.args(["-c", NO_HOOKS, "-c", "core.fsmonitor=false", "-C"]);
    c.arg(root).stdin(std::process::Stdio::null());
    c
}

/// git's answer about `root`, or None: not in a repository, or git failed or is not installed.
/// Outside a repository git isn't started: a Mac without the command line tools would offer to
/// install them.
pub fn git_out(root: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let at = real(root).ok()?;
    let mut up = at.ancestors();
    up.find(|d| d.join(".git").symlink_metadata().is_ok())?;
    let r = git(root).args(args).output().ok()?;
    r.status.success().then_some(r.stdout)
}

/// `git_out` as text.
pub fn git_text(root: &Path, args: &[&str]) -> Option<String> {
    Some(String::from_utf8_lossy(&git_out(root, args)?).into_owned())
}

/// Never read, in any mode: environment files, private keys and key stores, credential files.
static SECRET_NAME: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?ix)^(\.env(\..+)?|\.netrc|\.pgpass|\.npmrc|\.pypirc|credentials(\.json)?
        |.*\.(pem|key|p12|pfx|jks|keystore|kdbx|asc|gpg)
        |id_(rsa|dsa|ecdsa|ed25519)(\.pub)?|known_hosts|authorized_keys)$",
    )
    .expect("a regex")
});
static SAFE_ENV: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\.env\.(example|sample|template|dist)$").expect("a regex"));
const SECRET_DIR: [&str; 6] = [".git", ".ssh", ".gnupg", ".aws", ".docker", ".kube"];

/// `rel` (repo-relative, with `/`) is a file Brahma Code never reads. Case is ignored: macOS and
/// Windows disks treat `.GIT/config` as `.git/config`.
pub fn is_secret(rel: &str) -> bool {
    let low = rel.to_lowercase();
    let (dirs, name) = low.rsplit_once('/').unwrap_or(("", &low));
    dirs.split('/').any(|d| SECRET_DIR.contains(&d))
        || name == ".git"
        || (SECRET_NAME.is_match(name) && !SAFE_ENV.is_match(name))
}

/// The real path of what exists at `p`. Windows' `\\?\` form is undone: git, cmd and a test
/// command can't use it.
pub fn real(p: &Path) -> std::io::Result<PathBuf> {
    let full = p.canonicalize()?;
    #[cfg(windows)]
    if let Some(s) = full.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        return Ok(match s.strip_prefix(r"UNC\") {
            Some(share) => PathBuf::from(format!(r"\\{share}")),
            None => PathBuf::from(s),
        });
    }
    Ok(full)
}

/// `real` for a path whose end may not exist: the longest part that does is made real.
pub(crate) fn real_or_new(p: &Path) -> PathBuf {
    let mut rest = Vec::new();
    let mut at = p;
    loop {
        if let Ok(full) = real(at) {
            return rest.iter().rev().fold(full, |f, n| f.join(n));
        }
        let (Some(up), Some(name)) = (at.parent(), at.file_name()) else {
            return p.to_path_buf();
        };
        rest.push(name);
        at = up;
    }
}

/// Where `p` (absolute) really is, every link on the way followed, whether or not what it points
/// to exists: a new file must not be written through a dangling link either. Err: a link that
/// can't be followed, or too many; it is taken as a plain name there.
pub(crate) fn follow(p: &Path) -> Result<PathBuf, PathBuf> {
    fn parts(p: &Path) -> impl DoubleEndedIterator<Item = PathBuf> + '_ {
        p.components().map(|c| PathBuf::from(c.as_os_str()))
    }
    let mut at = PathBuf::new();
    let mut left: VecDeque<PathBuf> = parts(p).collect();
    let (mut links, mut whole) = (0, true);
    while let Some(part) = left.pop_front() {
        match part.components().next() {
            None | Some(Component::CurDir) => {}
            Some(Component::ParentDir) => {
                at.pop();
            }
            // an absolute link's target starts over
            Some(Component::RootDir | Component::Prefix(_)) => at.push(&part),
            Some(Component::Normal(_)) => {
                at.push(&part);
                if !at.symlink_metadata().is_ok_and(|m| m.is_symlink()) {
                    continue;
                }
                links += 1;
                let target = std::fs::read_link(&at).ok().filter(|_| links <= 40);
                let Some(target) = target else {
                    whole = false;
                    continue;
                };
                at.pop();
                for p in parts(&target).rev() {
                    left.push_front(p);
                }
            }
        }
    }
    let at = real_or_new(&at);
    match whole {
        true => Ok(at),
        false => Err(at),
    }
}

/// A path in the project: its real location, and that relative to the root with `/` ("" is the
/// root itself).
#[derive(Debug, Clone, PartialEq)]
pub struct Inside {
    pub full: PathBuf,
    pub rel: String,
}

/// `rel` in the project at `root`, or why it isn't. The real path counts: a link inside the root
/// to a file outside it is refused, and a link to another file inside it is judged as that file.
pub fn resolve(root: &Path, rel: &str) -> Result<Inside, String> {
    let rel = rel.trim();
    if rel.is_empty() || rel.contains('\0') {
        return Err("a path is needed".into());
    }
    let drive = rel.as_bytes().get(1) == Some(&b':') && rel.as_bytes()[0].is_ascii_alphabetic();
    if Path::new(rel).has_root() || rel.starts_with('~') || drive {
        return Err(format!("{rel}: use a path relative to the project root"));
    }
    // Windows reads `.git.`, `.git ` and `.git::$DATA` as `.git`
    let odd = |p: &str| p.contains(':') || (p.ends_with(['.', ' ']) && p != "." && p != "..");
    if cfg!(windows) && rel.split(['/', '\\']).any(odd) {
        return Err(format!("{rel}: not a file name"));
    }
    let root = real(root).map_err(|e| format!("{}: {e}", root.display()))?;
    let outside = || format!("{rel}: outside the project");
    let full = follow(&root.join(rel)).map_err(|_| outside())?;
    let inner = full.strip_prefix(&root).map_err(|_| outside())?;
    let parts: Option<Vec<&str>> = inner.iter().map(|p| p.to_str()).collect();
    let rel = parts.ok_or("a path must be text")?.join("/");
    Ok(Inside { full, rel })
}

/// `rel` (repo-relative, with `/`) matches `pattern`: `*` within a folder, `**` across folders,
/// `dir/` everything under dir, a pattern without a slash the file name anywhere (as in
/// .gitignore). Case is ignored, as a case-insensitive disk does.
pub fn globmatch(pattern: &str, rel: &str) -> bool {
    let pattern = pattern.trim();
    let mut p = pattern.trim_start_matches('/').to_string();
    if p.ends_with('/') {
        p += "**";
    }
    let anywhere = !pattern.trim_end_matches('/').contains('/');
    let mut re = String::from(if anywhere { "(?is)^(?:.*/)?" } else { "(?is)^" });
    let mut left = p.as_str();
    while let Some(c) = left.chars().next() {
        let (token, out) = if left.starts_with("**/") {
            ("**/", "(?:.*/)?".to_string())
        } else if left.starts_with("**") {
            ("**", ".*".to_string())
        } else {
            let out = match c {
                '*' => "[^/]*".to_string(),
                '?' => "[^/]".to_string(),
                c => regex::escape(c.encode_utf8(&mut [0; 4])),
            };
            (&left[..c.len_utf8()], out)
        };
        re += &out;
        left = &left[token.len()..];
    }
    Regex::new(&(re + "$")).is_ok_and(|r| r.is_match(rel))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs() {
        for (p, rel) in [
            ("*.py", "a/b/c.py"),
            ("src/**/*.ts", "src/x/y/z.ts"),
            ("src/**/*.ts", "src/z.ts"),
            (".github/", ".github/workflows/a.yml"),
            ("LICENSE*", "brahma/ee/LICENSE.md"),
            (".github/", ".GitHub/workflows/a.yml"),
            ("*.lock", "Cargo.LOCK"),
            ("a?c.(x)", "abc.(x)"),
        ] {
            assert!(globmatch(p, rel), "{p} {rel}");
        }
        for (p, rel) in [
            ("src/*.ts", "src/x/z.ts"),
            ("brahma/auth/", "brahma/authx.py"),
        ] {
            assert!(!globmatch(p, rel), "{p} {rel}");
        }
    }

    #[test]
    fn secret_files() {
        for p in [
            ".env",
            "config/.env.local",
            "keys/mesh.key",
            "id_ed25519",
            ".git/config",
            "a/.ssh/x",
            "certs/x.pem",
            ".GIT/config",
            "A/.SSH/x",
            ".ENV",
            "Keys/Mesh.KEY",
            "sub/.git",
        ] {
            assert!(is_secret(p), "{p}");
        }
        for p in [
            ".env.example",
            "src/env.py",
            "keyboard.py",
            ".github/x.yml",
            "",
        ] {
            assert!(!is_secret(p), "{p}");
        }
    }

    #[test]
    fn git_is_started_only_in_a_repository() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("a").join("b");
        std::fs::create_dir_all(&sub).unwrap();
        // this works anywhere, so None means git never ran
        let ran = || git_text(&sub, &["--version"]).is_some();
        assert!(!ran());
        // a worktree's .git is a file; git's own answer may still be a no
        std::fs::write(dir.path().join(".git"), "").unwrap();
        assert!(ran());
        assert_eq!(git_text(&sub, &["rev-parse", "--git-dir"]), None);
        assert_eq!(git_text(&sub.join("gone"), &["--version"]), None);
    }

    #[test]
    fn only_paths_inside_the_project() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("repo");
        std::fs::create_dir(&root).unwrap();
        let rel = |p: &str| resolve(&root, p).map(|r| r.rel);
        assert_eq!(rel("a/../b.txt"), Ok("b.txt".into()));
        assert_eq!(rel("./new/dir/x"), Ok("new/dir/x".into()));
        assert_eq!(rel("."), Ok(String::new()));
        for bad in ["../x", "/etc/passwd", "~/.ssh/id_rsa", "", "a\0b", "C:x"] {
            assert!(rel(bad).is_err(), "{bad}");
        }
        assert!(rel("../repo-2/x").unwrap_err().contains("outside"));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_judged_as_what_it_points_to() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("repo");
        std::fs::create_dir_all(root.join(".github")).unwrap();
        std::fs::write(root.join(".github/ci.yml"), "").unwrap();
        symlink("..", root.join("up")).unwrap();
        symlink(dir.path().join("not-yet"), root.join("dangling")).unwrap();
        symlink(".github/ci.yml", root.join("ci.yml")).unwrap();
        symlink(".git/hooks", root.join("hooks")).unwrap();
        symlink("loop", root.join("loop")).unwrap();
        let rel = |p: &str| resolve(&root, p).map(|r| r.rel);
        for bad in ["up/elsewhere", "dangling", "dangling/x", "loop"] {
            assert!(rel(bad).unwrap_err().contains("outside"), "{bad}");
        }
        assert_eq!(rel("ci.yml"), Ok(".github/ci.yml".into()));
        assert_eq!(
            rel("hooks/pre-commit"),
            Ok(".git/hooks/pre-commit".into()),
            "though .git/hooks isn't there"
        );
    }
}
