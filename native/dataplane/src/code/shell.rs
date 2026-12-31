// SPDX-License-Identifier: AGPL-3.0-only
//! What a shell command does, for Auto (docs/code.md, "Auto"): it only reads the project, it checks
//! the project's code with a usual tool, or nobody can tell (None), and the owner is asked.
//!
//! Every word counts. A command is known only when the shell would do nothing with the line but split
//! it into words, each program is in a table here, and each of its options is in the program's row.
//! So a new option, a variable, a substitution or a redirect to a file asks. The sandbox is behind
//! it: what is said to read runs with the project read-only (sandbox.rs `read`).

use super::paths::{git, is_secret, resolve, DIFF};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Does {
    /// it reads the project and changes nothing; `git`: it needs git's own files
    Read { git: bool },
    /// it builds or tests the project's code, as run_tests does
    Check,
}

/// What `line` does in the project at `root`, as `sh` reads it. None: it may do anything.
/// Windows' cmd reads its line another way, and has no sandbox behind it, so nothing is known there.
pub fn does(root: &Path, line: &str) -> Option<Does> {
    if cfg!(windows) {
        return None;
    }
    let commands = split(line)?;
    let (mut at, mut deep, mut uses_git, mut checks) = (String::new(), false, false, false);
    for (n, (words, then)) in commands.iter().enumerate() {
        let name = words[0].plain()?;
        let args = &words[1..];
        // elsewhere, a `cd` that fails would leave the rest in another folder than it says
        if n == 0 && name == "cd" && *then == Then::IfDone {
            let [to] = args else { return None };
            at = place(root, "", to.plain()?).filter(|to| root.join(to).is_dir())?;
            continue;
        }
        if name == "git" {
            reads_git(root, &at, args)?;
            uses_git = true;
        } else if check(root, &at, name, args) {
            checks = true;
        } else {
            deep |= reads(root, &at, name, args)?;
        }
    }
    match (checks, uses_git && deep) {
        (true, _) => Some(Does::Check),
        // it would read git's settings, which may hold a password
        (false, true) => None,
        (false, false) => Some(Does::Read { git: uses_git }),
    }
}

// -- words -------------------------------------------------------------------------------------------

/// A word of a command, its quotes taken off.
#[derive(Debug, Default, PartialEq)]
struct Word {
    text: String,
    /// the shell puts the names of files in its place
    glob: bool,
}

impl Word {
    fn plain(&self) -> Option<&str> {
        (!self.glob).then_some(&self.text)
    }
}

/// What comes after a command.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Then {
    /// `&&`
    IfDone,
    /// `;`, `|`, `||`, a new line, or the end
    Next,
}

/// The commands of a line. None: the shell would do more than split it into words.
fn split(line: &str) -> Option<Vec<(Vec<Word>, Then)>> {
    let (mut all, mut words, mut word) = (Vec::new(), Vec::new(), None::<Word>);
    let mut left = line.trim_matches([' ', '\t', '\n']);
    while let Some(c) = left.chars().next() {
        left = &left[c.len_utf8()..];
        match c {
            ' ' | '\t' => words.extend(word.take()),
            '\'' => {
                let (inside, rest) = left.split_once('\'')?;
                word.get_or_insert_with(Word::default).text += text(inside)?;
                left = rest;
            }
            '"' => left = quoted(left, &mut word.get_or_insert_with(Word::default).text)?,
            '\\' => {
                let next = left.chars().next().filter(|c| c.is_ascii_graphic())?;
                word.get_or_insert_with(Word::default).text.push(next);
                left = &left[1..];
            }
            ';' | '\n' | '|' | '&' => {
                let twice = left.strip_prefix(c).filter(|_| matches!(c, '|' | '&'));
                if c == '&' && twice.is_none() {
                    return None; // it would go on in the background
                }
                left = twice.unwrap_or(left);
                words.extend(word.take());
                if words.is_empty() {
                    return None;
                }
                let then = if c == '&' { Then::IfDone } else { Then::Next };
                all.push((std::mem::take(&mut words), then));
            }
            '>' => {
                // `2>` is one sign, and `a2>` is not
                match word.take() {
                    None => {}
                    Some(w) if matches!(w.text.as_str(), "1" | "2") => {}
                    Some(_) => return None,
                }
                let to = left.trim_start_matches([' ', '\t']);
                let to = ["/dev/null", "&1", "&2"]
                    .iter()
                    .find_map(|t| to.strip_prefix(t))?;
                if !(to.is_empty() || to.starts_with([' ', '\t', ';', '\n', '|', '&'])) {
                    return None;
                }
                left = to;
            }
            '*' | '?' | '[' | ']' => {
                let w = word.get_or_insert_with(Word::default);
                w.text.push(c);
                w.glob = true;
            }
            // `HEAD~2`; at the start of a word it is a home folder
            '~' => word.as_mut().filter(|w| !w.text.is_empty())?.text.push(c),
            c if c.is_ascii_alphanumeric() || "_-./,:=+@%^!".contains(c) => {
                word.get_or_insert_with(Word::default).text.push(c);
            }
            _ => return None,
        }
    }
    words.extend(word);
    if !words.is_empty() {
        all.push((words, Then::Next));
    }
    (!all.is_empty()).then_some(all)
}

fn text(s: &str) -> Option<&str> {
    (!s.contains(|c: char| c.is_control() && c != '\t')).then_some(s)
}

/// Take in what is between double quotes: what comes after them.
fn quoted<'a>(mut left: &'a str, out: &mut String) -> Option<&'a str> {
    loop {
        let c = left.chars().next()?;
        left = &left[c.len_utf8()..];
        match c {
            '"' => return Some(left),
            '`' => return None,
            '$' if !left.starts_with('"') => return None,
            '\\' => match left.chars().next()? {
                n @ ('$' | '`' | '"' | '\\') => {
                    out.push(n);
                    left = &left[1..];
                }
                _ => out.push(c),
            },
            c if c.is_control() && c != '\t' => return None,
            c => out.push(c),
        }
    }
}

// -- paths -------------------------------------------------------------------------------------------

/// Where `path` is in the project, seen from its folder `at`; None: outside it, or a secret file.
fn place(root: &Path, at: &str, path: &str) -> Option<String> {
    let inner = Path::new(path).strip_prefix(root).ok();
    let path = match inner {
        Some(p) if p.as_os_str().is_empty() => ".".into(),
        Some(p) => p.to_str()?.into(),
        None if path.starts_with(['/', '~']) => return None,
        None if at.is_empty() => path.to_string(),
        None => format!("{at}/{path}"),
    };
    let rel = resolve(root, &path).ok()?.rel;
    (!is_secret(&rel)).then_some(rel)
}

/// The names the shell puts in place of `word` are files in the project, and none is an option.
fn names(root: &Path, at: &str, word: &str) -> bool {
    let (dir, last) = word.rsplit_once('/').unwrap_or((".", word));
    // `.*` may stand for `..`
    if dir.contains(['*', '?', '['])
        || word.starts_with('/')
        || last.starts_with('.')
        || last.is_empty()
    {
        return false;
    }
    let Some(dir) = place(root, at, dir) else {
        return false;
    };
    let Ok(files) = std::fs::read_dir(root.join(dir)) else {
        return false;
    };
    files.flatten().all(|f| {
        let link = f.file_type().map_or(true, |t| t.is_symlink());
        !link && !f.file_name().to_string_lossy().starts_with('-')
    })
}

/// The words are paths in the project, or could be: what is no path is a name no file has.
fn all_inside<'a>(root: &Path, at: &str, words: impl IntoIterator<Item = &'a Word>) -> bool {
    words.into_iter().all(|w| match w.glob {
        true => names(root, at, &w.text),
        false => matches!(w.text.as_str(), "" | "/dev/null") || place(root, at, &w.text).is_some(),
    })
}

// -- programs ----------------------------------------------------------------------------------------

/// What a program's words are, but for its options.
#[derive(Clone, Copy, PartialEq)]
enum Rest {
    Files,
    /// at most one: a second is the file it writes
    One,
    /// a pattern, then files
    Pattern,
    Text,
    None,
}

/// A program, its options of one letter, those that take a value, its long options, and what its
/// other words are.
type Row = (&'static str, &'static str, &'static str, &'static str, Rest);

const READS: &[Row] = &[
    ("basename", "a", "s", "", Rest::Text),
    ("cat", "AbeEnstTuv", "", "", Rest::Files),
    ("cmp", "ls", "", "", Rest::Files),
    ("column", "t", "s", "", Rest::Files),
    ("comm", "123", "", "", Rest::Files),
    (
        "cut",
        "s",
        "bcdf",
        "--complement --delimiter --fields",
        Rest::Files,
    ),
    ("df", "hk", "", "", Rest::Files),
    (
        "diff",
        "BENbiqruwy",
        "UC",
        "--brief --color --recursive --side-by-side --unified",
        Rest::Files,
    ),
    ("dirname", "", "", "", Rest::Text),
    ("du", "achkmsb", "d", "--max-depth", Rest::Files),
    ("egrep", GREP.0, GREP.1, GREP.2, Rest::Pattern),
    ("fgrep", GREP.0, GREP.1, GREP.2, Rest::Pattern),
    ("file", "biI", "", "--mime-type", Rest::Files),
    ("grep", GREP.0, GREP.1, GREP.2, Rest::Pattern),
    ("head", "qv", "cn", "--bytes --lines", Rest::Files),
    ("hexdump", "Cv", "ns", "", Rest::Files),
    (
        "jq",
        "CMSacejnrs",
        "",
        "--compact-output --raw-output --slurp",
        Rest::Pattern,
    ),
    (
        "ls",
        "1ABCFGRSTUabcdfghiklmnopqrstuvwx",
        "",
        "--all --almost-all --color --group-directories-first --human-readable",
        Rest::Files,
    ),
    ("md5sum", "", "", "", Rest::Files),
    ("nl", "p", "bnsvw", "", Rest::Files),
    ("pwd", "LP", "", "", Rest::None),
    ("readlink", "efn", "", "", Rest::Files),
    ("realpath", "", "", "", Rest::Files),
    ("rev", "", "", "", Rest::Files),
    (
        "rg",
        "FHINPSchilnosvwx",
        "ABCTegmt",
        "--color --count --files-with-matches --fixed-strings --glob --heading \
     --ignore-case --line-number --max-count --no-heading --type \
     --word-regexp",
        Rest::Pattern,
    ),
    ("sha256sum", "", "", "", Rest::Files),
    ("shasum", "", "a", "", Rest::Files),
    (
        "sort",
        "MRVbdfghinrsuz",
        "kt",
        "--human-numeric-sort --key --numeric-sort --reverse --unique",
        Rest::Files,
    ),
    ("stat", "Lsx", "cft", "--format --printf", Rest::Files),
    ("tac", "", "", "", Rest::Files),
    ("tail", "qrv", "cn", "--bytes --lines", Rest::Files),
    ("tr", "Ccds", "", "", Rest::Text),
    (
        "tree",
        "CDFadfghinprstu",
        "ILP",
        "--dirsfirst --gitignore --noreport",
        Rest::Files,
    ),
    ("true", "", "", "", Rest::None),
    ("type", "", "", "", Rest::Text),
    ("uname", "amnoprsv", "", "", Rest::None),
    (
        "uniq",
        "cdiuz",
        "fsw",
        "--count --repeated --unique",
        Rest::One,
    ),
    ("wc", "Lclmw", "", "--bytes --lines --words", Rest::Files),
    ("which", "a", "", "", Rest::Text),
    ("whoami", "", "", "", Rest::None),
];

/// No `-f` (patterns from a file) and no `-R` (it follows links out of the project).
const GREP: (&str, &str, &str) = (
    "EFGHILPachilnoqrsvwxz",
    "ABCem",
    "--after-context --before-context --binary-files --color --context \
     --count --exclude --exclude-dir --extended-regexp --files-with-matches \
     --files-without-match --fixed-strings --ignore-case --include \
     --invert-match --line-number --max-count --no-filename --only-matching \
     --perl-regexp --recursive --with-filename --word-regexp",
);

/// What `find` may be told: nothing that runs a program, deletes, writes or follows links.
const FIND: &str = "-a -and -empty -iname -ipath -iregex -ls -maxdepth -mindepth -mmin \
     -mtime -name -newer -not -o -or -path -print -print0 -prune -regex -size \
     -type";

const LOG: &str = "--abbrev-commit --all --author --cached --color --date --decorate \
     --diff-filter --first-parent --follow --format --graph --grep \
     --ignore-all-space --max-count --merges --name-only --name-status \
     --no-color --no-decorate --no-merges --no-patch --numstat --oneline \
     --pretty --reverse --shortstat --since --staged --stat --until";
/// git's commands, with the same columns. What lists branches, tags or stashes makes one when it is
/// given a name.
const GIT: &[Row] = &[
    ("blame", "bcelstw", "", "--date", Rest::Files),
    (
        "branch",
        "arv",
        "",
        "--all --list --remotes --show-current --verbose",
        Rest::None,
    ),
    (
        "describe",
        "",
        "",
        "--abbrev --all --always --dirty --tags",
        Rest::Files,
    ),
    ("diff", "bsw", "U", LOG, Rest::Files),
    ("log", "", "n", LOG, Rest::Files),
    (
        "ls-files",
        "cdmo",
        "",
        "--cached --exclude-standard --modified --others",
        Rest::Files,
    ),
    ("merge-base", "", "", "--is-ancestor", Rest::Files),
    (
        "rev-list",
        "",
        "n",
        "--all --count --max-count",
        Rest::Files,
    ),
    (
        "rev-parse",
        "",
        "",
        "--abbrev-ref --git-dir --short --show-prefix --show-toplevel --verify",
        Rest::Files,
    ),
    ("shortlog", "ens", "", "--all --no-merges", Rest::Files),
    ("show", "bsw", "U", LOG, Rest::Files),
    (
        "status",
        "bsu",
        "",
        "--branch --ignored --porcelain --short",
        Rest::Files,
    ),
    ("tag", "l", "n", "--list", Rest::None),
];

const CARGO: (&str, &str, &str) = (
    "qv",
    "pFj",
    "--all --all-features --all-targets --benches --bin --bins --doc \
     --examples --exclude --features --lib --locked --message-format \
     --no-deps --no-default-features --no-fail-fast --no-run --offline \
     --package --quiet --release --test --tests --workspace --exact --ignored \
     --include-ignored --nocapture --test-threads",
);
const PYTEST: (&str, &str, &str) = (
    "lqsvx",
    "kmnr",
    "--co --collect-only --durations --exitfirst --failed-first --ff \
     --last-failed --lf --maxfail --no-header --no-summary --tb --verbose",
);
/// Tools that build or test the code, by the words they start with. They run what the project says,
/// as run_tests does. None is told to change a file, or where to write.
const CHECKS: &[Row] = &[
    ("black --check", "q", "", "--diff --quiet", Rest::Files),
    ("cargo build", CARGO.0, CARGO.1, CARGO.2, Rest::Files),
    ("cargo check", CARGO.0, CARGO.1, CARGO.2, Rest::Files),
    ("cargo clippy", "qv", "pFjADW", CARGO.2, Rest::Files),
    ("cargo fmt --all --check", "", "", "", Rest::None),
    ("cargo fmt --check", "", "", "--all", Rest::None),
    ("cargo test", CARGO.0, CARGO.1, CARGO.2, Rest::Files),
    (
        "go test",
        "v",
        "",
        "-count -race -run -short -timeout -v",
        Rest::Files,
    ),
    ("go vet", "v", "", "", Rest::Files),
    ("mypy", "", "p", "--strict", Rest::Files),
    ("npm run lint", "s", "", "", Rest::None),
    ("npm run test", "s", "", "", Rest::None),
    ("npm run typecheck", "s", "", "", Rest::None),
    ("npm test", "s", "", "", Rest::None),
    (
        "npx tsc --noEmit",
        "",
        "p",
        "--pretty --strict",
        Rest::Files,
    ),
    ("pnpm test", "s", "", "", Rest::None),
    ("pytest", PYTEST.0, PYTEST.1, PYTEST.2, Rest::Files),
    (
        "python -m pytest",
        PYTEST.0,
        PYTEST.1,
        PYTEST.2,
        Rest::Files,
    ),
    ("python -m unittest", "bcfqv", "k", "", Rest::Files),
    (
        "python3 -m pytest",
        PYTEST.0,
        PYTEST.1,
        PYTEST.2,
        Rest::Files,
    ),
    ("python3 -m unittest", "bcfqv", "k", "", Rest::Files),
    (
        "ruff check",
        "q",
        "",
        "--no-fix --output-format --select",
        Rest::Files,
    ),
    ("ruff format --check", "q", "", "--diff", Rest::Files),
    ("tsc --noEmit", "", "p", "--pretty --strict", Rest::Files),
    ("yarn test", "s", "", "", Rest::None),
];

fn is_option(w: &Word) -> bool {
    w.text.starts_with('-') && w.text != "-" && w.text != "--"
}

impl Word {
    /// The option is in the row: `-abc`, `-n5`, `--long`, `--long=value` or, as Go has it, `-long`.
    fn known(&self, (_, flags, valued, long, _): &Row) -> bool {
        let name = self.text.split_once('=').map_or(&*self.text, |t| t.0);
        if long.split(' ').any(|l| l == name) {
            return true;
        }
        for c in self.text[1..].chars() {
            if valued.contains(c) {
                return true;
            }
            if !(flags.contains(c) || c.is_ascii_digit()) {
                return false;
            }
        }
        true
    }

    fn has(&self, letter: char, long: &str) -> bool {
        self.text == long || !self.text.starts_with("--") && self.text.contains(letter)
    }
}

/// `args` are options of the row, and other words it takes.
fn fits(root: &Path, at: &str, row: &Row, args: &[Word]) -> bool {
    let (options, rest): (Vec<&Word>, Vec<&Word>) = args.iter().partition(|w| is_option(w));
    // `--include=*.rs`: the shell looks for files of that name, options themselves
    let known = |w: &&Word| w.known(row) && (!w.glob || names(root, at, &w.text));
    if !options.iter().all(known) {
        return false;
    }
    let files = |some: &[&Word]| all_inside(root, at, some.iter().copied());
    match row.4 {
        Rest::Files => files(&rest),
        Rest::One => rest.len() <= 1 && files(&rest),
        Rest::Pattern
            if options
                .iter()
                .any(|o| row.2.contains('e') && o.has('e', "")) =>
        {
            files(&rest)
        }
        // a pattern without quotes that names files gives them all
        Rest::Pattern => {
            let own = rest.first().map_or(0, |w| usize::from(!w.glob));
            files(&rest[own..])
        }
        Rest::Text => rest.iter().all(|w| !w.glob),
        Rest::None => rest.is_empty(),
    }
}

/// Whether the program only reads, with these words: true when it goes through whole folders.
fn reads(root: &Path, at: &str, name: &str, args: &[Word]) -> Option<bool> {
    let yes = match name {
        "find" => {
            let known = |w: &Word| FIND.split(' ').any(|f| f == w.text) && !w.glob;
            let (options, rest): (Vec<&Word>, Vec<&Word>) = args.iter().partition(|w| is_option(w));
            options.into_iter().all(known) && all_inside(root, at, rest)
        }
        // lines by number: its other commands write files and run programs
        "sed" => match args {
            [n, lines, files @ ..] if n.text == "-n" => {
                let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
                let part = |p: &str| {
                    let range = p.trim().strip_suffix('p').unwrap_or("");
                    let (from, to) = range.split_once(',').unwrap_or((range, "1"));
                    number(from) && (number(to) || to == "$")
                };
                lines.text.split(';').all(part)
                    && !files.iter().any(is_option)
                    && all_inside(root, at, files)
            }
            _ => false,
        },
        "command" => matches!(args, [v, name] if v.text == "-v" && !is_option(name) && !name.glob),
        "echo" | "printf" => args.iter().all(|w| !w.glob),
        "date" => args
            .iter()
            .all(|w| w.text == "-u" || w.text.starts_with('+') && !w.glob),
        _ => fits(root, at, READS.iter().find(|r| r.0 == name)?, args),
    };
    let deep = matches!(name, "grep" | "egrep" | "fgrep" | "diff");
    let deep = deep
        && args
            .iter()
            .any(|w| is_option(w) && w.has('r', "--recursive"));
    yes.then_some(deep)
}

/// Whether a git command only reads, and shows no secret file from an earlier commit.
fn reads_git(root: &Path, at: &str, args: &[Word]) -> Option<()> {
    let args = match args {
        [first, rest @ ..] if first.text == "--no-pager" => rest,
        all => all,
    };
    let (name, args) = args.split_first()?;
    let name = name.plain()?;
    if matches!((name, args), ("stash" | "worktree", [w]) if w.text == "list") {
        return Some(());
    }
    let row = GIT.iter().find(|r| r.0 == name)?;
    if !fits(root, at, row, args) {
        return None;
    }
    const NAMES: [&str; 7] = [
        "--name-only",
        "--name-status",
        "--no-patch",
        "--numstat",
        "--shortstat",
        "--stat",
        "-s",
    ];
    let listed = args.iter().any(|w| NAMES.contains(&&*w.text));
    if !matches!(name, "diff" | "show") || listed && !args.iter().any(|w| w.text.starts_with("-U"))
    {
        return Some(());
    }
    // `HEAD:path` is that file's text, and any other word may stand for a change
    let words = args
        .iter()
        .filter(|w| !is_option(w) || matches!(&*w.text, "--cached" | "--staged"));
    let (files, changes): (Vec<&str>, Vec<&str>) =
        words.map(|w| &*w.text).partition(|w| w.contains(':'));
    let shown = |w: &&str| {
        let (commit, path) = w.split_once(':').unwrap_or_default();
        let plain = |c: char| c.is_ascii_alphanumeric() || "_-./~^".contains(c);
        !commit.is_empty() && commit.chars().all(plain) && !is_secret(path)
    };
    if !files.iter().all(shown) {
        return None;
    }
    if changes.is_empty() && !files.is_empty() {
        return Some(());
    }
    // which files are in the change?
    let mut cmd = git(&root.join(at));
    cmd.args([name, DIFF[0], DIFF[1], "--no-renames", "--name-only", "-z"]);
    if name == "show" {
        cmd.arg("--format=");
    }
    let r = cmd
        .args(changes)
        .output()
        .ok()
        .filter(|r| r.status.success())?;
    let files = String::from_utf8_lossy(&r.stdout);
    (!files.split(['\0', '\n']).any(is_secret)).then_some(())
}

fn check(root: &Path, at: &str, name: &str, args: &[Word]) -> bool {
    CHECKS.iter().any(|row| {
        let mut start = row.0.split(' ');
        let own = start.clone().count() - 1;
        start.next() == Some(name)
            && args.len() >= own
            && start.zip(args).all(|(s, w)| w.text == s)
            && fits(root, at, row, &args[own..])
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    const READ: Option<Does> = Some(Does::Read { git: false });
    const GIT_READ: Option<Does> = Some(Does::Read { git: true });

    /// A project with a commit, a secret file in a second one, and a link out of it.
    fn project() -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let root = super::super::paths::real(dir.path()).unwrap();
        for d in ["src/deep", "links", "odd"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        for f in ["README.md", "src/a.rs", "src/deep/b.rs", "odd/-o", "odd/x"] {
            std::fs::write(root.join(f), "x\n").unwrap();
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink("/etc", root.join("links/out")).unwrap();
        let run = |args: &[&str]| {
            let who = ["-c", "user.name=t", "-c", "user.email=t@t"];
            assert!(git(&root).args(who).args(args).status().unwrap().success());
        };
        run(&["init", "-q"]);
        run(&["add", "README.md", "src"]);
        run(&["commit", "-q", "-m", "one"]);
        std::fs::write(root.join(".env"), "TOKEN=1\n").unwrap();
        run(&["add", "-f", ".env"]);
        run(&["commit", "-q", "-m", "two"]);
        run(&["rm", "-q", "--cached", ".env"]);
        run(&["commit", "-q", "-m", "three"]);
        std::fs::write(root.join("README.md"), "y\n").unwrap();
        run(&["commit", "-q", "-a", "-m", "four"]);
        (dir, root)
    }

    #[test]
    fn what_reads_is_known() {
        let (_dir, root) = project();
        for line in [
            "ls",
            "ls -la src",
            "pwd && ls -R src | head -50",
            "cat README.md src/a.rs",
            "cat src/*.rs | wc -l",
            "grep -rn 'fn main' src --include=*.rs",
            "grep -rnE \"foo|bar$\" . 2>/dev/null | head -20",
            "grep -n /etc/passwd src/a.rs",
            "rg -n 'a > b' src",
            "find . -name '*.rs' -not -path './target/*' -type f | sort",
            "find src \\( -name a -o -name b \\) -print",
            "sed -n '1,20p' src/a.rs",
            "sed -n '5p;9,$p' src/a.rs",
            "cd src && cat a.rs ../README.md",
            "echo '--- $HOME ---'; tail -n +2 README.md",
            "head -20 README.md || true",
            "uniq -c README.md 2>&1",
            "command -v cargo",
            "date +%F",
            "jq -r '.a' src/a.rs",
        ] {
            assert_eq!(does(&root, line), READ, "{line}");
        }
        let whole = format!("cd {} && cat {0}/README.md", root.display());
        assert_eq!(does(&root, &whole), READ);
        for line in [
            "git status --short",
            "git --no-pager log --oneline -5",
            "git log --stat -n 3 -- src | cat",
            "git diff",
            "git diff HEAD~1 -- README.md",
            "git show HEAD",
            "git show --stat HEAD~2",
            "git show HEAD:src/a.rs | head -5",
            "git branch -a && git tag",
            "git stash list",
        ] {
            assert_eq!(does(&root, line), GIT_READ, "{line}");
        }
    }

    #[test]
    fn checks_are_known() {
        let (_dir, root) = project();
        for line in [
            "cargo test",
            "cd src && cargo check --all-targets 2>&1 | tail -30",
            "cargo clippy --workspace -- -D warnings",
            "cargo test policy -- --nocapture",
            "cargo fmt --all --check",
            "python3 -m pytest -q tests/test_a.py -k name",
            "pytest -x --tb=short",
            "npm test",
            "npx tsc --noEmit -p .",
            "go test ./... -run TestX -count=1",
            "ruff check .",
        ] {
            assert_eq!(does(&root, line), Some(Does::Check), "{line}");
        }
    }

    #[test]
    fn anything_else_asks() {
        let (_dir, root) = project();
        let mut wrong = vec![];
        for line in [
            "",
            ";",
            "ls ;; ls",
            // other programs, and known ones with something hidden behind them
            "rm -rf src",
            "ls; rm README.md",
            "ls\nrm README.md",
            "ls & rm README.md",
            "ls |& tee x",
            "true && mv README.md x",
            "\\rm README.md",
            "'rm' README.md",
            "r\"m\" README.md",
            "command rm README.md",
            "env rm README.md",
            "sudo ls",
            "FOO=1 ls",
            "sh -c ls",
            "eval ls",
            ". ./x",
            "./ls",
            "/bin/ls",
            "find . | xargs rm",
            "awk 'BEGIN{system(\"rm x\")}'",
            "python3 -c 'print(1)'",
            "tee README.md",
            "make",
            "l* README.md",
            // the shell's own ways to do more
            "echo $(rm README.md)",
            "echo `rm README.md`",
            "echo \"$(rm README.md)\"",
            "echo \"`rm README.md`\"",
            "cat <(rm README.md)",
            "cat $HOME/x",
            "cat \"$HOME\"",
            "cat ${X}",
            "cat {a,b}",
            "(rm README.md)",
            "{ rm README.md; }",
            "! rm README.md",
            "if true; then rm README.md; fi",
            "ls # rm",
            "ls 'a",
            "ls \"a",
            "ls \\",
            "ls \u{a0}x",
            "ls\r",
            "ls 'a\nb'",
            // writes
            "echo x > README.md",
            "echo x >> README.md",
            "echo x >README.md",
            "ls 2>err",
            "ls &> README.md",
            "ls >& README.md",
            "ls >/dev/nullx",
            "ls >/dev/null/../../x",
            "cat < README.md",
            "sort -o README.md src/a.rs",
            "sort -uoREADME.md src/a.rs",
            "sort --output=README.md src/a.rs",
            "sort --out=README.md src/a.rs",
            "sort --compress-program=./x src/a.rs",
            "uniq src/a.rs README.md",
            "tree -o README.md",
            "sed -i s/a/b/ README.md",
            "sed 's/a/b/w README.md' src/a.rs",
            "sed -n '1e rm README.md' src/a.rs",
            "sed -n 1p -i README.md",
            "find . -delete",
            "find . -name x -exec rm {} +",
            "find . -fprint README.md",
            "find -L . -name x",
            "date -s 2020-01-01",
            "date 01010000",
            "tail -f README.md",
            "file -C -m README.md",
            // out of the project, and secrets
            "cat /etc/passwd",
            "cat ../x",
            "cat src/../../x",
            "cat ~/x",
            "ls ~",
            "cd .. && ls",
            "cd nowhere; cat ../x",
            "cd nowhere && ls",
            "cd src; cat ../../x",
            "ls | cd src && cat ../x",
            "grep -e x /etc/passwd",
            "grep -f /etc/passwd README.md",
            "grep -R x .",
            "grep x -r /etc",
            "rg --pre ./x a",
            "rg --hidden x",
            "cat links/out/passwd",
            "cat .env",
            "cat .git/config",
            "cat .*",
            "grep -r x .g*",
            "ls links/*",
            "sort odd/*",
            "cat */x",
            "git status && grep -r x .",
            // git
            "git",
            "git commit -am x",
            "git checkout .",
            "git reset --hard",
            "git clean -fd",
            "git stash",
            "git stash drop",
            "git branch new",
            "git branch -D main",
            "git tag v1",
            "git -c alias.x='!rm README.md' x",
            "git -C .. status",
            "git --exec-path=. status",
            "git log --output=README.md",
            "git diff --output README.md",
            "git diff --ext-diff",
            "git diff --no-index /etc/passwd README.md",
            "git log -p",
            "git grep x",
            "git show HEAD:.env",
            "git show HEAD~2:./.env",
            "git show HEAD~2",
            "git show --stat -U3 HEAD~2",
            "git show ':/two'",
            "git diff HEAD~3 HEAD~2",
            // tools told to change files, or run another program
            "cargo fmt",
            "cargo fmt --all",
            "cargo run",
            "cargo clippy --fix",
            "cargo test --target-dir src",
            "cargo test --config x",
            "cargo test; rm README.md",
            "cargo test > README.md",
            "pytest --basetemp=src",
            "pytest -p evil",
            "pytest /etc",
            "npm run deploy",
            "npm test -- --x",
            "npx tsc",
            "npx evil",
            "tsc --noEmit --outDir src",
            "go test -exec ./x ./...",
            "go test -o README.md",
            "ruff check --fix",
            "black .",
        ] {
            let got = does(&root, line);
            wrong.extend(got.map(|got| format!("{line}: {got:?}")));
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
