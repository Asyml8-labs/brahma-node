// SPDX-License-Identifier: AGPL-3.0-only
//! The models the app handles itself: the starter it may carry (copied into the data directory on
//! first launch, so the first chat needs no download) and the bot model it fetches in the background
//! where the node would load it (docs/bot.md). Also what the app reads of this machine to decide that.

use std::{
    fs,
    path::{Path, PathBuf},
};

/// A catalog model: the preset `brahma models add` takes (it downloads the converted model from the
/// Brahma model library, brahma/library.py), its folder under BRAHMA_HOME/models, and the node's RAM
/// estimate for it (brahma/cli.py PRESETS; models_api.switch refuses it past RAM_SHARE of this
/// machine's memory).
pub struct Model {
    pub key: &'static str,
    pub dir: &'static str,
    pub name: &'static str,
    pub ram_gb: f64,
    /// The library download, for the disk check.
    pub download_gb: f64,
    /// The library serves it now (brahma/library.py HOSTED).
    pub hosted: bool,
}

/// The model a first launch sets up, from the app when the build carries it
/// (desktop/runtime/build_runtime.py --starter), else downloaded.
pub const STARTER: Model = Model {
    key: "minicpm5-15b",
    dir: "minicpm5-15b-a2.5b",
    name: "MiniCPM5 15B",
    ram_gb: 12.0,
    download_gb: 10.5,
    hosted: true,
};

/// The starter where STARTER would run past the memory (under about 14.2 GB, so a 16 GB machine gets
/// STARTER), as brahma/cli.py default_model picks it.
pub const SMALL_STARTER: Model = Model {
    key: "marco-nano",
    dir: "marco-nano-8b",
    name: "Marco-Nano 8B",
    ram_gb: 10.0,
    download_gb: 8.9,
    hosted: true,
};

/// The model for machines that can hold it, which also drives the bot (docs/bot.md): fetched in the
/// background where it fits. ram_gb is its peak on a 48 GB M4 Pro (brahma/cli.py), so that rules out
/// 32 and 36 GB machines.
pub const BOT: Model = Model {
    key: "qwen4-35b",
    dir: "qwen4-35b-a3b",
    name: "Qwen4 35B-A3B",
    ram_gb: 37.0,
    download_gb: 39.0,
    hosted: true,
};

const RAM_SHARE: f64 = 0.85; // brahma/models_api.py

/// The starter for a machine with this much memory (0 where unknown: the small one).
pub fn starter(ram_gb: f64) -> &'static Model {
    if STARTER.ram_gb <= ram_gb * RAM_SHARE {
        &STARTER
    } else {
        &SMALL_STARTER
    }
}

/// Whether a node's model folder is one of the starters'.
pub fn is_starter(dir: &Path) -> bool {
    [&STARTER, &SMALL_STARTER].iter().any(|m| dir.ends_with(m.dir))
}

/// The starter `m`, if the build carries it: `runtime/models/<dir>` with its arch.json.
pub fn bundled_starter(runtime_dir: Option<&Path>, m: &Model) -> Option<PathBuf> {
    let d = runtime_dir?.join("models").join(m.dir);
    d.join("arch.json").is_file().then_some(d)
}

pub fn installed(home: &Path, m: &Model) -> bool {
    home.join("models").join(m.dir).join("arch.json").is_file()
}

/// The node's config.json names a starter as its model: not one the user picked since (`brahma
/// models use`, the chat's model picker and `brahma init --model` all rewrite model_dir).
pub fn on_starter(home: &Path) -> bool {
    fs::read_to_string(home.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|c| c.get("model_dir")?.as_str().map(|d| is_starter(Path::new(d))))
        .unwrap_or(false)
}

/// Copy a model folder (APFS clones the files, so this is instant there). A partial copy is
/// removed, so the next launch starts over instead of finding half a model. A model already at `to`
/// is replaced only once the copy is whole, and survives a failed swap (see swap_in).
pub fn copy_model(from: &Path, to: &Path) -> std::io::Result<()> {
    let (tmp, old) = (beside(to, "part"), beside(to, "old"));
    if !exists(to) && exists(&old) {
        // A swap cut off between its two renames: the model comes back first. If it can't, stop
        // here: swap_in clears `<to>.old`, which is then the only copy. A stale .part is harmless
        // (never read as a model, and the next copy deletes it first).
        fs::rename(&old, to)?;
    }
    let _ = fs::remove_dir_all(&tmp);
    copy_dir(from, &tmp).inspect_err(|_| {
        let _ = fs::remove_dir_all(&tmp);
    })?;
    swap_in(&tmp, to, |a, b| fs::rename(a, b))
}

/// Put the whole copy `new` at `to`: the folder already there moves aside to `<to>.old`, `new` is
/// renamed in, then the old one is deleted. If `new` can't be renamed in (permissions, an antivirus
/// lock), the old folder goes back, so a failed replace never leaves no model at all.
fn swap_in(new: &Path, to: &Path, rename: impl Fn(&Path, &Path) -> std::io::Result<()>) -> std::io::Result<()> {
    let old = beside(to, "old");
    let _ = fs::remove_dir_all(&old);
    let had = exists(to);
    if had {
        rename(to, &old).inspect_err(|_| {
            let _ = fs::remove_dir_all(new);
        })?;
    }
    if let Err(e) = rename(new, to) {
        if had {
            rename(&old, to)?;
        }
        let _ = fs::remove_dir_all(new);
        return Err(e);
    }
    if had {
        let _ = fs::remove_dir_all(&old);
    }
    Ok(())
}

/// `<to>.<tag>` next to `to` (appended, so a model folder named like `llama-3.1` keeps its dot).
fn beside(to: &Path, tag: &str) -> PathBuf {
    let mut name = to.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{tag}"));
    to.with_file_name(name)
}

/// Something is at `p` (a link counts, even a broken one: it still has to move aside).
fn exists(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok()
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for e in fs::read_dir(from)? {
        let e = e?;
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if e.file_type()?.is_dir() {
            copy_dir(&src, &dst)?;
        } else {
            fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

/// Bytes a library download of the model in `dir` has on disk so far: everything under BRAHMA_HOME/models/<dir>.part,
/// where `brahma models add` assembles the model before renaming it into place (brahma/library.py),
/// finished files and partial ones alike.
pub fn part_bytes(home: &Path, dir: &str) -> u64 {
    fn walk(p: &Path) -> u64 {
        fs::read_dir(p)
            .map(|d| {
                d.flatten()
                    .map(|e| match e.file_type() {
                        Ok(t) if t.is_dir() => walk(&e.path()),
                        Ok(t) if t.is_file() => e.metadata().map(|m| m.len()).unwrap_or(0),
                        _ => 0,
                    })
                    .sum()
            })
            .unwrap_or(0)
    }
    walk(&home.join("models").join(format!("{dir}.part")))
}

/// This machine's memory in GiB, as brahma/profiler.py counts it (0 where unknown: then nothing big
/// is fetched).
pub fn ram_gb() -> f64 {
    #[cfg(target_os = "macos")]
    {
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = std::ffi::CString::new("hw.memsize").unwrap();
        // SAFETY: sysctlbyname writes at most `len` bytes into `v`.
        let ok = unsafe {
            libc::sysctlbyname(name.as_ptr(), &mut v as *mut u64 as *mut _, &mut len, std::ptr::null_mut(), 0)
        };
        if ok == 0 {
            return v as f64 / (1u64 << 30) as f64;
        }
    }
    #[cfg(target_os = "linux")]
    if let Some(kb) = fs::read_to_string("/proc/meminfo").ok().and_then(|t| {
        t.lines()
            .find(|l| l.starts_with("MemTotal:"))
            .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
    }) {
        return kb / (1u64 << 20) as f64;
    }
    #[cfg(windows)]
    {
        let mut m = win::MemoryStatusEx { length: std::mem::size_of::<win::MemoryStatusEx>() as u32, ..Default::default() };
        // SAFETY: GlobalMemoryStatusEx fills the struct, whose length field says how big it is.
        if unsafe { win::GlobalMemoryStatusEx(&mut m) } != 0 {
            return m.total_phys as f64 / (1u64 << 30) as f64;
        }
    }
    0.0
}

/// Free space in GiB on the volume that holds `p` (0 where unknown).
pub fn free_gb(p: &Path) -> f64 {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(p.as_os_str().as_bytes()).unwrap_or_default();
        // SAFETY: statvfs fills the zeroed struct.
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut st) } == 0 {
            return st.f_bavail as f64 * st.f_frsize as f64 / (1u64 << 30) as f64;
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = p.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut free: u64 = 0;
        // SAFETY: a NUL-terminated path; the call writes only the one count asked for (the others are null).
        if unsafe { win::GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) } != 0 {
            return free as f64 / (1u64 << 30) as f64;
        }
    }
    let _ = p;
    0.0
}

/// The two kernel32 calls ram_gb and free_gb make on Windows, as brahma/osplat.py (win_memory) makes them.
#[cfg(windows)]
mod win {
    /// MEMORYSTATUSEX.
    #[repr(C)]
    #[derive(Default)]
    pub struct MemoryStatusEx {
        pub length: u32,
        pub memory_load: u32,
        pub total_phys: u64,
        pub avail_phys: u64,
        pub total_page_file: u64,
        pub avail_page_file: u64,
        pub total_virtual: u64,
        pub avail_virtual: u64,
        pub avail_extended_virtual: u64,
    }
    const _: () = assert!(std::mem::size_of::<MemoryStatusEx>() == 64, "MEMORYSTATUSEX is 64 bytes");

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        /// Free bytes available to the caller (quotas count), the volume's size and its free bytes.
        pub fn GetDiskFreeSpaceExW(directory: *const u16, free_to_caller: *mut u64, total: *mut u64,
                                   total_free: *mut u64) -> i32;
    }
}

/// Whether the node would load `m` here (its RAM rule) and the disk can take the library download (the
/// converted model, with a tenth to spare, as brahma/models_api.py counts it).
pub fn fits(m: &Model, ram_gb: f64, free_gb: f64) -> bool {
    m.ram_gb <= ram_gb * RAM_SHARE && free_gb >= m.download_gb * 1.1 + 10.0
}

/// install.sh's login service for this data directory (`brahma service install`: a LaunchAgent on
/// macOS, a systemd user unit on Linux, brahma/cli.py), if it is installed. (install.ps1's Task
/// Scheduler task is found by its running dashboard instead.)
pub fn service_for_home(home: &Path, user_home: &Path) -> Option<PathBuf> {
    let h = home.to_string_lossy();
    let (file, mark) = if cfg!(target_os = "macos") {
        ("Library/LaunchAgents/ai.brahma.node.plist", format!("<string>{h}</string>"))
    } else if cfg!(target_os = "linux") {
        (".config/systemd/user/brahma-node.service", format!("BRAHMA_HOME={h}\n"))
    } else {
        return None;
    };
    let p = user_home.join(file);
    fs::read_to_string(&p).ok().filter(|t| t.contains(&mark)).map(|_| p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bot_model_is_fetched_only_where_the_node_would_load_it() {
        // Qwen4-35B-A3B with Q4_K experts: the node's estimate is 37 GB, too much past 85% of RAM; 39 GB to download
        assert!(!fits(&BOT, 32.0, 500.0));
        assert!(!fits(&BOT, 36.0, 500.0), "a 36 GB Mac: it would stream experts from disk");
        assert!(fits(&BOT, 48.0, 500.0));
        assert!(fits(&BOT, 47.0, 500.0), "a 48 GB PC reports a little less");
        assert!(!fits(&BOT, 48.0, 50.0), "not enough disk for the download");
    }

    #[test]
    fn a_machine_without_the_memory_for_the_starter_gets_the_small_one() {
        assert_eq!(starter(32.0).key, "minicpm5-15b");
        assert_eq!(starter(15.4).key, "minicpm5-15b", "a 16 GB PC reports a little less");
        assert_eq!(starter(12.0).key, "marco-nano");
        assert_eq!(starter(8.0).key, "marco-nano");
        assert_eq!(starter(0.0).key, "marco-nano", "memory unknown");
    }

    #[test]
    fn this_machine_reports_its_memory_and_free_disk() {
        // 0 is "unknown", and then fits() never lets the bot model download: each platform must know both.
        assert!(ram_gb() > 0.5, "RAM: {}", ram_gb());
        assert!(free_gb(&std::env::temp_dir()) > 0.0);
    }

    #[test]
    fn the_starter_is_found_only_with_its_arch_json_and_copied_whole() {
        let d = std::env::temp_dir().join(format!("mybrahma-models-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        let rt = d.join("runtime");
        assert_eq!(bundled_starter(Some(&rt), &STARTER), None);
        let src = rt.join("models").join(STARTER.dir);
        fs::create_dir_all(src.join("experts")).unwrap();
        assert_eq!(bundled_starter(Some(&rt), &STARTER), None, "no arch.json: not a model");
        fs::write(src.join("arch.json"), "{}").unwrap();
        fs::write(src.join("experts").join("L0.E0.safetensors"), "w").unwrap();
        assert_eq!(bundled_starter(Some(&rt), &STARTER), Some(src.clone()));
        assert_eq!(bundled_starter(Some(&rt), &SMALL_STARTER), None);
        let home = d.join("home");
        assert!(!installed(&home, &STARTER));
        let to = home.join("models").join(STARTER.dir);
        copy_model(&src, &to).unwrap();
        assert!(installed(&home, &STARTER) && to.join("experts").join("L0.E0.safetensors").is_file());
        assert!(!beside(&to, "part").exists());
        let _ = fs::remove_dir_all(&d);
    }

    /// A model folder with one weights file, for the replace tests.
    fn model_at(dir: &Path, weights: &str) {
        fs::create_dir_all(dir.join("experts")).unwrap();
        fs::write(dir.join("arch.json"), "{}").unwrap();
        fs::write(dir.join("experts").join("L0.E0.safetensors"), weights).unwrap();
    }

    fn weights(dir: &Path) -> String {
        fs::read_to_string(dir.join("experts").join("L0.E0.safetensors")).unwrap()
    }

    #[test]
    fn replacing_a_model_keeps_the_working_copy_when_the_new_one_cannot_be_renamed_in() {
        let d = std::env::temp_dir().join(format!("mybrahma-swap-fail-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        let (to, new) = (d.join("marco-nano-8b"), d.join("marco-nano-8b.part"));
        model_at(&to, "old");
        model_at(&new, "new");
        // An antivirus lock on the new copy: only its rename into place fails.
        let locked = |a: &Path, b: &Path| {
            if a == new.as_path() {
                return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "locked"));
            }
            fs::rename(a, b)
        };
        let e = swap_in(&new, &to, locked).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(to.join("arch.json").is_file(), "the original model is still there");
        assert_eq!(weights(&to), "old", "with its own files");
        assert!(!beside(&to, "old").exists() && !new.exists(), "nothing left beside it");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn replacing_a_model_leaves_only_the_new_one() {
        let d = std::env::temp_dir().join(format!("mybrahma-swap-ok-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        let (src, to) = (d.join("src"), d.join("models").join("llama-3.1"));
        model_at(&src, "new");
        model_at(&to, "old");
        fs::write(to.join("stale.bin"), "x").unwrap();
        copy_model(&src, &to).unwrap();
        assert_eq!(weights(&to), "new");
        assert!(!to.join("stale.bin").exists(), "only the new model's files");
        let names: Vec<_> = fs::read_dir(d.join("models")).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(names, vec![std::ffi::OsString::from("llama-3.1")], "no .part or .old folder left");
        let _ = fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_broken_link_at_the_destination_is_replaced() {
        // rename moves the link itself, so a link to a deleted model moves aside like a folder.
        let d = std::env::temp_dir().join(format!("mybrahma-swap-link-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        let (src, to) = (d.join("src"), d.join("marco-nano-8b"));
        model_at(&src, "new");
        std::os::unix::fs::symlink(d.join("deleted-model"), &to).unwrap();
        copy_model(&src, &to).unwrap();
        assert!(!fs::symlink_metadata(&to).unwrap().file_type().is_symlink());
        assert_eq!(weights(&to), "new");
        assert!(!exists(&beside(&to, "old")) && !exists(&beside(&to, "part")));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_swap_cut_off_between_its_renames_gets_the_model_back() {
        let d = std::env::temp_dir().join(format!("mybrahma-swap-cut-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        let to = d.join("marco-nano-8b");
        model_at(&beside(&to, "old"), "old");
        let missing = d.join("no-such-source");
        assert!(copy_model(&missing, &to).is_err(), "the copy itself fails");
        assert_eq!(weights(&to), "old", "the model moved aside by the earlier swap is back in place");
        assert!(!beside(&to, "old").exists() && !beside(&to, "part").exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn download_progress_counts_everything_in_the_part_folder() {
        let home = std::env::temp_dir().join(format!("mybrahma-partbytes-{}", std::process::id()));
        let _ = fs::remove_dir_all(&home);
        assert_eq!(part_bytes(&home, "marco-nano-8b"), 0, "no download yet");
        let part = home.join("models").join("marco-nano-8b.part");
        fs::create_dir_all(part.join("experts")).unwrap();
        fs::write(part.join("dense.safetensors"), [0u8; 300]).unwrap();
        fs::write(part.join("experts").join("L0.E0.safetensors.part"), [0u8; 45]).unwrap();
        assert_eq!(part_bytes(&home, "marco-nano-8b"), 345, "finished and partial files, in subfolders too");
        assert_eq!(part_bytes(&home, BOT.dir), 0, "another model's download");
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn the_node_is_on_the_starter_only_while_its_config_names_it() {
        let home = std::env::temp_dir().join(format!("mybrahma-onstarter-{}", std::process::id()));
        let _ = fs::remove_dir_all(&home);
        fs::create_dir_all(&home).unwrap();
        assert!(!on_starter(&home), "no config.json");
        let cfg = |dir: &Path| {
            fs::write(home.join("config.json"), serde_json::json!({"model_dir": dir}).to_string()).unwrap();
        };
        cfg(&home.join("models").join(STARTER.dir));
        assert!(on_starter(&home));
        cfg(&home.join("models").join(format!("{}/", STARTER.dir)));
        assert!(on_starter(&home), "a trailing slash");
        cfg(&home.join("models").join("gpt-oss-120b"));
        assert!(!on_starter(&home), "the user picked another model");
        cfg(&home.join("models").join(BOT.dir));
        assert!(!on_starter(&home), "already on the bot model");
        fs::write(home.join("config.json"), "{\"model_dir\": 3}").unwrap();
        assert!(!on_starter(&home));
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn service_is_found_only_for_this_home() {
        let dir = std::env::temp_dir().join(format!("mybrahma-svc-{}", std::process::id()));
        let home = dir.join(".brahma");
        assert_eq!(service_for_home(&home, &dir), None);
        if cfg!(windows) {
            return;
        }
        let (rel, body) = if cfg!(target_os = "macos") {
            ("Library/LaunchAgents/ai.brahma.node.plist", format!("<key>BRAHMA_HOME</key><string>{}</string>", home.display()))
        } else {
            (".config/systemd/user/brahma-node.service", format!("Environment=BRAHMA_HOME={}\n", home.display()))
        };
        fs::create_dir_all(dir.join(rel).parent().unwrap()).unwrap();
        fs::write(dir.join(rel), &body).unwrap();
        assert_eq!(service_for_home(&home, &dir), Some(dir.join(rel)));
        assert_eq!(service_for_home(&dir.join(".brahma2"), &dir), None, "another home");
        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;

    #[test]
    fn windows_ram_gb_is_positive() {
        assert!(ram_gb() > 0.5);
    }

    #[test]
    fn windows_free_gb_of_temp_dir_is_positive() {
        assert!(free_gb(&std::env::temp_dir()) > 0.0);
    }
}
