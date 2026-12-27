// SPDX-License-Identifier: AGPL-3.0-only
//! How much memory this machine has, and how much the system can hand out now.

#[cfg(target_os = "macos")]
fn ask(program: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()
}

/// Bytes free or reclaimable at once in what vm_stat prints. Purgeable pages are left out: they are
/// among the inactive ones already.
#[cfg(any(target_os = "macos", test))]
fn vm_stat(text: &str) -> Option<u64> {
    let page: u64 = text
        .split("page size of ")
        .nth(1)?
        .split(' ')
        .next()?
        .parse()
        .ok()?;
    let kinds = ["Pages free", "Pages inactive", "Pages speculative"];
    let pages = text.lines().filter_map(|l| {
        let (k, v) = l.split_once(':')?;
        let n = v.trim().trim_end_matches('.').parse::<u64>().ok()?;
        kinds.contains(&k.trim()).then_some(n)
    });
    Some(pages.sum::<u64>() * page)
}

/// A field of /proc/meminfo, in bytes.
#[cfg(target_os = "linux")]
fn meminfo(key: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with(key))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb << 10)
}

/// (available, total) bytes; None where the system doesn't say.
#[cfg(target_os = "linux")]
pub fn memory() -> Option<(u64, u64)> {
    Some((meminfo("MemAvailable:")?, meminfo("MemTotal:")?))
}

#[cfg(target_os = "macos")]
pub fn memory() -> Option<(u64, u64)> {
    let total = ask("/usr/sbin/sysctl", &["-n", "hw.memsize"])?;
    Some((
        vm_stat(&ask("/usr/bin/vm_stat", &[])?)?,
        total.trim().parse().ok()?,
    ))
}

#[cfg(windows)]
pub fn memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some((m.ullAvailPhys, m.ullTotalPhys))
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub fn memory() -> Option<(u64, u64)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vm_stat_counts_what_can_be_reclaimed() {
        let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                    Pages free:                               10.\n\
                    Pages active:                           5000.\n\
                    Pages inactive:                           20.\n\
                    Pages speculative:                         3.\n\
                    Pages purgeable:                           1.\n";
        assert_eq!(vm_stat(text), Some(33 * 16384));
        assert_eq!(vm_stat("nothing"), None);
    }

    #[test]
    fn this_machine_has_memory() {
        if let Some((free, total)) = memory() {
            assert!(0 < free && free <= total);
        }
    }
}
