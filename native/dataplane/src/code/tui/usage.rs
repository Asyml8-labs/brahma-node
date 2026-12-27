// SPDX-License-Identifier: AGPL-3.0-only
//! What the system says of processes, the network and the GPU, on Linux, macOS and Windows.

#[cfg(not(target_os = "macos"))]
use std::collections::HashMap;

/// The counters of one process.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Proc {
    /// seconds of CPU time since it started
    pub cpu_s: f64,
    /// bytes read from and written to disk since it started
    pub disk: Option<u64>,
    /// bytes of memory of its own, and of files it maps
    pub own: u64,
    pub shared: u64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Gpu {
    /// 0 to 1
    pub busy: f64,
    pub used_gb: Option<f64>,
    pub total_gb: Option<f64>,
    /// the figures are of every program that uses the GPU
    pub all: bool,
}

pub use os::{network, processes, Meter};

/// How far a network counter went. macOS keeps 32 bits of it; elsewhere a lower one is an
/// interface that started again.
pub fn more(now: u64, was: u64) -> u64 {
    if cfg!(target_os = "macos") {
        u64::from((now as u32).wrapping_sub(was as u32))
    } else {
        now.saturating_sub(was)
    }
}

/// `root` and every process under it, from each process's parent.
#[cfg(not(target_os = "macos"))]
fn tree(root: u32, parents: &HashMap<u32, u32>) -> Vec<u32> {
    let mut all = vec![root];
    let mut at = 0;
    while at < all.len() {
        let of = all[at];
        let under = parents.iter().filter(|(p, up)| **up == of && **p != of);
        let new: Vec<u32> = under
            .map(|(p, _)| *p)
            .filter(|p| !all.contains(p))
            .collect();
        all.extend(new);
        at += 1;
    }
    all
}

/// What a small tool of the system prints.
#[cfg(unix)]
fn says(tool: &str, args: &[&str]) -> Option<String> {
    let mut cmd = std::process::Command::new(tool);
    cmd.args(args).stdin(std::process::Stdio::null());
    let out = cmd.output().ok().filter(|o| o.status.success())?;
    String::from_utf8(out.stdout).ok()
}

#[cfg(target_os = "linux")]
mod os {
    use super::{says, tree, Gpu, Proc};
    use std::collections::HashMap;
    use std::fs::read_to_string;
    use std::path::Path;

    /// The process's parent, and its CPU time in clock ticks.
    pub fn stat(line: &str) -> Option<(u32, u64)> {
        // the name, in brackets, may hold spaces and brackets
        let rest: Vec<&str> = line.rsplit_once(')')?.1.split_whitespace().collect();
        let n = |i: usize| rest.get(i)?.parse::<u64>().ok();
        Some((rest.get(1)?.parse().ok()?, n(11)? + n(12)?))
    }

    /// A field of a "Name: 12 kB" list.
    fn field(doc: &str, name: &str) -> Option<u64> {
        let line = doc.lines().find_map(|l| l.strip_prefix(name))?;
        line.trim_start_matches(':')
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    }

    pub fn processes(root: u32) -> HashMap<u32, Proc> {
        let dir = std::fs::read_dir("/proc").into_iter().flatten().flatten();
        let pids = dir.filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok());
        let stats: HashMap<u32, (u32, u64)> = pids
            .filter_map(|p| Some((p, stat(&read_to_string(format!("/proc/{p}/stat")).ok()?)?)))
            .collect();
        // SAFETY: sysconf only reads a setting.
        let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
        let parents = stats.iter().map(|(p, s)| (*p, s.0)).collect();
        let all = tree(root, &parents).into_iter();
        all.filter_map(|p| {
            let status = read_to_string(format!("/proc/{p}/status")).ok()?;
            let kb = |name| field(&status, name).unwrap_or(0) * 1024;
            let io = read_to_string(format!("/proc/{p}/io")).ok();
            let disk = io.and_then(|d| Some(field(&d, "read_bytes")? + field(&d, "write_bytes")?));
            let proc = Proc {
                cpu_s: stats.get(&p)?.1 as f64 / hz,
                disk,
                own: kb("RssAnon"),
                shared: kb("RssFile") + kb("RssShmem"),
            };
            Some((p, proc))
        })
        .collect()
    }

    /// Bytes in and out of each network card; in a container, of its one interface.
    pub fn network() -> Vec<(String, [u64; 2])> {
        let doc = read_to_string("/proc/net/dev").unwrap_or_default();
        let all: Vec<(String, [u64; 2])> = doc.lines().filter_map(interface).collect();
        let card = |name: &str| Path::new(&format!("/sys/class/net/{name}/device")).exists();
        let any = all.iter().any(|(n, _)| card(n));
        let keep = all.into_iter();
        keep.filter(|(n, _)| if any { card(n) } else { n != "lo" })
            .collect()
    }

    pub fn interface(line: &str) -> Option<(String, [u64; 2])> {
        let (name, rest) = line.split_once(':')?;
        let n: Vec<u64> = rest
            .split_whitespace()
            .map_while(|v| v.parse().ok())
            .collect();
        Some((name.trim().into(), [*n.first()?, *n.get(8)?]))
    }

    /// The lines of nvidia-smi, one for each GPU: percent, MiB used, MiB in all.
    pub fn nvidia(doc: &str) -> Option<Gpu> {
        let row = |l: &str| -> Option<[f64; 3]> {
            let n: Vec<f64> = l.split(',').map_while(|v| v.trim().parse().ok()).collect();
            n.try_into().ok()
        };
        let all: Vec<[f64; 3]> = doc.lines().filter_map(row).collect();
        let sum = |i: usize| all.iter().map(|g| g[i]).sum::<f64>();
        (!all.is_empty()).then(|| Gpu {
            busy: sum(0) / all.len() as f64 / 100.0,
            used_gb: Some(sum(1) / 1024.0),
            total_gb: Some(sum(2) / 1024.0),
            all: true,
        })
    }

    /// What the driver of an AMD or another open driver's card says in /sys.
    fn card() -> Option<Gpu> {
        let cards = std::fs::read_dir("/sys/class/drm").ok()?.flatten();
        let one = |dir: &Path| -> Option<Gpu> {
            let n = |f: &str| {
                let v = read_to_string(dir.join(f)).ok()?;
                v.trim().parse::<f64>().ok()
            };
            let gb = |f: &str| n(f).map(|b| b / super::super::power::GIB);
            Some(Gpu {
                busy: n("gpu_busy_percent")? / 100.0,
                used_gb: gb("mem_info_vram_used"),
                total_gb: gb("mem_info_vram_total"),
                all: true,
            })
        };
        // beside the processor's own graphics, the card with the most memory
        let all = cards.filter_map(|c| one(&c.path().join("device")));
        all.max_by(|a, b| {
            let of = |g: &Gpu| g.total_gb.unwrap_or(0.0);
            of(a).total_cmp(&of(b))
        })
    }

    #[derive(Default)]
    pub struct Meter {
        no_nvidia: bool,
    }

    impl Meter {
        pub fn gpu(&mut self, _: &HashMap<u32, Proc>) -> Option<Gpu> {
            if !self.no_nvidia {
                let ask = "--query-gpu=utilization.gpu,memory.used,memory.total";
                let doc = says("nvidia-smi", &[ask, "--format=csv,noheader,nounits"]);
                let gpu = doc.and_then(|d| nvidia(&d));
                self.no_nvidia = gpu.is_none();
                if gpu.is_some() {
                    return gpu;
                }
            }
            card()
        }
    }
}

#[cfg(target_os = "macos")]
mod os {
    use super::{says, Gpu, Proc};
    use std::collections::HashMap;

    /// The processes that `pid` started.
    fn children(pid: u32) -> Vec<u32> {
        let mut out = vec![0 as libc::pid_t; 1024];
        let size = std::mem::size_of_val(out.as_slice()) as libc::c_int;
        // SAFETY: a buffer of the size given.
        let n =
            unsafe { libc::proc_listchildpids(pid as libc::pid_t, out.as_mut_ptr().cast(), size) };
        out.truncate(usize::try_from(n).unwrap_or(0));
        out.into_iter()
            .filter_map(|p| u32::try_from(p).ok())
            .filter(|p| *p > 0)
            .collect()
    }

    /// Seconds in one unit of the kernel's clock.
    #[allow(deprecated)] // libc points to another crate for this one call
    fn unit() -> f64 {
        let mut t = libc::mach_timebase_info { numer: 0, denom: 0 };
        // SAFETY: writes the struct it is given.
        unsafe { libc::mach_timebase_info(&mut t) };
        f64::from(t.numer.max(1)) / f64::from(t.denom.max(1)) / 1e9
    }

    pub fn processes(root: u32) -> HashMap<u32, Proc> {
        let unit = unit();
        let mut out = HashMap::new();
        let mut todo = vec![root];
        while let Some(pid) = todo.pop() {
            // SAFETY: a zeroed struct of numbers is a valid one, and the call fills the version
            // that is asked for.
            let mut u: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
            let to = std::ptr::addr_of_mut!(u).cast();
            if unsafe { libc::proc_pid_rusage(pid as libc::c_int, libc::RUSAGE_INFO_V4, to) } != 0 {
                continue;
            }
            let own = u.ri_phys_footprint;
            let proc = Proc {
                cpu_s: (u.ri_user_time + u.ri_system_time) as f64 * unit,
                disk: Some(u.ri_diskio_bytesread + u.ri_diskio_byteswritten),
                own,
                shared: u.ri_resident_size.saturating_sub(own),
            };
            if out.insert(pid, proc).is_none() {
                todo.extend(children(pid));
            }
        }
        out
    }

    /// Bytes in and out of each network card (en0, en1 ...).
    pub fn network() -> Vec<(String, [u64; 2])> {
        let mut out = Vec::new();
        let mut first: *mut libc::ifaddrs = std::ptr::null_mut();
        // SAFETY: the list is read before it is given back, and only the entries that say they are
        // of a link have an if_data.
        unsafe {
            if libc::getifaddrs(&mut first) != 0 {
                return out;
            }
            let mut at = first;
            while let Some(i) = at.as_ref() {
                let link = i.ifa_addr.as_ref().map(|a| i32::from(a.sa_family));
                let name = std::ffi::CStr::from_ptr(i.ifa_name).to_string_lossy();
                if link == Some(libc::AF_LINK) && name.starts_with("en") && !i.ifa_data.is_null() {
                    let d = &*i.ifa_data.cast::<libc::if_data>();
                    let bytes = [u64::from(d.ifi_ibytes), u64::from(d.ifi_obytes)];
                    out.push((name.into_owned(), bytes));
                }
                at = i.ifa_next;
            }
            libc::freeifaddrs(first);
        }
        out
    }

    #[derive(Default)]
    pub struct Meter {}

    impl Meter {
        pub fn gpu(&mut self, _: &HashMap<u32, Proc>) -> Option<Gpu> {
            let doc = says("/usr/sbin/ioreg", &["-r", "-d", "1", "-c", "IOAccelerator"])?;
            super::accelerator(&doc)
        }
    }
}

/// The busiest accelerator of `ioreg -c IOAccelerator`.
#[cfg(any(target_os = "macos", test))]
fn accelerator(doc: &str) -> Option<Gpu> {
    let after = |line: &str, name: &str| -> Option<f64> {
        let rest = line.split_once(&format!("\"{name}\"="))?.1;
        let end = rest.find(|c: char| !c.is_ascii_digit());
        rest[..end.unwrap_or(rest.len())].parse().ok()
    };
    let all = doc.lines().filter_map(|l| {
        Some(Gpu {
            busy: after(l, "Device Utilization %")? / 100.0,
            used_gb: after(l, "In use system memory").map(|b| b / super::power::GIB),
            total_gb: None,
            all: true,
        })
    });
    all.max_by(|a, b| a.busy.total_cmp(&b.busy))
}

#[cfg(windows)]
mod os {
    use super::{tree, Gpu, Proc};
    use std::collections::HashMap;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::NetworkManagement::IpHelper::{
        FreeMibTable, GetIfTable2, IF_TYPE_ETHERNET_CSMACD, IF_TYPE_IEEE80211, MIB_IF_TABLE2,
    };
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::Performance::{
        PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
        PdhOpenQueryW, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY,
        PDH_MORE_DATA,
    };
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::{
        GetProcessIoCounters, GetProcessTimes, OpenProcess, IO_COUNTERS,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };

    fn parents() -> HashMap<u32, u32> {
        let mut out = HashMap::new();
        // SAFETY: the snapshot is closed after its last use, and the entry says its own size.
        unsafe {
            let all = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if all == INVALID_HANDLE_VALUE {
                return out;
            }
            let mut e: PROCESSENTRY32W = std::mem::zeroed();
            e.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut more = Process32FirstW(all, &mut e);
            while more != 0 {
                out.insert(e.th32ProcessID, e.th32ParentProcessID);
                more = Process32NextW(all, &mut e);
            }
            CloseHandle(all);
        }
        out
    }

    fn one(pid: u32) -> Option<Proc> {
        // SAFETY: the handle is closed after its last use, and each call writes the struct it is
        // given, whose size it is told.
        unsafe {
            let p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if p.is_null() {
                return None;
            }
            let mut t = [FILETIME::default(); 4];
            let [made, ended, kernel, user] = &mut t;
            let timed = GetProcessTimes(p, made, ended, kernel, user) != 0;
            let mut m: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
            m.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
            let to = std::ptr::addr_of_mut!(m).cast::<PROCESS_MEMORY_COUNTERS>();
            let held = K32GetProcessMemoryInfo(p, to, m.cb) != 0;
            let mut io: IO_COUNTERS = std::mem::zeroed();
            let disk = GetProcessIoCounters(p, &mut io) != 0;
            CloseHandle(p);
            let s = |f: &FILETIME| u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime);
            // private memory that is paged out is not in use
            let (all, own) = (m.WorkingSetSize as u64, m.PrivateUsage as u64);
            let own = own.min(all);
            (timed && held).then(|| Proc {
                cpu_s: (s(&t[2]) + s(&t[3])) as f64 / 1e7,
                disk: disk.then_some(io.ReadTransferCount + io.WriteTransferCount),
                own,
                shared: all - own,
            })
        }
    }

    pub fn processes(root: u32) -> HashMap<u32, Proc> {
        let all = tree(root, &parents()).into_iter();
        all.filter_map(|p| Some((p, one(p)?))).collect()
    }

    /// Bytes in and out of each network card.
    pub fn network() -> Vec<(String, [u64; 2])> {
        let mut table: *mut MIB_IF_TABLE2 = null_mut();
        // SAFETY: the table is read before it is given back, and holds as many rows as it says.
        unsafe {
            if GetIfTable2(&mut table) != 0 || table.is_null() {
                return Vec::new();
            }
            let first = std::ptr::addr_of!((*table).Table).cast();
            let rows: &[windows_sys::Win32::NetworkManagement::IpHelper::MIB_IF_ROW2] =
                std::slice::from_raw_parts(first, (*table).NumEntries as usize);
            // the first bit: there is hardware behind it, so no filter counts a card's bytes again
            let card = rows.iter().filter(|r| {
                r.InterfaceAndOperStatusFlags._bitfield & 1 != 0
                    && matches!(r.Type, IF_TYPE_ETHERNET_CSMACD | IF_TYPE_IEEE80211)
            });
            let out = card
                .map(|r| (r.InterfaceIndex.to_string(), [r.InOctets, r.OutOctets]))
                .collect();
            FreeMibTable(table.cast());
            out
        }
    }

    /// Windows' own counters of the GPU, which name the process.
    pub struct Meter {
        query: PDH_HQUERY,
        busy: PDH_HCOUNTER,
        memory: PDH_HCOUNTER,
    }

    impl Default for Meter {
        fn default() -> Meter {
            let mut m = Meter {
                query: null_mut(),
                busy: null_mut(),
                memory: null_mut(),
            };
            let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
            let busy = wide(r"\GPU Engine(*)\Utilization Percentage");
            let memory = wide(r"\GPU Process Memory(*)\Dedicated Usage");
            // SAFETY: the names end in a zero, and the first collection only starts the counters.
            unsafe {
                if PdhOpenQueryW(null(), 0, &mut m.query) != 0 {
                    m.query = null_mut();
                    return m;
                }
                if PdhAddEnglishCounterW(m.query, busy.as_ptr(), 0, &mut m.busy) != 0 {
                    m.busy = null_mut();
                }
                if PdhAddEnglishCounterW(m.query, memory.as_ptr(), 0, &mut m.memory) != 0 {
                    m.memory = null_mut();
                }
                PdhCollectQueryData(m.query);
            }
            m
        }
    }

    impl Drop for Meter {
        fn drop(&mut self) {
            if !self.query.is_null() {
                // SAFETY: opened by default(), and closed once.
                unsafe { PdhCloseQuery(self.query) };
            }
        }
    }

    /// A counter's instances ("pid_4242_luid_..._engtype_3D") and their values.
    fn values(counter: PDH_HCOUNTER) -> Option<Vec<(String, f64)>> {
        if counter.is_null() {
            return None;
        }
        let (mut size, mut n) = (0u32, 0u32);
        // SAFETY: the first call asks for the size. The names lie in the same buffer, behind the
        // items, and end in a zero. A buffer of u64 is aligned for the items.
        unsafe {
            let ask = PdhGetFormattedCounterArrayW;
            if ask(counter, PDH_FMT_DOUBLE, &mut size, &mut n, null_mut()) != PDH_MORE_DATA {
                return None;
            }
            let mut buf = vec![0u64; (size as usize).div_ceil(8)];
            let items = buf.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            if ask(counter, PDH_FMT_DOUBLE, &mut size, &mut n, items) != 0 {
                return None;
            }
            let all = std::slice::from_raw_parts(items, n as usize).iter();
            let good = all.filter(|i| i.FmtValue.CStatus <= 1);
            let read = good.map(|i| {
                let len = (0..).take_while(|n| *i.szName.add(*n) != 0).count();
                let name = std::slice::from_raw_parts(i.szName, len);
                let v = i.FmtValue.Anonymous.doubleValue;
                (String::from_utf16_lossy(name), v)
            });
            Some(read.collect())
        }
    }

    impl Meter {
        pub fn gpu(&mut self, procs: &HashMap<u32, Proc>) -> Option<Gpu> {
            // SAFETY: the query that default() opened.
            if self.query.is_null() || unsafe { PdhCollectQueryData(self.query) } != 0 {
                return None;
            }
            let ours = |all: Vec<(String, f64)>| super::of(&all, |p| procs.contains_key(&p));
            let busy = ours(values(self.busy)?);
            let memory = values(self.memory).map(ours);
            // a GPU's engines work side by side: the busiest is how busy it is
            let mut engines: HashMap<String, f64> = HashMap::new();
            for (engine, v) in busy {
                *engines.entry(engine).or_default() += v;
            }
            Some(Gpu {
                busy: engines.into_values().fold(0.0, f64::max) / 100.0,
                used_gb: memory
                    .map(|m| m.iter().map(|x| x.1).sum::<f64>() / super::super::power::GIB),
                total_gb: None,
                all: false,
            })
        }
    }
}

/// The counters of the processes that `ours` knows, named without the process.
#[cfg(any(windows, test))]
fn of(all: &[(String, f64)], ours: impl Fn(u32) -> bool) -> Vec<(String, f64)> {
    let each = all.iter().filter_map(|(name, v)| {
        let (pid, rest) = name.strip_prefix("pid_")?.split_once('_')?;
        ours(pid.parse().ok()?).then(|| (rest.to_string(), *v))
    });
    each.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_systems_words_are_read() {
        let doc = r#"  | "PerformanceStatistics" = {"In use system memory"=2147483648,"Device Utilization %"=37,"Renderer Utilization %"=2}"#;
        let g = accelerator(&format!("+-o AGX\n{doc}\n")).unwrap();
        assert_eq!((g.busy, g.used_gb, g.all), (0.37, Some(2.0), true));
        assert_eq!(accelerator("nothing"), None);
        let all = [
            ("pid_42_luid_0x0_phys_0_eng_0_engtype_3D".to_string(), 30.0),
            ("pid_7_luid_0x0_phys_0_eng_0_engtype_3D".to_string(), 60.0),
        ];
        let ours = of(&all, |p| p == 42);
        assert_eq!(ours, [("luid_0x0_phys_0_eng_0_engtype_3D".into(), 30.0)]);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a_tree_holds_children_of_children() {
        let mut got = tree(5, &HashMap::from([(6, 5), (7, 6), (8, 1), (5, 1), (0, 0)]));
        got.sort_unstable();
        assert_eq!(got, [5, 6, 7]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_files_are_read() {
        let line = "42 (a b) c) S 7 42 42 0 -1 4194560 1 2 3 4 150 50 9 9 20 0 1 0 5";
        assert_eq!(os::stat(line), Some((7, 200)));
        let line = "  eth0: 1000 5 0 0 0 0 0 0 2000 6 0 0 0 0 0 0";
        assert_eq!(os::interface(line), Some(("eth0".into(), [1000, 2000])));
        assert_eq!(os::interface("Inter-|   Receive"), None);
        let g = os::nvidia("90, 1024, 8192\n10, 1024, 8192\n").unwrap();
        assert_eq!(
            (g.busy, g.used_gb, g.total_gb),
            (0.5, Some(2.0), Some(16.0))
        );
        assert_eq!(os::nvidia("[N/A], 1, 2"), None);
    }
}
