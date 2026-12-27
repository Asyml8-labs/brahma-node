// SPDX-License-Identifier: AGPL-3.0-only
//! The power board under the footer: how strong this machine is, and how much of it Brahma uses.
//!
//! The node says what the machine is and which process it runs as (/api/machine). The score is the
//! one Mybrahma gives the machine (docs/mybrahma-api.md, "Capability score"). The use is read from
//! the system every two seconds (usage.rs): CPU, memory and disk of the node and the processes it
//! started. No system tells the network traffic of one program, and only Windows the GPU's, so the
//! board says "all apps" where a figure is the whole machine's.

use super::usage::{self, Gpu, Proc};
use super::work::Msg;
use crate::asknode;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

const EVERY: Duration = Duration::from_secs(2);
/// The node is asked again this often: a speed test may have run since.
const AGAIN: Duration = Duration::from_secs(60);
pub const GIB: f64 = (1u64 << 30) as f64;

/// What the machine is. A figure that was not measured is 0.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Machine {
    pub score: f64,
    pub threads: f64,
    pub ram_gb: f64,
    pub gpu: bool,
    pub accel_gb: f64,
    /// bytes per second: the disk's reads, and the faster way of the last speed test
    pub disk: f64,
    pub net: f64,
}

/// What Brahma uses now. None: the system does not say.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Use {
    /// threads kept busy
    pub cpu: Option<f64>,
    pub ram_gb: Option<f64>,
    pub gpu: Option<Gpu>,
    /// bytes per second, read and written
    pub disk: Option<f64>,
    /// bytes per second, in and out, of the whole machine
    pub net: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Power {
    pub machine: Machine,
    pub now: Use,
}

impl Machine {
    pub fn new(v: &Value) -> Machine {
        let f = |k: &str| v[k].as_f64().unwrap_or(0.0).max(0.0);
        let gpu = v["gpu"].is_string();
        let accel = if gpu { f("accel_mem_gb") } else { 0.0 };
        let cpu = match f("cpu_bench_s") {
            s if s > 0.0 => (0.15 / s).min(16.0),
            _ => 0.0,
        };
        let part = |v: f64, one: f64| (v / one).min(4.0);
        Machine {
            score: 0.5 * cpu
                + 0.15 * part(f("disk_read_mb_s"), 500.0)
                + 0.15 * part(f("ram_gb"), 16.0)
                + 0.1 * part(accel, 16.0)
                + 0.1 * part(f("up_mbps"), 50.0),
            threads: f("threads"),
            ram_gb: f("ram_gb"),
            gpu,
            accel_gb: accel,
            disk: f("disk_read_mb_s") * 1e6,
            net: f("up_mbps").max(f("down_mbps")) * 1e6 / 8.0,
        }
    }

    pub fn tier(&self) -> &'static str {
        match self.score {
            s if s >= 4.0 => "Gold",
            s if s >= 1.0 => "Silver",
            _ => "No tier",
        }
    }
}

/// The counters at one moment.
struct Seen {
    at: Instant,
    procs: HashMap<u32, Proc>,
    net: Vec<(String, [u64; 2])>,
}

impl Seen {
    fn now(root: u32) -> Seen {
        Seen {
            at: Instant::now(),
            procs: usage::processes(root),
            net: usage::network(),
        }
    }

    /// The use between `before` and this.
    fn since(&self, before: &Seen) -> Use {
        let s = (self.at - before.at).as_secs_f64().max(0.001);
        // a process that is new since then counts from its start, one that has ended no more
        let grown = |of: fn(&Proc) -> Option<f64>| -> Option<f64> {
            let each = self.procs.iter().filter_map(|(pid, p)| {
                let was = before.procs.get(pid).and_then(of).unwrap_or(0.0);
                Some((of(p)? - was).max(0.0))
            });
            each.reduce(|a, b| a + b).map(|sum| sum / s)
        };
        let moved = self.net.iter().filter_map(|(name, now)| {
            let (_, was) = before.net.iter().find(|(n, _)| n == name)?;
            Some(usage::more(now[0], was[0]) + usage::more(now[1], was[1]))
        });
        // the processes share the files they map (the model), so those count once
        let own: u64 = self.procs.values().map(|p| p.own).sum();
        let shared = self.procs.values().map(|p| p.shared).max();
        Use {
            cpu: grown(|p| Some(p.cpu_s)),
            ram_gb: shared.map(|m| (own + m) as f64 / GIB),
            gpu: None,
            disk: grown(|p| p.disk.map(|b| b as f64)),
            net: moved.reduce(|a, b| a + b).map(|b| b as f64 / s),
        }
    }
}

/// Watch the machine until the screen is gone.
pub fn watch(home: &Path, rt: &tokio::runtime::Handle, tx: &Sender<Msg>) {
    let mut meter = usage::Meter::default();
    loop {
        let doc = rt.block_on(asknode::get(home, "/api/machine")).ok();
        let root = doc.as_ref().and_then(|d| d["pid"].as_u64());
        let (Some(doc), Some(root)) = (doc, root.and_then(|p| u32::try_from(p).ok())) else {
            if tx.send(Msg::Power(None)).is_err() {
                return;
            }
            std::thread::sleep(EVERY);
            continue;
        };
        let machine = Machine::new(&doc);
        let asked = Instant::now();
        let mut before = Seen::now(root);
        while asked.elapsed() < AGAIN {
            std::thread::sleep(EVERY);
            let seen = Seen::now(root);
            if seen.procs.is_empty() {
                break; // the node has ended, or is another process now
            }
            let mut now = seen.since(&before);
            if machine.gpu {
                now.gpu = meter.gpu(&seen.procs);
            }
            let machine = machine.clone();
            if tx.send(Msg::Power(Some(Power { machine, now }))).is_err() {
                return;
            }
            before = seen;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_score_is_mybrahmas() {
        let m = Machine::new(
            &json!({"cpu_bench_s": 0.015, "disk_read_mb_s": 1000, "ram_gb": 48,
            "gpu": "Apple M4 Max GPU", "accel_mem_gb": 36, "up_mbps": 100, "down_mbps": 400,
            "threads": 16}),
        );
        // 0.5*10 + 0.15*2 + 0.15*3 + 0.1*2.25 + 0.1*2
        assert!((m.score - 6.175).abs() < 1e-9, "{}", m.score);
        assert_eq!((m.tier(), m.net), ("Gold", 50e6));
        // nothing measured, and memory of a GPU that is not there
        let m = Machine::new(&json!({"pid": 1, "accel_mem_gb": 64}));
        assert_eq!((m.score, m.tier()), (0.0, "No tier"));
        // the most there is
        let m = Machine::new(
            &json!({"cpu_bench_s": 0.002, "disk_read_mb_s": 9e4, "ram_gb": 999,
            "gpu": "x", "accel_mem_gb": 99, "up_mbps": 999}),
        );
        assert!((m.score - 10.0).abs() < 1e-9);
    }

    #[test]
    fn use_is_what_the_counters_gained() {
        let at = Instant::now();
        let p = |cpu_s, disk, own| Proc {
            cpu_s,
            disk: Some(disk),
            own,
            shared: 1 << 30,
        };
        let net = |a, b| vec![("eth0".to_string(), [a, b])];
        let before = Seen {
            at,
            procs: HashMap::from([(1, p(10.0, 500, 1 << 30)), (2, p(99.0, 9000, 5))]),
            net: net(100, 100),
        };
        let now = Seen {
            at: at + Duration::from_secs(2),
            procs: HashMap::from([(1, p(14.0, 2500, 1 << 30)), (3, p(2.0, 0, 1 << 30))]),
            net: net(500, 300),
        };
        let u = now.since(&before);
        assert_eq!(u.cpu, Some(3.0));
        assert_eq!(u.disk, Some(1000.0));
        assert_eq!(u.ram_gb, Some(3.0)); // two of their own, and one that they share
        assert_eq!(u.net, Some(300.0));
    }

    #[test]
    fn this_process_is_seen_working() {
        let me = std::process::id();
        let before = Seen::now(me);
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(300) {
            std::hint::black_box(start.elapsed());
        }
        let u = Seen::now(me).since(&before);
        assert!(u.cpu.is_some_and(|c| c > 0.2), "{u:?}");
        assert!(u.ram_gb.is_some_and(|g| g > 0.0 && g < 64.0), "{u:?}");
    }
}
