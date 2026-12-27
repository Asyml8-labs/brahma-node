// SPDX-License-Identifier: AGPL-3.0-only
//! When a node may serve seeding chunks to other people (launch/mybrahma-app-spec.md, serving
//! rules). A node serves only while every rule holds:
//!
//! * the device is idle: no user input for `idle_after_s` (5 minutes);
//! * it is plugged in, or on battery at `battery_stop` (15%) or more; below that it stops, and it
//!   resumes only at `battery_resume` (20%), so it does not flip on and off around the limit;
//! * it is not on a metered or cellular link (Wi-Fi, Ethernet and the like are fine);
//! * it is within thermal limits: at `thermal_stop` ("serious" on the 0 nominal, 1 fair,
//!   2 serious, 3 critical scale the attach protocol's heartbeat uses) it stops, and it resumes
//!   only after the state is back below that level and `thermal_backoff_s` has passed.
//!
//! Turning contribution off is `--seeding off`.
//!
//! The device state comes from a probe. The node's default probe reads what it can without help:
//! power through one interface, `read_power` (on AC, battery percent), whose reader the OS picks
//! (sysfs on Linux, `pmset -g batt` on macOS, GetSystemPowerStatus on Windows), and the default
//! route's link type from /proc/net/route. The decision reads only those values, never the OS's
//! name, so two machines in the same power state get the same answer. A value a reader cannot
//! read is None and does not block serving (a desktop has no battery; a headless server has no
//! user input to wait for). The desktop and mobile apps own idle, metered and thermal probes and
//! the settings screen (app packages 3, 6 and 7).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceState {
    /// seconds since the last user input on this device
    pub idle_s: Option<f64>,
    /// plugged in
    pub on_ac: Option<bool>,
    /// None: no battery, or unknown
    pub battery_pct: Option<f64>,
    /// ethernet | wifi | tether | cellular | vpn
    pub link: Option<String>,
    /// the OS marks the connection metered
    pub metered: Option<bool>,
    /// 0 nominal .. 3 critical
    pub thermal: Option<u8>,
}

const THERMAL_NAMES: [&str; 4] = ["nominal", "fair", "serious", "critical"];

pub struct Policy {
    pub idle_after_s: f64,
    pub battery_stop: f64,
    pub battery_resume: f64,
    pub thermal_stop: u8,
    pub thermal_backoff_s: f64,
    battery_low: bool,
    hot_until: f64,
    /// (may serve, reason) at the last check
    pub last: (bool, String),
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            idle_after_s: 300.0,
            battery_stop: 15.0,
            battery_resume: 20.0,
            thermal_stop: 2,
            thermal_backoff_s: 60.0,
            battery_low: false,
            hot_until: 0.0,
            last: (false, "not checked".into()),
        }
    }
}

impl Policy {
    /// (may serve, reason) for state `s` at monotonic time `now` (seconds). Updates the battery
    /// and thermal hysteresis and `last`.
    pub fn check(&mut self, s: &DeviceState, now: f64) -> (bool, String) {
        self.last = self.decide(s, now);
        self.last.clone()
    }

    fn decide(&mut self, s: &DeviceState, now: f64) -> (bool, String) {
        if let Some(t) = s.thermal.filter(|t| *t >= self.thermal_stop) {
            self.hot_until = now + self.thermal_backoff_s;
            let name = THERMAL_NAMES
                .get(t as usize)
                .map_or(t.to_string(), |n| n.to_string());
            return (false, format!("thermal state {name}"));
        }
        if now < self.hot_until {
            return (false, "cooling down after a thermal limit".into());
        }
        if matches!(s.link.as_deref(), Some("cellular" | "tether")) || s.metered == Some(true) {
            return (false, "metered or cellular connection".into());
        }
        match (s.on_ac, s.battery_pct) {
            (Some(true), _) | (_, None) => self.battery_low = false,
            (_, Some(pct)) => {
                if self.battery_low && pct >= self.battery_resume {
                    self.battery_low = false;
                } else if !self.battery_low && pct < self.battery_stop {
                    self.battery_low = true;
                }
                if self.battery_low {
                    return (
                        false,
                        format!(
                            "battery at {pct:.0}% (resumes at {:.0}%)",
                            self.battery_resume
                        ),
                    );
                }
            }
        }
        if s.idle_s.is_some_and(|i| i < self.idle_after_s) {
            return (false, "the device is in use".into());
        }
        (true, "ok".into())
    }
}

// -- the default probe ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PowerState {
    pub on_ac: Option<bool>,
    pub battery_pct: Option<f64>,
}

/// Linux: the power supplies under `root` (/sys/class/power_supply).
pub fn linux_power(root: &Path) -> PowerState {
    let mut out = PowerState::default();
    let Ok(dir) = std::fs::read_dir(root) else {
        return out;
    };
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).map(|s| s.trim().to_string());
    for e in dir.flatten() {
        let d = e.path();
        match read(d.join("type")).as_deref() {
            Ok("Mains") => {
                if let Ok(online) = read(d.join("online")) {
                    out.on_ac = Some(out.on_ac.unwrap_or(false) || online == "1");
                }
            }
            Ok("Battery") => {
                if let Some(pct) = read(d.join("capacity")).ok().and_then(|c| c.parse().ok()) {
                    out.battery_pct = Some(pct);
                }
            }
            _ => {}
        }
    }
    out
}

/// `pmset -g batt`: "Now drawing from 'AC Power'" or "'Battery Power'", then one line per battery
/// with its percent (none on a desktop Mac).
pub fn parse_pmset_batt(text: &str) -> PowerState {
    let on_ac = if text.contains("'AC Power'") {
        Some(true)
    } else if text.contains("'Battery Power'") {
        Some(false)
    } else {
        None
    };
    let b = text.as_bytes();
    let digits_after = |i: usize| b[i..].iter().take_while(|c| c.is_ascii_digit()).count();
    // "\t42%;" first, else the first percent sign with digits before it
    let tabbed = (0..b.len()).find_map(|i| {
        let n = if b[i] == b'\t' {
            digits_after(i + 1)
        } else {
            0
        };
        let rest = &b[i + 1 + n..];
        ((1..=3).contains(&n) && rest.starts_with(b"%;")).then(|| &text[i + 1..i + 1 + n])
    });
    let any = || {
        (0..b.len()).find_map(|p| {
            if b[p] != b'%' {
                return None;
            }
            let n = b[..p]
                .iter()
                .rev()
                .take_while(|c| c.is_ascii_digit())
                .count();
            (n > 0).then(|| &text[p - n.min(3)..p])
        })
    };
    PowerState {
        on_ac,
        battery_pct: tabbed.or_else(any).and_then(|d| d.parse().ok()),
    }
}

/// GetSystemPowerStatus's fields: ACLineStatus 0 off, 1 on, 255 unknown; BatteryFlag 128 = no
/// battery, 255 unknown; BatteryLifePercent 0-100, 255 unknown.
pub fn parse_power_status(ac_line: u8, battery_flag: u8, percent: u8) -> PowerState {
    PowerState {
        on_ac: match ac_line {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        },
        battery_pct: (!matches!(battery_flag, 128 | 255) && percent <= 100)
            .then_some(percent as f64),
    }
}

#[cfg(target_os = "linux")]
fn os_power() -> Result<PowerState, String> {
    Ok(linux_power(Path::new("/sys/class/power_supply")))
}

#[cfg(target_os = "macos")]
fn os_power() -> Result<PowerState, String> {
    let out = std::process::Command::new("/usr/bin/pmset")
        .args(["-g", "batt"])
        .output()
        .map_err(|e| format!("pmset: {e}"))?;
    Ok(parse_pmset_batt(&String::from_utf8_lossy(&out.stdout)))
}

#[cfg(windows)]
fn os_power() -> Result<PowerState, String> {
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    let mut st: SYSTEM_POWER_STATUS = unsafe { std::mem::zeroed() };
    // SAFETY: GetSystemPowerStatus fills the struct it is given and keeps no pointer to it.
    if unsafe { GetSystemPowerStatus(&mut st) } == 0 {
        return Err("GetSystemPowerStatus failed".into());
    }
    Ok(parse_power_status(
        st.ACLineStatus,
        st.BatteryFlag,
        st.BatteryLifePercent,
    ))
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn os_power() -> Result<PowerState, String> {
    Ok(PowerState::default())
}

static POWER_WARNED: AtomicBool = AtomicBool::new(false);

/// This machine's power state from its OS's reader; unknown (all None) when it fails (logged once).
pub fn read_power() -> PowerState {
    os_power().unwrap_or_else(|e| {
        if !POWER_WARNED.swap(true, Ordering::Relaxed) {
            log::warn!("power state unreadable ({e}); the battery rules are skipped");
        }
        PowerState::default()
    })
}

/// An interface's link type by its name (netprobe.py `_kind`).
pub fn link_kind(name: &str) -> &'static str {
    if ["utun", "tun", "wg", "ipsec", "ppp", "tap"]
        .iter()
        .any(|p| name.starts_with(p))
    {
        return "vpn";
    }
    if ["wwan", "rmnet", "pdp_ip"]
        .iter()
        .any(|p| name.starts_with(p))
    {
        return "cellular";
    }
    if Path::new("/sys/class/net")
        .join(name)
        .join("wireless")
        .exists()
    {
        return "wifi";
    }
    "ethernet"
}

/// The default route's link type, from a /proc/net/route table (no subprocess, nothing blocks).
pub fn default_link(route_table: &str) -> Option<&'static str> {
    route_table.lines().skip(1).find_map(|l| {
        let r: Vec<&str> = l.split_whitespace().collect();
        (r.len() > 2 && r[1] == "00000000").then(|| link_kind(r[0]))
    })
}

/// The node's own probe: power, and the default route's link type where /proc/net/route exists.
pub fn default_probe() -> DeviceState {
    let p = read_power();
    let link = std::fs::read_to_string("/proc/net/route")
        .ok()
        .and_then(|t| default_link(&t).map(String::from));
    DeviceState {
        on_ac: p.on_ac,
        battery_pct: p.battery_pct,
        link,
        ..DeviceState::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stops_serving_for_each_limit() {
        let mut p = Policy::default();
        let idle = DeviceState::default();
        assert_eq!(p.check(&idle, 0.0), (true, "ok".into()));
        let in_use = DeviceState {
            idle_s: Some(10.0),
            ..idle.clone()
        };
        assert_eq!(p.check(&in_use, 0.0).1, "the device is in use");
        let away = DeviceState {
            idle_s: Some(301.0),
            ..idle.clone()
        };
        assert!(p.check(&away, 0.0).0);
        for link in ["cellular", "tether"] {
            let s = DeviceState {
                link: Some(link.into()),
                ..idle.clone()
            };
            assert_eq!(p.check(&s, 0.0).1, "metered or cellular connection");
        }
        let metered = DeviceState {
            metered: Some(true),
            link: Some("wifi".into()),
            ..idle.clone()
        };
        assert!(!p.check(&metered, 0.0).0);
        // battery: stops under 15%, resumes only at 20%
        let bat = |pct: f64, ac: bool| DeviceState {
            battery_pct: Some(pct),
            on_ac: Some(ac),
            ..DeviceState::default()
        };
        assert!(p.check(&bat(16.0, false), 0.0).0);
        assert_eq!(
            p.check(&bat(14.0, false), 0.0).1,
            "battery at 14% (resumes at 20%)"
        );
        assert!(!p.check(&bat(18.0, false), 0.0).0);
        assert!(p.check(&bat(20.0, false), 0.0).0);
        assert!(p.check(&bat(5.0, true), 0.0).0); // plugged in
                                                  // thermal: stops at serious, resumes after the backoff once below
        let hot = DeviceState {
            thermal: Some(2),
            ..idle.clone()
        };
        assert_eq!(p.check(&hot, 100.0).1, "thermal state serious");
        let cool = DeviceState {
            thermal: Some(1),
            ..idle.clone()
        };
        assert_eq!(
            p.check(&cool, 130.0).1,
            "cooling down after a thermal limit"
        );
        assert!(p.check(&cool, 161.0).0);
        assert_eq!(p.last, (true, "ok".into()));
    }

    #[test]
    fn power_readers() {
        let laptop = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=4653155)\t42%; \
                      discharging; 3:12 remaining present: true\n";
        assert_eq!(
            parse_pmset_batt(laptop),
            PowerState {
                on_ac: Some(false),
                battery_pct: Some(42.0)
            }
        );
        let plugged = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining\n";
        assert_eq!(parse_pmset_batt(plugged).battery_pct, Some(100.0));
        assert_eq!(
            parse_pmset_batt("Now drawing from 'AC Power'\n"), // a desktop Mac
            PowerState {
                on_ac: Some(true),
                battery_pct: None
            }
        );
        assert_eq!(parse_pmset_batt("x 1234% y").battery_pct, Some(234.0));
        assert_eq!(
            parse_power_status(1, 128, 255),
            PowerState {
                on_ac: Some(true),
                battery_pct: None
            }
        );
        assert_eq!(
            parse_power_status(0, 8, 37),
            PowerState {
                on_ac: Some(false),
                battery_pct: Some(37.0)
            }
        );
        assert_eq!(parse_power_status(255, 255, 255), PowerState::default());
        let d = tempfile::tempdir().unwrap();
        for (name, files) in [
            ("AC", [("type", "Mains"), ("online", "0")]),
            ("BAT0", [("type", "Battery"), ("capacity", "64")]),
        ] {
            std::fs::create_dir(d.path().join(name)).unwrap();
            for (k, v) in files {
                std::fs::write(d.path().join(name).join(k), format!("{v}\n")).unwrap();
            }
        }
        assert_eq!(
            linux_power(d.path()),
            PowerState {
                on_ac: Some(false),
                battery_pct: Some(64.0)
            }
        );
        assert_eq!(linux_power(&d.path().join("none")), PowerState::default());
        // the same power state gets the same answer, whatever reads it
        let mut p = Policy::default();
        let s = DeviceState {
            on_ac: Some(false),
            battery_pct: Some(10.0),
            ..DeviceState::default()
        };
        assert!(!p.check(&s, 0.0).0);
    }

    #[test]
    fn default_route_link_type() {
        let table = "Iface\tDestination\tGateway\tFlags\n\
                     wlx0\t0000A8C0\t00000000\t0001\n\
                     wwan0\t00000000\t0100A8C0\t0003\n";
        assert_eq!(default_link(table), Some("cellular"));
        assert_eq!(default_link("Iface\tDestination\n"), None);
        assert_eq!(link_kind("wg0"), "vpn");
        assert_eq!(link_kind("no-such-if0"), "ethernet");
    }
}
