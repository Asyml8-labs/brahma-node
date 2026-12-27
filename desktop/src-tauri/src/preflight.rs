// SPDX-License-Identifier: AGPL-3.0-only

pub fn disk(free: u64, core: u64, model: u64) -> Result<(), String> {
    let need = (core + model) * 6 / 5;
    if free < need {
        let missing = need - free;
        let gb = (missing + 1_000_000_000 - 1) / 1_000_000_000;
        Err(format!("Not enough disk space: free {} GB on this disk, then try again.", gb))
    } else {
        Ok(())
    }
}

pub fn os_version(os: &str, have: (u32, u32), min: (u32, u32)) -> Result<(), String> {
    if have < min {
        Err(format!("This version of OS is too old: update OS to {}.{} or later.", min.0, min.1))
    } else {
        Ok(())
    }
}

pub fn arch(have: &str, targets: &[&str]) -> Result<(), String> {
    if targets.contains(&have) {
        Ok(())
    } else {
        Err(format!("Brahma has no build for this processor ({}) yet.", have))
    }
}

pub fn network(bytes: u64, bytes_per_s: f64) -> Option<String> {
    if bytes_per_s <= 0.0 {
        return Some("The download server did not answer: check the internet connection, then try again.".to_string());
    }
    let seconds = bytes as f64 / bytes_per_s;
    if seconds > 600.0 {
        let minutes = (seconds / 60.0).ceil() as u32;
        return Some(format!("The download will take about {} minutes on this connection.", minutes));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_passes_with_room() {
        assert!(disk(10_000_000_000, 2_000_000_000, 1_000_000_000).is_ok());
    }

    #[test]
    fn disk_fails_with_the_gb_to_free() {
        let free: u64 = 1_000_000_000;
        let core: u64 = 2_000_000_000;
        let model: u64 = 1_000_000_000;
        let err = disk(free, core, model).unwrap_err();
        assert!(err.contains("Not enough disk space: free 3 GB on this disk, then try again."));
    }

    #[test]
    fn os_too_old_names_the_minimum() {
        let err = os_version("Linux", (1, 2), (3, 4)).unwrap_err();
        assert!(err.contains("This version of OS is too old: update OS to 3.4 or later."));
    }

    #[test]
    fn arch_without_a_build_names_it() {
        let err = arch("armv7", &["x86_64", "aarch64"]).unwrap_err();
        assert!(err.contains("Brahma has no build for this processor (armv7) yet."));
    }

    #[test]
    fn slow_network_warns_with_minutes() {
        let warn = network(10_000_000_000, 1_000_000.0).unwrap();
        assert!(warn.contains("The download will take about 167 minutes on this connection."));
    }

    #[test]
    fn dead_network_says_so() {
        let warn = network(1_000_000_000, 0.0).unwrap();
        assert!(warn.contains("The download server did not answer: check the internet connection, then try again."));
    }

    #[test]
    fn fast_network_is_quiet() {
        assert!(network(1_000_000_000, 100_000_000.0).is_none());
    }
}
