// SPDX-License-Identifier: AGPL-3.0-only

pub fn newest_libpython(names: &[String], ext: &str) -> Option<String> {
    let prefix = "libpython3.";
    let mut best: Option<(u32, String)> = None;

    for name in names {
        if !name.starts_with(prefix) {
            continue;
        }
        let rest = &name[prefix.len()..];
        if !rest.ends_with(ext) {
            continue;
        }
        let minor_str = &rest[..rest.len().saturating_sub(ext.len())];
        if minor_str.is_empty() || !minor_str.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let minor = match minor_str.parse::<u32>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some((cur_min, _)) = &best {
            if minor <= *cur_min {
                continue;
            }
        }
        best = Some((minor, name.clone()));
    }

    best.map(|(_, s)| s)
}

#[cfg(test)] mod tests {
    use super::newest_libpython;

    #[test]
    fn picks_3_12_over_3_9() {
        let names = [
            "libpython3.9.so".to_string(),
            "libpython3.12.so".to_string(),
        ];
        assert_eq!(newest_libpython(&names, ".so"), Some("libpython3.12.so".to_string()));
    }

    #[test]
    fn ignores_the_stable_abi_stub_and_others() {
        let names = [
            "libpython3.so".to_string(),
            "libpython3.9.so".to_string(),
            "libpython3.12.so.1.0".to_string(),
            "libpython3.12.so".to_string(),
        ];
        assert_eq!(newest_libpython(&names, ".so"), Some("libpython3.12.so".to_string()));
    }

    #[test]
    fn none_when_nothing_matches() {
        let names = ["libfoo3.9.so".to_string(), "libpython3.so".to_string()];
        assert_eq!(newest_libpython(&names, ".so"), None);
    }

    #[test]
    fn skips_overflowing_version_and_picks_valid_one() {
        let names = [
            "libpython3.12.so".to_string(),
            "libpython3.99999999999999999999999999999999999999.so".to_string(),
        ];
        assert_eq!(newest_libpython(&names, ".so"), Some("libpython3.12.so".to_string()));
    }
}
