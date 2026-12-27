// SPDX-License-Identifier: AGPL-3.0-only
//! The paired devices, read from `$BRAHMA_HOME/devices.json` (docs/attach-protocol.md,
//! "Pairing"). `brahma device pair` and the Settings page write the file (brahma/devices/
//! registry.py, atomically, under a lock); the hub only reads it, and reads it again when its
//! bytes change, so a revoke closes the device's session within a watch period.
//!
//! ```text
//! {"secret": "<64 hex chars>", "devices": {"d-0123456789ab": {"name": ..., "created": ..., "revoked": ...}}}
//! ```
//!
//! A device's key is `wire::device_key(S, device id)`, where S is the node's mesh key when it has
//! one, else the `secret` (its hex text is the HKDF input). Without either no device can attach.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::Value;

use super::wire;

pub const FILE: &str = "devices.json";

pub fn valid_id(id: &str) -> bool {
    id.len() == 14
        && id.starts_with("d-")
        && id[2..]
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[derive(Clone, Debug, Default)]
pub struct Entry {
    pub name: String,
    pub revoked: bool,
}

/// Python's truth value, which registry.py's `revoked` checks use.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

pub struct Registry {
    path: PathBuf,
    mesh_key: Option<String>,
    secret: Option<String>,
    devices: BTreeMap<String, Entry>,
    seen: Option<Vec<u8>>,
}

impl Registry {
    pub fn new(home: PathBuf, mesh_key: Option<String>) -> Registry {
        let mut r = Registry {
            path: home.join(FILE),
            mesh_key: mesh_key.filter(|k| !k.is_empty()),
            secret: None,
            devices: BTreeMap::new(),
            seen: None,
        };
        r.load();
        r
    }

    fn on_disk(&self) -> Option<Vec<u8>> {
        std::fs::read(&self.path).ok()
    }

    /// True when the file's bytes changed since they were last read. The bytes are compared,
    /// not the mtime: two writes within the timestamp granularity share an mtime.
    pub fn changed(&self) -> bool {
        self.on_disk() != self.seen
    }

    /// Read the file again when another process (`brahma device pair`, the dashboard) wrote it.
    pub fn fresh(&mut self) -> &mut Registry {
        if self.changed() {
            self.load();
        }
        self
    }

    /// Read the file again. A missing or unreadable file means no devices.
    pub fn load(&mut self) {
        let raw = self.on_disk();
        let doc: Value = raw
            .as_deref()
            .and_then(|b| serde_json::from_slice(b).ok())
            .unwrap_or(Value::Null);
        self.secret = doc
            .get("secret")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        self.devices = doc
            .get("devices")
            .and_then(Value::as_object)
            .map(|m| {
                m.iter()
                    .filter(|(k, v)| valid_id(k) && v.is_object())
                    .map(|(k, v)| {
                        let name: String = v
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .chars()
                            .take(64)
                            .collect();
                        let revoked = truthy(v.get("revoked"));
                        (k.clone(), Entry { name, revoked })
                    })
                    .collect()
            })
            .unwrap_or_default();
        self.seen = raw;
    }

    /// (key, entry) of a paired device that is not revoked.
    pub fn lookup(&self, id: &str) -> Option<([u8; 32], Entry)> {
        if !valid_id(id) {
            return None;
        }
        let e = self.devices.get(id).filter(|e| !e.revoked)?;
        let root = self.mesh_key.as_ref().or(self.secret.as_ref())?;
        Some((wire::device_key(root, id), e.clone()))
    }

    pub fn allowed(&self, id: &str) -> bool {
        self.devices.get(id).is_some_and(|e| !e.revoked)
    }

    /// Paired devices that are not revoked.
    pub fn paired(&self) -> usize {
        self.devices.values().filter(|e| !e.revoked).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_keys_and_revocations() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join(FILE);
        std::fs::write(
            &f,
            r#"{"secret": "ab", "devices": {"d-0123456789ab": {"name": "Tab", "created": 1, "revoked": null},
               "d-111111111111": {"name": "Old", "revoked": 1700000000}, "bad": {}}}"#,
        )
        .unwrap();
        let mut r = Registry::new(dir.path().to_path_buf(), None);
        let (k, e) = r.lookup("d-0123456789ab").unwrap();
        assert_eq!(k, wire::device_key("ab", "d-0123456789ab"));
        assert_eq!(e.name, "Tab");
        assert!(r.lookup("d-111111111111").is_none() && r.lookup("bad").is_none());
        assert_eq!(r.paired(), 1);
        let with_mesh = Registry::new(dir.path().to_path_buf(), Some("mk".into()));
        assert_eq!(
            with_mesh.lookup("d-0123456789ab").unwrap().0,
            wire::device_key("mk", "d-0123456789ab")
        );
        assert!(!r.changed());
        std::fs::write(&f, r#"{"secret": "ab", "devices": {}}"#).unwrap();
        assert!(r.changed());
        r.load();
        assert!(!r.allowed("d-0123456789ab"));
    }
}
