// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! The enterprise sign-in methods, the Rust side of brahma/ee, under the commercial license in
//! LICENSE.md here. They load only with a license that covers them (auth/license.rs), as brahma/ee does.
//!
//! ```text
//! saml.rs   SAML 2.0 single sign-on (xml.rs parses and canonicalizes, der.rs reads the
//!           pinned certificates; both are in the shared core)
//! vc/       wallet sign-in: OpenID4VP 1.0 with SD-JWT VC and W3C credentials
//! ```

pub mod saml;
pub mod vc;

use super::config::Config;
use super::license::Installed;
use super::methods::Method;
use super::net::Fetch;
use std::sync::Arc;

/// The enterprise features, each a config section and a license feature.
pub const FEATURES: &[&str] = &["saml", "vc"];

fn set_up(cfg: &Config, feature: &str) -> bool {
    !cfg.section(feature).is_empty()
}

/// The enterprise sign-in methods the config sets up, by feature. Each is offered only while the
/// installed license covers its feature ([`licensed`]): a license that expires or is replaced takes
/// effect on the next request, without a restart.
pub fn configured(
    cfg: &Config,
    fetch: &Arc<dyn Fetch>,
) -> Vec<(&'static str, Vec<Arc<dyn Method>>)> {
    FEATURES
        .iter()
        .filter(|f| set_up(cfg, f))
        .map(|&feature| {
            let methods = match feature {
                "saml" => saml::methods(cfg),
                _ => vc::methods(cfg, &vc::Shared::new(fetch.clone())),
            };
            (feature, methods)
        })
        .collect()
}

/// Of `configured`, the methods the license covers now (ee.load_methods).
pub fn licensed(
    configured: &[(&'static str, Vec<Arc<dyn Method>>)],
    lic: &Installed,
) -> Vec<Arc<dyn Method>> {
    configured
        .iter()
        .filter(|(f, _)| lic.has(f))
        .flat_map(|(_, m)| m.iter().cloned())
        .collect()
}

/// The enterprise sign-in methods the license allows and the config sets up (ee.load_methods).
pub fn load_methods(cfg: &Config, fetch: &Arc<dyn Fetch>, lic: &Installed) -> Vec<Arc<dyn Method>> {
    licensed(&configured(cfg, fetch), lic)
}

/// Enterprise methods that are set up but not loaded, and why, for the team page (ee.held_back).
pub fn held_back(cfg: &Config, lic: &Installed) -> Vec<(String, String)> {
    FEATURES
        .iter()
        .filter(|f| set_up(cfg, f) && !lic.has(f))
        .map(|f| {
            let why = if lic.current().is_some() {
                format!("the installed license does not include {f}")
            } else {
                lic.problem().unwrap_or_else(|| {
                    "no commercial license is installed (brahma license install <file>)".into()
                })
            };
            (f.to_string(), why)
        })
        .collect()
}
