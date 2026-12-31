// SPDX-License-Identifier: AGPL-3.0-only
//! "Suggest a connector": what the user typed goes to Asyml8 when they press Send, and nothing else does
//! (supabase/functions/suggest-connector). The request is not signed, so it doesn't say which node sent it.

use super::{Refusal, Res};
use crate::mybrahma::{api, store::Store};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

/// The refusals of the function, in words for the user. The dialog keeps what they typed.
fn words(e: &api::MsError) -> Refusal {
    match e.code.as_str() {
        "name" => Refusal::Bad("Give the service's name, in at most 80 characters.".into()),
        "why" | "too_large" => {
            Refusal::Bad("Keep what you'd use it for under 1,000 characters.".into())
        }
        "email" => Refusal::Bad("That email address doesn't look right.".into()),
        "rate_limited" => {
            Refusal::Failed("You've sent several suggestions. Try again in an hour.".into())
        }
        "busy" => Refusal::Failed(
            "Many people are sending suggestions right now. Try again in an hour.".into(),
        ),
        "unreachable" => Refusal::Failed(
            "Couldn't reach Asyml8. Check your internet connection, then press Send again.".into(),
        ),
        _ => Refusal::Failed(
            "Asyml8 couldn't take the suggestion. Try again later, or write to hello@asyml8.com."
                .into(),
        ),
    }
}

pub(super) async fn send(home: &Path, name: &str, why: &str, email: &str) -> Res<Value> {
    if name.trim().is_empty() {
        return Err(words(&api::MsError::new("name")));
    }
    let base = api::base_url(&Store::new(home).config(), None).map_err(Refusal::Failed)?;
    let client = api::Client::new(base, Arc::new(api::Http::new()));
    client
        .unsigned(
            api::SUGGEST_CONNECTOR,
            &json!({"name": name.trim(), "why": why.trim(), "email": email.trim()}),
        )
        .await
        .map_err(|e| {
            log::warn!("connectors: a suggestion wasn't sent: {}", e.code);
            words(&e)
        })?;
    Ok(json!({"sent": true}))
}
