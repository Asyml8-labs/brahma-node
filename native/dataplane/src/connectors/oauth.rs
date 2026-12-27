// SPDX-License-Identifier: AGPL-3.0-only
//! Signing in to a remote connector on the service's own page (OAuth 2.1, as MCP asks for it).
//!
//! Brahma registers itself with the service for each sign-in (RFC 7591), so no key of ours ships
//! with the app. The answer comes back to a listener on a free port of 127.0.0.1, opened for that
//! one sign-in and closed after it: the dashboard's own port and its key take no part. The tokens
//! are sealed on this machine (store.rs), are never logged and never reach the page or the chat.
//! The protocol itself (discovery, PKCE, refresh) is the SDK's.

use super::catalog::SignIn;
use super::store::Store;
use super::{blocking, Refusal};
use async_trait::async_trait;
use futures::StreamExt as _;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::Url;
use rmcp::transport::auth::{
    AuthClient, AuthError, AuthorizationCallback, AuthorizationManager,
    AuthorizationMetadataSource, CredentialStore, OAuthAddressPolicy, OAuthClientConfig,
    OAuthHttpClient, OAuthHttpClientError, OAuthHttpClientFuture, OAuthHttpRedirectPolicy,
    OAuthHttpRequest, StoredCredentials,
};
use serde::{Deserialize, Serialize};
use std::future::IntoFuture as _;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// How long the service's page may stay open before the sign-in is given up.
pub const WAIT: Duration = Duration::from_secs(600);
const REQUEST: Duration = Duration::from_secs(30);
const MOST: usize = 1 << 20;
const REDIRECTS: usize = 5;

/// What a connector that is not signed in answers.
pub const SIGN_IN: &str = "sign in to use it (Connectors, Sign in)";

/// Whether the service turned the sign-in down, by the SDK's words for it.
pub fn refused(error: &str) -> bool {
    [
        "Auth required",
        "authorization required",
        "refresh token was rejected",
    ]
    .iter()
    .any(|w| error.contains(w))
}

// -- the requests ---------------------------------------------------------------------------------

/// The SDK's requests over Brahma's own TLS settings. A service's description of its sign-in names
/// other addresses: one inside this machine or its network is not contacted, unless the connector
/// itself is there.
struct Http {
    policy: OAuthAddressPolicy,
    follow: reqwest::Client,
    stop: reqwest::Client,
}

struct Public(OAuthAddressPolicy);

impl Resolve for Public {
    fn resolve(&self, name: Name) -> Resolving {
        let policy = self.0;
        Box::pin(async move {
            let found = tokio::net::lookup_host((name.as_str(), 0)).await?;
            let kept: Vec<_> = found
                .filter(|a| policy.allows_resolved_ip(a.ip()))
                .collect();
            if kept.is_empty() {
                return Err(format!("{} has no address to use", name.as_str()).into());
            }
            Ok(Box::new(kept.into_iter()) as Addrs)
        })
    }
}

impl Http {
    fn new(base: &Url) -> Result<Http, String> {
        let policy = OAuthAddressPolicy::new(base);
        let client = |redirect| {
            reqwest::Client::builder()
                .timeout(REQUEST)
                .redirect(redirect)
                .no_proxy()
                .dns_resolver(Arc::new(Public(policy)))
                .tls_backend_preconfigured(crate::auth::net::client_config()?)
                .build()
                .map_err(|e| e.to_string())
        };
        let follow = reqwest::redirect::Policy::custom(move |a| {
            if a.previous().len() > REDIRECTS || !policy.allows_url(a.url()) {
                a.error("a redirect that is not followed")
            } else {
                a.follow()
            }
        });
        Ok(Http {
            policy,
            follow: client(follow)?,
            stop: client(reqwest::redirect::Policy::none())?,
        })
    }

    async fn send(
        &self,
        r: OAuthHttpRequest,
    ) -> Result<http::Response<Vec<u8>>, OAuthHttpClientError> {
        let client = match r.redirect_policy {
            OAuthHttpRedirectPolicy::Follow => &self.follow,
            _ => &self.stop,
        };
        let request = reqwest::Request::try_from(r.request)?;
        if !self.policy.allows_url(request.url()) {
            return Err(format!("{} is not contacted", request.url()).into());
        }
        let got = client.execute(request).await?;
        let mut out = http::Response::builder().status(got.status());
        for (k, v) in got.headers() {
            out = out.header(k, v);
        }
        let mut body = Vec::new();
        let mut parts = got.bytes_stream();
        while let Some(part) = parts.next().await {
            body.extend_from_slice(&part?);
            if body.len() > MOST {
                return Err("the answer is too large".into());
            }
        }
        Ok(out.body(body)?)
    }
}

impl OAuthHttpClient for Http {
    fn execute(&self, request: OAuthHttpRequest) -> OAuthHttpClientFuture<'_> {
        Box::pin(self.send(request))
    }
}

// -- what is kept ---------------------------------------------------------------------------------

/// A sign-in as it is sealed on this machine. Some services give their client a secret even when
/// it asks for none (Supabase, GitLab, Miro), and want it with each refresh.
#[derive(Serialize, Deserialize)]
struct Kept {
    client_secret: Option<String>,
    redirect_uri: String,
    credentials: StoredCredentials,
}

struct Vault {
    store: Store,
    id: String,
    client_secret: Option<String>,
    redirect_uri: String,
}

fn load(store: &Store, id: &str) -> Option<Kept> {
    serde_json::from_slice(&store.sign_in(id)?).ok()
}

fn vault_error(e: Refusal) -> AuthError {
    AuthError::CredentialStoreError(e.to_string())
}

#[async_trait]
impl CredentialStore for Vault {
    async fn load(&self) -> Result<Option<StoredCredentials>, AuthError> {
        let (store, id) = (self.store.clone(), self.id.clone());
        blocking(move || Ok(load(&store, &id).map(|k| k.credentials)))
            .await
            .map_err(vault_error)
    }

    async fn save(&self, credentials: StoredCredentials) -> Result<(), AuthError> {
        let kept = serde_json::to_vec(&Kept {
            client_secret: self.client_secret.clone(),
            redirect_uri: self.redirect_uri.clone(),
            credentials,
        })
        .map_err(|e| AuthError::CredentialStoreError(e.to_string()))?;
        let (store, id) = (self.store.clone(), self.id.clone());
        blocking(move || store.set_sign_in(&id, &kept))
            .await
            .map_err(vault_error)
    }

    async fn clear(&self) -> Result<(), AuthError> {
        let (store, id) = (self.store.clone(), self.id.clone());
        blocking(move || store.sign_out(&id))
            .await
            .map_err(vault_error)
    }
}

// -- the connection -------------------------------------------------------------------------------

/// The SDK's manager for `url`, knowing where the service signs people in.
async fn manager(url: &str) -> Result<AuthorizationManager, String> {
    let base: Url = url.parse().map_err(|_| format!("not an address: {url}"))?;
    let http = Arc::new(Http::new(&base)?);
    let text = |e: AuthError| e.to_string();
    let mut m = AuthorizationManager::new_with_oauth_http_client(base, http)
        .await
        .map_err(text)?;
    // The `iss` of an answer tells two services' answers apart. Here each sign-in has its own
    // client and its own port, which does the same (RFC 9700, 4.4.2), and some services send none.
    m.set_allow_missing_response_issuer(true);
    let found = m.resolve_metadata().await.map_err(text)?;
    if found.source == AuthorizationMetadataSource::LegacyEndpointFallback {
        return Err("the service does not say where to sign in".into());
    }
    m.set_metadata(found.metadata);
    Ok(m)
}

/// `client` with the connector's tokens: refreshed when they run out, and sealed again.
pub async fn signed_in(
    store: &Store,
    id: &str,
    url: &str,
    client: reqwest::Client,
) -> Result<AuthClient<reqwest::Client>, String> {
    let (s, i) = (store.clone(), id.to_string());
    let kept = blocking(move || Ok(load(&s, &i)))
        .await
        .map_err(|e| e.to_string())?
        .ok_or(SIGN_IN)?;
    let mut m = manager(url).await?;
    let mut config = OAuthClientConfig::new(&kept.credentials.client_id, &kept.redirect_uri);
    config.client_secret = kept.client_secret.clone();
    m.configure_client(config).map_err(|e| e.to_string())?;
    m.set_credential_store(Vault {
        store: store.clone(),
        id: id.into(),
        client_secret: kept.client_secret,
        redirect_uri: kept.redirect_uri,
    });
    Ok(AuthClient::new(client, m))
}

// -- signing in -----------------------------------------------------------------------------------

/// A sign-in that waits for the person on the service's page.
pub struct Waiting {
    /// the service's page
    pub url: String,
    state: String,
    listener: TcpListener,
    manager: AuthorizationManager,
}

/// Whether the browser may be sent to `page`, which the service chose: https, or http on this
/// machine. Never a `javascript:` address, whatever host it names.
fn opens(page: &Url) -> bool {
    match page.scheme() {
        "https" => true,
        "http" => page.host_str() == Some("127.0.0.1"),
        _ => false,
    }
}

/// Register with the service and make the address of its sign-in page.
pub async fn begin(store: &Store, id: &str, url: &str, ask: &SignIn) -> Result<Waiting, String> {
    let text = |e: AuthError| e.to_string();
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .await
        .map_err(|e| e.to_string())?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let back = format!("http://127.0.0.1:{port}/callback");
    let mut m = manager(url).await?;
    let own: Vec<&str> = ask.scopes.iter().map(String::as_str).collect();
    let scopes = m.select_initial_scopes(&own).await;
    let scopes: Vec<&str> = scopes.iter().map(String::as_str).collect();
    let client = m
        .register_client("Brahma", &back, &scopes)
        .await
        .map_err(text)?;
    m.set_credential_store(Vault {
        store: store.clone(),
        id: id.into(),
        client_secret: client.client_secret,
        redirect_uri: client.redirect_uri,
    });
    let page = m.get_authorization_url(&scopes).await.map_err(text)?;
    let parsed: Url = page.parse().map_err(|_| "a bad sign-in address")?;
    if !opens(&parsed) {
        return Err("the service's sign-in page is not https".into());
    }
    let state = parsed.query_pairs().find(|(k, _)| k == "state");
    let state = state.map(|(_, v)| v.into_owned()).unwrap_or_default();
    Ok(Waiting {
        url: page,
        state,
        listener,
        manager: m,
    })
}

impl Waiting {
    /// Wait for the service to send the person back, and keep the tokens it gives. `name` is the
    /// connector's, for the page the person is left on.
    pub async fn finish(self, name: &str) -> Result<(), String> {
        let Waiting {
            state,
            listener,
            manager,
            ..
        } = self;
        let (tx, mut rx) = mpsc::channel(4);
        let app = axum::Router::new().route(
            "/callback",
            axum::routing::get(move |uri: http::Uri| {
                let tx = tx.clone();
                async move {
                    let (reply, page) = tokio::sync::oneshot::channel();
                    let _ = tx.send((uri, reply)).await;
                    page.await
                        .unwrap_or_else(|_| page_of("This sign-in is over", &[CLOSE]))
                }
            }),
        );
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let served = tokio::spawn(
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = stopped.await;
                })
                .into_future(),
        );
        let answer = async {
            while let Some((uri, reply)) = rx.recv().await {
                let url = format!("http://127.0.0.1{uri}");
                let Ok(url) = url.parse::<Url>() else {
                    continue;
                };
                let part = |k: &str| {
                    let mut all = url.query_pairs();
                    all.find(|(n, _)| n == k).map(|(_, v)| v.into_owned())
                };
                // any page can send a browser here: only the answer to this sign-in counts
                if state.is_empty() || part("state").as_ref() != Some(&state) {
                    let _ = reply.send(page_of(
                        "This is not the sign-in Brahma is waiting for",
                        &[CLOSE],
                    ));
                    continue;
                }
                let done = match part("error") {
                    Some(e) if e == "access_denied" => Err("the sign-in was declined".into()),
                    Some(e) => Err(part("error_description").unwrap_or(e)),
                    None => exchange(&manager, url.as_str()).await,
                };
                let _ = reply.send(match &done {
                    Ok(()) => page_of(&format!("Brahma is signed in to {name}"), &[CLOSE]),
                    Err(e) => page_of(
                        &format!("Brahma could not sign in to {name}"),
                        &[e, "Close this tab and try again in Brahma."],
                    ),
                });
                return done;
            }
            Err("the sign-in stopped".into())
        };
        let done = tokio::time::timeout(WAIT, answer)
            .await
            .unwrap_or_else(|_| Err("nobody signed in within 10 minutes".into()));
        let _ = stop.send(());
        let _ = tokio::time::timeout(Duration::from_secs(2), served).await;
        done
    }
}

async fn exchange(manager: &AuthorizationManager, url: &str) -> Result<(), String> {
    let text = |e: AuthError| e.to_string();
    let c = AuthorizationCallback::from_redirect_url(url).map_err(text)?;
    manager
        .exchange_code_for_token_with_issuer(&c.code, &c.csrf_token, c.issuer.as_deref())
        .await
        .map_err(text)?;
    Ok(())
}

const CLOSE: &str = "You can close this tab.";

/// The page the person is left on. It runs nothing, loads nothing and tells no one its address.
/// What a service or the person wrote is shown as text, and a long reason gets a smaller drawing
/// above it, to leave it room.
fn page_of(title: &str, lines: &[&str]) -> http::Response<axum::body::Body> {
    let text = |s: &str| {
        let s: String = s.chars().take(500).collect();
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    let long = lines.iter().chain([&title]).any(|s| s.chars().count() > 90);
    let lines: String = lines
        .iter()
        .map(|s| format!("<p>{}</p>", text(s)))
        .collect();
    let html = include_str!("../pages/signed-in.html")
        .replace("__SIZE__", if long { "long" } else { "" })
        .replace("__TITLE__", &text(title))
        .replace("__TEXT__", &lines);
    http::Response::builder()
        .header("content-type", "text/html; charset=utf-8")
        .header("cache-control", "no-store")
        .header("referrer-policy", "no-referrer")
        .header(
            "content-security-policy",
            "default-src 'none'; style-src 'unsafe-inline'",
        )
        .body(html.into())
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "oauth_tests.rs"]
mod tests;
