// SPDX-License-Identifier: AGPL-3.0-only
//! Brahma's expert data plane in Rust.
//!
//! * `brahma-expertd` (src/bin): a separate process that serves `DispatchExpertBatch` and
//!   `FetchExpert` from memory-mapped expert files, on a persistent
//!   compute pool, over gRPC/HTTP-2 (tonic) and, when both sides support it, QUIC. Same wire
//!   contract and the same mesh security as the Python node (`brahma/node.py`, `brahma/rpc.py`).
//! * `client`: the fan-out a token node uses for one layer (one call per host, concurrently,
//!   hedged, first answer per expert wins), exposed to Python as `brahma._native.DataPlane`.

pub mod agents;
pub mod asknode;
pub mod auth;
pub mod blake2b;
pub mod bot;
pub mod bridge;
pub mod canon;
pub mod chat;
pub mod chatapi;
pub mod chatplace;
pub mod chats;
pub mod client;
pub mod coact;
pub mod code;
pub mod compute;
pub mod connectors;
pub mod control;
pub mod controlfile;
pub mod coordinator;
pub mod dashfront;
pub mod devices;
pub mod discovery;
pub mod expertd;
pub mod fedcert;
pub mod federation;
pub mod filelock;
pub mod gateway;
pub mod generate;
pub mod graphplace;
pub mod gzip;
pub mod hashring;
pub mod hedging;
pub mod hexastore;
pub mod hosting;
pub mod hyperplace;
pub mod inuse;
pub mod jsonapi;
pub mod lanmesh;
pub mod leases;
pub mod limits;
pub mod linkwatch;
pub mod mcpserver;
pub mod membership;
pub mod meshca;
pub mod meshprofile;
pub mod meshremote;
pub mod mybrahma;
pub mod netplace;
pub mod nettwin;
pub mod pages;
pub mod placement;
pub mod plugins;
pub mod policy;
pub mod pool;
pub mod precision;
pub mod publicnet;
pub mod quant;
pub mod quic;
pub mod receipts;
pub mod registry;
pub mod relay;
pub mod routestats;
pub mod routing;
pub mod seeding;
pub mod senses;
pub mod server;
pub mod store;
pub mod sysmem;
pub mod teamfront;
pub mod telemetry;
pub mod terminal;
pub mod tls;
pub mod toolcalls;
pub mod triplestore;
pub mod usage;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[allow(clippy::all)]
pub mod pb {
    tonic::include_proto!("cluster_mesh");
}
