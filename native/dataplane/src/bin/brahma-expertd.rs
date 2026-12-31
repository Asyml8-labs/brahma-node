// SPDX-License-Identifier: AGPL-3.0-only
//! brahma-expertd: the node's gRPC front. Every Brahma node (brahma/node.py) spawns one: it owns
//! the node's LAN port and federation port, serves the expert data plane natively and passes the
//! rest to the Python node over the loopback bridge (bridge.rs) after its trust gate.
//!
//! ```text
//! brahma-expertd --listen HOST:PORT --control 127.0.0.1:0 [--insecure-lan] [--threads N]
//!                [--queue-rows R] [--quic 0.0.0.0:0] [--federation ADDR --fed-cert PEM --fed-key PEM]
//!                [--chats] [--dense-precision P] [--kv-cache T] [--dense-threads N]
//!                [--max-sessions N] [--prompt-chunk-ms MS] [--prefix-cache-mb MB] [--context-mb MB] [--speculate on|off]
//!                [--mtp auto|on|off]
//!                [--home DIR] [--knowledge-db FILE [--knowledge on|off]
//!                 [--knowledge-extractor patterns|model] [--knowledge-schema DIR] [--knowledge-inject on|off]]
//!                [--chat-placement on|off]
//! brahma-expertd fingerprint            # the mesh CA fingerprint for BRAHMA_CLUSTER_KEY
//! brahma-expertd eyes doctor|look|watch ...  # the camera's commands (senses/eyes.rs)
//! brahma-expertd media-parse            # opens one attached file for the node, which starts it
//! brahma-expertd senses [--parent PID] ...   # the voice and camera host (senses/mod.rs)
//! brahma-expertd receipts list|verify|export [--limit N] [--batches] LOG...   # brahma receipts
//! brahma-expertd seed-manifest build|verify ...   # seeding release tooling (seeding/cli.rs)
//! brahma-expertd seed-keys [--key K]...           # the trusted seeding release keys
//! brahma-expertd mybrahma HOME          # one Mybrahma action for the CLI (mybrahma/mod.rs)
//! brahma-expertd seed-fetch DEST --origin URL ...  # the model library's download (brahma/library.py)
//! brahma-expertd https --home H --port P [--identity-home I] [--domain D] [--bind B] [--renew | --keep]
//! brahma-expertd agent-relay SOCKET PORT -- PROGRAM ...   # in an agent's sandbox (agents/door.rs)
//! brahma-expertd agent-watch FOLDER     # beside an agent's run (agents/tree.rs)
//! ```
//!
//! `https` prints the node HTTPS name's status as one JSON line (docs/node-https.md), the state
//! the node's devices hub keeps in `H/https/`; with `--renew` it first publishes the LAN addresses
//! and asks for a new certificate. The Edge Functions URL comes from `BRAHMA_NODE_API`.
//!
//! The mesh key comes from the environment (`BRAHMA_CLUSTER_KEY`), never the command line, so it
//! does not show in `ps`. Without one the LAN listener must be on loopback (plaintext), or
//! `--insecure-lan` given, as the Python node allowed. When another program holds the LAN port a
//! free one is taken (the ready line says which); the federation port never moves. On start it
//! prints one JSON line (`{"ready": ...}`) to stdout, or `{"ready": false, "error": ...}`.
//!
//! With `--control` (a loopback address) the first line of stdin is the control channel's secret
//! in hex (control.rs); the node writes it there so it shows in no command line. The node then
//! keeps stdin open: when it closes, the node is gone (however it ended, on every platform), and
//! expertd exits.
//!
//! With `--control-file HOME` as well, nobody supervises it: it makes its own control secret and
//! publishes the channel in HOME/run/control.json (controlfile.rs, 0600) for other programs of
//! the same user, reads nothing from stdin, and takes the file back when it stops.
//!
//! `--chats` runs the node's token loop here (chat/node.rs): every reply on the node's models,
//! which the node names over the control channel (`chat_models`) once their files are checked.
//! The options after it are the node's own (config.py), so a model runs as the node asked.
//! `--generate` takes the settings of the generation service (generate/service.rs) as JSON, and turns
//! it on; `models` lists and installs its models (generate/install.rs).
//! `--home` is BRAHMA_HOME (the layer cake's layers.json, and the models that read
//! attached pictures and recordings: brahma-media); `--knowledge-db` is the
//! knowledge layer's file (chat/knowledge.rs: facts read out of finished replies) and `--knowledge`
//! whether it reads from the start (the control op `knowledge` turns it on or off later).

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use brahma_dataplane::chat::knowledge;
use brahma_dataplane::chat::node::Settings;
use brahma_dataplane::connectors::files::MEDIA_PARSE;
use brahma_dataplane::{
    bot, chats, code, compute, connectors, controlfile, expertd, mcpserver, meshca, mybrahma,
    plugins, receipts, senses,
};
use brahma_media::extract::Extractor;
use brahma_media::limits::Times;
use brahma_media::models::Installed;
use brahma_media::parser::Parser;

/// `log::` lines go to stderr, which the node writes to its own log. Without a logger they are
/// dropped, and a stopped listener would say nothing.
struct Stderr;

impl log::Log for Stderr {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Info
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("brahma-expertd: {}: {}", r.level(), r.args());
        }
    }
    fn flush(&self) {}
}

static LOGGER: Stderr = Stderr;

fn usage() -> ! {
    eprintln!("usage: brahma-expertd --listen ADDR [--control ADDR [--control-file HOME]] [--insecure-lan] [--threads N] [--queue-rows R] [--quic ADDR] [--federation ADDR --fed-cert PEM --fed-key PEM] [--chats [--dense-precision P] [--kv-cache T] [--dense-threads N] [--max-sessions N] [--prompt-chunk-ms MS] [--prefix-cache-mb MB] [--context-mb MB] [--speculate on|off] [--mtp auto|on|off] [--home DIR] [--knowledge-db FILE [--knowledge on|off] [--knowledge-extractor patterns|model] [--knowledge-schema DIR] [--knowledge-inject on|off]]] [--generate JSON] [--chat-placement on|off] | fingerprint | models list|add NAME [--keep-source] | senses [--parent PID] | eyes doctor|look|watch | receipts list|verify|export [--limit N] [--batches] LOG... | seed-manifest build|verify ... | seed-keys [--key K]... | seed-fetch DEST --origin URL ... | mybrahma HOME | https --home H --port P [--identity-home I] [--domain D] [--bind B] [--renew | --keep] | plugins ACTION [ID [VALUE]] | connectors [ACTION [ID]] | files [--read-only] -- DIR... | bot [--browser user|bot] [--allow-site HOST] [--auto] [--max-steps N] -- TASK | code init|new|lint|status|run [NAME] ... | mcp serve | review [--repo DIR] [--base REV | --staged | --diff FILE] [--tests CMD] [--effort E] [--timeout S]");
    std::process::exit(2)
}

fn default_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Ok(o) = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.perflevel0.physicalcpu"])
            .output()
        {
            if let Ok(n) = String::from_utf8_lossy(&o.stdout).trim().parse::<usize>() {
                return n.max(1);
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// The control secret: the first line of stdin, hex.
fn read_secret() -> Vec<u8> {
    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
    match hex::decode(line.trim()) {
        Ok(s) if s.len() >= brahma_dataplane::control::MIN_SECRET => s,
        _ => {
            eprintln!(
                "brahma-expertd: --control needs a secret of at least {} bytes, hex, on the first line of stdin",
                brahma_dataplane::control::MIN_SECRET
            );
            std::process::exit(2)
        }
    }
}

/// What reads the files attached to chats: this program again as the parser, and the models
/// installed under `home`.
fn attachments(home: &Path, threads: usize) -> Option<Arc<Extractor>> {
    let program = std::env::current_exe()
        .map_err(|e| eprintln!("brahma-expertd: attached files can't be read: {e}"))
        .ok()?;
    let parser = Parser::new(program, vec![MEDIA_PARSE.into()]);
    let models = Installed::new(home, threads);
    Some(Arc::new(Extractor::new(
        Arc::new(parser),
        Arc::new(models),
        Times::default(),
    )))
}

/// Ends the process without running exit handlers. ggml's Metal teardown is one of them, and it
/// aborts if GPU memory is still held, which it was here even though ggml-sys has a handler that
/// frees it first. The likely reason: a stopping node asks for a shutdown and closes our stdin at
/// the same moment, so two threads end us at once and the teardown can start before the memory is
/// freed. The system takes it all back anyway. The agents' runs are stopped first: the programs
/// they started end with them.
fn leave() -> ! {
    brahma_dataplane::agents::host::stop_all();
    unsafe { libc::_exit(0) }
}

/// `brahma-expertd https ...`: the node HTTPS name's status (and a renewal on `--renew`). `--keep`
/// keeps the name published and its certificate fresh until stdin ends (the chat's phone listener,
/// brahma/phone.py), with a line for each change.
fn https(args: &[String]) {
    use brahma_dataplane::devices::https::{Config, Manager};
    let (mut home, mut ident, mut domain, mut bind, mut port, mut renew, mut keep) = (
        None::<PathBuf>,
        None::<PathBuf>,
        None,
        None,
        None::<u16>,
        false,
        false,
    );
    let mut it = args.iter().cloned();
    while let Some(a) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--home" => home = Some(val().into()),
            "--identity-home" => ident = Some(val().into()),
            "--domain" => domain = Some(val()),
            "--bind" => bind = Some(val()),
            "--port" => port = Some(val().parse().unwrap_or_else(|_| usage())),
            "--renew" => renew = true,
            "--keep" => keep = true,
            _ => usage(),
        }
    }
    let home = home.unwrap_or_else(|| usage());
    let cfg = Config {
        identity_home: ident.unwrap_or_else(|| home.clone()),
        home,
        api: std::env::var("BRAHMA_NODE_API")
            .ok()
            .filter(|a| !a.is_empty()),
        domain,
        tls_port: port.unwrap_or_else(|| usage()),
        bind,
        cgnat: true,
    };
    let m = match Manager::new(&cfg) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", serde_json::json!({ "error": e }));
            std::process::exit(1)
        }
    };
    if keep {
        std::thread::spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            std::process::exit(0);
        });
    }
    if (renew || keep) && m.api.is_some() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async {
            let mut told = String::new();
            let mut tell = || {
                let line = m.status().to_string();
                if line != told {
                    println!("{line}");
                    told = line;
                }
            };
            while keep {
                tell(); // a certificate from an earlier run is there at once
                m.step().await;
                tell();
                tokio::time::sleep(std::time::Duration::from_secs_f64(m.next_wake())).await;
            }
            m.publish(true).await;
            m.renew().await;
        });
    }
    println!("{}", m.status());
}

fn main() {
    #[cfg(unix)]
    {
        use brahma_dataplane::agents::launch;
        let args: Vec<_> = std::env::args_os().skip(1).collect();
        if args.first().is_some_and(|a| a == "agent-start") {
            std::process::exit(launch::start(&args[1..]));
        }
        launch::from_this_program();
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    // first of all: a parser handles files nobody vouches for, so it should hold nothing
    if args.first().map(String::as_str) == Some(MEDIA_PARSE) {
        brahma_media::parser::child_main();
    }
    let key = std::env::var("BRAHMA_CLUSTER_KEY")
        .ok()
        .filter(|k| !k.is_empty());
    #[cfg(unix)]
    if args.first().map(String::as_str) == Some("agent-relay") {
        std::process::exit(brahma_dataplane::agents::outside::relay(&args[1..]));
    }
    #[cfg(unix)]
    if args.first().map(String::as_str) == Some("agent-watch") {
        std::process::exit(brahma_dataplane::agents::outside::watch(&args[1..]));
    }
    if args.first().map(String::as_str) == Some("receipts") {
        std::process::exit(receipts::cli(&args[1..]));
    }
    if let Some(name @ ("senses" | "eyes")) = args.first().map(String::as_str) {
        let _ = log::set_logger(&LOGGER).map(|()| log::set_max_level(log::LevelFilter::Info));
        let code = match name {
            "senses" => senses::run(&args[1..]),
            _ => senses::eyes::cli(&args[1..]),
        };
        // SAFETY: ends the process at once: the models' threads may still run (see `leave`)
        unsafe { libc::_exit(code) }
    }
    if args.first().map(String::as_str) == Some("models") {
        std::process::exit(brahma_dataplane::generate::install::cli(&args[1..]));
    }
    if let Some(cmd @ ("seed-manifest" | "seed-keys" | "seed-fetch")) =
        args.first().map(String::as_str)
    {
        std::process::exit(brahma_dataplane::seeding::cli::main(cmd, &args[1..]));
    }
    if args.first().map(String::as_str) == Some("mybrahma") {
        std::process::exit(mybrahma::cli(&args[1..]));
    }
    if args.first().map(String::as_str) == Some("plugins") {
        std::process::exit(plugins::cli::plugins(&chats::default_home(), &args[1..]));
    }
    if args.first().map(String::as_str) == Some("connectors") {
        std::process::exit(connectors::cli::main(&chats::default_home(), &args[1..]));
    }
    if args.first().map(String::as_str) == Some("files") {
        std::process::exit(connectors::files::main(&args[1..]));
    }
    if args.first().map(String::as_str) == Some("bot") {
        std::process::exit(bot::cli::main(&chats::default_home(), &args[1..]));
    }
    if args.first().map(String::as_str) == Some("mcp") {
        std::process::exit(mcpserver::main(&chats::default_home(), &args[1..]));
    }
    if args.first().map(String::as_str) == Some("code") {
        std::process::exit(code::cli::main(&chats::default_home(), &args[1..]));
    }
    if args.first().map(String::as_str) == Some("review") {
        std::process::exit(plugins::cli::review(&chats::default_home(), &args[1..]));
    }
    if args.first().map(String::as_str) == Some("fingerprint") {
        match key.as_deref().map(meshca::fingerprint) {
            Some(Ok(fp)) => println!("{fp}"),
            _ => {
                eprintln!("BRAHMA_CLUSTER_KEY is not set");
                std::process::exit(1)
            }
        }
        return;
    }
    if args.first().map(String::as_str) == Some("https") {
        return https(&args[1..]);
    }
    let mut listen: Option<SocketAddr> = None;
    let mut control: Option<SocketAddr> = None;
    let mut control_file: Option<PathBuf> = None;
    let mut threads = default_threads();
    let mut queue_rows: Option<usize> = None;
    let mut quic: Option<SocketAddr> = None;
    let mut insecure_lan = false;
    let mut chats = false;
    let mut chat = Settings::default();
    let mut knowledge = knowledge::Settings {
        db: PathBuf::new(),
        extractor: knowledge::Extractor::Patterns,
        schema: None,
        inject: false,
    };
    let mut generate: Option<brahma_dataplane::generate::service::Settings> = None;
    // chatplace.rs: off, this node neither hands its chats to LAN members nor takes theirs
    let mut chat_placement = true;
    let (mut fed, mut fed_cert, mut fed_key): (
        Option<SocketAddr>,
        Option<PathBuf>,
        Option<PathBuf>,
    ) = (None, None, None);
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--listen" => listen = Some(val().parse().unwrap_or_else(|_| usage())),
            "--control" => control = Some(val().parse().unwrap_or_else(|_| usage())),
            "--control-file" => control_file = Some(val().into()),
            "--threads" => threads = val().parse().unwrap_or_else(|_| usage()),
            "--queue-rows" => queue_rows = Some(val().parse().unwrap_or_else(|_| usage())),
            "--quic" => quic = Some(val().parse().unwrap_or_else(|_| usage())),
            "--insecure-lan" => insecure_lan = true,
            "--federation" => fed = Some(val().parse().unwrap_or_else(|_| usage())),
            "--fed-cert" => fed_cert = Some(val().into()),
            "--fed-key" => fed_key = Some(val().into()),
            "--chats" => chats = true,
            "--dense-precision" => {
                chat.dense = match val().as_str() {
                    "auto" => None,
                    p => Some(brahma_kernels::matrix::Dtype::parse(p).unwrap_or_else(|_| usage())),
                }
            }
            "--kv-cache" => {
                chat.kv = brahma_engine::kv::KvType::parse(&val()).unwrap_or_else(|_| usage())
            }
            "--dense-threads" => chat.threads = val().parse().unwrap_or_else(|_| usage()),
            "--max-sessions" => chat.max_sessions = val().parse().unwrap_or_else(|_| usage()),
            "--prompt-chunk-ms" => {
                chat.prompt_chunk_ms = val()
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .unwrap_or_else(|| usage())
            }
            "--prefix-cache-mb" => {
                let mb: f64 = val()
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .unwrap_or_else(|| usage());
                chat.prefix_cache_bytes = (mb * 1048576.0) as usize
            }
            "--context-mb" => {
                let mb: f64 = val()
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .unwrap_or_else(|| usage());
                chat.context_bytes = (mb * 1048576.0) as usize
            }
            "--speculate" => {
                chat.speculate = match val().as_str() {
                    "on" => true,
                    "off" => false,
                    _ => usage(),
                }
            }
            "--mtp" => chat.mtp = val().parse().unwrap_or_else(|_| usage()),
            "--home" => chat.home = Some(val().into()),
            "--generate" => {
                generate = Some(serde_json::from_str(&val()).unwrap_or_else(|e| {
                    eprintln!("--generate: {e}");
                    usage()
                }));
            }
            "--knowledge-db" => {
                knowledge.db = val().into();
            }
            "--knowledge" => {
                chat.knowledge_on = match val().as_str() {
                    "on" => true,
                    "off" => false,
                    _ => usage(),
                }
            }
            "--knowledge-extractor" => {
                knowledge.extractor =
                    knowledge::Extractor::parse(&val()).unwrap_or_else(|_| usage())
            }
            "--knowledge-schema" => knowledge.schema = Some(val().into()),
            "--knowledge-inject" => {
                knowledge.inject = match val().as_str() {
                    "on" => true,
                    "off" => false,
                    _ => usage(),
                }
            }
            "--chat-placement" => {
                chat_placement = match val().as_str() {
                    "on" => true,
                    "off" => false,
                    _ => usage(),
                }
            }
            _ => usage(),
        }
    }
    let listen = listen.unwrap_or_else(|| usage());
    let files = chat.home.as_deref().and_then(|h| attachments(h, threads));
    if !knowledge.db.as_os_str().is_empty() {
        chat.knowledge = Some(knowledge);
    }
    let federation = match (fed, fed_cert, fed_key) {
        (Some(a), Some(c), Some(k)) => {
            let read = |p: &PathBuf| {
                std::fs::read(p).unwrap_or_else(|e| {
                    eprintln!("{}: {e}", p.display());
                    std::process::exit(1)
                })
            };
            Some((a, read(&c), read(&k)))
        }
        (None, _, _) => None,
        _ => usage(),
    };
    if control_file.is_some() && control.is_none() {
        usage()
    }
    let control = control.map(|addr| expertd::Control {
        addr,
        secret: if control_file.is_some() {
            controlfile::new_secret()
        } else {
            read_secret()
        },
    });
    let published = control_file.zip(control.as_ref().map(|c| c.secret.clone()));
    let supervised = control.is_some() && published.is_none();
    // the soft limit is often 256 (macOS) or 1024; the listeners size their connection limits
    // from what this leaves them
    let _ = brahma_dataplane::limits::raise_nofile();
    if log::set_logger(&LOGGER).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("expertd-io")
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(async move {
        let cfg = expertd::Config {
            listen,
            mesh_key: key,
            insecure_lan,
            control,
            threads,
            // as many rows waiting as the Python node allows items in flight (32 per core)
            queue_rows: queue_rows.unwrap_or(32 * threads),
            quic,
            federation,
            compute: Arc::from(compute::default_compute()),
            files,
            chat: chats.then_some(chat),
            generate,
        };
        let run = match expertd::start(cfg).await {
            Ok(r) => r,
            Err(e) => {
                // the node reads this line: its error is the node's reason for not starting
                println!("{}", serde_json::json!({"ready": false, "error": e.to_string()}));
                eprintln!("brahma-expertd: {e}");
                std::process::exit(1)
            }
        };
        run.engine.chats.set_placement(chat_placement);
        // published before the ready line: whoever waits for that line can read the file
        if let (Some((home, secret)), Some(addr)) = (&published, run.control) {
            if let Err(e) = controlfile::publish(home, addr, secret) {
                eprintln!("brahma-expertd: {}: {e}", controlfile::path(home).display());
                std::process::exit(1)
            }
        }
        println!(
            "{}",
            serde_json::json!({"ready": true, "listen": run.listen.to_string(),
                "quic": run.quic.map(|a| a.to_string()), "federation": run.federation.map(|a| a.to_string()),
                "control": run.control.map(|a| a.to_string()),
                "fingerprint": run.fingerprint, "threads": threads, "pid": std::process::id()})
        );
        if supervised {
            // the node supervises us through stdin: EOF means it is gone (even SIGKILL or
            // TerminateProcess), so we go too. Watched from here on, so a failed start above
            // still exits with its own code.
            std::thread::spawn(|| {
                use std::io::Read;
                let mut buf = [0u8; 256];
                let mut stdin = std::io::stdin().lock();
                while matches!(stdin.read(&mut buf), Ok(n) if n > 0) {}
                leave();
            });
        }
        #[cfg(unix)]
        {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("signal");
            tokio::select! {
                _ = run.shutdown => {},
                _ = term.recv() => {},
                _ = tokio::signal::ctrl_c() => {},
            }
        }
        #[cfg(windows)]
        {
            use tokio::signal::windows;
            let mut brk = windows::ctrl_break().expect("ctrl_break");
            let mut close = windows::ctrl_close().expect("ctrl_close");
            tokio::select! {
                _ = run.shutdown => {},
                _ = tokio::signal::ctrl_c() => {},
                _ = brk.recv() => {},
                _ = close.recv() => {},
            }
        }
        if let Some((home, secret)) = &published {
            controlfile::withdraw(home, secret);
        }
        // a leaving beacon: the other nodes drop this one now rather than wait it out
        if let Some(c) = run.engine.coord.lock().unwrap().take() {
        c.stop();
    }
    run.engine.membership.stop().await;
    });
    leave()
}
