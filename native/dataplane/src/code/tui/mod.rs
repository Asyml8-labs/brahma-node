// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma code`: the full-screen interface (docs/code.md, "The full-screen interface").
//!
//! Four threads: this one owns the screen, one reads the keyboard, one works (work.rs), and one
//! watches the machine (power.rs). They speak through one channel of messages, so nothing the model or a test run does holds up a key.
//!
//!   term    the terminal: raw keys, size, the screen given back as it was
//!   keys    keys from what the terminal sends
//!   screen  styled text, and the least to send for a change
//!   egg     Brahma's mark, turning
//!   edit    the box to type in
//!   app     what the screen holds, and what a key or a message does to it
//!   view    draws it
//!   work    the project, the conversation and the model
//!   power   the machine's score, and what Brahma uses of it
//!   usage   what the system says of processes, the network and the GPU

mod app;
mod edit;
mod egg;
mod keys;
mod power;
mod screen;
mod term;
mod usage;
mod view;
mod work;

#[cfg(test)]
mod tests;

use super::cli::Stop;
use super::policy::Mode;
use super::sandbox::Sandbox;
use crate::asknode;
use app::{Act, App};
use screen::Screen;
use serde_json::Value;
use std::path::Path;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};
use work::{Do, Ended, Msg, Worker};

/// How long the screen waits for news: while something moves, and otherwise (a new window size is
/// seen after it).
const TICK: Duration = Duration::from_millis(100);
const CALM: Duration = Duration::from_millis(400);
/// How often the node is looked at.
const LOOK: Duration = Duration::from_secs(5);
/// The work has this long to stop when the owner leaves.
const LEAVE: Duration = Duration::from_secs(3);

/// Whether the owner wants things to move (brahma/banner.py has the same switch).
fn moves() -> bool {
    let v = std::env::var("BRAHMA_ANIMATION").unwrap_or_default();
    !matches!(
        v.trim().to_lowercase().as_str(),
        "0" | "off" | "false" | "no"
    )
}

fn colors() -> bool {
    std::env::var_os("NO_COLOR").map_or(true, |v| v.is_empty())
}

/// The model the node has, or why it can't be asked.
async fn node(home: &Path) -> Result<String, String> {
    let doc = asknode::get(home, "/api/models").await?;
    let all = doc["models"].as_array();
    let on = all.and_then(|a| a.iter().find(|m| m["active"] == true));
    let name = on.and_then(|m| m["name"].as_str());
    let name = name.or(doc["active"].as_str()).unwrap_or("no model yet");
    Ok(name.into())
}

/// SIGTERM and a closed terminal end the program as /quit does: the terminal comes back, and no
/// test run is left behind.
#[cfg(unix)]
async fn ended() {
    use tokio::signal::unix::{signal, SignalKind};
    let (Ok(mut term), Ok(mut hup)) = (
        signal(SignalKind::terminate()),
        signal(SignalKind::hangup()),
    ) else {
        return std::future::pending().await;
    };
    tokio::select! {
        _ = term.recv() => {}
        _ = hup.recv() => {}
    }
}

#[cfg(windows)]
async fn ended() {
    match tokio::signal::windows::ctrl_close() {
        Ok(mut close) => {
            close.recv().await;
        }
        Err(_) => std::future::pending().await,
    }
}

/// Open the interface in the project at `repo`: the exit status.
pub fn open(home: &Path, repo: &Path) -> i32 {
    if !term::there() {
        eprintln!(
            "brahma code opens a full-screen interface, which needs a terminal. Without one, use \
             brahma code run NAME (docs/code.md)."
        );
        return 1;
    }
    let done = tokio::runtime::Runtime::new().and_then(|rt| {
        // a crash gives the terminal back before it says why
        let say = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            term::give_back();
            say(info);
            std::process::exit(101);
        }));
        term::take()?;
        let done = run(home, repo, &rt);
        term::give_back();
        rt.shutdown_background();
        done
    });
    match done {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("brahma code: {e}");
            1
        }
    }
}

fn run(home: &Path, repo: &Path, rt: &tokio::runtime::Runtime) -> std::io::Result<()> {
    let (tx, rx) = channel();
    let (todo, work) = channel();
    let stop = Arc::<Stop>::default();
    let mode: super::policy::Live = Mode::Autopilot.into();
    let worker = Worker {
        home: home.into(),
        rt: rt.handle().clone(),
        tx: tx.clone(),
        stop: stop.clone(),
        mode: mode.clone(),
    };
    let thread = |name: &str| std::thread::Builder::new().name(name.into());
    thread("code").spawn(move || worker.run(&work))?;
    let keys = tx.clone();
    thread("keys").spawn(move || {
        let mut input = term::Input::default();
        loop {
            let bytes = input.read();
            let gone = bytes.is_empty();
            if keys.send(Msg::Keys(bytes)).is_err() || gone {
                return;
            }
        }
    })?;
    let (at, watcher, on) = (home.to_path_buf(), tx.clone(), rt.handle().clone());
    thread("power").spawn(move || power::watch(&at, &on, &watcher))?;
    rt.spawn(look(home.into(), tx.clone()));
    rt.spawn(async move {
        ended().await;
        let _ = tx.send(Msg::Quit);
    });
    let mut app = App::new(todo, stop, mode);
    app.start(Do::Open(repo.into(), false), Instant::now());
    screen(&mut app, &rx)?;
    // no answer comes any more, and a test run or a model call is not left to go on alone
    app.halt();
    let until = Instant::now() + LEAVE;
    while app.doing.is_some() {
        match rx.recv_timeout(until.saturating_duration_since(Instant::now())) {
            Ok(Msg::Done(_)) | Err(_) => break,
            Ok(_) => {} // a question's sender goes with it, which is a no
        }
    }
    Ok(())
}

/// Tell the screen when the node, or its model, changes.
async fn look(home: std::path::PathBuf, tx: Sender<Msg>) {
    let mut last = None;
    loop {
        let now = Some(node(&home).await);
        if now != last {
            last.clone_from(&now);
            if now.is_some_and(|n| tx.send(Msg::Node(n)).is_err()) {
                return;
            }
        }
        tokio::time::sleep(LOOK).await;
    }
}

/// Draw, wait, hear; until the owner leaves.
fn screen(app: &mut App, rx: &Receiver<Msg>) -> std::io::Result<()> {
    let (moves, colors) = (moves(), colors());
    let started = Instant::now();
    let mut keys = keys::Parser::default();
    let mut before: Option<Screen> = None;
    loop {
        let now = Instant::now();
        let (w, h) = term::size().unwrap_or((80, 24));
        let tick = if moves {
            (now - started).as_millis() / TICK.as_millis()
        } else {
            0
        };
        let next = view::draw(app, w, h, tick as usize, now);
        if before.as_ref() != Some(&next) {
            term::write(&next.since(before.as_ref(), colors));
            before = Some(next);
        }
        let wait = if let Some(left) = keys.waits(now) {
            left
        } else if app.doing.is_some() || moves && app.items.is_empty() {
            TICK
        } else {
            CALM
        };
        let mut heard = match rx.recv_timeout(wait) {
            Ok(m) => Some(m),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        };
        // all that is there, then one new screen
        while let Some(m) = heard {
            let now = Instant::now();
            match m {
                Msg::Quit => return Ok(()),
                Msg::Keys(bytes) if bytes.is_empty() => return Ok(()),
                Msg::Keys(bytes) => {
                    for k in keys.feed(&bytes, now) {
                        match app.key(k, now) {
                            Act::None => {}
                            Act::Quit => return Ok(()),
                            Act::Wheel(on) => term::wheel(on),
                            Act::Suspend => {
                                #[cfg(unix)]
                                {
                                    term::suspend()?;
                                    term::wheel(app.wheel);
                                    before = None;
                                }
                            }
                        }
                    }
                }
                m => app.hear(m, now),
            }
            heard = rx.try_recv().ok();
        }
        // looked at every time: a model that writes leaves no quiet moment
        let now = Instant::now();
        if keys.due(now).is_some_and(|k| app.key(k, now) == Act::Quit) {
            return Ok(());
        }
    }
}

/// `brahma code check`: whether the interface can open here, said without opening it. It draws a
/// screen, and looks at the terminal, the node and the sandbox. What a machine lacks (a build
/// server has no terminal and no node) is said, and is no failure.
pub fn check(home: &Path) -> i32 {
    let (todo, _rx) = channel();
    let now = Instant::now();
    let mut app = App::new(todo, Arc::default(), Mode::Autopilot.into());
    app.hear(Msg::Node(Ok("model".into())), now);
    app.hear(Msg::Info(Box::default()), now);
    let first = view::draw(&mut app, 100, 40, 0, now).plain();
    app.hear(Msg::Done(Ended::Said("**ready**".into())), now);
    app.hear(Msg::Live(false, Value::Null), now);
    let second = view::draw(&mut app, 120, 40, 0, now).plain();
    let drawn = first.contains(egg::CAPTION) && second.contains("ready");
    println!("screen: {}", if drawn { "drawn" } else { "not drawn" });
    println!(
        "terminal: {}",
        match (term::there(), term::size()) {
            (true, Some((w, h))) => format!("{w} columns, {h} rows"),
            _ => "none here (brahma code needs one to open)".into(),
        }
    );
    let asked = tokio::runtime::Runtime::new().map(|rt| rt.block_on(node(home)));
    println!(
        "node: {}",
        match asked {
            Ok(Ok(model)) => format!("running, {model}"),
            Ok(Err(why)) => why,
            Err(e) => e.to_string(),
        }
    );
    let kind = Sandbox::detect(home).kind.map(|k| k.name());
    println!(
        "sandbox: {}",
        kind.unwrap_or("none (every command asks first)")
    );
    if !drawn {
        println!("Brahma Code: FAILED");
        return 1;
    }
    println!("Brahma Code: ok");
    0
}
