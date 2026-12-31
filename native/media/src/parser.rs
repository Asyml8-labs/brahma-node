// SPDX-License-Identifier: AGPL-3.0-only
//! The decoders in a process of their own, which the node can kill.
//!
//! An attached file is untrusted bytes, so the node never decodes one itself. It starts its own
//! program again as a parser (`child_main`), sends it one job, reads one answer, and kills it at
//! the step's time limit. Before the parser touches the file it limits itself (`limits`): memory,
//! processor time, no written files, few open ones. On Windows the node caps its memory from
//! outside before it sends anything. One idle parser is started ahead, so a file need not wait.
//!
//! A message, either way, is a 4-byte big-endian length, a JSON header, then raw blobs whose sizes
//! the header gives. What a parser answers is checked like any other input: it may have been
//! taken over by the file it read.

mod limits;

use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{mpsc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::audio::{self, AudioMeta};
use crate::extract::Parse;
use crate::image::{self, ImageMeta};
use crate::office::{self, Office};
use crate::pdf::{self, Pdf};
use crate::shape::{self, Shape};
use crate::video::{self, Sound, Video, VideoMeta};
use crate::{Error, Result, Rgb};

/// Parsers at work at once; more files wait for their turn.
const WORKERS: usize = 2;
/// A parser's memory limit.
const MEMORY_BYTES: usize = 1536 << 20;
/// The longest header, and the longest answer with its blobs, that is read.
const MAX_HEADER: usize = 64 << 20;
const MAX_ANSWER: usize = 512 << 20;
/// A job is given this long even when it waited for its turn almost to its limit.
const LEAST_TIME: Duration = Duration::from_millis(500);

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Op {
    Image {
        max_pixels: usize,
        side: usize,
    },
    Audio {
        max_s: f64,
    },
    Video {
        max_s: f64,
        side: usize,
    },
    Pdf {
        pages: usize,
        text_chars: usize,
        ocr_pages: usize,
        max_pixels: usize,
        side: usize,
        max_image_bytes: usize,
    },
    Office {
        text_chars: usize,
        rows: usize,
    },
    Shape {
        format: shape::Format,
        side: usize,
    },
    #[cfg(all(test, unix))]
    Test(tests::Act),
}

#[derive(Debug, Serialize, Deserialize)]
struct Job {
    op: Op,
    mem_bytes: usize,
    cpu_s: u64,
    blobs: Vec<usize>,
}

#[derive(Debug, Serialize, Deserialize)]
enum Answer {
    Image {
        size: (usize, usize),
        meta: ImageMeta,
    },
    Audio(AudioMeta),
    Video {
        meta: VideoMeta,
        /// Each still's time, width and height. Their pictures are the first blobs.
        stills: Vec<(f64, usize, usize)>,
        sound: Heard,
    },
    Pdf {
        pages: usize,
        encrypted: bool,
        texts: Vec<String>,
        /// Each scanned page's number, and its picture's width and height.
        scans: Vec<(usize, usize, usize)>,
    },
    Office {
        text: String,
        meta: Map<String, Value>,
    },
    Shape {
        text: String,
        meta: Map<String, Value>,
        /// The picture's width and height; its pixels are the only blob.
        views: Option<(usize, usize)>,
    },
    #[cfg(all(test, unix))]
    Test(Vec<u64>),
}

/// A video's sound track (video::Sound). Its samples are the last blob.
#[derive(Debug, Serialize, Deserialize)]
enum Heard {
    Silent,
    Track(AudioMeta),
    Unreadable(String),
}

#[derive(Debug, Serialize, Deserialize)]
struct Reply {
    result: Result<Answer>,
    blobs: Vec<usize>,
}

// -- messages -------------------------------------------------------------------------------------

fn send(out: &mut impl Write, header: &impl Serialize, blobs: &[&[u8]]) -> io::Result<()> {
    let header = serde_json::to_vec(header)?;
    let len = u32::try_from(header.len()).map_err(|_| io::ErrorKind::InvalidData)?;
    out.write_all(&len.to_be_bytes())?;
    out.write_all(&header)?;
    for b in blobs {
        out.write_all(b)?;
    }
    out.flush()
}

/// `n` bytes. The buffer grows as they arrive, so a false size takes no memory.
fn take(from: &mut impl Read, n: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    from.by_ref().take(n as u64).read_to_end(&mut out)?;
    if out.len() < n {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(out)
}

fn receive<T: for<'a> Deserialize<'a>>(from: &mut impl Read) -> io::Result<T> {
    let mut len = [0; 4];
    from.read_exact(&mut len)?;
    let len = u32::from_be_bytes(len) as usize;
    if len > MAX_HEADER {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(serde_json::from_slice(&take(from, len)?)?)
}

fn receive_blobs(from: &mut impl Read, sizes: &[usize]) -> io::Result<Vec<Vec<u8>>> {
    let total = sizes.iter().try_fold(0usize, |a, &n| a.checked_add(n));
    if total.map_or(true, |t| t > MAX_ANSWER) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    sizes.iter().map(|&n| take(from, n)).collect()
}

// -- the node's side ------------------------------------------------------------------------------

/// Reads files in parser processes. Its calls block until the answer or the time limit.
pub struct Parser {
    program: PathBuf,
    args: Vec<OsString>,
    cap: limits::Cap,
    /// An idle parser, waiting for a job.
    spare: Mutex<Option<Child>>,
    busy: Mutex<usize>,
    freed: Condvar,
}

/// A parser at work, killed and reaped when this goes.
struct Worker(Child);

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A turn, given back when this goes.
struct Turn<'a>(&'a Parser);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *lock(&self.0.busy) -= 1;
        self.0.freed.notify_one();
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Parser {
    /// `program` with `args` must run `child_main`.
    pub fn new(program: PathBuf, args: Vec<OsString>) -> Parser {
        Parser {
            program,
            args,
            cap: limits::Cap::new(MEMORY_BYTES),
            spare: Mutex::new(None),
            busy: Mutex::new(0),
            freed: Condvar::new(),
        }
    }

    fn run(&self, op: Op, data: &[u8], limit: Duration) -> Result<(Answer, Vec<Vec<u8>>)> {
        let started = Instant::now();
        let late = |why: &str| {
            Error::Timeout(format!(
                "took longer than {:.0} s{why}",
                limit.as_secs_f64()
            ))
        };
        let _turn = self
            .turn(limit)
            .ok_or_else(|| late(" (other files were being read)"))?;
        let left = limit.saturating_sub(started.elapsed()).max(LEAST_TIME);
        let deadline = Instant::now() + left;
        let job = Job {
            op,
            mem_bytes: MEMORY_BYTES,
            cpu_s: left.as_secs() + 1,
            blobs: vec![data.len()],
        };
        let mut worker = self.worker()?;
        let (stdin, stdout) = (worker.0.stdin.take(), worker.0.stdout.take());
        let (Some(mut stdin), Some(mut stdout)) = (stdin, stdout) else {
            return Err(nonsense());
        };
        let (done, answer) = mpsc::channel();
        std::thread::scope(|threads| {
            // One thread writes while another reads: a parser may answer before it has read all.
            // Both end when the parser does, because that closes the pipes
            threads.spawn(move || send(&mut stdin, &job, &[data]));
            threads.spawn(move || {
                let reply = receive::<Reply>(&mut stdout).and_then(|r| {
                    let blobs = receive_blobs(&mut stdout, &r.blobs)?;
                    Ok((r.result, blobs))
                });
                let _ = done.send(reply);
            });
            // While that runs, start the next file's parser
            self.refill();
            let reply = answer.recv_timeout(deadline.saturating_duration_since(Instant::now()));
            let result = match reply {
                Ok(Ok((result, blobs))) => result.map(|answer| (answer, blobs)),
                Err(mpsc::RecvTimeoutError::Timeout) => Err(late("")),
                Ok(Err(_)) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                    Err(died(worker.stopped()))
                }
            };
            drop(worker);
            result
        })
    }

    /// A turn to run a parser, or None after `limit`.
    fn turn(&self, limit: Duration) -> Option<Turn<'_>> {
        let (mut busy, wait) = self
            .freed
            .wait_timeout_while(lock(&self.busy), limit, |n| *n >= WORKERS)
            .unwrap_or_else(PoisonError::into_inner);
        if wait.timed_out() {
            return None;
        }
        *busy += 1;
        Some(Turn(self))
    }

    /// The spare parser if it still runs, or a new one.
    fn worker(&self) -> Result<Worker> {
        let spare = lock(&self.spare).take().map(Worker);
        if let Some(mut w) = spare {
            if matches!(w.0.try_wait(), Ok(None)) {
                return Ok(w);
            }
        }
        self.spawn()
            .map(Worker)
            .map_err(|e| Error::Unreadable(format!("the file reader did not start: {e}")))
    }

    fn refill(&self) {
        let mut spare = lock(&self.spare);
        if spare.is_none() {
            // Without a spare the next file starts its own
            *spare = self.spawn().ok();
        }
    }

    fn spawn(&self) -> io::Result<Child> {
        let mut command = Command::new(&self.program);
        command
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .env_clear();
        // None of the node's keys reach a parser: only what a program needs to start
        for name in ["PATH", "LD_LIBRARY_PATH", "SYSTEMROOT"] {
            if let Some(v) = std::env::var_os(name) {
                command.env(name, v);
            }
        }
        self.cap.spawn(&mut command)
    }
}

impl Parse for Parser {
    fn image(
        &self,
        data: &[u8],
        max_pixels: usize,
        side: usize,
        limit: Duration,
    ) -> Result<(Rgb, ImageMeta)> {
        match self.run(Op::Image { max_pixels, side }, data, limit)? {
            (Answer::Image { size: (w, h), meta }, mut blobs) if blobs.len() == 1 => {
                Ok((picture(w, h, blobs.remove(0))?, meta))
            }
            _ => Err(nonsense()),
        }
    }

    fn audio(&self, data: &[u8], max_s: f64, limit: Duration) -> Result<(Vec<f32>, AudioMeta)> {
        match self.run(Op::Audio { max_s }, data, limit)? {
            (Answer::Audio(meta), blobs) if blobs.len() == 1 && blobs[0].len() % 4 == 0 => {
                Ok((samples(&blobs[0]), meta))
            }
            _ => Err(nonsense()),
        }
    }

    fn video(&self, data: &[u8], max_s: f64, side: usize, limit: Duration) -> Result<Video> {
        let (answer, mut blobs) = self.run(Op::Video { max_s, side }, data, limit)?;
        let Answer::Video {
            meta,
            stills,
            sound,
        } = answer
        else {
            return Err(nonsense());
        };
        let sound = match sound {
            Heard::Silent => Sound::Silent,
            Heard::Unreadable(why) => Sound::Unreadable(why),
            Heard::Track(meta) => Sound::Track(samples(&blobs.pop().ok_or_else(nonsense)?), meta),
        };
        if blobs.len() != stills.len() {
            return Err(nonsense());
        }
        let stills = stills.into_iter().zip(blobs);
        let stills = stills.map(|((t, w, h), rgb)| Ok((t, picture(w, h, rgb)?)));
        Ok(Video {
            meta,
            stills: stills.collect::<Result<_>>()?,
            sound,
        })
    }

    fn pdf(&self, data: &[u8], limits: &pdf::Limits, limit: Duration) -> Result<Pdf> {
        let op = Op::Pdf {
            pages: limits.pages,
            text_chars: limits.text_chars,
            ocr_pages: limits.ocr_pages,
            max_pixels: limits.max_pixels,
            side: limits.side,
            max_image_bytes: limits.max_image_bytes,
        };
        match self.run(op, data, limit)? {
            (
                Answer::Pdf {
                    pages,
                    encrypted,
                    texts,
                    scans,
                },
                blobs,
            ) if blobs.len() == scans.len() => Ok(Pdf {
                pages,
                encrypted,
                texts,
                scans: scans
                    .into_iter()
                    .zip(blobs)
                    .map(|((page, w, h), rgb)| Ok((page, picture(w, h, rgb)?)))
                    .collect::<Result<_>>()?,
            }),
            _ => Err(nonsense()),
        }
    }

    fn office(
        &self,
        data: &[u8],
        text_chars: usize,
        rows: usize,
        limit: Duration,
    ) -> Result<Office> {
        match self.run(Op::Office { text_chars, rows }, data, limit)? {
            (Answer::Office { text, meta }, _) => Ok(Office { text, meta }),
            _ => Err(nonsense()),
        }
    }

    fn shape(
        &self,
        data: &[u8],
        format: shape::Format,
        side: usize,
        limit: Duration,
    ) -> Result<Shape> {
        match self.run(Op::Shape { format, side }, data, limit)? {
            (Answer::Shape { text, meta, views }, mut blobs)
                if blobs.len() == usize::from(views.is_some()) =>
            {
                let views = views.map(|(w, h)| picture(w, h, blobs.remove(0)));
                Ok(Shape {
                    text,
                    meta,
                    views: views.transpose()?,
                })
            }
            _ => Err(nonsense()),
        }
    }
}

impl Drop for Parser {
    fn drop(&mut self) {
        drop(lock(&self.spare).take().map(Worker));
    }
}

impl Worker {
    /// How the parser ended, once its answer broke off.
    fn stopped(&mut self) -> Option<ExitStatus> {
        // It has closed its output, so it is ending, unless a file has taken it over
        for _ in 0..50 {
            if let Ok(Some(status)) = self.0.try_wait() {
                return Some(status);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        None
    }
}

fn picture(width: usize, height: usize, rgb: Vec<u8>) -> Result<Rgb> {
    Rgb::new(width, height, rgb).map_err(|_| nonsense())
}

fn samples(bytes: &[u8]) -> Vec<f32> {
    let four = bytes.chunks_exact(4);
    four.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn sample_bytes(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

/// The parser answered something that is not an answer to its job.
fn nonsense() -> Error {
    Error::Unreadable("the file could not be read: its reader failed".into())
}

fn died(status: Option<ExitStatus>) -> Error {
    match status {
        Some(s) if limits::out_of_memory(s) => Error::OutOfMemory,
        Some(s) => Error::Unreadable(format!("the file could not be read: it stopped ({s})")),
        None => nonsense(),
    }
}

// -- the parser's side ----------------------------------------------------------------------------

/// The whole life of a parser process: one job from standard input, its answer to standard output.
pub fn child_main() -> ! {
    // Ends quietly when the node goes away or never uses this parser
    let _ = serve();
    limits::leave(0)
}

fn serve() -> io::Result<()> {
    let (mut from, mut to) = (io::stdin().lock(), io::stdout().lock());
    let job: Job = receive(&mut from)?;
    let data = receive_blobs(&mut from, &job.blobs)?.concat();
    limits::limit_self(job.mem_bytes, job.cpu_s);
    let (result, blobs) = match catch_unwind(AssertUnwindSafe(|| work(&job.op, &data))) {
        Ok(Ok((answer, blobs))) => (Ok(answer), blobs),
        Ok(Err(e)) => (Err(e), Vec::new()),
        Err(_) => (Err(nonsense()), Vec::new()),
    };
    let sizes = blobs.iter().map(Vec::len).collect();
    let blobs: Vec<&[u8]> = blobs.iter().map(Vec::as_slice).collect();
    let reply = Reply {
        result,
        blobs: sizes,
    };
    send(&mut to, &reply, &blobs)
}

fn work(op: &Op, data: &[u8]) -> Result<(Answer, Vec<Vec<u8>>)> {
    Ok(match *op {
        Op::Image { max_pixels, side } => {
            let (img, meta) = image::open(data, max_pixels, side)?;
            let size = (img.width, img.height);
            (Answer::Image { size, meta }, vec![img.rgb])
        }
        Op::Audio { max_s } => {
            let (samples, meta) = audio::read(data, max_s)?;
            (Answer::Audio(meta), vec![sample_bytes(&samples)])
        }
        Op::Video { max_s, side } => {
            let Video {
                meta,
                stills,
                sound,
            } = video::read(data, max_s, side)?;
            let sizes = stills.iter().map(|(t, i)| (*t, i.width, i.height));
            let sizes = sizes.collect();
            let mut blobs: Vec<Vec<u8>> = stills.into_iter().map(|(_, i)| i.rgb).collect();
            let sound = match sound {
                Sound::Silent => Heard::Silent,
                Sound::Unreadable(why) => Heard::Unreadable(why),
                Sound::Track(samples, meta) => {
                    blobs.push(sample_bytes(&samples));
                    Heard::Track(meta)
                }
            };
            let answer = Answer::Video {
                meta,
                stills: sizes,
                sound,
            };
            (answer, blobs)
        }
        Op::Pdf {
            pages,
            text_chars,
            ocr_pages,
            max_pixels,
            side,
            max_image_bytes,
        } => {
            let limits = pdf::Limits {
                pages,
                text_chars,
                ocr_pages,
                max_pixels,
                side,
                max_image_bytes,
            };
            let pdf = pdf::read(data, &limits)?;
            let size = |(page, img): &(usize, Rgb)| (*page, img.width, img.height);
            let answer = Answer::Pdf {
                pages: pdf.pages,
                encrypted: pdf.encrypted,
                texts: pdf.texts,
                scans: pdf.scans.iter().map(size).collect(),
            };
            (answer, pdf.scans.into_iter().map(|(_, i)| i.rgb).collect())
        }
        Op::Office { text_chars, rows } => {
            let Office { text, meta } = office::read(data, text_chars, rows)?;
            (Answer::Office { text, meta }, Vec::new())
        }
        Op::Shape { format, side } => {
            let Shape { text, meta, views } = shape::read(data, format, side)?;
            let size = views.as_ref().map(|v| (v.width, v.height));
            let answer = Answer::Shape {
                text,
                meta,
                views: size,
            };
            (answer, views.into_iter().map(|v| v.rgb).collect())
        }
        #[cfg(all(test, unix))]
        Op::Test(ref act) => (Answer::Test(act.run(data)), Vec::new()),
    })
}

#[cfg(all(test, unix))]
mod tests;
