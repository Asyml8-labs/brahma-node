// SPDX-License-Identifier: AGPL-3.0-only
//! A persistent pool of compute threads, and admission by what those threads are actually doing.
//!
//! The Python node counts in-flight items against `max_queue_depth`. Here a job is admitted when
//! the work already waiting for a thread (`queued`) plus the new job's rows stays under a limit:
//! a burst that the threads will clear quickly is accepted, a host whose threads are all busy with
//! a long backlog answers OVERLOADED at once, so the caller can hedge elsewhere.
//!
//! Two lanes. A small request (every item under `SMALL_ROWS` rows: a decode step) is limited by
//! the small work waiting, `queue_rows`, and its jobs go before any prompt pass's, so a reply step
//! never waits behind prompts or is refused for them. A prompt pass's request may queue up to
//! `BIG_QUEUE` times that: its token node gates its own calls (hfengine `_host_gates`), and a
//! refusal only makes it sleep and resend while this host's threads may sit idle. AWS round 9
//! (8 machines, every one reading long prompts): staggered prompt chunks of about 256 rows per host
//! were refused whenever anything was queued, and the reply steps queued with them were refused too.

//!
//! A job that panics (a bug, or input a check missed) is caught on its thread: the caller's
//! channel is dropped, so it answers with an error, and the thread goes on to the next job with
//! its counters restored. Without that, `panic = "unwind"` ended the thread and left `busy`
//! counting it forever, and enough such requests left no compute thread at all.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use crossbeam_channel::{unbounded, Sender};

type Job = Box<dyn FnOnce() + Send + 'static>;

#[derive(Default)]
pub struct PoolStats {
    pub busy: AtomicUsize,
    pub queued_rows: AtomicUsize,
    /// of those, rows of small (decode) requests
    pub queued_small: AtomicUsize,
    pub jobs: AtomicU64,
    pub rows: AtomicU64,
    pub busy_ns: AtomicU64,
    pub rejected: AtomicU64,
    /// jobs that panicked (caught; the thread kept running)
    pub panics: AtomicU64,
    /// compute threads running (all of them, unless one could not be kept alive)
    pub alive: AtomicUsize,
}

/// Restores the per-job counters however the job ends (returned or unwound).
struct JobGuard<'a> {
    st: &'a PoolStats,
    rows: usize,
    t0: Instant,
}

impl Drop for JobGuard<'_> {
    fn drop(&mut self) {
        let st = self.st;
        st.busy_ns
            .fetch_add(self.t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        st.jobs.fetch_add(1, Ordering::Relaxed);
        st.rows.fetch_add(self.rows as u64, Ordering::Relaxed);
        st.busy.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Counts a compute thread out of `alive` when it ends for any reason.
struct AliveGuard(Arc<PoolStats>);

impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.alive.fetch_sub(1, Ordering::AcqRel);
    }
}

/// An item of fewer rows is a decode step's (the Python node's quant.PREFILL_MIN_ROWS).
pub const SMALL_ROWS: usize = 16;
/// A prompt pass's requests may queue this many times `queue_rows`.
pub const BIG_QUEUE: usize = 16;

pub struct Pool {
    tx: Sender<(usize, bool, Job)>,
    tx_small: Sender<(usize, bool, Job)>,
    pub threads: usize,
    pub queue_rows: usize,
    pub stats: Arc<PoolStats>,
}

impl Pool {
    pub fn new(threads: usize, queue_rows: usize) -> Pool {
        let threads = threads.max(1);
        let (tx, rx) = unbounded::<(usize, bool, Job)>();
        let (tx_small, rx_small) = unbounded::<(usize, bool, Job)>();
        let stats = Arc::new(PoolStats::default());
        for i in 0..threads {
            let rx = rx.clone();
            let rx_small = rx_small.clone();
            let st = stats.clone();
            st.alive.fetch_add(1, Ordering::AcqRel);
            thread::Builder::new()
                .name(format!("expert-{i}"))
                .spawn(move || {
                    let _alive = AliveGuard(st.clone());
                    loop {
                        // small jobs first; else whichever lane has work
                        let next = rx_small.try_recv().or_else(|_| {
                            crossbeam_channel::select! {
                                recv(rx_small) -> j => j,
                                recv(rx) -> j => j,
                            }
                        });
                        let Ok((rows, small, job)) = next else { break };
                        st.queued_rows.fetch_sub(rows, Ordering::AcqRel);
                        if small {
                            st.queued_small.fetch_sub(rows, Ordering::AcqRel);
                        }
                        st.busy.fetch_add(1, Ordering::AcqRel);
                        let guard = JobGuard {
                            st: &st,
                            rows,
                            t0: Instant::now(),
                        };
                        // The job owns nothing shared that a panic could leave half-updated (its
                        // inputs are moved in, its answer goes out on a oneshot that is dropped
                        // on unwind), so going on with the next job is sound.
                        if catch_unwind(AssertUnwindSafe(job)).is_err() {
                            st.panics.fetch_add(1, Ordering::Relaxed);
                        }
                        drop(guard);
                    }
                })
                .expect("spawn compute thread");
        }
        Pool {
            tx,
            tx_small,
            threads,
            queue_rows: queue_rows.max(1),
            stats,
        }
    }

    /// Admit `rows` more rows of work, or refuse (the caller answers OVERLOADED). `small`: a
    /// decode step's request (its own lane and limit). An admitted reservation must be followed by
    /// `run` calls for the same rows and `small`.
    pub fn admit(&self, rows: usize, small: bool) -> bool {
        let (q, limit) = if small {
            (&self.stats.queued_small, self.queue_rows)
        } else {
            (
                &self.stats.queued_rows,
                self.queue_rows.saturating_mul(BIG_QUEUE),
            )
        };
        let mut cur = q.load(Ordering::Acquire);
        loop {
            // a whole batch always fits when nothing waits: one big call is never refused outright
            if cur > 0 && cur + rows > limit {
                self.stats.rejected.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            match q.compare_exchange_weak(cur, cur + rows, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
        if small {
            self.stats.queued_rows.fetch_add(rows, Ordering::AcqRel);
        }
        true
    }

    /// Run an admitted job; the answer comes back on the returned channel.
    pub fn run<F, R>(&self, rows: usize, small: bool, f: F) -> tokio::sync::oneshot::Receiver<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let job: Job = Box::new(move || {
            if tx.is_closed() {
                return; // the caller gave up (a hedge it no longer needs): do not compute it
            }
            let _ = tx.send(f());
        });
        let tx = if small { &self.tx_small } else { &self.tx };
        if tx.send((rows, small, job)).is_err() {
            self.stats.queued_rows.fetch_sub(rows, Ordering::AcqRel);
            if small {
                self.stats.queued_small.fetch_sub(rows, Ordering::AcqRel);
            }
        }
        rx
    }

    pub fn depth(&self) -> usize {
        self.stats.busy.load(Ordering::Relaxed) + self.stats.queued_rows.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn runs_and_refuses_when_backlogged() {
        let p = Pool::new(1, 4);
        assert!(p.admit(4, true));
        let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
        let a = p.run(4, true, move || {
            gate_rx.recv().unwrap();
            1
        });
        // the thread took the first job: its rows left the queue
        while p.stats.busy.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }
        assert!(p.admit(3, true));
        let b = p.run(3, true, || 2);
        assert!(!p.admit(2, true), "3 rows wait and the limit is 4");
        gate_tx.send(()).unwrap();
        assert_eq!(a.await.unwrap(), 1);
        assert_eq!(b.await.unwrap(), 2);
        assert!(p.admit(4, true));
        p.run(4, true, || ()).await.unwrap();
        assert_eq!(p.stats.rejected.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn a_panicking_job_does_not_kill_the_pool() {
        let p = Pool::new(1, 64);
        for _ in 0..3 {
            assert!(p.admit(2, false));
            let rx = p.run(2, false, || -> u32 { panic!("crafted input") });
            assert!(rx.await.is_err(), "the caller sees the job fail");
        }
        // the one thread is still there and its counters are back where they were
        assert!(p.admit(1, true));
        assert_eq!(p.run(1, true, || 7).await.unwrap(), 7);
        assert_eq!(p.stats.panics.load(Ordering::Relaxed), 3);
        assert_eq!(p.stats.alive.load(Ordering::Relaxed), 1);
        while p.stats.busy.load(Ordering::Acquire) != 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(p.stats.queued_rows.load(Ordering::Relaxed), 0);
        assert_eq!(p.stats.jobs.load(Ordering::Relaxed), 4);
    }

    #[tokio::test]
    async fn decode_steps_pass_prompt_work_and_are_never_refused_for_it() {
        let p = Pool::new(1, 4);
        let order = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
        assert!(p.admit(30, false));
        let first = p.run(30, false, move || gate_rx.recv().unwrap());
        while p.stats.busy.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }
        // a prompt backlog far past queue_rows (4) is still admitted, up to BIG_QUEUE x 4 = 64
        assert!(p.admit(40, false));
        let o = order.clone();
        let big = p.run(40, false, move || o.lock().unwrap().push("prompt"));
        assert!(!p.admit(30, false), "40 rows wait and the limit is 64");
        // a decode step is admitted beside it and runs first
        assert!(p.admit(2, true));
        let o = order.clone();
        let small = p.run(2, true, move || o.lock().unwrap().push("decode"));
        gate_tx.send(()).unwrap();
        first.await.unwrap();
        big.await.unwrap();
        small.await.unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["decode", "prompt"]);
        while p.stats.busy.load(Ordering::Acquire) != 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(p.stats.queued_rows.load(Ordering::Relaxed), 0);
        assert_eq!(p.stats.queued_small.load(Ordering::Relaxed), 0);
    }
}
