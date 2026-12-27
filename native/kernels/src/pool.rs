// SPDX-License-Identifier: AGPL-3.0-only
//! Persistent worker pools, one per thread count asked for, started on first use and kept for the
//! life of the process.
//!
//! A decode step runs a few small parallel regions per layer (QKV, attention, output projection,
//! experts), hundreds per token, each only tens of microseconds long. A fork-join pool that puts its
//! workers to sleep between regions pays a wake-up per worker per region, and that was about a third
//! of decode cycles. So these workers spin, as ggml's do: after a region they watch for the next one
//! for `BRAHMA_SPIN_US` microseconds (default 1000) before they park, and the caller hands work over
//! by bumping one counter. The caller is worker 0 and takes items like the others; items are handed
//! out one at a time from a shared counter, so uneven items still balance.
//!
//! One region runs on a pool at a time. A second caller waits for the pool; a call made from inside
//! a region (a worker of any pool) runs inline, so nesting never deadlocks.
//!
//! `BRAHMA_PIN_THREADS=1` (Linux) pins worker i of every pool to core i (mod the cores this process
//! may use), so an expert's slice of weights is always streamed by the same core: the "fixed
//! silicon" half of running each expert like a dedicated circuit. Off by default until measured.

use std::cell::Cell;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const MAX_THREADS: usize = 256;

thread_local! {
    /// Set while this thread runs a region's items (a pool worker, or a caller inside its region).
    static IN_REGION: Cell<bool> = const { Cell::new(false) };
    /// this thread already asked for the performance cores (fast_cores)
    static CALLER_FAST: Cell<bool> = const { Cell::new(false) };
}

/// The current region: a borrowed closure, valid until all `n` of its items have finished.
#[derive(Clone, Copy)]
struct Job {
    /// low 32 bits of the region's generation; `claim` carries it so an item can only be claimed
    /// for the region it belongs to
    tag: u32,
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
}

// SAFETY: `f` points at a `Sync` closure the caller keeps alive until every item has finished, and
// an item is only run after a successful claim, which can only happen while its region is open.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    /// bumped once per region; workers start a region when they see it change
    generation: AtomicU64,
    job: Mutex<Option<Job>>,
    /// `tag << 32 | next item`: workers claim items with a compare-and-swap, so a worker that
    /// wakes late, after its region closed, finds a stale tag and claims nothing
    claim: AtomicU64,
    /// items of the current region that have finished
    done: AtomicUsize,
    /// workers parked on `wake`
    sleepers: AtomicUsize,
    sleep: Mutex<()>,
    wake: Condvar,
    /// an item panicked in the current region
    panicked: AtomicBool,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

pub struct Pool {
    shared: Arc<Shared>,
    /// one region at a time
    region: Mutex<()>,
}

fn spin_for() -> Duration {
    static SPIN: OnceLock<Duration> = OnceLock::new();
    *SPIN.get_or_init(|| {
        let us = std::env::var("BRAHMA_SPIN_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000);
        Duration::from_micros(us)
    })
}

impl Pool {
    fn new(threads: usize) -> Pool {
        let shared = Arc::new(Shared {
            generation: AtomicU64::new(0),
            job: Mutex::new(None),
            claim: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
            panicked: AtomicBool::new(false),
            panic: Mutex::new(None),
        });
        for i in 1..threads {
            let s = shared.clone();
            std::thread::Builder::new()
                .name(format!("brahma-k{threads}-{i}"))
                .spawn(move || {
                    if pin_threads() {
                        pin_to_core(i);
                    }
                    fast_cores();
                    IN_REGION.with(|r| r.set(true));
                    // generation 0: a region may start before this thread first runs, so the
                    // worker must not read its starting point from `generation`.
                    worker(&s, 0);
                })
                .expect("spawn a brahma kernel worker");
        }
        Pool {
            shared,
            region: Mutex::new(()),
        }
    }

    /// Run the region. The caller waits for its items, not for its workers: a worker the OS has
    /// descheduled (more runnable threads than cores) never holds a region up.
    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        assert!(
            n <= u32::MAX as usize,
            "a region has at most 2^32 - 1 items"
        );
        let _one = self.region.lock().unwrap_or_else(|e| e.into_inner());
        let s = &*self.shared;
        // SAFETY: the lifetime is erased only for the workers, and the caller waits below until
        // all n items have finished before `f` can go out of scope, also when an item panics.
        let f: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
        let tag = (s.generation.load(Ordering::Relaxed) + 1) as u32;
        let job = Job { tag, f, n };
        *s.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(job);
        s.done.store(0, Ordering::Relaxed);
        s.panicked.store(false, Ordering::Relaxed);
        s.claim.store((tag as u64) << 32, Ordering::Release);
        s.generation.fetch_add(1, Ordering::SeqCst);
        if s.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = s.sleep.lock().unwrap_or_else(|e| e.into_inner());
            s.wake.notify_all();
        }
        CALLER_FAST.with(|c| {
            if !c.get() {
                fast_cores();
                c.set(true);
            }
        });
        IN_REGION.with(|r| r.set(true));
        take(s, job);
        IN_REGION.with(|r| r.set(false));
        let mut k = 0u32;
        while s.done.load(Ordering::Acquire) < n {
            backoff(&mut k);
        }
        if s.panicked.load(Ordering::Acquire) {
            if let Some(p) = s.panic.lock().unwrap_or_else(|e| e.into_inner()).take() {
                panic::resume_unwind(p);
            }
        }
    }
}

/// Claim and run the job's items until none are left (or the job's region has closed).
fn take(s: &Shared, job: Job) {
    let tag = job.tag as u64;
    let mut c = s.claim.load(Ordering::Acquire);
    loop {
        let i = (c & 0xffff_ffff) as usize;
        if c >> 32 != tag || i >= job.n {
            return;
        }
        match s
            .claim
            .compare_exchange_weak(c, c + 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                // SAFETY: item i is claimed and unfinished, so the caller is still waiting and
                // keeps `f` alive.
                let f = unsafe { &*job.f };
                if let Err(p) = panic::catch_unwind(AssertUnwindSafe(|| f(i))) {
                    let mut slot = s.panic.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(p);
                    }
                    s.panicked.store(true, Ordering::Release);
                }
                s.done.fetch_add(1, Ordering::Release);
                c = s.claim.load(Ordering::Acquire);
            }
            Err(now) => c = now,
        }
    }
}

fn worker(s: &Shared, mut seen: u64) {
    loop {
        // wait for the next region: spin, then park
        let t0 = Instant::now();
        let mut k = 0u32;
        loop {
            let g = s.generation.load(Ordering::Acquire);
            if g != seen {
                seen = g;
                break;
            }
            if k & 63 == 63 && t0.elapsed() >= spin_for() {
                s.sleepers.fetch_add(1, Ordering::SeqCst);
                let mut guard = s.sleep.lock().unwrap_or_else(|e| e.into_inner());
                while s.generation.load(Ordering::SeqCst) == seen {
                    guard = s.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                drop(guard);
                s.sleepers.fetch_sub(1, Ordering::SeqCst);
                seen = s.generation.load(Ordering::Acquire);
                break;
            }
            k = k.wrapping_add(1);
            std::hint::spin_loop();
        }
        let job = *s.job.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(job) = job {
            take(s, job);
        }
    }
}

fn backoff(k: &mut u32) {
    if *k < 1 << 12 {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
    *k = k.saturating_add(1);
}

/// The pool for `threads` workers (None for one thread: the caller runs everything itself).
pub fn get(threads: usize) -> Option<Arc<Pool>> {
    let threads = threads.clamp(1, MAX_THREADS);
    if threads == 1 {
        return None;
    }
    static POOLS: OnceLock<Mutex<Vec<Option<Arc<Pool>>>>> = OnceLock::new();
    let pools = POOLS.get_or_init(|| Mutex::new(vec![None; MAX_THREADS + 1]));
    let mut g = pools.lock().unwrap_or_else(|e| e.into_inner());
    Some(
        g[threads]
            .get_or_insert_with(|| Arc::new(Pool::new(threads)))
            .clone(),
    )
}

/// Run `f(i)` for i in 0..n on `threads` threads (inline when threads == 1, n == 1, or when called
/// from inside another region).
pub fn for_each<F>(threads: usize, n: usize, f: F)
where
    F: Fn(usize) + Sync + Send,
{
    if n == 0 {
        return;
    }
    if n == 1 || threads <= 1 || IN_REGION.with(|r| r.get()) {
        (0..n).for_each(f);
        return;
    }
    // Always the full pool, also when n < threads: workers with no item just check in. A smaller
    // pool would spin its own workers on top of this one's and oversubscribe the cores.
    match get(threads) {
        Some(p) => p.run(n, &f),
        None => (0..n).for_each(f),
    }
}

fn pin_threads() -> bool {
    static PIN: OnceLock<bool> = OnceLock::new();
    *PIN.get_or_init(|| std::env::var("BRAHMA_PIN_THREADS").is_ok_and(|v| v == "1"))
}

#[cfg(target_os = "linux")]
fn pin_to_core(i: usize) {
    // The cores this process may run on (a container or taskset may allow fewer than the machine has).
    unsafe {
        let mut allowed: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed) != 0 {
            return;
        }
        let cores: Vec<usize> = (0..libc::CPU_SETSIZE as usize)
            .filter(|&c| libc::CPU_ISSET(c, &allowed))
            .collect();
        if cores.is_empty() {
            return;
        }
        let mut one: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cores[i % cores.len()], &mut one);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &one);
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_to_core(_i: usize) {}

/// On a chip with performance and efficiency cores (Apple silicon), ask the scheduler for the
/// performance cores: every item of a region waits for the slowest, so one item on an efficiency
/// core holds back the whole step. macOS cannot pin a thread to a core; the user-interactive class
/// is how a thread asks for the fast ones. Other threads (disk, network, dashboard) keep the
/// default class and go to the efficiency cores first. BRAHMA_QOS=0 turns this off, to measure it.
#[cfg(target_vendor = "apple")]
fn fast_cores() {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var("BRAHMA_QOS").map_or(true, |v| v != "0")) {
        unsafe {
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
fn fast_cores() {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn every_item_runs_once() {
        for threads in [2, 3, 8] {
            for n in [0, 1, 2, 7, 100, 1000] {
                let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
                for_each(threads, n, |i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(
                    hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                    "t{threads} n{n}"
                );
            }
        }
    }

    #[test]
    fn many_regions_back_to_back() {
        let total = AtomicUsize::new(0);
        for _ in 0..5000 {
            for_each(4, 16, |i| {
                total.fetch_add(i, Ordering::Relaxed);
            });
        }
        assert_eq!(total.load(Ordering::Relaxed), 5000 * 120);
    }

    #[test]
    fn nested_call_runs_inline() {
        let total = AtomicUsize::new(0);
        for_each(4, 8, |_| {
            for_each(4, 8, |j| {
                total.fetch_add(j, Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 8 * 28);
    }

    #[test]
    fn concurrent_callers_share_a_pool() {
        let total = Arc::new(AtomicUsize::new(0));
        let hs: Vec<_> = (0..4)
            .map(|_| {
                let t = total.clone();
                std::thread::spawn(move || {
                    for _ in 0..500 {
                        for_each(3, 10, |i| {
                            t.fetch_add(i, Ordering::Relaxed);
                        });
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        assert_eq!(total.load(Ordering::Relaxed), 4 * 500 * 45);
    }

    #[test]
    fn panic_reaches_the_caller_and_the_pool_survives() {
        let r = panic::catch_unwind(|| {
            for_each(5, 50, |i| {
                if i == 37 {
                    panic!("item 37");
                }
            })
        });
        assert!(r.is_err());
        let total = AtomicUsize::new(0);
        for_each(5, 50, |i| {
            total.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 1225);
    }

    /// Both items of a 2-thread region wait for each other, so they must run on different
    /// threads at once: this fails (instead of passing by the caller doing everything) if a
    /// worker never picks an item up.
    fn meet(arrived: &AtomicUsize) {
        arrived.fetch_add(1, Ordering::SeqCst);
        let t0 = Instant::now();
        while arrived.load(Ordering::SeqCst) < 2 {
            assert!(
                t0.elapsed() < Duration::from_secs(10),
                "no worker took an item"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_worker_runs_items() {
        let caller = std::thread::current().id();
        for _ in 0..50 {
            let arrived = AtomicUsize::new(0);
            let off_caller = AtomicUsize::new(0);
            for_each(2, 2, |_| {
                meet(&arrived);
                if std::thread::current().id() != caller {
                    off_caller.fetch_add(1, Ordering::SeqCst);
                }
            });
            assert_eq!(off_caller.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn a_worker_panic_reaches_the_caller() {
        let caller = std::thread::current().id();
        let arrived = AtomicUsize::new(0);
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            for_each(2, 2, |_| {
                meet(&arrived);
                if std::thread::current().id() != caller {
                    panic!("worker item");
                }
            })
        }));
        let msg = r.expect_err("the worker's panic reaches the caller");
        assert_eq!(msg.downcast_ref::<&str>(), Some(&"worker item"));
        let total = AtomicUsize::new(0);
        for_each(2, 2, |i| {
            total.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn workers_park_and_wake() {
        let total = AtomicUsize::new(0);
        for _ in 0..3 {
            for_each(4, 8, |i| {
                total.fetch_add(i, Ordering::Relaxed);
            });
            std::thread::sleep(spin_for() + Duration::from_millis(5));
        }
        assert_eq!(total.load(Ordering::Relaxed), 3 * 28);
    }
}
