// SPDX-License-Identifier: AGPL-3.0-only
//! What a caller can make brahma-expertd hold: connections, TLS handshakes and request bytes.
//!
//! * `accept`: the listeners' incoming connections. Each TCP connection takes a slot of a fixed
//!   number (and, on the federation port, one of a few per remote address) before anything is
//!   read from it, and keeps it until it closes; when there is none it is closed at once. The TLS
//!   handshake runs on its own task with a deadline, so a client that connects and says nothing
//!   holds its slot for that long only and never stalls the accept loop.
//! * `ByteBudget` / `Lease`: the federation port's request bytes per session key and in all: a
//!   call reserves the port's receive limit before its body is read, then keeps only what it
//!   still holds.
//! * `memory_budget_bytes`: compute the memory budget as available bytes minus a headroom.
//!   The headroom defaults to 8% of total RAM and the result saturates at zero.

use std::collections::HashMap;
use std::future::Future;
use std::io;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

/// Default headroom percentage of total RAM.
pub const DEFAULT_HEADROOM_PERCENT: u64 = 8;

/// Compute the memory budget as available bytes minus a headroom.
///
/// * `mem_total_bytes`: total system RAM.
/// * `mem_available_bytes`: memory available for new allocations.
/// * `headroom_percent`: None uses DEFAULT_HEADROOM_PERCENT (8%), Some(p) uses p.
///
/// The headroom is `total * p / 100` using u128 arithmetic to avoid overflow. The result
/// saturates at zero even when the headroom percentage exceeds 100% or total overflows u64.
pub fn memory_budget_bytes(
    mem_total_bytes: u64,
    mem_available_bytes: u64,
    headroom_percent: Option<u64>,
) -> u64 {
    let headroom_percent = headroom_percent.unwrap_or(DEFAULT_HEADROOM_PERCENT);
    let headroom =
        (mem_total_bytes as u128 * headroom_percent as u128 / 100u128).min(u64::MAX as u128) as u64;
    mem_available_bytes.saturating_sub(headroom)
}

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};
use tonic::transport::server::{Connected, TcpConnectInfo};

// -- byte budgets -----------------------------------------------------------------------------

/// Bytes held for callers at once: at most `total` in all, at most a per-key limit each.
pub struct ByteBudget {
    total: usize,
    state: Mutex<BudgetState>,
    room: Notify,
}

#[derive(Default)]
struct BudgetState {
    used: usize,
    by_key: HashMap<u32, usize>,
}

impl ByteBudget {
    pub fn new(total: usize) -> Arc<ByteBudget> {
        Arc::new(ByteBudget {
            total,
            state: Mutex::new(BudgetState::default()),
            room: Notify::new(),
        })
    }

    pub fn used(&self) -> usize {
        self.state.lock().unwrap().used
    }

    fn try_take(&self, key: u32, n: usize, limit: usize) -> bool {
        let mut s = self.state.lock().unwrap();
        let mine = s.by_key.get(&key).copied().unwrap_or(0);
        if s.used.saturating_add(n) > self.total || mine.saturating_add(n) > limit {
            return false;
        }
        s.used += n;
        *s.by_key.entry(key).or_insert(0) += n;
        true
    }

    fn give(&self, key: u32, n: usize) {
        if n == 0 {
            return;
        }
        {
            let mut s = self.state.lock().unwrap();
            s.used = s.used.saturating_sub(n);
            let left = s.by_key.get(&key).copied().unwrap_or(0).saturating_sub(n);
            if left > 0 {
                s.by_key.insert(key, left);
            } else {
                s.by_key.remove(&key);
            }
        }
        self.room.notify_waiters();
    }

    /// Take `n` bytes for `key`, waiting up to `wait` for room. None when the time runs out, or
    /// at once when `n` is more than the key may ever hold.
    async fn take(&self, key: u32, n: usize, limit: usize, wait: Duration) -> bool {
        if n > limit.min(self.total) {
            return false;
        }
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            let room = self.room.notified();
            tokio::pin!(room);
            room.as_mut().enable(); // registered before the check: a give() in between wakes us
            if self.try_take(key, n, limit) {
                return true;
            }
            if tokio::time::timeout_at(deadline, room).await.is_err() {
                return false;
            }
        }
    }

    /// A lease of `n` bytes for one call of `key` (None: no room within `wait`).
    pub async fn lease(
        self: &Arc<Self>,
        key: u32,
        n: usize,
        limit: usize,
        wait: Duration,
    ) -> Option<Lease> {
        if !self.take(key, n, limit, wait).await {
            return None;
        }
        Some(Lease(Arc::new(LeaseInner {
            budget: self.clone(),
            key,
            limit,
            held: Mutex::new(n),
        })))
    }
}

/// What one call holds of a ByteBudget; given back when the last clone is dropped. Cloneable so
/// it can ride in the request's extensions to the handler.
#[derive(Clone)]
pub struct Lease(Arc<LeaseInner>);

struct LeaseInner {
    budget: Arc<ByteBudget>,
    key: u32,
    limit: usize,
    held: Mutex<usize>,
}

impl Drop for LeaseInner {
    fn drop(&mut self) {
        let n = *self.held.get_mut().unwrap();
        self.budget.give(self.key, n);
    }
}

impl Lease {
    pub fn held(&self) -> usize {
        *self.0.held.lock().unwrap()
    }

    /// Hold `n` bytes from now on, giving back the rest (a no-op when it holds `n` or less).
    pub fn keep(&self, n: usize) {
        let mut h = self.0.held.lock().unwrap();
        if n < *h {
            self.0.budget.give(self.0.key, *h - n);
            *h = n;
        }
    }

    /// Hold `n` more bytes, waiting up to `wait` for room; false when there is none (or the call
    /// would hold more than its key may).
    pub async fn reserve(&self, n: usize, wait: Duration) -> bool {
        if self.held().saturating_add(n) > self.0.limit.min(self.0.budget.total) {
            return false;
        }
        if !self.0.budget.take(self.0.key, n, self.0.limit, wait).await {
            return false;
        }
        *self.0.held.lock().unwrap() += n;
        true
    }
}

// -- connections ------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct ConnLimits {
    /// connections open at once, handshakes included
    pub max: usize,
    /// connections open at once from one remote address (None: no per-address limit)
    pub per_ip: Option<usize>,
    /// how long a TLS handshake may take
    pub handshake: Duration,
}

type PerIp = Arc<Mutex<HashMap<IpAddr, usize>>>;

/// Gives back an address's connection slot.
struct IpSlot {
    map: PerIp,
    ip: IpAddr,
}

impl Drop for IpSlot {
    fn drop(&mut self) {
        let mut m = self.map.lock().unwrap();
        if let Some(n) = m.get_mut(&self.ip) {
            *n -= 1;
            if *n == 0 {
                m.remove(&self.ip);
            }
        }
    }
}

/// A TCP connection holding its slots until it is dropped.
pub struct Guarded {
    inner: TcpStream,
    _slot: OwnedSemaphorePermit,
    _ip: Option<IpSlot>,
}

impl Connected for Guarded {
    type ConnectInfo = TcpConnectInfo;

    fn connect_info(&self) -> TcpConnectInfo {
        TcpConnectInfo {
            local_addr: self.inner.local_addr().ok(),
            remote_addr: self.inner.peer_addr().ok(),
        }
    }
}

impl AsyncRead for Guarded {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for Guarded {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }
    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

pub type Incoming<IO> = tokio_stream::wrappers::ReceiverStream<Result<IO, io::Error>>;

/// The connections of `listener` under `limits`, each through `setup` (the TLS handshake, or
/// nothing) on its own task within `limits.handshake`, for `serve_with_incoming`. A connection
/// over a limit is closed unread; one whose setup fails or runs out of time is dropped.
pub fn accept<IO, F, Fut>(listener: TcpListener, limits: ConnLimits, setup: F) -> Incoming<IO>
where
    IO: Send + 'static,
    F: Fn(Guarded) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = io::Result<IO>> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let slots = Arc::new(Semaphore::new(limits.max.max(1)));
    let per_ip: PerIp = Arc::new(Mutex::new(HashMap::new()));
    let setup = Arc::new(setup);
    tokio::spawn(async move {
        loop {
            let (sock, peer) = match listener.accept().await {
                Ok(c) => c,
                Err(e) => {
                    // EMFILE and friends: back off instead of spinning on the error
                    log::warn!("accept: {e}");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                }
            };
            if tx.is_closed() {
                return;
            }
            let Ok(slot) = slots.clone().try_acquire_owned() else {
                continue; // full: closed unread (dropped)
            };
            let ip = match limits.per_ip {
                Some(cap) => {
                    let mut m = per_ip.lock().unwrap();
                    let n = m.entry(peer.ip()).or_insert(0);
                    if *n >= cap {
                        continue;
                    }
                    *n += 1;
                    Some(IpSlot {
                        map: per_ip.clone(),
                        ip: peer.ip(),
                    })
                }
                None => None,
            };
            let _ = sock.set_nodelay(true);
            let g = Guarded {
                inner: sock,
                _slot: slot,
                _ip: ip,
            };
            let (tx, setup) = (tx.clone(), setup.clone());
            tokio::spawn(async move {
                match tokio::time::timeout(limits.handshake, setup(g)).await {
                    Ok(Ok(io)) => {
                        let _ = tx.send(Ok(io)).await;
                    }
                    Ok(Err(e)) => log::debug!("connection from {peer}: {e}"),
                    Err(_) => log::debug!("connection from {peer}: handshake timed out"),
                }
            });
        }
    });
    tokio_stream::wrappers::ReceiverStream::new(rx)
}

/// This process's open-file soft limit.
#[cfg(unix)]
pub fn nofile() -> Option<u64> {
    // SAFETY: getrlimit with a valid pointer to a local struct.
    unsafe {
        let mut r = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        (libc::getrlimit(libc::RLIMIT_NOFILE, &mut r) == 0).then_some(r.rlim_cur)
    }
}

/// Raise this process's open-file soft limit to its hard limit (macOS caps it at OPEN_MAX), so
/// the connection limits above are what bounds connections, not a default of 256 descriptors.
#[cfg(unix)]
pub fn raise_nofile() -> Option<u64> {
    // SAFETY: getrlimit/setrlimit with a valid pointer to a local struct.
    unsafe {
        let mut r = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut r) != 0 {
            return None;
        }
        // setrlimit refuses more than OPEN_MAX (10240) on macOS, even with an unlimited hard limit
        let want = if cfg!(target_os = "macos") {
            r.rlim_max.min(10240)
        } else {
            r.rlim_max
        };
        if want > r.rlim_cur {
            let n = libc::rlimit {
                rlim_cur: want,
                rlim_max: r.rlim_max,
            };
            if libc::setrlimit(libc::RLIMIT_NOFILE, &n) == 0 {
                return Some(want);
            }
        }
        Some(r.rlim_cur)
    }
}

/// Windows has no descriptor soft limit: sockets are handles, bounded only by memory. The
/// connection limits are sized from this nominal number instead.
#[cfg(not(unix))]
pub const NOMINAL_NOFILE: u64 = 8192;

#[cfg(not(unix))]
pub fn nofile() -> Option<u64> {
    Some(NOMINAL_NOFILE)
}

#[cfg(not(unix))]
pub fn raise_nofile() -> Option<u64> {
    Some(NOMINAL_NOFILE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_budget_uses_eight_percent_by_default() {
        let total: u64 = 1000;
        let available: u64 = 600;
        let budget = memory_budget_bytes(total, available, None);
        // headroom = 1000 * 8 / 100 = 80, budget = 600 - 80 = 520
        assert_eq!(budget, 520);
    }

    #[test]
    fn memory_budget_uses_custom_headroom() {
        let total: u64 = 1000;
        let available: u64 = 600;
        // 20% headroom -> 200, budget = 600 - 200 = 400
        assert_eq!(memory_budget_bytes(total, available, Some(20)), 400);
        // 0% headroom -> 0, budget = 600 - 0 = 600
        assert_eq!(memory_budget_bytes(total, available, Some(0)), 600);
    }

    #[test]
    fn memory_budget_saturates_at_zero() {
        let total: u64 = 1000;
        let available: u64 = 50;
        // 8% headroom = 80, budget = 50 - 80 = 0 (saturates)
        assert_eq!(memory_budget_bytes(total, available, None), 0);
        // u64::MAX overflow case: headroom > available
        assert_eq!(memory_budget_bytes(u64::MAX, 0, Some(100)), 0);
    }

    #[tokio::test]
    async fn budgets_hold_per_key_and_in_all() {
        let b = ByteBudget::new(100);
        let w = Duration::from_millis(20);
        let a = b.lease(1, 40, 60, w).await.expect("room");
        assert!(b.lease(1, 30, 60, w).await.is_none(), "key 1 over its 60");
        let c = b.lease(2, 50, 60, w).await.expect("key 2 has room");
        assert!(b.lease(3, 20, 60, w).await.is_none(), "100 in all");
        assert!(
            b.lease(3, 70, 60, w).await.is_none(),
            "more than a key may ever hold"
        );
        a.keep(10); // the call keeps only what it still holds
        assert_eq!(b.used(), 60);
        let d = b.lease(3, 20, 60, w).await.expect("room again");
        assert!(
            !a.reserve(60, w).await,
            "a call never holds more than its key may"
        );
        assert!(a.reserve(20, w).await);
        assert_eq!(a.held(), 30);
        drop((a, c, d));
        assert_eq!(b.used(), 0);
    }

    #[tokio::test]
    async fn a_waiter_gets_room_when_it_is_given_back() {
        let b = ByteBudget::new(10);
        let a = b.lease(1, 10, 10, Duration::ZERO).await.unwrap();
        let b2 = b.clone();
        let w = tokio::spawn(async move { b2.lease(2, 5, 10, Duration::from_secs(5)).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        drop(a);
        assert!(w.await.unwrap().is_some());
    }

    #[tokio::test]
    async fn connections_over_the_limits_are_closed_and_handshakes_time_out() {
        use tokio::io::AsyncReadExt;
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let limits = ConnLimits {
            max: 3,
            per_ip: Some(2),
            handshake: Duration::from_millis(200),
        };
        // a "handshake" that waits for one byte from the client
        let mut inc = accept(l, limits, |mut g: Guarded| async move {
            let mut b = [0u8; 1];
            g.inner.read_exact(&mut b).await?;
            Ok(g)
        });
        let c1 = TcpStream::connect(addr).await.unwrap();
        let _c2 = TcpStream::connect(addr).await.unwrap();
        let mut c3 = TcpStream::connect(addr).await.unwrap(); // over the per-address limit of 2
        let mut b = [0u8; 1];
        let r = tokio::time::timeout(Duration::from_secs(2), c3.read(&mut b)).await;
        assert!(matches!(r, Ok(Ok(0)) | Ok(Err(_))), "closed unread: {r:?}");
        // c1 and c2 never finish their handshake: both are dropped after 200 ms, freeing slots
        let mut c1 = c1;
        let r = tokio::time::timeout(Duration::from_secs(2), c1.read(&mut b)).await;
        assert!(matches!(r, Ok(Ok(0)) | Ok(Err(_))), "timed out: {r:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
        let mut c4 = TcpStream::connect(addr).await.unwrap();
        tokio::io::AsyncWriteExt::write_all(&mut c4, b"x")
            .await
            .unwrap();
        let got = tokio::time::timeout(Duration::from_secs(2), futures::StreamExt::next(&mut inc))
            .await
            .expect("a connection that completes its handshake comes through");
        assert!(matches!(got, Some(Ok(_))));
    }
}
