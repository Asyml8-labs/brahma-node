// SPDX-License-Identifier: AGPL-3.0-only
//! A node's slice of the six-way transposed hexastore, on disk (ported from brahma/hexastore.py,
//! which kept it in SQLite; hexastore.rs places the rows across the mesh).
//!
//! Every triple (s, p, o) is written in six permutations; a permutation row leads with the term
//! its placement hashes (hexastore.rs). Each permutation here is one sorted index of rows.
//!
//! Terms are dictionary-encoded: each distinct string is kept once and the rows hold `u32` ids,
//! so a long IRI is not repeated in every row of every permutation. Ids are local to this store
//! and never leave it: the API and the wire use strings.
//!
//! In memory, a permutation is a sorted `Vec` of `[u32; 3]` (12 bytes a row) with two small
//! ordered overlays, rows added and base rows removed since the last merge; a merge folds them in
//! once they grow past an eighth of the base. A scan is a range of the base merged with a range
//! of the overlay.
//!
//! On disk, in the store's directory:
//!
//! * `snapshot.bin`: magic, generation, the terms, every permutation's rows, SHA-256 of all that.
//!   Written whole to `snapshot.tmp`, synced, then renamed over the old one (and the directory
//!   synced): a crash leaves the old snapshot or the new, never half of one.
//! * `log.bin`: magic and the generation of the snapshot it follows, then one record per change
//!   (`[len u32][kind u8][body][fnv64 of kind and body]`): a new term, rows inserted into a
//!   permutation, rows deleted. Each write is flushed before the call returns. On open the log is
//!   replayed onto the snapshot; a torn or damaged record at the tail (a crash mid-write) ends
//!   the replay and is cut off. A log of another generation predates the snapshot (everything in
//!   it is in the snapshot already) and is replaced.
//!
//! Compaction writes a new snapshot (one generation up) and starts an empty log: the log's bytes
//! go back to the disk, and terms no row uses any more are dropped. The ids that remain keep
//! their order, so no index needs sorting again. hexastore.rs compacts while the node is idle and
//! after a handoff dropped rows.

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use sha2::{Digest, Sha256};

/// The six permutations, by name, in index order.
pub const PERMS: [&str; 6] = ["spo", "sop", "pso", "pos", "osp", "ops"];
/// Each permutation's order of (s, p, o).
pub const ORDER: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// A triple, or a permutation row (leading term first), as strings.
pub type Row = (String, String, String);

const SNAP_MAGIC: &[u8; 8] = b"BRHXSNP1";
const LOG_MAGIC: &[u8; 8] = b"BRHXLOG1";
const SNAPSHOT: &str = "snapshot.bin";
const SNAPSHOT_TMP: &str = "snapshot.tmp";
const LOG: &str = "log.bin";
const LOG_TMP: &str = "log.tmp";
const REC_TERM: u8 = 1;
const REC_INSERT: u8 = 2;
const REC_DELETE: u8 = 3;
/// The largest log record body read back (a term of this size is refused on write as well).
const MAX_RECORD: usize = 1 << 28;
/// Overlays merge into the base past max(this, base / 8) rows.
const MERGE_MIN: usize = 1 << 16;

/// The index of a permutation name; only the six exist (names arrive from the wire).
pub fn perm_index(perm: &str) -> Result<usize, String> {
    PERMS
        .iter()
        .position(|p| *p == perm)
        .ok_or_else(|| format!("unknown index permutation {perm:?}"))
}

fn pick(t: &Row, i: usize) -> &String {
    match i {
        0 => &t.0,
        1 => &t.1,
        _ => &t.2,
    }
}

/// A triple as the row of permutation `perm` (an index into PERMS).
pub fn permute(t: &Row, perm: usize) -> Row {
    let [i, j, k] = ORDER[perm];
    (pick(t, i).clone(), pick(t, j).clone(), pick(t, k).clone())
}

/// A row of permutation `perm` back as (s, p, o).
pub fn unpermute(row: &Row, perm: usize) -> Row {
    let mut out: [Option<&String>; 3] = [None; 3];
    for (pos, idx) in ORDER[perm].iter().enumerate() {
        out[*idx] = Some(pick(row, pos));
    }
    (
        out[0].unwrap().clone(),
        out[1].unwrap().clone(),
        out[2].unwrap().clone(),
    )
}

fn fnv64(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for p in parts {
        for b in *p {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// One permutation: a sorted base and the overlays since the last merge. Invariants: `added`
/// and `base` are disjoint, `removed` is a subset of `base`.
#[derive(Default)]
struct Index {
    base: Vec<[u32; 3]>,
    added: BTreeSet<[u32; 3]>,
    removed: BTreeSet<[u32; 3]>,
}

impl Index {
    fn in_base(&self, r: &[u32; 3]) -> bool {
        self.base.binary_search(r).is_ok()
    }

    /// -> whether the row is new
    fn insert(&mut self, r: [u32; 3]) -> bool {
        let new = if self.in_base(&r) {
            self.removed.remove(&r)
        } else {
            self.added.insert(r)
        };
        self.maybe_merge();
        new
    }

    /// -> whether the row was there
    fn delete(&mut self, r: &[u32; 3]) -> bool {
        let gone = if self.added.remove(r) {
            true
        } else if self.in_base(r) {
            self.removed.insert(*r)
        } else {
            false
        };
        self.maybe_merge();
        gone
    }

    fn len(&self) -> usize {
        self.base.len() - self.removed.len() + self.added.len()
    }

    fn maybe_merge(&mut self) {
        if self.added.len() + self.removed.len() > MERGE_MIN.max(self.base.len() / 8) {
            self.merge();
        }
    }

    fn merge(&mut self) {
        if self.added.is_empty() && self.removed.is_empty() {
            return;
        }
        let mut out = Vec::with_capacity(self.len());
        let mut add = std::mem::take(&mut self.added).into_iter().peekable();
        let removed = std::mem::take(&mut self.removed);
        for r in std::mem::take(&mut self.base) {
            while let Some(a) = add.peek() {
                if *a < r {
                    out.push(*a);
                    add.next();
                } else {
                    break;
                }
            }
            if !removed.contains(&r) {
                out.push(r);
            }
        }
        out.extend(add);
        self.base = out;
    }

    /// Rows from `lo` to `hi` (both included), in order, at most `limit` (0: all).
    fn range(&self, lo: [u32; 3], hi: [u32; 3], limit: usize) -> Vec<[u32; 3]> {
        let a = self.base.partition_point(|r| *r < lo);
        let b = self.base.partition_point(|r| *r <= hi);
        let mut base = self.base[a..b]
            .iter()
            .filter(|r| self.removed.is_empty() || !self.removed.contains(*r))
            .peekable();
        let mut add = self.added.range(lo..=hi).peekable();
        let mut out = Vec::new();
        loop {
            if limit > 0 && out.len() >= limit {
                break;
            }
            let next = match (base.peek(), add.peek()) {
                (Some(x), Some(y)) => {
                    if *x < *y {
                        base.next()
                    } else {
                        add.next()
                    }
                }
                (Some(_), None) => base.next(),
                (None, Some(_)) => add.next(),
                (None, None) => break,
            };
            out.extend(next.copied());
        }
        out
    }
}

/// What a replay rebuilds.
struct Mem {
    terms: Vec<Arc<str>>,
    ids: HashMap<Arc<str>, u32>,
    idx: [Index; 6],
}

struct Inner {
    /// id -> term
    terms: Vec<Arc<str>>,
    ids: HashMap<Arc<str>, u32>,
    idx: [Index; 6],
    log: BufWriter<File>,
    log_bytes: u64,
    snap_bytes: u64,
    gen: u64,
    last_used: Instant,
}

/// The node's local triple store (module note).
pub struct TripleStore {
    dir: PathBuf,
    inner: Mutex<Inner>,
}

/// Bytes on disk: the snapshot and the log (what a compaction gives back is about the log).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Space {
    pub snapshot_bytes: u64,
    pub log_bytes: u64,
}

fn io(what: &str, e: std::io::Error) -> String {
    format!("{what}: {e}")
}

fn sync_dir(dir: &Path) {
    // a directory sync is what makes a rename durable on Unix; Windows has no such call
    #[cfg(unix)]
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|e| *e <= self.b.len())
            .ok_or("snapshot is truncated")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

fn rows_bytes(rows: &[[u32; 3]]) -> Vec<u8> {
    let mut b = Vec::with_capacity(rows.len() * 12);
    for r in rows {
        for x in r {
            b.extend_from_slice(&x.to_le_bytes());
        }
    }
    b
}

/// The state a snapshot holds.
type Loaded = (Vec<Arc<str>>, [Index; 6], u64);

fn read_snapshot(path: &Path) -> Result<Option<Loaded>, String> {
    let data = match fs::read(path) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io("hexastore snapshot", e)),
    };
    if data.len() < 8 + 8 + 4 + 32 || &data[..8] != SNAP_MAGIC {
        return Err(format!("{}: not a hexastore snapshot", path.display()));
    }
    let (body, sum) = data.split_at(data.len() - 32);
    if Sha256::digest(body)[..] != *sum {
        return Err(format!(
            "{}: the snapshot's checksum does not match",
            path.display()
        ));
    }
    let mut r = Reader { b: body, at: 8 };
    let gen = r.u64()?;
    let n = r.u32()? as usize;
    let mut terms = Vec::with_capacity(n);
    for _ in 0..n {
        let len = r.u32()? as usize;
        let s = std::str::from_utf8(r.take(len)?).map_err(|_| "snapshot term is not UTF-8")?;
        terms.push(Arc::from(s));
    }
    let mut idx: [Index; 6] = Default::default();
    for ix in idx.iter_mut() {
        let count = r.u64()? as usize;
        let raw = r.take(count.checked_mul(12).ok_or("snapshot is truncated")?)?;
        let mut base = Vec::with_capacity(count);
        for c in raw.chunks_exact(12) {
            let w = |i: usize| u32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().unwrap());
            let row = [w(0), w(1), w(2)];
            if row.iter().any(|t| *t as usize >= n) {
                return Err(
                    "snapshot row points at a term id that is not in the dictionary".into(),
                );
            }
            base.push(row);
        }
        if base.windows(2).any(|w| w[0] >= w[1]) {
            return Err("snapshot rows are not in order".into());
        }
        ix.base = base;
    }
    if r.at != body.len() {
        return Err("snapshot has trailing bytes".into());
    }
    Ok(Some((terms, idx, gen)))
}

impl TripleStore {
    /// Open (or create) the store in `dir`: the snapshot, then the log replayed onto it.
    pub fn open(dir: &Path) -> Result<TripleStore, String> {
        fs::create_dir_all(dir).map_err(|e| io("hexastore directory", e))?;
        let snap_path = dir.join(SNAPSHOT);
        let (terms, idx, gen) = read_snapshot(&snap_path)?.unwrap_or_default();
        let snap_bytes = fs::metadata(&snap_path).map(|m| m.len()).unwrap_or(0);
        let ids = terms
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let log_path = dir.join(LOG);
        let mut mem = Mem { terms, ids, idx };
        let (log, log_bytes) = match replay(&mut mem, &log_path, gen)? {
            Some(end) => {
                let mut f = OpenOptions::new()
                    .write(true)
                    .open(&log_path)
                    .map_err(|e| io("hexastore log", e))?;
                f.set_len(end).map_err(|e| io("hexastore log", e))?;
                f.seek(SeekFrom::Start(end))
                    .map_err(|e| io("hexastore log", e))?;
                (BufWriter::new(f), end)
            }
            None => (new_log(dir, gen)?, LOG_MAGIC.len() as u64 + 8),
        };
        let Mem {
            terms,
            ids,
            mut idx,
        } = mem;
        for ix in idx.iter_mut() {
            ix.merge();
        }
        let st = Inner {
            terms,
            ids,
            idx,
            log,
            log_bytes,
            snap_bytes,
            gen,
            last_used: Instant::now(),
        };
        let _ = fs::remove_file(dir.join(SNAPSHOT_TMP));
        Ok(TripleStore {
            dir: dir.to_path_buf(),
            inner: Mutex::new(st),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Insert rows into permutation `perm`; -> the rows given (as the Python returned).
    pub fn insert(&self, perm: &str, rows: &[Row]) -> Result<usize, String> {
        let p = perm_index(perm)?;
        if rows.is_empty() {
            return Ok(0);
        }
        let mut st = self.inner.lock().unwrap();
        st.last_used = Instant::now();
        let mut new_terms: Vec<u32> = Vec::new();
        let mut enc = Vec::with_capacity(rows.len());
        for r in rows {
            let mut ids = [0u32; 3];
            for (i, t) in [&r.0, &r.1, &r.2].into_iter().enumerate() {
                if t.len() > MAX_RECORD / 2 {
                    return Err("hexastore term is too long".into());
                }
                ids[i] = match st.ids.get(t.as_str()) {
                    Some(id) => *id,
                    None => {
                        let id = u32::try_from(st.terms.len())
                            .map_err(|_| "hexastore holds too many terms".to_string())?;
                        let a: Arc<str> = Arc::from(t.as_str());
                        st.terms.push(a.clone());
                        st.ids.insert(a, id);
                        new_terms.push(id);
                        id
                    }
                };
            }
            enc.push(ids);
        }
        let added: Vec<[u32; 3]> = enc.into_iter().filter(|r| st.idx[p].insert(*r)).collect();
        let st = &mut *st;
        for id in new_terms {
            let t = st.terms[id as usize].clone();
            let mut body = id.to_le_bytes().to_vec();
            body.extend_from_slice(t.as_bytes());
            write_record(st, REC_TERM, &body)?;
        }
        if !added.is_empty() {
            let mut body = vec![p as u8];
            body.extend_from_slice(&rows_bytes(&added));
            write_record(st, REC_INSERT, &body)?;
        }
        st.log.flush().map_err(|e| io("hexastore log", e))?;
        Ok(rows.len())
    }

    /// Delete rows from permutation `perm` (unknown rows are ignored); -> the rows removed.
    pub fn delete(&self, perm: &str, rows: &[Row]) -> Result<usize, String> {
        let p = perm_index(perm)?;
        let mut st = self.inner.lock().unwrap();
        st.last_used = Instant::now();
        let mut gone = Vec::new();
        for r in rows {
            let id = |t: &String| st.ids.get(t.as_str()).copied();
            let (Some(a), Some(b), Some(c)) = (id(&r.0), id(&r.1), id(&r.2)) else {
                continue;
            };
            gone.push([a, b, c]);
        }
        let gone: Vec<[u32; 3]> = gone.into_iter().filter(|r| st.idx[p].delete(r)).collect();
        if !gone.is_empty() {
            let mut body = vec![p as u8];
            body.extend_from_slice(&rows_bytes(&gone));
            let st = &mut *st;
            write_record(st, REC_DELETE, &body)?;
            st.log.flush().map_err(|e| io("hexastore log", e))?;
        }
        Ok(gone.len())
    }

    /// The rows of `perm` that lead with `lead` (and have `second` next, when given), in order,
    /// at most `limit` (0: all).
    pub fn scan(
        &self,
        perm: &str,
        lead: &str,
        second: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Row>, String> {
        let p = perm_index(perm)?;
        let mut st = self.inner.lock().unwrap();
        st.last_used = Instant::now();
        let Some(&a) = st.ids.get(lead) else {
            return Ok(Vec::new());
        };
        let (lo, hi) = match second {
            Some(s) => match st.ids.get(s) {
                Some(&b) => ([a, b, 0], [a, b, u32::MAX]),
                None => return Ok(Vec::new()),
            },
            None => ([a, 0, 0], [a, u32::MAX, u32::MAX]),
        };
        let rows = st.idx[p].range(lo, hi, limit);
        Ok(rows.into_iter().map(|r| decode(&st.terms, r)).collect())
    }

    /// Every row of `perm` (a handoff walks them).
    pub fn rows(&self, perm: &str) -> Result<Vec<Row>, String> {
        let p = perm_index(perm)?;
        let mut st = self.inner.lock().unwrap();
        st.idx[p].merge();
        Ok(st.idx[p]
            .base
            .iter()
            .map(|r| decode(&st.terms, *r))
            .collect())
    }

    /// Rows per permutation, in PERMS order.
    pub fn counts(&self) -> [usize; 6] {
        let st = self.inner.lock().unwrap();
        let mut out = [0; 6];
        for (o, ix) in out.iter_mut().zip(&st.idx) {
            *o = ix.len();
        }
        out
    }

    /// Distinct terms in the dictionary (some may be unused until the next compaction).
    pub fn terms(&self) -> usize {
        self.inner.lock().unwrap().terms.len()
    }

    pub fn space(&self) -> Space {
        let st = self.inner.lock().unwrap();
        Space {
            snapshot_bytes: st.snap_bytes,
            log_bytes: st.log_bytes,
        }
    }

    /// Seconds since the last read or write.
    pub fn idle_s(&self) -> f64 {
        self.inner.lock().unwrap().last_used.elapsed().as_secs_f64()
    }

    /// Write a new snapshot without the terms no row uses, start an empty log. -> bytes given
    /// back to the disk (negative when the store grew since the last snapshot).
    pub fn compact(&self) -> Result<i64, String> {
        let mut st = self.inner.lock().unwrap();
        let before = (st.snap_bytes + st.log_bytes) as i64;
        for ix in st.idx.iter_mut() {
            ix.merge();
        }
        // the ids still used, renumbered in their order: rows keep their order
        let n = st.terms.len();
        let mut used = vec![false; n];
        for ix in &st.idx {
            for r in &ix.base {
                for t in r {
                    used[*t as usize] = true;
                }
            }
        }
        let mut map = vec![u32::MAX; n];
        let mut terms = Vec::new();
        for (i, u) in used.iter().enumerate() {
            if *u {
                map[i] = terms.len() as u32;
                terms.push(st.terms[i].clone());
            }
        }
        for ix in st.idx.iter_mut() {
            for r in ix.base.iter_mut() {
                *r = [map[r[0] as usize], map[r[1] as usize], map[r[2] as usize]];
            }
        }
        st.ids = terms
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        st.terms = terms;
        let gen = st.gen + 1;
        let snap = encode_snapshot(&st, gen);
        let tmp = self.dir.join(SNAPSHOT_TMP);
        {
            let mut f = File::create(&tmp).map_err(|e| io("hexastore snapshot", e))?;
            f.write_all(&snap)
                .and_then(|_| f.sync_all())
                .map_err(|e| io("hexastore snapshot", e))?;
        }
        fs::rename(&tmp, self.dir.join(SNAPSHOT)).map_err(|e| io("hexastore snapshot", e))?;
        sync_dir(&self.dir);
        // the old log is of the old generation now: ignored if a crash comes before this
        st.log = new_log(&self.dir, gen)?;
        st.gen = gen;
        st.snap_bytes = snap.len() as u64;
        st.log_bytes = LOG_MAGIC.len() as u64 + 8;
        Ok(before - (st.snap_bytes + st.log_bytes) as i64)
    }
}

fn decode(terms: &[Arc<str>], r: [u32; 3]) -> Row {
    (
        terms[r[0] as usize].to_string(),
        terms[r[1] as usize].to_string(),
        terms[r[2] as usize].to_string(),
    )
}

fn encode_snapshot(st: &Inner, gen: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(SNAP_MAGIC);
    b.extend_from_slice(&gen.to_le_bytes());
    b.extend_from_slice(&(st.terms.len() as u32).to_le_bytes());
    for t in &st.terms {
        b.extend_from_slice(&(t.len() as u32).to_le_bytes());
        b.extend_from_slice(t.as_bytes());
    }
    for ix in &st.idx {
        b.extend_from_slice(&(ix.base.len() as u64).to_le_bytes());
        b.extend_from_slice(&rows_bytes(&ix.base));
    }
    let sum = Sha256::digest(&b);
    b.extend_from_slice(&sum);
    b
}

/// An empty log for generation `gen`, made whole and renamed into place.
fn new_log(dir: &Path, gen: u64) -> Result<BufWriter<File>, String> {
    let tmp = dir.join(LOG_TMP);
    {
        let mut f = File::create(&tmp).map_err(|e| io("hexastore log", e))?;
        f.write_all(LOG_MAGIC)
            .and_then(|_| f.write_all(&gen.to_le_bytes()))
            .and_then(|_| f.sync_all())
            .map_err(|e| io("hexastore log", e))?;
    }
    fs::rename(&tmp, dir.join(LOG)).map_err(|e| io("hexastore log", e))?;
    sync_dir(dir);
    let mut f = OpenOptions::new()
        .append(true)
        .open(dir.join(LOG))
        .map_err(|e| io("hexastore log", e))?;
    f.seek(SeekFrom::End(0))
        .map_err(|e| io("hexastore log", e))?;
    Ok(BufWriter::new(f))
}

fn write_record(st: &mut Inner, kind: u8, body: &[u8]) -> Result<(), String> {
    let len = (body.len() + 1) as u32;
    let sum = fnv64(&[&[kind], body]);
    let w = &mut st.log;
    w.write_all(&len.to_le_bytes())
        .and_then(|_| w.write_all(&[kind]))
        .and_then(|_| w.write_all(body))
        .and_then(|_| w.write_all(&sum.to_le_bytes()))
        .map_err(|e| io("hexastore log", e))?;
    st.log_bytes += 4 + len as u64 + 8;
    Ok(())
}

/// Replay `path` onto `st` if it follows generation `gen`. -> the offset after the last good
/// record, or None when there is no usable log (missing, or of another generation).
fn replay(st: &mut Mem, path: &Path, gen: u64) -> Result<Option<u64>, String> {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io("hexastore log", e)),
    };
    let mut data = Vec::new();
    f.read_to_end(&mut data)
        .map_err(|e| io("hexastore log", e))?;
    if data.len() < 16 || &data[..8] != LOG_MAGIC {
        return Ok(None);
    }
    if u64::from_le_bytes(data[8..16].try_into().unwrap()) != gen {
        return Ok(None);
    }
    let mut at = 16usize;
    while let Some(head) = data.get(at..at + 4) {
        let len = u32::from_le_bytes(head.try_into().unwrap()) as usize;
        if len == 0 || len > MAX_RECORD {
            break;
        }
        let Some(rec) = data.get(at + 4..at + 4 + len + 8) else {
            break;
        };
        let (kb, sum) = rec.split_at(len);
        if fnv64(&[kb]) != u64::from_le_bytes(sum.try_into().unwrap()) {
            break;
        }
        if apply(st, kb[0], &kb[1..]).is_err() {
            break;
        }
        at += 4 + len + 8;
    }
    Ok(Some(at as u64))
}

fn apply(st: &mut Mem, kind: u8, body: &[u8]) -> Result<(), ()> {
    match kind {
        REC_TERM => {
            let id = u32::from_le_bytes(body.get(..4).ok_or(())?.try_into().unwrap());
            let t = std::str::from_utf8(&body[4..]).map_err(|_| ())?;
            if id as usize != st.terms.len() {
                return Err(());
            }
            let a: Arc<str> = Arc::from(t);
            st.terms.push(a.clone());
            st.ids.insert(a, id);
            Ok(())
        }
        REC_INSERT | REC_DELETE => {
            let p = *body.first().ok_or(())? as usize;
            let raw = &body[1..];
            if p >= 6 || raw.len() % 12 != 0 {
                return Err(());
            }
            let n = st.terms.len();
            for c in raw.chunks_exact(12) {
                let w = |i: usize| u32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().unwrap());
                let r = [w(0), w(1), w(2)];
                if r.iter().any(|t| *t as usize >= n) {
                    return Err(());
                }
                if kind == REC_INSERT {
                    st.idx[p].insert(r);
                } else {
                    st.idx[p].delete(&r);
                }
            }
            Ok(())
        }
        _ => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(a: &str, b: &str, c: &str) -> Row {
        (a.into(), b.into(), c.into())
    }

    // brahma/tests/test_components.py: test_hexastore_six_permutations
    #[test]
    fn six_permutations() {
        let d = tempfile::tempdir().unwrap();
        let s = TripleStore::open(d.path()).unwrap();
        let tr = t(":Socrates", "rdf:type", ":Human");
        for (p, name) in PERMS.iter().enumerate() {
            let row = permute(&tr, p);
            assert_eq!(unpermute(&row, p), tr);
            s.insert(name, &[row]).unwrap();
        }
        assert_eq!(
            s.scan("ops", ":Human", None, 0).unwrap(),
            vec![t(":Human", "rdf:type", ":Socrates")]
        );
        assert_eq!(
            s.scan("spo", ":Socrates", Some("rdf:type"), 0).unwrap(),
            vec![tr.clone()]
        );
        assert_eq!(s.counts()[perm_index("pos").unwrap()], 1);
        assert!(s.insert("nope", &[tr]).is_err());
        assert!(perm_index("idx_spo; DROP").is_err());
    }

    // test_hexastore_dictionary_encodes_terms
    #[test]
    fn dictionary_encodes_terms_and_persists() {
        let d = tempfile::tempdir().unwrap();
        let s = TripleStore::open(d.path()).unwrap();
        let rows: Vec<Row> = (0..50)
            .map(|i| {
                t(
                    &format!(":e{i}"),
                    "rdf:type",
                    ":LongClassNameUsedEverywhere",
                )
            })
            .collect();
        assert_eq!(s.insert("spo", &rows).unwrap(), 50);
        assert_eq!(s.insert("spo", &rows[..5]).unwrap(), 5);
        assert_eq!(s.counts()[0], 50); // idempotent
        assert_eq!(s.terms(), 52); // 50 subjects + 1 predicate + 1 class
        let mut all = s.rows("spo").unwrap();
        all.sort();
        let mut want = rows.clone();
        want.sort();
        assert_eq!(all, want);
        assert_eq!(
            s.scan("spo", ":e7", None, 0).unwrap(),
            vec![rows[7].clone()]
        );
        assert_eq!(
            s.scan("spo", ":e7", Some("rdf:type"), 0).unwrap(),
            vec![rows[7].clone()]
        );
        assert!(s.scan("spo", ":missing", None, 0).unwrap().is_empty());
        assert!(s
            .scan("spo", ":e7", Some(":noSuchPred"), 0)
            .unwrap()
            .is_empty());
        let mut del = rows[..10].to_vec();
        del.push(t(":never", "seen", ":before"));
        assert_eq!(s.delete("spo", &del).unwrap(), 10);
        assert_eq!(s.counts()[0], 40);
        assert!(s.scan("spo", ":e3", None, 0).unwrap().is_empty());
        s.compact().unwrap(); // prunes the 10 subjects no row uses
        assert_eq!(s.terms(), 42);
        s.insert("spo", &[rows[3].clone()]).unwrap(); // a pruned term comes back
        assert_eq!(
            s.scan("spo", ":e3", None, 0).unwrap(),
            vec![rows[3].clone()]
        );
        drop(s);
        let s2 = TripleStore::open(d.path()).unwrap(); // reopen: snapshot + log
        assert_eq!(s2.counts()[0], 41);
        assert_eq!(
            s2.scan("spo", ":e3", None, 0).unwrap(),
            vec![rows[3].clone()]
        );
        assert_eq!(s2.scan("spo", ":e9", None, 0).unwrap().len(), 0);
        assert_eq!(s2.scan("spo", ":e49", None, 0).unwrap().len(), 1);
    }

    #[test]
    fn scans_merge_overlays_in_order_and_limit() {
        let d = tempfile::tempdir().unwrap();
        let s = TripleStore::open(d.path()).unwrap();
        // enough rows to merge the overlay into the base, then more in the overlay
        let base: Vec<Row> = (0..70_000)
            .map(|i| t(":a", "p", &format!("o{i:06}")))
            .collect();
        s.insert("spo", &base).unwrap();
        let more: Vec<Row> = (0..10)
            .map(|i| t(":a", "p", &format!("o{i:06}x")))
            .collect();
        s.insert("spo", &more).unwrap();
        s.delete("spo", &[base[1].clone()]).unwrap();
        let got = s.scan("spo", ":a", Some("p"), 0).unwrap();
        assert_eq!(got.len(), 70_009);
        // ids follow first use: base rows, then the overlay's, each in order of insertion
        assert_eq!(got[0], base[0]);
        assert_eq!(got[1], base[2]);
        assert_eq!(s.scan("spo", ":a", None, 3).unwrap().len(), 3);
        assert_eq!(s.counts()[0], 70_009);
    }

    #[test]
    fn a_torn_log_tail_is_cut_and_the_rest_kept() {
        let d = tempfile::tempdir().unwrap();
        {
            let s = TripleStore::open(d.path()).unwrap();
            s.insert("spo", &[t("a", "b", "c")]).unwrap();
            s.insert("spo", &[t("d", "e", "f")]).unwrap();
        }
        let log = d.path().join(LOG);
        let len = fs::metadata(&log).unwrap().len();
        // a crash mid-write: the last record loses its last bytes, then garbage follows
        let f = OpenOptions::new().write(true).open(&log).unwrap();
        f.set_len(len - 3).unwrap();
        drop(f);
        let s = TripleStore::open(d.path()).unwrap();
        assert_eq!(s.counts()[0], 1);
        assert_eq!(s.scan("spo", "a", None, 0).unwrap().len(), 1);
        // writes go on after the good records, and survive a reopen
        s.insert("spo", &[t("g", "h", "i")]).unwrap();
        drop(s);
        let s = TripleStore::open(d.path()).unwrap();
        assert_eq!(s.counts()[0], 2);
        assert_eq!(s.scan("spo", "g", None, 0).unwrap().len(), 1);
    }

    #[test]
    fn compaction_gives_the_log_back_and_survives_a_crash_between_steps() {
        let d = tempfile::tempdir().unwrap();
        let s = TripleStore::open(d.path()).unwrap();
        let rows: Vec<Row> = (0..3000)
            .map(|i| t(&format!(":e{i}"), "rdf:type", ":X"))
            .collect();
        s.insert("spo", &rows).unwrap();
        s.delete("spo", &rows[..2900]).unwrap();
        let before = s.space();
        assert!(s.compact().unwrap() > 0);
        let after = s.space();
        assert!(after.log_bytes < before.log_bytes);
        assert_eq!(s.terms(), 102);
        s.insert("pos", &[t("rdf:type", ":X", ":new")]).unwrap();
        // an old-generation log next to the new snapshot (a crash after the rename) is ignored
        let snap_gen = s.inner.lock().unwrap().gen;
        drop(s);
        let stale = d.path().join(LOG);
        let mut b = LOG_MAGIC.to_vec();
        b.extend_from_slice(&(snap_gen - 1).to_le_bytes());
        b.extend_from_slice(&[9, 9, 9, 9]);
        fs::write(&stale, b).unwrap();
        let s = TripleStore::open(d.path()).unwrap();
        assert_eq!(s.counts()[0], 100);
        assert_eq!(s.counts()[3], 0); // that write was in the replaced log
        assert_eq!(fs::metadata(&stale).unwrap().len(), 16);
    }

    #[test]
    fn a_damaged_snapshot_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let s = TripleStore::open(d.path()).unwrap();
        s.insert("spo", &[t("a", "b", "c")]).unwrap();
        s.compact().unwrap();
        drop(s);
        let p = d.path().join(SNAPSHOT);
        let mut b = fs::read(&p).unwrap();
        b[20] ^= 1;
        fs::write(&p, b).unwrap();
        assert!(TripleStore::open(d.path()).is_err());
    }
}
