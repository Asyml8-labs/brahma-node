// SPDX-License-Identifier: AGPL-3.0-only
//! The few SQLite calls the knowledge store needs (knowledge.rs), from the system's own SQLite
//! library, opened at run time.
//!
//! The store is one SQLite file that `brahma knowledge` and the mesh link (Python's sqlite3) also
//! read and write, so the front must speak the same format. No SQLite crate is in the build, and
//! linking libsqlite3 at build time would make every build of the front need its development
//! files. So the library is loaded when a store is opened:
//! libsqlite3 on Linux and macOS (the one Python's sqlite3 uses), winsqlite3.dll (part of Windows
//! since 10) or sqlite3.dll on Windows. A machine without one gets an error naming what is missing
//! when the store is opened, and its chats run on without one.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Arc, OnceLock};

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_INTEGER: c_int = 1;
const SQLITE_FLOAT: c_int = 2;
const SQLITE_TEXT: c_int = 3;
const SQLITE_NULL: c_int = 5;
const SQLITE_OPEN_READWRITE: c_int = 0x2;
const SQLITE_OPEN_CREATE: c_int = 0x4;
const SQLITE_OPEN_FULLMUTEX: c_int = 0x10000;
/// SQLITE_TRANSIENT: SQLite copies a bound string before the call returns.
const TRANSIENT: isize = -1;
/// How long a statement waits for another process's lock (Python's sqlite3 waits 5 s too).
const BUSY_MS: c_int = 5000;

type Open = unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_int, *const c_char) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void) -> c_int;
type Errmsg = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type Busy = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type Prepare = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    c_int,
    *mut *mut c_void,
    *mut *const c_char,
) -> c_int;
type Step = unsafe extern "C" fn(*mut c_void) -> c_int;
type Finalize = unsafe extern "C" fn(*mut c_void) -> c_int;
type BindText = unsafe extern "C" fn(*mut c_void, c_int, *const c_char, c_int, isize) -> c_int;
type BindDouble = unsafe extern "C" fn(*mut c_void, c_int, f64) -> c_int;
type BindInt64 = unsafe extern "C" fn(*mut c_void, c_int, i64) -> c_int;
type ColumnType = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type ColumnText = unsafe extern "C" fn(*mut c_void, c_int) -> *const u8;
type ColumnBytes = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type ColumnDouble = unsafe extern "C" fn(*mut c_void, c_int) -> f64;
type ColumnInt64 = unsafe extern "C" fn(*mut c_void, c_int) -> i64;
type ColumnCount = unsafe extern "C" fn(*mut c_void) -> c_int;
type Changes = unsafe extern "C" fn(*mut c_void) -> c_int;

/// The library's entry points.
struct Lib {
    open: Open,
    close: Close,
    errmsg: Errmsg,
    busy: Busy,
    prepare: Prepare,
    step: Step,
    finalize: Finalize,
    bind_text: BindText,
    bind_double: BindDouble,
    bind_int64: BindInt64,
    column_type: ColumnType,
    column_text: ColumnText,
    column_bytes: ColumnBytes,
    column_double: ColumnDouble,
    column_int64: ColumnInt64,
    column_count: ColumnCount,
    changes: Changes,
}

#[cfg(unix)]
mod dl {
    use std::ffi::{c_void, CString};

    #[cfg(target_os = "macos")]
    pub const NAMES: &[&str] = &[
        "/usr/lib/libsqlite3.dylib",
        "libsqlite3.dylib",
        "libsqlite3.0.dylib",
    ];
    #[cfg(not(target_os = "macos"))]
    pub const NAMES: &[&str] = &["libsqlite3.so.0", "libsqlite3.so"];

    pub fn open(name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        // SAFETY: dlopen takes a NUL-terminated path; a null handle is checked
        let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        (!h.is_null()).then_some(h)
    }

    pub fn sym(h: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        // SAFETY: a live handle from dlopen and a NUL-terminated name
        let p = unsafe { libc::dlsym(h, c.as_ptr()) };
        (!p.is_null()).then_some(p)
    }
}

#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_void, CString};

    pub const NAMES: &[&str] = &["winsqlite3.dll", "sqlite3.dll"];

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub fn open(name: &str) -> Option<*mut c_void> {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: a NUL-terminated UTF-16 name; a null module is checked
        let h = unsafe { LoadLibraryW(wide.as_ptr()) };
        (!h.is_null()).then_some(h)
    }

    pub fn sym(h: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        // SAFETY: a loaded module and a NUL-terminated name
        let p = unsafe { GetProcAddress(h, c.as_ptr()) };
        (!p.is_null()).then_some(p)
    }
}

impl Lib {
    fn load() -> Result<Lib, String> {
        let h = dl::NAMES.iter().find_map(|n| dl::open(n)).ok_or_else(|| {
            format!(
                "the knowledge store needs the system's SQLite library ({}), which is not \
                     installed",
                dl::NAMES.join(" or ")
            )
        })?;
        macro_rules! sym {
            ($name:literal, $t:ty) => {{
                let p = dl::sym(h, $name)
                    .ok_or_else(|| format!("the SQLite library has no {}", $name))?;
                // SAFETY: the symbol is the SQLite C API function of that name, whose signature
                // the field's type spells out (sqlite3.h)
                unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
            }};
        }
        Ok(Lib {
            open: sym!("sqlite3_open_v2", Open),
            close: sym!("sqlite3_close_v2", Close),
            errmsg: sym!("sqlite3_errmsg", Errmsg),
            busy: sym!("sqlite3_busy_timeout", Busy),
            prepare: sym!("sqlite3_prepare_v2", Prepare),
            step: sym!("sqlite3_step", Step),
            finalize: sym!("sqlite3_finalize", Finalize),
            bind_text: sym!("sqlite3_bind_text", BindText),
            bind_double: sym!("sqlite3_bind_double", BindDouble),
            bind_int64: sym!("sqlite3_bind_int64", BindInt64),
            column_type: sym!("sqlite3_column_type", ColumnType),
            column_text: sym!("sqlite3_column_text", ColumnText),
            column_bytes: sym!("sqlite3_column_bytes", ColumnBytes),
            column_double: sym!("sqlite3_column_double", ColumnDouble),
            column_int64: sym!("sqlite3_column_int64", ColumnInt64),
            column_count: sym!("sqlite3_column_count", ColumnCount),
            changes: sym!("sqlite3_changes", Changes),
        })
    }
}

/// The library, loaded once per process (it stays loaded).
fn lib() -> Result<Arc<Lib>, String> {
    static LIB: OnceLock<Result<Arc<Lib>, String>> = OnceLock::new();
    LIB.get_or_init(|| Lib::load().map(Arc::new)).clone()
}

/// A value bound to a statement's `?`.
#[derive(Debug, Clone, Copy)]
pub enum Arg<'a> {
    Text(&'a str),
    Real(f64),
    Int(i64),
}

/// A column of a result row.
#[derive(Debug, Clone, PartialEq)]
pub enum Col {
    Null,
    Int(i64),
    Real(f64),
    Text(String),
}

impl Col {
    pub fn text(&self) -> String {
        match self {
            Col::Text(s) => s.clone(),
            Col::Int(i) => i.to_string(),
            Col::Real(x) => x.to_string(),
            Col::Null => String::new(),
        }
    }

    pub fn real(&self) -> f64 {
        match self {
            Col::Real(x) => *x,
            Col::Int(i) => *i as f64,
            Col::Text(s) => s.parse().unwrap_or(0.0),
            Col::Null => 0.0,
        }
    }

    pub fn int(&self) -> i64 {
        match self {
            Col::Int(i) => *i,
            Col::Real(x) => *x as i64,
            Col::Text(s) => s.parse().unwrap_or(0),
            Col::Null => 0,
        }
    }
}

/// One open database. Statements run one at a time (the connection is opened serialized, and
/// the store keeps it behind a lock).
pub struct Db {
    lib: Arc<Lib>,
    db: *mut c_void,
}

// SAFETY: the connection is opened with SQLITE_OPEN_FULLMUTEX, which makes every call on it safe
// from any thread
unsafe impl Send for Db {}
unsafe impl Sync for Db {}

impl Drop for Db {
    fn drop(&mut self) {
        // SAFETY: the handle came from sqlite3_open_v2 and is closed once
        unsafe {
            (self.lib.close)(self.db);
        }
    }
}

struct Stmt<'a> {
    db: &'a Db,
    st: *mut c_void,
}

impl Drop for Stmt<'_> {
    fn drop(&mut self) {
        // SAFETY: a statement from sqlite3_prepare_v2, finalized once
        unsafe {
            (self.db.lib.finalize)(self.st);
        }
    }
}

impl Db {
    /// Opens (creating it if missing) the database file at `path`.
    pub fn open(path: &str) -> Result<Db, String> {
        let lib = lib()?;
        let c = CString::new(path).map_err(|_| format!("{path}: a path with a NUL byte"))?;
        let mut db: *mut c_void = std::ptr::null_mut();
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
        // SAFETY: a NUL-terminated path and an out pointer; the handle is closed by Drop even
        // when the open failed (sqlite3.h: it is allocated either way)
        let rc = unsafe { (lib.open)(c.as_ptr(), &mut db, flags, std::ptr::null()) };
        let out = Db { lib, db };
        if rc != SQLITE_OK {
            return Err(format!("{path}: {}", out.errmsg()));
        }
        // SAFETY: a live handle
        unsafe {
            (out.lib.busy)(out.db, BUSY_MS);
        }
        Ok(out)
    }

    fn errmsg(&self) -> String {
        if self.db.is_null() {
            return "out of memory".into();
        }
        // SAFETY: a live handle; the message is a NUL-terminated string SQLite owns
        unsafe {
            let p = (self.lib.errmsg)(self.db);
            if p.is_null() {
                return "unknown error".into();
            }
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }

    fn prepare(&self, sql: &str, args: &[Arg]) -> Result<Stmt<'_>, String> {
        let c = CString::new(sql).map_err(|_| "SQL with a NUL byte".to_string())?;
        let mut st: *mut c_void = std::ptr::null_mut();
        // SAFETY: a live handle, NUL-terminated SQL, out pointers
        let rc =
            unsafe { (self.lib.prepare)(self.db, c.as_ptr(), -1, &mut st, std::ptr::null_mut()) };
        if rc != SQLITE_OK || st.is_null() {
            return Err(self.errmsg());
        }
        let stmt = Stmt { db: self, st };
        for (i, a) in args.iter().enumerate() {
            let k = (i + 1) as c_int;
            // SAFETY: a live statement; a text argument is copied by SQLite (TRANSIENT)
            let rc = unsafe {
                match *a {
                    Arg::Text(s) => (self.lib.bind_text)(
                        st,
                        k,
                        s.as_ptr() as *const c_char,
                        s.len() as c_int,
                        TRANSIENT,
                    ),
                    Arg::Real(x) => (self.lib.bind_double)(st, k, x),
                    Arg::Int(x) => (self.lib.bind_int64)(st, k, x),
                }
            };
            if rc != SQLITE_OK {
                return Err(self.errmsg());
            }
        }
        Ok(stmt)
    }

    /// Runs one statement that returns no rows; the rows it changed.
    pub fn execute(&self, sql: &str, args: &[Arg]) -> Result<usize, String> {
        let st = self.prepare(sql, args)?;
        loop {
            // SAFETY: a live statement
            match unsafe { (self.lib.step)(st.st) } {
                SQLITE_DONE => break,
                SQLITE_ROW => continue,
                _ => return Err(self.errmsg()),
            }
        }
        // SAFETY: a live handle
        Ok(unsafe { (self.lib.changes)(self.db) }.max(0) as usize)
    }

    /// Runs several statements separated by semicolons (a schema), none with arguments.
    pub fn execute_batch(&self, sql: &str) -> Result<(), String> {
        for part in sql.split(';') {
            if !part.trim().is_empty() {
                self.execute(part, &[])?;
            }
        }
        Ok(())
    }

    /// Every row of a query.
    pub fn query(&self, sql: &str, args: &[Arg]) -> Result<Vec<Vec<Col>>, String> {
        let st = self.prepare(sql, args)?;
        let mut rows = Vec::new();
        loop {
            // SAFETY: a live statement; column pointers are read before the next step
            match unsafe { (self.lib.step)(st.st) } {
                SQLITE_DONE => break,
                SQLITE_ROW => {
                    let n = unsafe { (self.lib.column_count)(st.st) };
                    let mut row = Vec::with_capacity(n.max(0) as usize);
                    for i in 0..n {
                        row.push(unsafe { self.column(st.st, i) });
                    }
                    rows.push(row);
                }
                _ => return Err(self.errmsg()),
            }
        }
        Ok(rows)
    }

    /// SAFETY: `st` is a statement that has just stepped to a row, and `i` one of its columns.
    unsafe fn column(&self, st: *mut c_void, i: c_int) -> Col {
        match (self.lib.column_type)(st, i) {
            SQLITE_INTEGER => Col::Int((self.lib.column_int64)(st, i)),
            SQLITE_FLOAT => Col::Real((self.lib.column_double)(st, i)),
            SQLITE_NULL => Col::Null,
            t => {
                let p = (self.lib.column_text)(st, i);
                let n = (self.lib.column_bytes)(st, i).max(0) as usize;
                if p.is_null() {
                    return Col::Null;
                }
                let s = String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned();
                if t == SQLITE_TEXT {
                    Col::Text(s)
                } else {
                    // a blob, read as text: the store keeps none
                    Col::Text(s)
                }
            }
        }
    }

    /// Runs `f` in one transaction: committed when it returns Ok, rolled back when it fails.
    pub fn transaction<T>(&self, f: impl FnOnce(&Db) -> Result<T, String>) -> Result<T, String> {
        self.execute("BEGIN", &[])?;
        match f(self) {
            Ok(v) => {
                self.execute("COMMIT", &[])?;
                Ok(v)
            }
            Err(e) => {
                let _ = self.execute("ROLLBACK", &[]);
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_written_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        let db = Db::open(&path.to_string_lossy()).unwrap();
        db.execute_batch("CREATE TABLE t (a TEXT, b REAL, c INTEGER); CREATE INDEX ti ON t (a);")
            .unwrap();
        let n = db
            .transaction(|db| {
                db.execute(
                    "INSERT INTO t VALUES (?,?,?)",
                    &[Arg::Text("héllo"), Arg::Real(0.5), Arg::Int(7)],
                )
            })
            .unwrap();
        assert_eq!(n, 1);
        let rows = db.query("SELECT a, b, c, NULL FROM t", &[]).unwrap();
        assert_eq!(
            rows,
            vec![vec![
                Col::Text("héllo".into()),
                Col::Real(0.5),
                Col::Int(7),
                Col::Null
            ]]
        );
        let failed: Result<(), String> = db.transaction(|db| {
            db.execute("INSERT INTO t VALUES ('x', 1, 1)", &[])?;
            Err("no".into())
        });
        assert!(failed.is_err());
        assert_eq!(
            db.query("SELECT COUNT(*) FROM t", &[]).unwrap()[0][0],
            Col::Int(1)
        );
        assert!(db.execute("SELECT * FROM nowhere", &[]).is_err());
    }
}
