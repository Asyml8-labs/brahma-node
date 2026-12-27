// SPDX-License-Identifier: AGPL-3.0-only
//! Read-only weight storage that may be owned, memory-mapped or borrowed from a caller.
//!
//! A `Store<T>` is a pointer, a length and a keep-alive handle (the owning `Vec`, the `Mmap`, or
//! whatever the caller hands in, such as a Python buffer). The kernels only ever read through it,
//! so many threads may share one.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

/// Errors from building or running kernels.
#[derive(Debug)]
pub enum Error {
    /// Shapes or lengths that do not fit together.
    Shape(String),
    /// A file or buffer that is not in the expected format.
    Format(String),
    /// A pointer that is not aligned for its element type.
    Align(String),
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(s) => write!(f, "shape: {s}"),
            Error::Format(s) => write!(f, "format: {s}"),
            Error::Align(s) => write!(f, "alignment: {s}"),
            Error::Io(e) => write!(f, "io: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn shape_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Shape(msg.into()))
}

/// Something that keeps a store's memory alive.
pub type Keep = Arc<dyn Any + Send + Sync>;

pub struct Store<T: Copy> {
    ptr: *const T,
    len: usize,
    keep: Keep,
}

// The memory is never written through a Store, and the keep-alive is Send + Sync.
unsafe impl<T: Copy + Sync> Send for Store<T> {}
unsafe impl<T: Copy + Sync> Sync for Store<T> {}

impl<T: Copy> Clone for Store<T> {
    fn clone(&self) -> Self {
        Store {
            ptr: self.ptr,
            len: self.len,
            keep: self.keep.clone(),
        }
    }
}

impl<T: Copy + Send + Sync + 'static> Store<T> {
    pub fn from_vec(v: Vec<T>) -> Self {
        let ptr = v.as_ptr();
        let len = v.len();
        Store {
            ptr,
            len,
            keep: Arc::new(v),
        }
    }

    /// A store over memory someone else owns. `keep` must keep `len` elements at `ptr` alive and
    /// unchanged for as long as the store (and its clones) exist.
    ///
    /// # Safety
    /// `ptr` must point to `len` initialised, readable `T`s that stay valid while `keep` lives.
    pub unsafe fn from_raw(ptr: *const T, len: usize, keep: Keep) -> Result<Self> {
        if len > 0 && ptr.is_null() {
            return Err(Error::Align("null pointer".into()));
        }
        if (ptr as usize) % std::mem::align_of::<T>() != 0 {
            return Err(Error::Align(format!(
                "pointer {:p} is not aligned to {} bytes",
                ptr,
                std::mem::align_of::<T>()
            )));
        }
        Ok(Store { ptr, len, keep })
    }

    /// `count` elements at byte offset `off` of a memory map, bounds- and alignment-checked.
    pub fn from_mmap(map: Arc<memmap2::Mmap>, off: usize, count: usize) -> Result<Self> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| Error::Shape("size overflow".into()))?;
        let end = off
            .checked_add(bytes)
            .ok_or_else(|| Error::Shape("size overflow".into()))?;
        if end > map.len() {
            return Err(Error::Format(format!(
                "tensor bytes {off}..{end} past the end of a {}-byte file",
                map.len()
            )));
        }
        let ptr = unsafe { map.as_ptr().add(off) } as *const T;
        let keep: Keep = map;
        unsafe { Self::from_raw(ptr, count, keep) }
    }
}

impl<T: Copy> Store<T> {
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn nbytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// What keeps this store's memory alive (for something else reading it in place).
    pub fn keep(&self) -> Keep {
        self.keep.clone()
    }
}

/// A raw output pointer that tasks on different threads write disjoint parts of.
#[derive(Clone, Copy)]
pub(crate) struct OutPtr(pub *mut f32);
impl OutPtr {
    #[inline(always)]
    pub fn ptr(&self) -> *mut f32 {
        self.0
    }
}
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}
