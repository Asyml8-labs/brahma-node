// SPDX-License-Identifier: AGPL-3.0-only
//! A shared library opened by its full path, kept for the life of the process.

use std::ffi::{c_void, CStr};
use std::path::Path;

/// An open library. It is never closed: the pointers taken from it stay good.
pub struct Library(*mut c_void);

// SAFETY: the handle is only read, by calls the system allows from any thread.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    /// Opens the library at `path`, which must name a file: a bare name would let the system pick
    /// one (Windows ships an old onnxruntime.dll of its own).
    pub fn open(path: &Path) -> Result<Library, String> {
        if !path.is_file() {
            return Err(format!("{} is not a file", path.display()));
        }
        let path = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
        imp::open(&path)
            .map(Library)
            .map_err(|e| format!("{} did not load: {e}", path.display()))
    }

    /// The address of `name`.
    pub fn symbol(&self, name: &CStr) -> Result<*mut c_void, String> {
        let p = imp::symbol(self.0, name);
        if p.is_null() {
            return Err(format!("the library has no {}", name.to_string_lossy()));
        }
        Ok(p)
    }
}

#[cfg(unix)]
mod imp {
    use std::ffi::{c_void, CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        let c = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: `c` is a NUL-terminated path; dlerror's text is copied before another call.
        unsafe {
            let h = libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if !h.is_null() {
                return Ok(h);
            }
            let e = libc::dlerror();
            Err(if e.is_null() {
                "unknown error".into()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            })
        }
    }

    pub fn symbol(h: *mut c_void, name: &CStr) -> *mut c_void {
        // SAFETY: `h` came from dlopen and is never closed.
        unsafe { libc::dlsym(h, name.as_ptr()) }
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::{c_void, CStr};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    };

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        let w: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: `w` is a NUL-terminated absolute path.
        let h = unsafe {
            LoadLibraryExW(
                w.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        };
        if h.is_null() {
            return Err(std::io::Error::last_os_error().to_string());
        }
        Ok(h)
    }

    pub fn symbol(h: *mut c_void, name: &CStr) -> *mut c_void {
        // SAFETY: `h` came from LoadLibraryExW and is never freed.
        unsafe { GetProcAddress(h, name.as_ptr().cast()) }
            .map_or(std::ptr::null_mut(), |f| f as *mut c_void)
    }
}
