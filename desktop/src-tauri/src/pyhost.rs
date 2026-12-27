// SPDX-License-Identifier: AGPL-3.0-only
//! The app's own executable runs the node's Python, so macOS counts the node as Mybrahma.
//!
//! macOS lets a program reach the local network only with the Local Network permission. It records
//! that permission for an app and tells programs apart by their main executable's code signature and
//! UUID (Apple TN3179). The node used to run as the bundled python-build-standalone `python3`: a stock
//! binary, signed ad hoc by its linker, whose UUID every copy of that Python release shares (uv
//! installs the same file). So the node was not Mybrahma to macOS, and the Mybrahma switch in
//! Privacy & Security > Local Network did not let it send its LAN hellos.
//!
//! Now the node runs as Mybrahma's own executable. Started through a link named `mybrahma-python`
//! (`link`), `main` hands the process to `run_if_python`: it loads the bundled libpython and passes
//! the arguments to Python's own main (`Py_BytesMain`). The process has the app's signature, UUID
//! and Info.plist. Python's `sys.executable` is the link, so what the node starts with it (a restart
//! after a model switch and the media parser) runs the same way.
//!
//! Accepted cost: any program running as this user can make its own `mybrahma-python` link and run
//! Python code (`-c`) as Mybrahma, with the permissions the user gave Mybrahma (today, Local Network).
//! That is what running the node as the app means: the node is arbitrary Python. What it cannot do
//! is load other code into the signed app: the runtime comes only from the bundle in a release
//! build (`runtime_dir`), and the app keeps the hardened runtime's library validation (no
//! disable-library-validation entitlement), so only libraries signed with Mybrahma's Team ID load.

use std::{
    ffi::{c_char, c_int, CString, OsString},
    io,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
};

#[path = "pyver.rs"]
mod pyver;

/// The name the app's executable answers to as Python.
pub const LINK: &str = "mybrahma-python";
/// Where the runtime is, for tests and development builds (a release finds it in the bundle).
pub const RUNTIME_ENV: &str = "MYBRAHMA_RUNTIME";

/// Run Python and return its exit code when this process was started as `mybrahma-python`;
/// None for the app itself.
pub fn run_if_python() -> Option<i32> {
    let argv: Vec<OsString> = std::env::args_os().collect();
    let name = argv.first().map(Path::new).and_then(Path::file_name)?;
    if name != LINK {
        return None;
    }
    Some(match run(&argv) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("{LINK}: {e}");
            127
        }
    })
}

/// The bundled runtime: `Contents/Resources/runtime` beside the real executable (the link points at
/// `Contents/MacOS/Mybrahma`). Debug builds (tests, development) may name another in
/// `$MYBRAHMA_RUNTIME`; a release build never does, so nobody can make the signed app load a
/// libpython from outside its bundle.
pub fn runtime_dir() -> io::Result<PathBuf> {
    if cfg!(debug_assertions) {
        if let Some(d) = std::env::var_os(RUNTIME_ENV).filter(|d| !d.is_empty()) {
            return Ok(PathBuf::from(d));
        }
    }
    let exe = std::env::current_exe()?.canonicalize()?;
    let contents = exe
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| io::Error::other("no bundle"))?;
    Ok(contents.join("Resources").join("runtime"))
}

/// libpython3.X in the runtime's lib directory (not the stable-ABI libpython3), if there is one.
pub fn libpython(python_home: &Path) -> Option<PathBuf> {
    let ext = if cfg!(target_os = "macos") {
        ".dylib"
    } else {
        ".so"
    };
    let dir = python_home.join("lib");
    let names: Vec<String> = std::fs::read_dir(&dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name())
        .filter_map(|n| n.to_string_lossy().into_owned().into())
        .filter(|n: &String| {
            n.strip_prefix("libpython3.")
                .and_then(|r| r.strip_suffix(ext))
                .is_some_and(|minor| !minor.is_empty() && minor.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect();
    pyver::newest_libpython(&names, ext).map(|name| dir.join(name))
}

/// `dir/mybrahma-python`, a link to `exe`: made, or fixed when it points elsewhere (the app moved
/// or was updated in place).
pub fn link(dir: &Path, exe: &Path) -> io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let p = dir.join(LINK);
    if std::fs::read_link(&p).ok().as_deref() == Some(exe) {
        return Ok(p);
    }
    match std::fs::remove_file(&p) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    std::os::unix::fs::symlink(exe, &p)?;
    Ok(p)
}

type DecodeLocale = unsafe extern "C" fn(*const c_char, *mut usize) -> *mut libc::wchar_t;
type SetPythonHome = unsafe extern "C" fn(*const libc::wchar_t);
type BytesMain = unsafe extern "C" fn(c_int, *mut *mut c_char) -> c_int;

fn cstr(b: &[u8]) -> io::Result<CString> {
    CString::new(b).map_err(|_| io::Error::other("an argument holds a NUL byte"))
}

unsafe fn sym<T>(lib: *mut libc::c_void, name: &str) -> io::Result<T> {
    let c = cstr(name.as_bytes())?;
    let p = libc::dlsym(lib, c.as_ptr());
    if p.is_null() {
        return Err(io::Error::other(format!("libpython has no {name}")));
    }
    Ok(std::mem::transmute_copy::<*mut libc::c_void, T>(&p))
}

fn run(argv: &[OsString]) -> io::Result<i32> {
    let home = runtime_dir()?.join("python");
    let lib = libpython(&home).ok_or_else(|| {
        io::Error::other(format!(
            "no libpython3.X under {}",
            home.join("lib").display()
        ))
    })?;
    let lib_c = cstr(lib.as_os_str().as_bytes())?;
    // RTLD_GLOBAL: extension modules are built to find Python's symbols in the process, as they do
    // in a python3 that has the interpreter linked in.
    let handle = unsafe { libc::dlopen(lib_c.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
    if handle.is_null() {
        let why = unsafe { std::ffi::CStr::from_ptr(libc::dlerror()) }
            .to_string_lossy()
            .into_owned();
        return Err(io::Error::other(format!(
            "cannot load {}: {why}",
            lib.display()
        )));
    }
    let home_c = cstr(home.as_os_str().as_bytes())?;
    let mut args: Vec<CString> = argv
        .iter()
        .map(|a| cstr(a.as_bytes()))
        .collect::<io::Result<_>>()?;
    let mut ptrs: Vec<*mut c_char> = args.iter_mut().map(|a| a.as_ptr() as *mut c_char).collect();
    ptrs.push(std::ptr::null_mut());
    unsafe {
        let decode: DecodeLocale = sym(handle, "Py_DecodeLocale")?;
        let set_home: SetPythonHome = sym(handle, "Py_SetPythonHome")?;
        let main: BytesMain = sym(handle, "Py_BytesMain")?;
        // The home is set in the interpreter, not as PYTHONHOME: `-I` (the media parser runs with it)
        // ignores PYTHON* variables. Py_SetPythonHome is deprecated from 3.11 and still works in 3.12,
        // the runtime's Python (desktop/runtime/build_runtime.py); 3.13 needs PyConfig.home instead.
        let w = decode(home_c.as_ptr(), std::ptr::null_mut());
        if w.is_null() {
            return Err(io::Error::other("cannot decode the runtime path"));
        }
        set_home(w); // kept for the life of the process, as Python requires
        Ok(main((ptrs.len() - 1) as c_int, ptrs.as_mut_ptr()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mybrahma-pyhost-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn finds_the_versioned_libpython_only() {
        let d = tmp("lib");
        let lib = d.join("lib");
        fs::create_dir_all(&lib).unwrap();
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        for n in [
            format!("libpython3.{ext}"),
            format!("libtcl9.0.{ext}"),
            "libpython3.12.a".into(),
        ] {
            fs::write(lib.join(n), "").unwrap();
        }
        assert_eq!(
            libpython(&d),
            None,
            "the stable-ABI stub is not the interpreter"
        );
        fs::write(lib.join(format!("libpython3.12.{ext}")), "").unwrap();
        assert_eq!(
            libpython(&d),
            Some(lib.join(format!("libpython3.12.{ext}")))
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn link_is_made_and_repointed() {
        let d = tmp("link");
        let (a, b) = (d.join("a"), d.join("b"));
        fs::write(&a, "").unwrap();
        fs::write(&b, "").unwrap();
        let p = link(&d.join("bin"), &a).unwrap();
        assert_eq!(p.file_name().unwrap(), LINK);
        assert_eq!(fs::read_link(&p).unwrap(), a);
        assert_eq!(
            link(&d.join("bin"), &a).unwrap(),
            p,
            "unchanged when it already points there"
        );
        link(&d.join("bin"), &b).unwrap();
        assert_eq!(
            fs::read_link(&p).unwrap(),
            b,
            "the app moved: the link follows"
        );
        let _ = fs::remove_dir_all(&d);
    }
}
