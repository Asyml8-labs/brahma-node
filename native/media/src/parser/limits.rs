// SPDX-License-Identifier: AGPL-3.0-only
//! What a parser process may use. On Unix it limits itself before it touches the file; Windows has
//! no such limits, so there the node puts it in a job object that caps its memory and ends it with
//! the node. On both, a thread watches the memory in use and ends the process past the limit:
//! macOS refuses the address-space limit, and a job object can fail to be made.

use std::io;
use std::process::{Child, Command, ExitStatus};
use std::time::Duration;

/// The exit code of a parser that used too much memory.
const OUT_OF_MEMORY: i32 = 77;

/// Ends the process at once: exit handlers, such as a GPU library's, have nothing to do here.
pub fn leave(code: i32) -> ! {
    #[cfg(unix)]
    // SAFETY: _exit takes any code and does not return.
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}

/// Ends the process once it uses more than `bytes`, looking every 20 ms.
fn watch(bytes: usize) {
    let watcher = std::thread::Builder::new()
        .stack_size(64 << 10)
        .spawn(move || loop {
            if used_bytes().is_some_and(|n| n > bytes) {
                leave(OUT_OF_MEMORY);
            }
            std::thread::sleep(Duration::from_millis(20));
        });
    if watcher.is_err() {
        leave(OUT_OF_MEMORY);
    }
}

/// Whether a parser that ended this way ran out of memory.
pub fn out_of_memory(status: ExitStatus) -> bool {
    // A failed allocation aborts the process, and so does an overflowed stack
    #[cfg(unix)]
    let aborted = std::os::unix::process::ExitStatusExt::signal(&status) == Some(libc::SIGABRT);
    #[cfg(windows)]
    let aborted = matches!(
        status.code(),
        Some(windows_sys::Win32::Foundation::STATUS_STACK_BUFFER_OVERRUN)
            | Some(windows_sys::Win32::Foundation::STATUS_STACK_OVERFLOW)
    );
    aborted || status.code() == Some(OUT_OF_MEMORY)
}

#[cfg(unix)]
pub use unix::*;
#[cfg(windows)]
pub use windows::*;

#[cfg(unix)]
mod unix {
    use super::*;

    /// Nothing: on Unix a parser limits itself.
    pub struct Cap;

    impl Cap {
        pub fn new(_bytes: usize) -> Cap {
            Cap
        }

        pub fn spawn(&self, command: &mut Command) -> io::Result<Child> {
            command.spawn()
        }
    }

    pub fn limit_self(mem_bytes: usize, cpu_s: u64) {
        let limits = [
            (libc::RLIMIT_AS, mem_bytes as u64),
            (libc::RLIMIT_CPU, cpu_s),
            (libc::RLIMIT_FSIZE, 0),
            (libc::RLIMIT_NOFILE, 64),
            (libc::RLIMIT_CORE, 0),
        ];
        // A write past the file limit fails without ending the process: on Intel Macs the system
        // tries one when it turns a photo upright, and manages without it.
        // SAFETY: ignoring a signal installs no handler.
        unsafe { libc::signal(libc::SIGXFSZ, libc::SIG_IGN) };
        for (resource, value) in limits {
            let mut now = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: both calls get a valid resource and a pointer to an rlimit that outlives
            // them. macOS refuses RLIMIT_AS; the watcher covers that.
            unsafe {
                if libc::getrlimit(resource, &mut now) == 0 {
                    // RLIM_INFINITY is the largest value, so this only ever lowers a limit
                    now.rlim_max = now.rlim_max.min(value as libc::rlim_t);
                    now.rlim_cur = now.rlim_max;
                    libc::setrlimit(resource, &now);
                }
            }
        }
        watch(mem_bytes);
    }

    /// Memory resident now. Not the peak: on Linux that starts from the node's own.
    #[cfg(target_os = "linux")]
    pub fn used_bytes() -> Option<usize> {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: usize = statm.split_whitespace().nth(1)?.parse().ok()?;
        // SAFETY: sysconf only reads a setting.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        Some(pages * usize::try_from(page).ok()?)
    }

    /// The most memory that was resident, which macOS counts in bytes and starts at zero.
    #[cfg(not(target_os = "linux"))]
    pub fn used_bytes() -> Option<usize> {
        // SAFETY: an all-zero rusage is valid, and getrusage fills the one it is given.
        unsafe {
            let mut usage: libc::rusage = std::mem::zeroed();
            (libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0)
                .then_some(usage.ru_maxrss as usize)
        }
    }
}

#[cfg(windows)]
mod windows {
    use std::mem::{size_of, zeroed};
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::os::windows::process::CommandExt;

    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
    };
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, CREATE_NO_WINDOW};

    use super::*;

    /// A job object: each process in it may commit so much memory, and all of them end when this
    /// closes, which the node's own end does too. None where it could not be made; the parser's
    /// watcher is then the only limit.
    pub struct Cap(Option<OwnedHandle>);

    impl Cap {
        pub fn new(bytes: usize) -> Cap {
            // SAFETY: CreateJobObjectW takes null for both; the handle it returns is owned here
            // and nowhere else. The limits are a zeroed plain struct, passed with its own size.
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    return Cap(None);
                }
                let job = OwnedHandle::from_raw_handle(job);
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
                info.BasicLimitInformation.LimitFlags =
                    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
                info.ProcessMemoryLimit = bytes;
                let set = SetInformationJobObject(
                    job.as_raw_handle(),
                    JobObjectExtendedLimitInformation,
                    std::ptr::from_ref(&info).cast(),
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                Cap((set != 0).then_some(job))
            }
        }

        /// Starts the parser and puts it in the job; it has been sent nothing yet.
        pub fn spawn(&self, command: &mut Command) -> io::Result<Child> {
            let child = command.creation_flags(CREATE_NO_WINDOW).spawn()?;
            if let Some(job) = &self.0 {
                // SAFETY: both handles are open: `self` and `child` own them.
                unsafe { AssignProcessToJobObject(job.as_raw_handle(), child.as_raw_handle()) };
            }
            Ok(child)
        }
    }

    pub fn limit_self(mem_bytes: usize, _cpu_s: u64) {
        watch(mem_bytes);
    }

    /// Memory committed by this process.
    pub fn used_bytes() -> Option<usize> {
        // SAFETY: the counters are a zeroed plain struct, passed with its own size.
        unsafe {
            let mut c: PROCESS_MEMORY_COUNTERS = zeroed();
            let size = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            (GetProcessMemoryInfo(GetCurrentProcess(), &mut c, size) != 0)
                .then_some(c.PagefileUsage)
        }
    }
}
