// SPDX-License-Identifier: AGPL-3.0-only
//! The terminal itself: keys one by one, its size, and the screen given back as it was. Windows'
//! console speaks the same escape sequences once it is asked to.

use std::io::{IsTerminal as _, Write as _};
use std::sync::{Mutex, MutexGuard};

/// The other screen, pasted text marked as such, and the wheel.
const ENTER: &str = "\x1b[?1049h\x1b[?2004h\x1b[?1000h\x1b[?1006h\x1b[2J";
const LEAVE: &str = "\x1b[0m\x1b[?1006l\x1b[?1000l\x1b[?2004l\x1b[?25h\x1b[?1049l";

/// Whether there is a terminal to draw in and read from.
pub fn there() -> bool {
    std::io::stdin().is_terminal()
        && std::io::stdout().is_terminal()
        && std::env::var_os("TERM").map_or(true, |t| t != "dumb")
}

pub fn write(text: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(text.as_bytes()).and_then(|()| out.flush());
}

/// The wheel for this program (it scrolls the conversation), or for the terminal (text can be
/// selected).
pub fn wheel(on: bool) {
    let k = if on { 'h' } else { 'l' };
    write(&format!("\x1b[?1000{k}\x1b[?1006{k}"));
}

/// How the terminal was, while it is ours.
static BEFORE: Mutex<Option<sys::Before>> = Mutex::new(None);

fn before() -> MutexGuard<'static, Option<sys::Before>> {
    BEFORE.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn take() -> std::io::Result<()> {
    *before() = Some(sys::raw()?);
    write(ENTER);
    Ok(())
}

/// Give the terminal back as it was. Once: a second call does nothing.
pub fn give_back() {
    if let Some(b) = before().take() {
        write(LEAVE);
        sys::restore(&b);
    }
}

/// Give it back for now, as Ctrl+Z does, until the shell brings this program back.
#[cfg(unix)]
pub fn suspend() -> std::io::Result<()> {
    give_back();
    // SAFETY: a plain system call. The whole group stops: `brahma code` waits for this program in
    // Python, and the shell waits for both
    unsafe { libc::kill(0, libc::SIGTSTP) };
    take()
}

pub use sys::{size, Input};

#[cfg(unix)]
mod sys {
    use std::io::{Error, Read as _, Result};

    pub type Before = libc::termios;

    pub fn raw() -> Result<Before> {
        // SAFETY: termios is plain data that tcgetattr fills
        let mut now: Before = unsafe { std::mem::zeroed() };
        // SAFETY: valid pointers to termios
        unsafe {
            if libc::tcgetattr(0, &mut now) != 0 {
                return Err(Error::last_os_error());
            }
            let before = now;
            libc::cfmakeraw(&mut now);
            if libc::tcsetattr(0, libc::TCSADRAIN, &now) != 0 {
                return Err(Error::last_os_error());
            }
            Ok(before)
        }
    }

    pub fn restore(before: &Before) {
        // SAFETY: what tcgetattr gave
        unsafe { libc::tcsetattr(0, libc::TCSADRAIN, before) };
    }

    /// Columns and rows.
    pub fn size() -> Option<(usize, usize)> {
        // SAFETY: winsize is plain data that ioctl fills
        let mut s: libc::winsize = unsafe { std::mem::zeroed() };
        // SAFETY: a valid pointer to winsize
        let ok = unsafe { libc::ioctl(1, libc::TIOCGWINSZ, &mut s) } == 0;
        (ok && s.ws_col > 0).then_some((s.ws_col.into(), s.ws_row.into()))
    }

    /// What is typed, as bytes.
    #[derive(Default)]
    pub struct Input {}

    impl Input {
        /// The next bytes: none when the terminal is gone.
        pub fn read(&mut self) -> Vec<u8> {
            let mut buf = [0; 4096];
            // not std's own buffer: a read takes what is there
            let mut tty = std::mem::ManuallyDrop::new(
                // SAFETY: standard input stays open, and ManuallyDrop never closes it
                unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(0) },
            );
            loop {
                match tty.read(&mut buf) {
                    Ok(n) => return buf[..n].to_vec(),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => return Vec::new(),
                }
            }
        }
    }
}

#[cfg(windows)]
mod sys {
    use std::io::{Error, Result};
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Console::{
        GetConsoleMode, GetConsoleScreenBufferInfo, GetStdHandle, ReadConsoleW, SetConsoleMode,
        CONSOLE_SCREEN_BUFFER_INFO, DISABLE_NEWLINE_AUTO_RETURN, ENABLE_EXTENDED_FLAGS,
        ENABLE_PROCESSED_OUTPUT, ENABLE_VIRTUAL_TERMINAL_INPUT, ENABLE_VIRTUAL_TERMINAL_PROCESSING,
        STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };

    /// The modes of the input and the output.
    pub type Before = (u32, u32);

    fn input() -> HANDLE {
        // SAFETY: a plain system call
        unsafe { GetStdHandle(STD_INPUT_HANDLE) }
    }

    fn output() -> HANDLE {
        // SAFETY: a plain system call
        unsafe { GetStdHandle(STD_OUTPUT_HANDLE) }
    }

    pub fn raw() -> Result<Before> {
        let (mut i, mut o) = (0, 0);
        // SAFETY: valid pointers; a handle that is no console fails
        unsafe {
            if GetConsoleMode(input(), &mut i) == 0 || GetConsoleMode(output(), &mut o) == 0 {
                return Err(Error::last_os_error());
            }
            let draw = ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
            if SetConsoleMode(output(), draw | DISABLE_NEWLINE_AUTO_RETURN) == 0
                || SetConsoleMode(
                    input(),
                    ENABLE_VIRTUAL_TERMINAL_INPUT | ENABLE_EXTENDED_FLAGS,
                ) == 0
            {
                let e = Error::last_os_error();
                restore(&(i, o));
                return Err(e);
            }
        }
        Ok((i, o))
    }

    pub fn restore(before: &Before) {
        // SAFETY: the modes GetConsoleMode gave
        unsafe {
            SetConsoleMode(input(), before.0 | ENABLE_EXTENDED_FLAGS);
            SetConsoleMode(output(), before.1);
        }
    }

    /// Columns and rows of the window.
    pub fn size() -> Option<(usize, usize)> {
        // SAFETY: plain data that the call fills
        let mut s: CONSOLE_SCREEN_BUFFER_INFO = unsafe { std::mem::zeroed() };
        // SAFETY: a valid pointer
        let ok = unsafe { GetConsoleScreenBufferInfo(output(), &mut s) } != 0;
        let w = usize::try_from(i32::from(s.srWindow.Right) - i32::from(s.srWindow.Left) + 1);
        let h = usize::try_from(i32::from(s.srWindow.Bottom) - i32::from(s.srWindow.Top) + 1);
        ok.then_some((w.ok()?, h.ok()?))
    }

    /// What is typed, as UTF-8 bytes.
    #[derive(Default)]
    pub struct Input {
        /// half of a character that two reads split
        half: Option<u16>,
    }

    impl Input {
        /// The next bytes: none when the console is gone.
        pub fn read(&mut self) -> Vec<u8> {
            let mut buf = [0u16; 2048];
            loop {
                let mut n = 0;
                // SAFETY: the buffer holds as many characters as the call is told
                let ok = unsafe {
                    ReadConsoleW(
                        input(),
                        buf.as_mut_ptr().cast(),
                        buf.len() as u32,
                        &mut n,
                        std::ptr::null(),
                    )
                };
                if ok == 0 {
                    return Vec::new();
                }
                let mut text: Vec<u16> = self.half.take().into_iter().collect();
                text.extend_from_slice(&buf[..n as usize]);
                if text.last().is_some_and(|u| (0xd800..0xdc00).contains(u)) {
                    self.half = text.pop();
                }
                if !text.is_empty() {
                    return String::from_utf16_lossy(&text).into_bytes();
                }
            }
        }
    }
}
