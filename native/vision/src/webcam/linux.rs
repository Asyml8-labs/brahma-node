// SPDX-License-Identifier: AGPL-3.0-only
//! A webcam over Video4Linux (linux/videodev2.h, the 64-bit layout).

use std::ffi::CString;
use std::io::Error;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::raw::c_ulong;
use std::path::{Path, PathBuf};

use crate::camera::{Shot, Source};
use crate::Result;

const CAPTURE: u32 = 1;
const MMAP: u32 = 1;
const CAN_CAPTURE: u32 = 1;
const CAN_STREAM: u32 = 0x0400_0000;
const HAS_DEVICE_CAPS: u32 = 0x8000_0000;
/// The camera says this buffer's picture is damaged.
const DAMAGED: u32 = 0x40;
const MJPG: u32 = u32::from_le_bytes(*b"MJPG");
const JPEG: u32 = u32::from_le_bytes(*b"JPEG");
const YUYV: u32 = u32::from_le_bytes(*b"YUYV");
const BUFFERS: u32 = 4;
/// How long one wait for a picture is, in milliseconds.
const WAIT: i32 = 250;

#[repr(C)]
#[derive(Default)]
struct Capability {
    driver: [u8; 16],
    card: [u8; 32],
    bus: [u8; 32],
    version: u32,
    all: u32,
    device: u32,
    reserved: [u32; 3],
}

#[repr(C)]
#[derive(Default)]
struct Described {
    index: u32,
    kind: u32,
    flags: u32,
    description: [u8; 32],
    format: u32,
    code: u32,
    reserved: [u32; 3],
}

#[repr(C, align(8))]
#[derive(Default)]
struct Picture {
    width: u32,
    height: u32,
    format: u32,
    field: u32,
    stride: u32,
    size: u32,
    rest: [u32; 32],
    more: [u32; 12],
}

#[repr(C)]
#[derive(Default)]
struct Format {
    kind: u32,
    picture: Picture,
}

#[repr(C)]
#[derive(Default)]
struct Request {
    count: u32,
    kind: u32,
    memory: u32,
    capabilities: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Default)]
struct Buffer {
    index: u32,
    kind: u32,
    used: u32,
    flags: u32,
    field: u32,
    time: [i64; 2],
    code: [u32; 4],
    sequence: u32,
    memory: u32,
    offset: u64,
    length: u32,
    reserved: [u32; 2],
}

/// The number the kernel knows a request by: 2 reads, 1 writes, 3 both.
const fn request<T>(way: u32, n: u32) -> c_ulong {
    (way << 30 | (std::mem::size_of::<T>() as u32) << 16 | (b'V' as u32) << 8 | n) as c_ulong
}

const QUERYCAP: c_ulong = request::<Capability>(2, 0);
const ENUM_FMT: c_ulong = request::<Described>(3, 2);
const S_FMT: c_ulong = request::<Format>(3, 5);
const REQBUFS: c_ulong = request::<Request>(3, 8);
const QUERYBUF: c_ulong = request::<Buffer>(3, 9);
const QBUF: c_ulong = request::<Buffer>(3, 15);
const DQBUF: c_ulong = request::<Buffer>(3, 17);
const STREAMON: c_ulong = request::<i32>(1, 18);
const STREAMOFF: c_ulong = request::<i32>(1, 19);

/// `T` must be the type that `what` was made from.
fn ask<T>(fd: &OwnedFd, what: c_ulong, arg: &mut T) -> std::io::Result<()> {
    loop {
        // SAFETY: the kernel reads and writes size_of::<T>() bytes at `arg`, as `what` says.
        if unsafe { libc::ioctl(fd.as_raw_fd(), what as _, arg as *mut T) } >= 0 {
            return Ok(());
        }
        let e = Error::last_os_error();
        if e.raw_os_error() != Some(libc::EINTR) {
            return Err(e);
        }
    }
}

struct Mapped {
    at: *mut libc::c_void,
    len: usize,
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: mapped by us with this length, and nobody else holds it.
        unsafe { libc::munmap(self.at, self.len) };
    }
}

pub struct Webcam {
    // dropped in this order: the buffers, then the device
    buffers: Vec<Mapped>,
    fd: OwnedFd,
    format: u32,
    width: usize,
    height: usize,
    stride: usize,
}

// SAFETY: the maps belong to this value alone.
unsafe impl Send for Webcam {}

fn device(path: &Path) -> Result<OwnedFd> {
    let name = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
    let flags = libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC;
    // SAFETY: a C string; the descriptor is ours when it is not negative.
    let fd = unsafe { libc::open(name.as_ptr(), flags) };
    if fd < 0 {
        return Err(format!("{}: {}", path.display(), Error::last_os_error()));
    }
    // SAFETY: just opened, and owned by nobody else.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Whether a device gives pictures: a webcam often has a second one that doesn't.
fn captures(fd: &OwnedFd) -> bool {
    let mut c = Capability::default();
    if ask(fd, QUERYCAP, &mut c).is_err() {
        return false;
    }
    let can = if c.all & HAS_DEVICE_CAPS != 0 {
        c.device
    } else {
        c.all
    };
    can & (CAN_CAPTURE | CAN_STREAM) == CAN_CAPTURE | CAN_STREAM
}

impl Webcam {
    pub fn open(n: usize, width: usize, height: usize) -> Result<Webcam> {
        let mut problem = "none found".to_string();
        let mut left = n;
        for i in 0..64 {
            let path = PathBuf::from(format!("/dev/video{i}"));
            if !path.exists() {
                continue;
            }
            match device(&path) {
                Ok(fd) if captures(&fd) => {
                    if left == 0 {
                        return Webcam::begin(fd, width, height);
                    }
                    left -= 1;
                }
                Ok(_) => {}
                Err(e) => problem = e,
            }
        }
        Err(problem)
    }

    fn begin(fd: OwnedFd, width: usize, height: usize) -> Result<Webcam> {
        let mut offered = Vec::new();
        for index in 0..64 {
            let mut d = Described {
                index,
                kind: CAPTURE,
                ..Described::default()
            };
            if ask(&fd, ENUM_FMT, &mut d).is_err() {
                break;
            }
            offered.push(d.format);
        }
        // compressed first: over USB the other is slow at this size
        let format = [MJPG, JPEG, YUYV].into_iter().find(|f| offered.contains(f));
        let format = format.ok_or("it gives neither MJPEG nor YUYV pictures")?;
        let (width, height) = (width as u32, height as u32);
        let picture = Picture {
            width,
            height,
            format,
            field: 1,
            ..Picture::default()
        };
        let mut f = Format {
            kind: CAPTURE,
            picture,
        };
        let failed = |what: &'static str| move |e: Error| format!("{what}: {e}");
        ask(&fd, S_FMT, &mut f).map_err(failed("setting the picture size"))?;
        let p = &f.picture;
        if p.format != format || p.width == 0 || p.height == 0 {
            return Err("it gives neither MJPEG nor YUYV pictures".into());
        }
        let mut r = Request {
            count: BUFFERS,
            kind: CAPTURE,
            memory: MMAP,
            ..Request::default()
        };
        ask(&fd, REQBUFS, &mut r).map_err(failed("asking for buffers"))?;
        let mut cam = Webcam {
            buffers: Vec::new(),
            fd,
            format,
            width: p.width as usize,
            height: p.height as usize,
            stride: (p.stride as usize).max(p.width as usize * 2),
        };
        for index in 0..r.count {
            let mut b = Buffer {
                index,
                kind: CAPTURE,
                memory: MMAP,
                ..Buffer::default()
            };
            ask(&cam.fd, QUERYBUF, &mut b).map_err(failed("asking for buffers"))?;
            let len = b.length as usize;
            let (prot, fd) = (libc::PROT_READ | libc::PROT_WRITE, cam.fd.as_raw_fd());
            // the kernel fills the low half of the union the offset is in
            let offset = (b.offset & u32::MAX as u64) as libc::off_t;
            // SAFETY: a new map of the length and offset the driver just gave.
            let at = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    prot,
                    libc::MAP_SHARED,
                    fd,
                    offset,
                )
            };
            if at == libc::MAP_FAILED {
                return Err(format!("mapping a buffer: {}", Error::last_os_error()));
            }
            cam.buffers.push(Mapped { at, len });
            ask(&cam.fd, QBUF, &mut b).map_err(failed("queueing a buffer"))?;
        }
        ask(&cam.fd, STREAMON, &mut (CAPTURE as i32)).map_err(failed("starting it"))?;
        Ok(cam)
    }

    /// The buffer that was filled first, if one is.
    fn filled(&self) -> Result<Option<Buffer>> {
        let mut b = Buffer {
            kind: CAPTURE,
            memory: MMAP,
            ..Buffer::default()
        };
        match ask(&self.fd, DQBUF, &mut b) {
            Ok(()) => Ok(Some(b)),
            Err(e) if e.raw_os_error() == Some(libc::EAGAIN) => Ok(None),
            Err(e) => Err(format!("The camera stopped: {e}")),
        }
    }

    fn give_back(&self, mut b: Buffer) -> Result<()> {
        ask(&self.fd, QBUF, &mut b).map_err(|e| format!("The camera stopped: {e}"))
    }
}

impl Source for Webcam {
    fn next(&mut self) -> Result<Option<Shot>> {
        let mut p = libc::pollfd {
            fd: self.fd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one pollfd of ours.
        if unsafe { libc::poll(&mut p, 1, WAIT) } <= 0 {
            return Ok(None);
        }
        let Some(mut newest) = self.filled()? else {
            // ready, with nothing to give: unplugged
            if p.revents & (libc::POLLERR | libc::POLLHUP) != 0 {
                return Err("The camera was unplugged.".into());
            }
            return Ok(None);
        };
        while let Some(newer) = self.filled()? {
            self.give_back(std::mem::replace(&mut newest, newer))?;
        }
        let whole = newest.flags & DAMAGED == 0;
        let shot = self
            .buffers
            .get(newest.index as usize)
            .filter(|_| whole)
            .map(|m| {
                let used = (newest.used as usize).min(m.len);
                // SAFETY: the map holds m.len bytes, and the driver leaves a dequeued buffer alone.
                let bytes = unsafe { std::slice::from_raw_parts(m.at as *const u8, used) }.to_vec();
                if self.format == YUYV {
                    let Webcam {
                        width,
                        height,
                        stride,
                        ..
                    } = *self;
                    Shot::Yuyv {
                        width,
                        height,
                        stride,
                        bytes,
                    }
                } else {
                    Shot::Jpeg(bytes)
                }
            });
        self.give_back(newest)?;
        Ok(shot)
    }
}

impl Drop for Webcam {
    fn drop(&mut self) {
        let _ = ask(&self.fd, STREAMOFF, &mut (CAPTURE as i32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_are_the_kernels() {
        // from linux/videodev2.h on a 64-bit machine
        let ours = [
            QUERYCAP, ENUM_FMT, S_FMT, REQBUFS, QUERYBUF, QBUF, DQBUF, STREAMON, STREAMOFF,
        ];
        let kernel = [
            0x8068_5600,
            0xc040_5602,
            0xc0d0_5605,
            0xc014_5608,
            0xc058_5609,
            0xc058_560f,
            0xc058_5611,
            0x4004_5612,
            0x4004_5613,
        ];
        assert_eq!(ours, kernel);
        assert_eq!(std::mem::offset_of!(Format, picture), 8);
        assert_eq!(std::mem::offset_of!(Buffer, offset), 64);
        assert_eq!(std::mem::offset_of!(Buffer, length), 72);
    }
}
