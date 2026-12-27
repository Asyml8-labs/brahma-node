// SPDX-License-Identifier: AGPL-3.0-only
//! A webcam through mac.m or windows.cpp (webcam.h).

use std::ffi::{c_char, c_int, c_void, CStr};

use crate::camera::{Shot, Source};
use crate::Result;

enum Opaque {}
type Take = unsafe extern "C" fn(*mut c_void, *const u8, isize, usize, usize);

extern "C" {
    fn brahma_webcam_open(
        n: usize,
        width: usize,
        height: usize,
        error: *mut c_char,
        error_size: usize,
    ) -> *mut Opaque;
    fn brahma_webcam_next(
        cam: *mut Opaque,
        take: Take,
        to: *mut c_void,
        error: *mut c_char,
        error_size: usize,
    ) -> c_int;
    fn brahma_webcam_close(cam: *mut Opaque);
}

/// Room for the reason a call failed.
struct Why([c_char; 512]);

impl Why {
    fn words(&self) -> String {
        // SAFETY: starts as zeroes, and the other side always ends what it writes with one.
        unsafe { CStr::from_ptr(self.0.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

pub struct Webcam(*mut Opaque);

// SAFETY: both sides may be called from any thread, one at a time.
unsafe impl Send for Webcam {}

impl Webcam {
    pub fn open(n: usize, width: usize, height: usize) -> Result<Webcam> {
        let mut why = Why([0; 512]);
        // SAFETY: the buffer is ours and its size is right.
        let cam = unsafe { brahma_webcam_open(n, width, height, why.0.as_mut_ptr(), why.0.len()) };
        if cam.is_null() {
            return Err(why.words());
        }
        Ok(Webcam(cam))
    }
}

/// Copies a picture out, top row first.
///
/// # Safety
/// `to` is an `Option<Shot>`, and `top` begins `height` rows of `width` pixels, `stride` apart.
unsafe extern "C" fn take(
    to: *mut c_void,
    top: *const u8,
    stride: isize,
    width: usize,
    height: usize,
) {
    let mut bytes = Vec::with_capacity(width * height * 4);
    for y in 0..height as isize {
        bytes.extend_from_slice(std::slice::from_raw_parts(
            top.offset(y * stride),
            width * 4,
        ));
    }
    *(to as *mut Option<Shot>) = Some(Shot::Bgrx {
        width,
        height,
        bytes,
    });
}

impl Source for Webcam {
    fn next(&mut self) -> Result<Option<Shot>> {
        let (mut shot, mut why) = (None::<Shot>, Why([0; 512]));
        let to = &mut shot as *mut Option<Shot> as *mut c_void;
        // SAFETY: an open camera; `take` gets the pointer it expects, during this call only.
        let got = unsafe { brahma_webcam_next(self.0, take, to, why.0.as_mut_ptr(), why.0.len()) };
        if got < 0 {
            return Err(why.words());
        }
        Ok(shot)
    }
}

impl Drop for Webcam {
    fn drop(&mut self) {
        // SAFETY: opened by us, and closed once.
        unsafe { brahma_webcam_close(self.0) };
    }
}
