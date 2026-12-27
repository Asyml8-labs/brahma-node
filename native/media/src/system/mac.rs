// SPDX-License-Identifier: AGPL-3.0-only
//! macOS: ImageIO for pictures, VideoToolbox for the key frames of a video (keyframes.rs).

use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};

use super::{keyframes, rgb};
use crate::image::not_too_large;
use crate::video::VideoMeta;
use crate::{Error, Result, Rgb};

/// Any Core Foundation object.
type Ref = *const c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

/// CMTime, which the callback gets by value.
#[repr(C)]
#[derive(Clone, Copy)]
struct Time {
    value: i64,
    scale: i32,
    flags: u32,
    epoch: i64,
}

type Decoded = unsafe extern "C" fn(*mut c_void, *mut c_void, i32, u32, Ref, Time, Time);

#[repr(C)]
struct Callback {
    call: Decoded,
    context: *mut c_void,
}

/// Opaque structures whose addresses are passed.
#[repr(C)]
struct Opaque([u8; 0]);

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    static kCFTypeDictionaryKeyCallBacks: Opaque;
    static kCFTypeDictionaryValueCallBacks: Opaque;
    static kCFBooleanTrue: Ref;
    static kCFAllocatorNull: Ref;
    fn CFRelease(object: Ref);
    fn CFDataCreate(allocator: Ref, bytes: *const u8, len: isize) -> Ref;
    fn CFNumberCreate(allocator: Ref, kind: isize, value: *const c_void) -> Ref;
    fn CFNumberGetValue(number: Ref, kind: isize, value: *mut c_void) -> u8;
    fn CFStringCreateWithCString(allocator: Ref, text: *const c_char, encoding: u32) -> Ref;
    fn CFDictionaryCreate(
        allocator: Ref,
        keys: *const Ref,
        values: *const Ref,
        count: isize,
        key_calls: *const Opaque,
        value_calls: *const Opaque,
    ) -> Ref;
    fn CFDictionaryGetValue(dictionary: Ref, key: Ref) -> Ref;
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    static kCGColorSpaceSRGB: Ref;
    fn CGColorSpaceCreateWithName(name: Ref) -> Ref;
    fn CGImageGetWidth(image: Ref) -> usize;
    fn CGImageGetHeight(image: Ref) -> usize;
    fn CGBitmapContextCreate(
        data: *mut c_void,
        width: usize,
        height: usize,
        bits: usize,
        row: usize,
        space: Ref,
        info: u32,
    ) -> Ref;
    fn CGContextDrawImage(context: Ref, rect: Rect, image: Ref);
}

#[link(name = "ImageIO", kind = "framework")]
extern "C" {
    static kCGImagePropertyPixelWidth: Ref;
    static kCGImagePropertyPixelHeight: Ref;
    static kCGImageSourceCreateThumbnailFromImageAlways: Ref;
    static kCGImageSourceCreateThumbnailWithTransform: Ref;
    static kCGImageSourceThumbnailMaxPixelSize: Ref;
    fn CGImageSourceCreateWithData(data: Ref, options: Ref) -> Ref;
    fn CGImageSourceGetCount(source: Ref) -> usize;
    fn CGImageSourceGetPrimaryImageIndex(source: Ref) -> usize;
    fn CGImageSourceCopyPropertiesAtIndex(source: Ref, index: usize, options: Ref) -> Ref;
    fn CGImageSourceCreateThumbnailAtIndex(source: Ref, index: usize, options: Ref) -> Ref;
}

#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    static kCVPixelBufferPixelFormatTypeKey: Ref;
    fn CVPixelBufferLockBaseAddress(buffer: Ref, flags: u64) -> i32;
    fn CVPixelBufferUnlockBaseAddress(buffer: Ref, flags: u64) -> i32;
    fn CVPixelBufferGetBaseAddress(buffer: Ref) -> *const u8;
    fn CVPixelBufferGetBytesPerRow(buffer: Ref) -> usize;
    fn CVPixelBufferGetWidth(buffer: Ref) -> usize;
    fn CVPixelBufferGetHeight(buffer: Ref) -> usize;
    fn CVPixelBufferGetPixelFormatType(buffer: Ref) -> u32;
}

#[link(name = "CoreMedia", kind = "framework")]
extern "C" {
    static kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: Ref;
    fn CMVideoFormatDescriptionCreate(
        allocator: Ref,
        codec: u32,
        width: i32,
        height: i32,
        extensions: Ref,
        out: *mut Ref,
    ) -> i32;
    fn CMBlockBufferCreateWithMemoryBlock(
        allocator: Ref,
        memory: *mut c_void,
        len: usize,
        block_allocator: Ref,
        source: *const c_void,
        offset: usize,
        data_len: usize,
        flags: u32,
        out: *mut Ref,
    ) -> i32;
    fn CMSampleBufferCreateReady(
        allocator: Ref,
        block: Ref,
        format: Ref,
        samples: isize,
        timings: isize,
        timing: *const c_void,
        sizes: isize,
        size: *const usize,
        out: *mut Ref,
    ) -> i32;
}

#[link(name = "VideoToolbox", kind = "framework")]
extern "C" {
    fn VTDecompressionSessionCreate(
        allocator: Ref,
        format: Ref,
        decoder: Ref,
        output: Ref,
        callback: *const Callback,
        out: *mut Ref,
    ) -> i32;
    fn VTDecompressionSessionDecodeFrame(
        session: Ref,
        sample: Ref,
        flags: u32,
        frame: *mut c_void,
        info: *mut u32,
    ) -> i32;
    fn VTDecompressionSessionFinishDelayedFrames(session: Ref) -> i32;
    fn VTDecompressionSessionWaitForAsynchronousFrames(session: Ref) -> i32;
    fn VTDecompressionSessionInvalidate(session: Ref);
}

const SINT32: isize = 3; // kCFNumberSInt32Type
const UTF8: u32 = 0x0800_0100;
const RGBX: u32 = 5; // kCGImageAlphaNoneSkipLast
const BGRA: u32 = u32::from_be_bytes(*b"BGRA");
const READ_ONLY: u64 = 1;

/// An object this code owns, released when it goes. Never null.
struct Owned(Ref);

impl Owned {
    fn new(object: Ref) -> Option<Owned> {
        (!object.is_null()).then(|| Owned(object))
    }

    /// What `make` puts out, when it answers 0.
    fn made(make: impl FnOnce(*mut Ref) -> i32) -> Option<Owned> {
        let mut out = null();
        let status = make(&mut out);
        Owned::new(out).filter(|_| status == 0)
    }

    fn number(n: i32) -> Option<Owned> {
        // SAFETY: the value is an i32, as the type says, and is copied.
        Owned::new(unsafe { CFNumberCreate(null(), SINT32, std::ptr::from_ref(&n).cast()) })
    }

    fn data(bytes: &[u8]) -> Option<Owned> {
        // SAFETY: the bytes are valid for their length, and are copied.
        Owned::new(unsafe { CFDataCreate(null(), bytes.as_ptr(), bytes.len() as isize) })
    }

    /// `pairs` of live objects; the dictionary retains them.
    fn dictionary(pairs: &[(Ref, Ref)]) -> Option<Owned> {
        let (keys, values): (Vec<Ref>, Vec<Ref>) = pairs.iter().copied().unzip();
        // SAFETY: both arrays hold `pairs.len()` objects, and the callbacks are the system's.
        Owned::new(unsafe {
            CFDictionaryCreate(
                null(),
                keys.as_ptr(),
                values.as_ptr(),
                pairs.len() as isize,
                std::ptr::addr_of!(kCFTypeDictionaryKeyCallBacks),
                std::ptr::addr_of!(kCFTypeDictionaryValueCallBacks),
            )
        })
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: owned here, and released once.
        unsafe { CFRelease(self.0) }
    }
}

pub fn image(data: &[u8], max_pixels: usize, side: usize) -> Result<(Rgb, (usize, usize))> {
    let damaged = || Error::Unreadable("the picture is damaged or cut short".into());
    let bytes = Owned::data(data).ok_or(Error::OutOfMemory)?;
    // SAFETY: every object passed is live: `Owned`, or a constant of the system's.
    unsafe {
        let source = Owned::new(CGImageSourceCreateWithData(bytes.0, null()));
        let source = source
            .filter(|s| CGImageSourceGetCount(s.0) > 0)
            .ok_or_else(|| Error::Unsupported("macOS has no decoder for this picture".into()))?;
        let index = CGImageSourceGetPrimaryImageIndex(source.0);
        let facts = Owned::new(CGImageSourceCopyPropertiesAtIndex(source.0, index, null()));
        let facts = facts.ok_or_else(damaged)?;
        let length = |key| {
            let (n, mut v) = (CFDictionaryGetValue(facts.0, key), 0i32);
            let got =
                !n.is_null() && CFNumberGetValue(n, SINT32, std::ptr::from_mut(&mut v).cast()) != 0;
            usize::try_from(v).ok().filter(|&v| got && v > 0)
        };
        let width = length(kCGImagePropertyPixelWidth).ok_or_else(damaged)?;
        let height = length(kCGImagePropertyPixelHeight).ok_or_else(damaged)?;
        not_too_large(width, height, max_pixels)?;
        let most = Owned::number(side.clamp(1, 1 << 15) as i32).ok_or(Error::OutOfMemory)?;
        let options = Owned::dictionary(&[
            (kCGImageSourceCreateThumbnailFromImageAlways, kCFBooleanTrue),
            (kCGImageSourceCreateThumbnailWithTransform, kCFBooleanTrue),
            (kCGImageSourceThumbnailMaxPixelSize, most.0),
        ])
        .ok_or(Error::OutOfMemory)?;
        let small = CGImageSourceCreateThumbnailAtIndex(source.0, index, options.0);
        let small = Owned::new(small).ok_or_else(damaged)?;
        let small = drawn(&small).ok_or_else(damaged)?;
        // ImageIO gives the lengths as stored, and only the thumbnail is turned
        let turned = (width > height && small.width < small.height)
            || (width < height && small.width > small.height);
        let full = if turned {
            (height, width)
        } else {
            (width, height)
        };
        Ok((small, full))
    }
}

/// A CGImage's pixels as sRGB, on white.
fn drawn(image: &Owned) -> Option<Rgb> {
    // SAFETY: the context draws into `pixels`, which is as large as it is told and outlives it.
    unsafe {
        let (width, height) = (CGImageGetWidth(image.0), CGImageGetHeight(image.0));
        let mut pixels = vec![0xFFu8; width.checked_mul(height)?.checked_mul(4)?];
        let space = Owned::new(CGColorSpaceCreateWithName(kCGColorSpaceSRGB))?;
        let to = pixels.as_mut_ptr().cast();
        let context = CGBitmapContextCreate(to, width, height, 8, width * 4, space.0, RGBX);
        let context = Owned::new(context)?;
        let whole = Rect {
            x: 0.0,
            y: 0.0,
            width: width as f64,
            height: height as f64,
        };
        CGContextDrawImage(context.0, whole, image.0);
        drop(context);
        Rgb::new(width, height, rgb(std::iter::once(&pixels[..]), [0, 1, 2])).ok()
    }
}

/// Apple's MPEG-4 decoder can give wrong pixels in a process that decoded an H.264 or HEVC video
/// before (seen on macOS 26), so each video needs a process of its own, which parser.rs gives it.
pub fn stills(data: &[u8], _: &VideoMeta, times: &[f64], each: &mut dyn FnMut(f64, Rgb)) {
    let Some((track, frames)) = keyframes::find(data, times) else {
        return;
    };
    let Some(mut decoder) = Decoder::new(&track) else {
        return;
    };
    for (at, sample) in frames {
        if let Some(picture) = decoder.decode(&sample) {
            each(at, picture);
        }
    }
}

struct Decoder {
    session: Owned,
    format: Owned,
    /// Where the callback leaves a picture. A pointer, because the session holds one too.
    out: *mut Option<Rgb>,
}

impl Decoder {
    fn new(track: &keyframes::Track) -> Option<Decoder> {
        let extensions = match &track.config {
            Some((kind, body)) => {
                let name = [kind[0], kind[1], kind[2], kind[3], 0];
                // SAFETY: the name ends in a zero, and is copied.
                let name = unsafe { CFStringCreateWithCString(null(), name.as_ptr().cast(), UTF8) };
                let (name, body) = (Owned::new(name)?, Owned::data(body)?);
                let atoms = Owned::dictionary(&[(name.0, body.0)])?;
                // SAFETY: a constant of the system's.
                let key = unsafe { kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms };
                Some(Owned::dictionary(&[(key, atoms.0)])?)
            }
            None => None,
        };
        let size = (i32::from(track.width), i32::from(track.height));
        // SAFETY: the extensions are a live dictionary or null, and the key is the system's.
        let (format, key) = unsafe {
            let extensions = extensions.as_ref().map_or(null(), |e| e.0);
            let format = Owned::made(|out| {
                let codec = track.codec;
                CMVideoFormatDescriptionCreate(null(), codec, size.0, size.1, extensions, out)
            });
            (format?, kCVPixelBufferPixelFormatTypeKey)
        };
        let output = Owned::dictionary(&[(key, Owned::number(BGRA as i32)?.0)])?;
        let out = Box::into_raw(Box::new(None));
        let callback = Callback {
            call: keep,
            context: out.cast(),
        };
        // SAFETY: the callback record is copied; `out` lives until the session is gone (Drop).
        let session = Owned::made(|session| unsafe {
            VTDecompressionSessionCreate(null(), format.0, null(), output.0, &callback, session)
        });
        let Some(session) = session else {
            // SAFETY: no session took it.
            drop(unsafe { Box::from_raw(out) });
            return None;
        };
        Some(Decoder {
            session,
            format,
            out,
        })
    }

    fn decode(&mut self, sample: &[u8]) -> Option<Rgb> {
        // SAFETY: the block buffer borrows `sample`, only to read it, and goes before it does.
        // Once the session has finished every frame the callback no longer runs, so `out` is ours.
        unsafe {
            let (at, len) = (sample.as_ptr().cast_mut().cast(), sample.len());
            let block = Owned::made(|out| {
                let borrowed = kCFAllocatorNull;
                CMBlockBufferCreateWithMemoryBlock(
                    null(),
                    at,
                    len,
                    borrowed,
                    null(),
                    0,
                    len,
                    0,
                    out,
                )
            })?;
            let buffer = Owned::made(|out| {
                let format = self.format.0;
                CMSampleBufferCreateReady(null(), block.0, format, 1, 0, null(), 1, &len, out)
            })?;
            let session = self.session.0;
            VTDecompressionSessionDecodeFrame(session, buffer.0, 0, null_mut(), null_mut());
            VTDecompressionSessionFinishDelayedFrames(session);
            VTDecompressionSessionWaitForAsynchronousFrames(session);
            (*self.out).take()
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: an invalidated session calls back no more, so nothing else holds `out`.
        unsafe {
            VTDecompressionSessionInvalidate(self.session.0);
            drop(Box::from_raw(self.out));
        }
    }
}

/// The session's callback: copies the picture out. `context` is Decoder::out.
unsafe extern "C" fn keep(
    context: *mut c_void,
    _: *mut c_void,
    status: i32,
    _: u32,
    buffer: Ref,
    _: Time,
    _: Time,
) {
    if status != 0 || buffer.is_null() {
        return;
    }
    // SAFETY: the buffer is live during the call, and its rows are read while it is locked.
    // `context` is not used elsewhere until the session has waited for this call.
    unsafe {
        if CVPixelBufferGetPixelFormatType(buffer) != BGRA
            || CVPixelBufferLockBaseAddress(buffer, READ_ONLY) != 0
        {
            return;
        }
        let (width, height) = (
            CVPixelBufferGetWidth(buffer),
            CVPixelBufferGetHeight(buffer),
        );
        let (row, base) = (
            CVPixelBufferGetBytesPerRow(buffer),
            CVPixelBufferGetBaseAddress(buffer),
        );
        if !base.is_null() && row >= width * 4 {
            let rows =
                (0..height).map(|y| std::slice::from_raw_parts(base.add(y * row), width * 4));
            *context.cast::<Option<Rgb>>() = Rgb::new(width, height, rgb(rows, [2, 1, 0])).ok();
        }
        CVPixelBufferUnlockBaseAddress(buffer, READ_ONLY);
    }
}
