// SPDX-License-Identifier: AGPL-3.0-only
//! Windows: the Windows Imaging Component for pictures, Media Foundation for videos. HEIC, HEVC
//! and AV1 need codecs from the Microsoft Store, which many PCs come with.

use windows::core::{Interface, Result as Win, HRESULT};
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_WICPixelFormat32bppPBGRA, IWICBitmapSource, IWICImagingFactory,
    WICBitmapDitherTypeNone, WICBitmapInterpolationModeFant, WICBitmapPaletteTypeCustom,
    WICDecodeMetadataCacheOnDemand,
};
use windows::Win32::Media::MediaFoundation::{
    IMF2DBuffer, IMFMediaBuffer, IMFSourceReader, MFMediaType_Video, MFVideoFormat_RGB32,
    MF_E_NOT_AVAILABLE, MF_E_TOPO_CODEC_NOT_FOUND, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_SIZE,
    MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READERF_ERROR,
    MF_SOURCE_READER_ALL_STREAMS, MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING,
    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
};
use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, IStream, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::UI::Shell::SHCreateMemStream;

use super::{keyframes, mf, rgb};
use crate::image::not_too_large;
use crate::video::VideoMeta;
use crate::{Error, Result, Rgb};

/// What Windows answers when it has no codec: for the container, for the pictures in it, or one
/// that does not start.
const NO_CODEC: [HRESULT; 4] = [
    HRESULT(0x88982F07_u32 as i32), // WINCODEC_ERR_UNKNOWNIMAGEFORMAT
    HRESULT(0x88982F50_u32 as i32), // WINCODEC_ERR_COMPONENTNOTFOUND
    HRESULT(0x88982F8B_u32 as i32), // WINCODEC_ERR_COMPONENTINITIALIZEFAILURE
    MF_E_TOPO_CODEC_NOT_FOUND,
];
/// Empty answers taken before a video's next picture, such as a gap in the stream.
const MAX_GAPS: usize = 100;
const VIDEO: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;

/// The file as a COM stream, with COM started on this thread. The parser process ends with its
/// one file, so nothing shuts COM down.
fn stream(data: &[u8]) -> Win<IStream> {
    // SAFETY: SHCreateMemStream copies the bytes. A thread that already has COM is no error.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        SHCreateMemStream(Some(data)).ok_or_else(windows::core::Error::from_thread)
    }
}

pub fn image(data: &[u8], max_pixels: usize, side: usize) -> Result<(Rgb, (usize, usize))> {
    let failed = |e: windows::core::Error| {
        if NO_CODEC.contains(&e.code()) {
            Error::Unsupported("Windows has no codec for this picture".into())
        } else {
            log::info!("Windows could not read a picture: {e}");
            Error::Unreadable("the picture is damaged or cut short".into())
        }
    };
    let (source, factory) = open(data).map_err(failed)?;
    let (width, height) = size(&source).map_err(failed)?;
    not_too_large(width, height, max_pixels)?;
    let small = small(&factory, &source, (width, height), side).map_err(failed)?;
    Ok((small, (width, height)))
}

/// The file's first picture. A HEIF picture's own turn is part of decoding it, so its EXIF
/// orientation, which repeats that, is not looked at.
fn open(data: &[u8]) -> Win<(IWICBitmapSource, IWICImagingFactory)> {
    let stream = stream(data)?;
    // SAFETY: plain COM calls on live objects.
    unsafe {
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)?;
        let when = WICDecodeMetadataCacheOnDemand;
        let decoder = factory.CreateDecoderFromStream(&stream, std::ptr::null(), when)?;
        Ok((decoder.GetFrame(0)?.cast()?, factory))
    }
}

fn size(source: &IWICBitmapSource) -> Win<(usize, usize)> {
    let (mut w, mut h) = (0, 0);
    // SAFETY: both point to a u32.
    unsafe { source.GetSize(&mut w, &mut h)? };
    Ok((w as usize, h as usize))
}

fn small(
    factory: &IWICImagingFactory,
    source: &IWICBitmapSource,
    (width, height): (usize, usize),
    side: usize,
) -> Win<Rgb> {
    let scale = (side.max(1) as f64 / width.max(height).max(1) as f64).min(1.0);
    let scaled = |n: usize| ((n as f64 * scale).round() as usize).max(1);
    let (width, height) = (scaled(width), scaled(height));
    let mut pixels = vec![0u8; width * height * 4];
    // SAFETY: plain COM calls on live objects; the last one writes into `pixels`, whose length it
    // is told.
    unsafe {
        let premultiplied = factory.CreateFormatConverter()?;
        premultiplied.Initialize(
            source,
            &GUID_WICPixelFormat32bppPBGRA,
            WICBitmapDitherTypeNone,
            None,
            0.0,
            WICBitmapPaletteTypeCustom,
        )?;
        let scaler = factory.CreateBitmapScaler()?;
        let fine = WICBitmapInterpolationModeFant;
        scaler.Initialize(&premultiplied, width as u32, height as u32, fine)?;
        scaler.CopyPixels(std::ptr::null(), width as u32 * 4, &mut pixels)?;
    }
    for px in pixels.chunks_exact_mut(4) {
        let white = 255 - px[3];
        px[..3]
            .iter_mut()
            .for_each(|c| *c = c.saturating_add(white));
    }
    let rgb = rgb(std::iter::once(&pixels[..]), [2, 1, 0]);
    Ok(Rgb { width, height, rgb })
}

/// Whether this Windows can read videos at all; see mf.rs.
pub fn reads_videos() -> bool {
    mf::get().is_some()
}

pub fn stills(data: &[u8], meta: &VideoMeta, times: &[f64], each: &mut dyn FnMut(f64, Rgb)) {
    let failed = |e| log::info!("Windows could not read a video's pictures: {e}");
    let Some((track, frames)) = keyframes::find(data, times) else {
        return seek(data, meta, times, each).unwrap_or_else(failed);
    };
    for (at, frame) in frames {
        let file = keyframes::alone(&track, &frame);
        match reader(&file).and_then(|r| next(&r, meta)) {
            Ok(Some((_, picture))) => each(at, picture),
            Ok(None) => {}
            Err(e) => failed(e),
        }
    }
}

/// The stills of a video that is no MP4 or MOV file, such as an AVI.
fn seek(data: &[u8], meta: &VideoMeta, times: &[f64], each: &mut dyn FnMut(f64, Rgb)) -> Win<()> {
    let reader = reader(data)?;
    for t in times {
        // Media Foundation counts in 100 ns, and goes to the key frame at or before the time
        let at = PROPVARIANT::from((t * 1e7) as i64);
        // SAFETY: a null GUID means that unit.
        if unsafe { reader.SetCurrentPosition(&windows::core::GUID::zeroed(), &at) }.is_err() {
            break;
        }
        match next(&reader, meta)? {
            Some((at, picture)) => each(at, picture),
            None => break,
        }
    }
    Ok(())
}

/// Reads a video's pictures as RGB.
fn reader(data: &[u8]) -> Win<IMFSourceReader> {
    let mf = mf::get().ok_or(MF_E_NOT_AVAILABLE)?;
    let stream = stream(data)?;
    mf.startup()?;
    let attributes = mf.attributes(1)?;
    // SAFETY: plain COM calls on live objects.
    unsafe {
        attributes.SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1)?;
        let bytes = mf.byte_stream(&stream)?;
        let reader = mf.source_reader(&bytes, &attributes)?;
        reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false)?;
        reader.SetStreamSelection(VIDEO, true)?;
        let wanted = mf.media_type()?;
        wanted.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
        wanted.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)?;
        reader.SetCurrentMediaType(VIDEO, None, &wanted)?;
        Ok(reader)
    }
}

/// The next picture and its time in seconds. None at the end of the video.
fn next(reader: &IMFSourceReader, meta: &VideoMeta) -> Win<Option<(f64, Rgb)>> {
    for _ in 0..MAX_GAPS {
        let (mut flags, mut at, mut sample) = (0u32, 0i64, None);
        // SAFETY: each pointer is to a live variable of its type.
        unsafe {
            let (flags, at) = (std::ptr::from_mut(&mut flags), std::ptr::from_mut(&mut at));
            let sample = std::ptr::from_mut(&mut sample);
            reader.ReadSample(VIDEO, 0, None, Some(flags), Some(at), Some(sample))?;
        }
        let over = MF_SOURCE_READERF_ENDOFSTREAM.0 | MF_SOURCE_READERF_ERROR.0;
        if let Some(sample) = sample {
            // SAFETY: a plain COM call on a live object.
            let buffer = unsafe { sample.ConvertToContiguousBuffer()? };
            let picture = picture(reader, &buffer, meta)?;
            return Ok(picture.map(|p| (at as f64 / 1e7, p)));
        }
        if flags & over as u32 != 0 {
            break;
        }
    }
    Ok(None)
}

/// A decoded picture's pixels, without the padding a codec adds at the right and the bottom.
fn picture(
    reader: &IMFSourceReader,
    buffer: &IMFMediaBuffer,
    meta: &VideoMeta,
) -> Win<Option<Rgb>> {
    // SAFETY: a plain COM call on a live object. The type may change from picture to picture.
    let (size, stride) = unsafe {
        let now = reader.GetCurrentMediaType(VIDEO)?;
        let stride = now.GetUINT32(&MF_MT_DEFAULT_STRIDE).ok();
        (now.GetUINT64(&MF_MT_FRAME_SIZE)?, stride)
    };
    let (full_width, full_height) = ((size >> 32) as usize, size as u32 as usize);
    let width = full_width.min(meta.width as usize);
    let height = full_height.min(meta.height as usize);
    // A negative stride: the rows are stored from the bottom up
    let read = |top: *const u8, pitch: isize| {
        // SAFETY: the locked buffer holds `full_height` rows, `pitch` bytes apart, of
        // `full_width` four-byte pixels, and no more than those are read.
        let row = |y: usize| unsafe {
            std::slice::from_raw_parts(top.offset(y as isize * pitch), width * 4)
        };
        Rgb::new(width, height, rgb((0..height).map(row), [2, 1, 0])).ok()
    };
    if let Ok(flat) = buffer.cast::<IMF2DBuffer>() {
        let (mut top, mut pitch) = (std::ptr::null_mut(), 0i32);
        // SAFETY: both point to live variables. The rows are read before the buffer is unlocked.
        unsafe {
            flat.Lock2D(&mut top, &mut pitch)?;
            let wide = pitch.unsigned_abs() as usize >= full_width * 4;
            let out = wide.then(|| read(top, pitch as isize)).flatten();
            flat.Unlock2D()?;
            return Ok(out);
        }
    }
    let pitch = stride.map_or(full_width as isize * 4, |s| s as i32 as isize);
    let (mut start, mut len) = (std::ptr::null_mut(), 0u32);
    // SAFETY: as above. The rows fit the length the buffer says it holds.
    unsafe {
        buffer.Lock(&mut start, None, Some(&mut len))?;
        let step = pitch.unsigned_abs();
        let fits = step >= full_width * 4 && step * full_height <= len as usize;
        let out = fits.then(|| {
            let last = full_height.saturating_sub(1) * step;
            read(if pitch < 0 { start.add(last) } else { start }, pitch)
        });
        buffer.Unlock()?;
        Ok(out.flatten())
    }
}
