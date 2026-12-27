// SPDX-License-Identifier: AGPL-3.0-only
//! Media Foundation's entry points, looked up when a video is opened. Windows N, Windows KN and a
//! plain Windows Server do not have it, and there a program that links to it cannot start at all.

use std::ffi::c_void;
use std::mem::transmute;
use std::sync::OnceLock;

use windows::core::{s, w, Interface, Result, HRESULT, PCSTR, PCWSTR};
use windows::Win32::Foundation::E_POINTER;
use windows::Win32::Media::MediaFoundation::{
    IMFAttributes, IMFByteStream, IMFMediaType, IMFSourceReader, MFSTARTUP_LITE, MF_VERSION,
};
use windows::Win32::System::Com::IStream;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
};

type Out = *mut *mut c_void;
type Startup = unsafe extern "system" fn(u32, u32) -> HRESULT;
type Attributes = unsafe extern "system" fn(Out, u32) -> HRESULT;
type ByteStream = unsafe extern "system" fn(*mut c_void, Out) -> HRESULT;
type MediaType = unsafe extern "system" fn(Out) -> HRESULT;
type SourceReader = unsafe extern "system" fn(*mut c_void, *mut c_void, Out) -> HRESULT;

pub struct MediaFoundation {
    startup: Startup,
    attributes: Attributes,
    byte_stream: ByteStream,
    media_type: MediaType,
    source_reader: SourceReader,
}

/// None on a Windows without it.
pub fn get() -> Option<&'static MediaFoundation> {
    static FOUND: OnceLock<Option<MediaFoundation>> = OnceLock::new();
    FOUND.get_or_init(|| load().ok()).as_ref()
}

fn load() -> Result<MediaFoundation> {
    type Proc = unsafe extern "system" fn() -> isize;
    let find = |dll: PCWSTR, name: PCSTR| -> Result<Proc> {
        // SAFETY: both names end in a null. The library is never unloaded, so its functions stay.
        unsafe {
            let dll = LoadLibraryExW(dll, None, LOAD_LIBRARY_SEARCH_SYSTEM32)?;
            GetProcAddress(dll, name).ok_or_else(windows::core::Error::from_thread)
        }
    };
    let (plat, readwrite) = (w!("mfplat.dll"), w!("mfreadwrite.dll"));
    // SAFETY: each type is the function's declaration in mfapi.h, mfidl.h or mfreadwrite.h.
    unsafe {
        Ok(MediaFoundation {
            startup: transmute::<Proc, Startup>(find(plat, s!("MFStartup"))?),
            attributes: transmute::<Proc, Attributes>(find(plat, s!("MFCreateAttributes"))?),
            byte_stream: transmute::<Proc, ByteStream>(find(
                plat,
                s!("MFCreateMFByteStreamOnStream"),
            )?),
            media_type: transmute::<Proc, MediaType>(find(plat, s!("MFCreateMediaType"))?),
            source_reader: transmute::<Proc, SourceReader>(find(
                readwrite,
                s!("MFCreateSourceReaderFromByteStream"),
            )?),
        })
    }
}

/// The object `make` writes, owned.
fn made<T: Interface>(make: impl FnOnce(Out) -> HRESULT) -> Result<T> {
    let mut object = std::ptr::null_mut();
    make(&mut object).ok()?;
    if object.is_null() {
        return Err(E_POINTER.into());
    }
    // SAFETY: `make` succeeded, so this is a `T`, whose reference is ours.
    Ok(unsafe { T::from_raw(object) })
}

impl MediaFoundation {
    pub fn startup(&self) -> Result<()> {
        // SAFETY: takes two numbers.
        unsafe { (self.startup)(MF_VERSION, MFSTARTUP_LITE) }.ok()
    }

    pub fn attributes(&self, room: u32) -> Result<IMFAttributes> {
        // SAFETY: `out` is live.
        made(|out| unsafe { (self.attributes)(out, room) })
    }

    pub fn byte_stream(&self, stream: &IStream) -> Result<IMFByteStream> {
        // SAFETY: a live object, which the new one keeps a reference to.
        made(|out| unsafe { (self.byte_stream)(stream.as_raw(), out) })
    }

    pub fn media_type(&self) -> Result<IMFMediaType> {
        // SAFETY: `out` is live.
        made(|out| unsafe { (self.media_type)(out) })
    }

    pub fn source_reader(
        &self,
        bytes: &IMFByteStream,
        how: &IMFAttributes,
    ) -> Result<IMFSourceReader> {
        // SAFETY: as byte_stream.
        made(|out| unsafe { (self.source_reader)(bytes.as_raw(), how.as_raw(), out) })
    }
}
