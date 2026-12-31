// SPDX-License-Identifier: AGPL-3.0-only
//! The part of ONNX Runtime's C API this crate calls (onnxruntime_c_api.h, MIT).
//!
//! `OrtApi` is a table of function pointers that only ever grows at its end, so a function's
//! place in it never changes. The table is read by place (`at`), not declared as a struct: the
//! places below are counted from the 1.32 header and are the same in 1.23 (the last four came after 1.6).

use std::ffi::{c_char, c_int, c_void};

/// The API version asked for: 1.23's, the last release with a build for Intel Macs.
pub const API_VERSION: u32 = 23;

#[cfg(windows)]
pub type PathChar = u16;
#[cfg(not(windows))]
pub type PathChar = c_char;

/// Every opaque object (OrtEnv, OrtSession, OrtValue, ...).
pub type Obj = *mut c_void;
/// Null for success, else an OrtStatus to release.
pub type Status = *mut c_void;

#[repr(C)]
pub struct ApiBase {
    pub get_api: unsafe extern "system" fn(u32) -> *const *const c_void,
    pub get_version_string: unsafe extern "system" fn() -> *const c_char,
}

pub const LOG_ERROR: c_int = 3;
pub const OPTIMIZE_ALL: c_int = 99;
pub const DEVICE_ALLOCATOR: c_int = 0;
pub const MEM_DEFAULT: c_int = 0;
/// ONNXType's tensor.
pub const TYPE_TENSOR: c_int = 1;

macro_rules! table {
    ($($name:ident: $at:literal => fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        /// The functions used, taken from the library's table.
        #[allow(non_snake_case)]
        pub struct Api {
            $(pub $name: unsafe extern "system" fn($($arg),*) $(-> $ret)?,)*
        }

        impl Api {
            /// # Safety
            /// `table` is what `GetApi(API_VERSION)` returned.
            pub unsafe fn read(table: *const *const c_void) -> Api {
                Api {
                    $($name: std::mem::transmute::<
                        *const c_void,
                        unsafe extern "system" fn($($arg),*) $(-> $ret)?,
                    >(*table.add($at)),)*
                }
            }
        }
    };
}

table! {
    GetErrorMessage: 2 => fn(Status) -> *const c_char;
    CreateEnv: 3 => fn(c_int, *const c_char, *mut Obj) -> Status;
    DisableTelemetryEvents: 6 => fn(Obj) -> Status;
    CreateSession: 7 => fn(Obj, *const PathChar, Obj, *mut Obj) -> Status;
    CreateSessionFromArray: 8 => fn(Obj, *const c_void, usize, Obj, *mut Obj) -> Status;
    Run: 9 => fn(Obj, *const c_void, *const *const c_char, *const Obj, usize,
                 *const *const c_char, usize, *mut Obj) -> Status;
    CreateSessionOptions: 10 => fn(*mut Obj) -> Status;
    SetSessionGraphOptimizationLevel: 23 => fn(Obj, c_int) -> Status;
    SetIntraOpNumThreads: 24 => fn(Obj, c_int) -> Status;
    SetInterOpNumThreads: 25 => fn(Obj, c_int) -> Status;
    SessionGetInputCount: 30 => fn(Obj, *mut usize) -> Status;
    SessionGetOutputCount: 31 => fn(Obj, *mut usize) -> Status;
    SessionGetInputTypeInfo: 33 => fn(Obj, usize, *mut Obj) -> Status;
    SessionGetOutputTypeInfo: 34 => fn(Obj, usize, *mut Obj) -> Status;
    SessionGetInputName: 36 => fn(Obj, usize, Obj, *mut *mut c_char) -> Status;
    SessionGetOutputName: 37 => fn(Obj, usize, Obj, *mut *mut c_char) -> Status;
    CreateTensorWithDataAsOrtValue: 49 => fn(Obj, *mut c_void, usize, *const i64, usize, c_int, *mut Obj) -> Status;
    IsTensor: 50 => fn(Obj, *mut c_int) -> Status;
    GetTensorMutableData: 51 => fn(Obj, *mut *mut c_void) -> Status;
    CastTypeInfoToTensorInfo: 55 => fn(Obj, *mut Obj) -> Status;
    GetOnnxTypeFromTypeInfo: 56 => fn(Obj, *mut c_int) -> Status;
    GetTensorElementType: 60 => fn(Obj, *mut c_int) -> Status;
    GetDimensionsCount: 61 => fn(Obj, *mut usize) -> Status;
    GetDimensions: 62 => fn(Obj, *mut i64, usize) -> Status;
    GetTensorTypeAndShape: 65 => fn(Obj, *mut Obj) -> Status;
    CreateCpuMemoryInfo: 69 => fn(c_int, c_int, *mut Obj) -> Status;
    AllocatorFree: 76 => fn(Obj, *mut c_void) -> Status;
    GetAllocatorWithDefaultOptions: 78 => fn(*mut Obj) -> Status;
    ReleaseStatus: 93 => fn(Status);
    ReleaseSession: 95 => fn(Obj);
    ReleaseValue: 96 => fn(Obj);
    ReleaseTypeInfo: 98 => fn(Obj);
    ReleaseTensorTypeAndShapeInfo: 99 => fn(Obj);
    ReleaseSessionOptions: 100 => fn(Obj);
    AddFreeDimensionOverrideByName: 124 => fn(Obj, *const c_char, i64) -> Status;
    GetAvailableProviders: 125 => fn(*mut *mut *mut c_char, *mut c_int) -> Status;
    ReleaseAvailableProviders: 126 => fn(*mut *mut c_char, c_int) -> Status;
    AddSessionConfigEntry: 130 => fn(Obj, *const c_char, *const c_char) -> Status;
    SessionOptionsAppendExecutionProvider: 216 => fn(Obj, *const c_char, *const *const c_char,
                 *const *const c_char, usize) -> Status;
}
