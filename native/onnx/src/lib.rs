// SPDX-License-Identifier: AGPL-3.0-only
//! ONNX models on the CPU (and on Apple's GPU), through ONNX Runtime's C API: what Brahma's voice, camera and
//! attachments run their models on.
//!
//! The official shared library is loaded the first time a session opens, from the first of:
//!
//! 1. `BRAHMA_ONNXRUNTIME`, a file or the folder that holds it;
//! 2. the folder of this program, or `lib` beside that folder;
//! 3. the Python environment this program is installed in (its onnxruntime package).
//!
//! A missing library is an error from `Session::open`, never a panic, so a node without it only
//! loses the features that need it.
//!
//! ```no_run
//! use brahma_onnx::{Options, Session, Tensor};
//! # fn main() -> Result<(), brahma_onnx::Error> {
//! let s = Session::open("model.onnx".as_ref(), &Options::default())?;
//! let x = Tensor::new(&[1, 4], vec![0f32; 4])?;
//! let out = s.run(&[("x", &x)], &["y"])?;
//! let y: &[f32] = out[0].data()?;
//! # Ok(()) }
//! ```

pub mod dylib;
mod sys;

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use sys::{Obj, Status};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    fn new(s: impl Into<String>) -> Error {
        Error(s.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<Error> for String {
    fn from(e: Error) -> String {
        e.0
    }
}

pub type Result<T> = std::result::Result<T, Error>;

// -- the library ---------------------------------------------------------------------------

struct Runtime {
    api: sys::Api,
    env: Obj,
    /// Describes plain memory of this process, which input tensors are made over.
    cpu: Obj,
    /// The library's own allocator: the names it hands out go back to it.
    alloc: Obj,
    version: String,
    path: PathBuf,
}

// SAFETY: ONNX Runtime allows its env, memory info and default allocator from any thread.
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

static RUNTIME: OnceLock<Result<Runtime>> = OnceLock::new();

fn runtime() -> Result<&'static Runtime> {
    RUNTIME
        .get_or_init(Runtime::load)
        .as_ref()
        .map_err(Clone::clone)
}

/// Whether the library is on this machine. Does not load it.
pub fn installed() -> bool {
    find_library().is_ok()
}

/// The version of the ONNX Runtime library in use, and its file. Loads it if need be.
pub fn version() -> Result<(&'static str, &'static Path)> {
    runtime().map(|r| (r.version.as_str(), r.path.as_path()))
}

/// Whether `name` is the library's file: libonnxruntime.so, .so.1.32.0, .1.32.0.dylib, or
/// onnxruntime.dll (and not its providers' libraries).
fn is_library(name: &str) -> bool {
    if cfg!(windows) {
        return name.eq_ignore_ascii_case("onnxruntime.dll");
    }
    let Some(rest) = name.strip_prefix("libonnxruntime.") else {
        return false;
    };
    let numbers = |s: &str| s.chars().all(|c| c.is_ascii_digit() || c == '.');
    if cfg!(target_os = "macos") {
        rest.strip_suffix("dylib").is_some_and(numbers)
    } else {
        rest.strip_prefix("so").is_some_and(numbers)
    }
}

fn library_in(dir: &Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(is_library))
        .map(|e| e.path())
        .collect();
    found.sort();
    found.into_iter().next()
}

/// The onnxruntime package of the Python environment whose programs are in `bin`: bin or Scripts,
/// or on Windows the environment's own folder, where the app keeps python.exe.
fn python_packages(bin: &Path) -> Vec<PathBuf> {
    let Some(root) = bin.parent() else {
        return Vec::new();
    };
    let mut out = vec![bin.join("Lib"), root.join("Lib")];
    if let Ok(d) = std::fs::read_dir(root.join("lib")) {
        out.extend(
            d.flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("python3"))
                .map(|e| e.path()),
        );
    }
    out.iter()
        .map(|d| d.join("site-packages/onnxruntime/capi"))
        .collect()
}

fn find_library() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("BRAHMA_ONNXRUNTIME").filter(|p| !p.is_empty()) {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
        return library_in(&p).ok_or_else(|| {
            Error::new(format!(
                "BRAHMA_ONNXRUNTIME is {}, which has no ONNX Runtime library",
                p.display()
            ))
        });
    }
    let exe = std::env::current_exe().map_err(|e| Error::new(e.to_string()))?;
    let mut dirs = Vec::new();
    if let Some(bin) = exe.parent() {
        dirs.push(bin.to_path_buf());
        dirs.extend(bin.parent().map(|d| d.join("lib")));
        dirs.extend(python_packages(bin));
    }
    dirs.iter().find_map(|d| library_in(d)).ok_or_else(|| {
        Error::new("the ONNX Runtime library is not installed on this node (looked beside Brahma's program; BRAHMA_ONNXRUNTIME names another place)")
    })
}

impl Runtime {
    fn load() -> Result<Runtime> {
        let path = find_library()?;
        let lib = dylib::Library::open(&path).map_err(Error)?;
        let base = lib.symbol(c"OrtGetApiBase").map_err(Error)?;
        // SAFETY: OrtGetApiBase's published signature; the library is never closed, so its
        // tables live as long as the process.
        unsafe {
            let base: unsafe extern "system" fn() -> *const sys::ApiBase =
                std::mem::transmute(base);
            let base = base();
            if base.is_null() {
                return Err(Error::new(format!("{} gave no API", path.display())));
            }
            let version = CStr::from_ptr(((*base).get_version_string)())
                .to_string_lossy()
                .into_owned();
            let table = ((*base).get_api)(sys::API_VERSION);
            if table.is_null() {
                return Err(Error::new(format!(
                    "{} is ONNX Runtime {version}; Brahma needs 1.{} or newer",
                    path.display(),
                    sys::API_VERSION
                )));
            }
            let mut rt = Runtime {
                api: sys::Api::read(table),
                env: null_mut(),
                cpu: null_mut(),
                alloc: null_mut(),
                version,
                path,
            };
            let (mut env, mut cpu, mut alloc) = (null_mut(), null_mut(), null_mut());
            rt.check((rt.api.CreateEnv)(
                sys::LOG_ERROR,
                c"brahma".as_ptr(),
                &mut env,
            ))?;
            // Windows builds of the library report usage to Microsoft unless told not to.
            rt.check((rt.api.DisableTelemetryEvents)(env))?;
            rt.check((rt.api.CreateCpuMemoryInfo)(
                sys::DEVICE_ALLOCATOR,
                sys::MEM_DEFAULT,
                &mut cpu,
            ))?;
            rt.check((rt.api.GetAllocatorWithDefaultOptions)(&mut alloc))?;
            (rt.env, rt.cpu, rt.alloc) = (env, cpu, alloc);
            Ok(rt)
        }
    }

    fn check(&self, s: Status) -> Result<()> {
        if s.is_null() {
            return Ok(());
        }
        // SAFETY: a non-null status is ours to read and release, once.
        unsafe {
            let msg = CStr::from_ptr((self.api.GetErrorMessage)(s))
                .to_string_lossy()
                .into_owned();
            (self.api.ReleaseStatus)(s);
            Err(Error(msg))
        }
    }

    unsafe fn use_core_ml(&self, so: Obj, c: &CoreMl) -> Result<()> {
        let text = |s: &str| CString::new(s).map_err(|e| Error::new(e.to_string()));
        for (name, size) in c.dims {
            let name = text(name)?;
            self.check((self.api.AddFreeDimensionOverrideByName)(
                so,
                name.as_ptr(),
                *size,
            ))?;
        }
        let cache = c.cache.to_str();
        let cache = text(cache.ok_or_else(|| Error::new("the cache folder's name is not text"))?)?;
        // The GPU and not the Neural Engine, which works in half precision.
        let options = [
            (c"ModelFormat", c"MLProgram"),
            (c"MLComputeUnits", c"CPUAndGPU"),
            (c"RequireStaticInputShapes", c"1"),
            (c"ModelCacheDirectory", cache.as_c_str()),
        ];
        let keys = options.map(|o| o.0.as_ptr());
        let values = options.map(|o| o.1.as_ptr());
        self.check((self.api.SessionOptionsAppendExecutionProvider)(
            so,
            c"CoreML".as_ptr(),
            keys.as_ptr(),
            values.as_ptr(),
            options.len(),
        ))
    }

    /// Type and shape out of an OrtTensorTypeAndShapeInfo.
    unsafe fn type_and_shape(&self, info: Obj) -> Result<(c_int, Vec<i64>)> {
        let (mut ty, mut n) = (0, 0usize);
        self.check((self.api.GetTensorElementType)(info, &mut ty))?;
        self.check((self.api.GetDimensionsCount)(info, &mut n))?;
        let mut dims = vec![0i64; n];
        self.check((self.api.GetDimensions)(info, dims.as_mut_ptr(), n))?;
        Ok((ty, dims))
    }
}

/// Releases an object of the library's when dropped, on every way out.
struct Held(Obj, unsafe extern "system" fn(Obj));

impl Drop for Held {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: made by the library and released once, here.
            unsafe { (self.1)(self.0) }
        }
    }
}

// -- tensors -------------------------------------------------------------------------------

/// What a tensor's elements are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    F32,
    F16,
    F64,
    U8,
    I8,
    I32,
    I64,
    Bool,
    /// A type this crate does not read (its ONNX number).
    Other(i32),
}

impl Type {
    fn of(n: c_int) -> Type {
        match n {
            1 => Type::F32,
            2 => Type::U8,
            3 => Type::I8,
            6 => Type::I32,
            7 => Type::I64,
            9 => Type::Bool,
            10 => Type::F16,
            11 => Type::F64,
            n => Type::Other(n),
        }
    }

    fn number(self) -> c_int {
        match self {
            Type::F32 => 1,
            Type::U8 => 2,
            Type::I8 => 3,
            Type::I32 => 6,
            Type::I64 => 7,
            Type::Bool => 9,
            Type::F16 => 10,
            Type::F64 => 11,
            Type::Other(n) => n,
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A Rust type a tensor can hold.
pub trait Element: sealed::Sealed + Copy + Send + Sync + 'static {
    const TYPE: Type;
}

macro_rules! elements {
    ($($t:ty => $k:ident),*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const TYPE: Type = Type::$k;
        }
    )*};
}
elements!(f32 => F32, half::f16 => F16, f64 => F64, u8 => U8, i8 => I8, i32 => I32, i64 => I64, bool => Bool);

/// A tensor: one made here from a `Vec`, or one a session returned. Either kind can be an input,
/// so a model's state goes from one run to the next without a copy.
pub struct Tensor {
    rt: &'static Runtime,
    value: Obj,
    ty: Type,
    shape: Vec<i64>,
    len: usize,
    data: *const c_void,
    /// The memory `value` is over, when it was made here.
    _own: Option<Box<dyn std::any::Any + Send + Sync>>,
}

// SAFETY: nothing changes a tensor once made; sessions only read their inputs.
unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}

fn elements(shape: &[i64]) -> Option<usize> {
    shape.iter().try_fold(1usize, |n, d| {
        usize::try_from(*d).ok().and_then(|d| n.checked_mul(d))
    })
}

impl Tensor {
    /// `data` as a tensor of `shape` (`&[]` for a scalar; a dimension may be 0).
    pub fn new<T: Element>(shape: &[i64], data: Vec<T>) -> Result<Tensor> {
        let rt = runtime()?;
        if elements(shape) != Some(data.len()) {
            return Err(Error(format!(
                "{} values do not fill shape {shape:?}",
                data.len()
            )));
        }
        let mut value = null_mut();
        let (len, ptr) = (data.len(), data.as_ptr() as *mut c_void);
        // SAFETY: the buffer is moved into the tensor below, which does not move its contents,
        // and is freed after the value (see Drop). Sessions do not write to their inputs.
        unsafe {
            rt.check((rt.api.CreateTensorWithDataAsOrtValue)(
                rt.cpu,
                ptr,
                std::mem::size_of_val(data.as_slice()),
                shape.as_ptr(),
                shape.len(),
                T::TYPE.number(),
                &mut value,
            ))?;
        }
        Ok(Tensor {
            rt,
            value,
            ty: T::TYPE,
            shape: shape.to_vec(),
            len,
            data: ptr,
            _own: Some(Box::new(data)),
        })
    }

    /// One value, with no dimensions.
    pub fn scalar<T: Element>(v: T) -> Result<Tensor> {
        Tensor::new(&[], vec![v])
    }

    /// Takes over a value the library made.
    unsafe fn adopt(rt: &'static Runtime, value: Obj) -> Result<Tensor> {
        let mut t = Tensor {
            rt,
            value,
            ty: Type::Other(0),
            shape: Vec::new(),
            len: 0,
            data: null(),
            _own: None,
        };
        let mut is = 0;
        rt.check((rt.api.IsTensor)(value, &mut is))?;
        if is == 0 {
            return Err(Error::new(
                "the model returned something other than a tensor",
            ));
        }
        let mut info = null_mut();
        rt.check((rt.api.GetTensorTypeAndShape)(value, &mut info))?;
        let info = Held(info, rt.api.ReleaseTensorTypeAndShapeInfo);
        let (ty, shape) = rt.type_and_shape(info.0)?;
        t.len = elements(&shape).ok_or_else(|| Error(format!("a tensor of shape {shape:?}")))?;
        (t.ty, t.shape) = (Type::of(ty), shape);
        if !matches!(t.ty, Type::Other(_)) {
            let mut p = null_mut();
            rt.check((rt.api.GetTensorMutableData)(value, &mut p))?;
            t.data = p;
        }
        Ok(t)
    }

    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    pub fn ty(&self) -> Type {
        self.ty
    }

    /// The elements, in row-major order. An error if they are not `T`s.
    pub fn data<T: Element>(&self) -> Result<&[T]> {
        if self.ty != T::TYPE {
            return Err(Error(format!(
                "the tensor holds {:?}, not {:?}",
                self.ty,
                T::TYPE
            )));
        }
        if self.len == 0 {
            return Ok(&[]);
        }
        // SAFETY: `len` elements of this type, aligned by the library or by the Vec they came
        // in, unchanged for as long as the tensor lives. The library writes bools as 0 or 1.
        Ok(unsafe { std::slice::from_raw_parts(self.data.cast(), self.len) })
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        // SAFETY: released once, before `_own` frees the memory under it.
        unsafe { (self.rt.api.ReleaseValue)(self.value) }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor({:?} {:?})", self.ty, self.shape)
    }
}

// -- sessions ------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Threads for one run; 0 lets the library use the machine's cores.
    pub threads: usize,
}

/// Running a model on Apple's GPU, through Core ML.
#[derive(Clone, Copy, Debug)]
pub struct CoreMl<'a> {
    /// The size of each dimension that varies, by its name in the model. Core ML is quick only
    /// with sizes it knows beforehand.
    pub dims: &'a [(&'a str, i64)],
    /// Where the compiled model is kept, which can take a minute to make. The library never checks
    /// or clears it: one folder is for one model, with these sizes, on one library version.
    pub cache: &'a Path,
}

/// Whether the library can run models through Core ML. Loads it if need be.
pub fn has_core_ml() -> bool {
    providers().is_ok_and(|p| p.iter().any(|p| p == "CoreMLExecutionProvider"))
}

/// What the library can run models on.
fn providers() -> Result<Vec<String>> {
    let rt = runtime()?;
    let (mut list, mut n) = (null_mut(), 0);
    // SAFETY: the library makes `n` strings, which are copied and given back to it.
    unsafe {
        rt.check((rt.api.GetAvailableProviders)(&mut list, &mut n))?;
        let names = (0..n as usize)
            .map(|i| CStr::from_ptr(*list.add(i)).to_string_lossy().into_owned())
            .collect();
        rt.check((rt.api.ReleaseAvailableProviders)(list, n))?;
        Ok(names)
    }
}

/// A model's input or output. A dimension that varies is -1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Port {
    pub name: String,
    pub ty: Type,
    pub shape: Vec<i64>,
}

/// A loaded model. `run` may be called from several threads at once.
pub struct Session {
    rt: &'static Runtime,
    ptr: Obj,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
}

// SAFETY: the C API's Run is safe to call on one session from many threads.
unsafe impl Send for Session {}
unsafe impl Sync for Session {}

fn native_path(p: &Path) -> Result<Vec<sys::PathChar>> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        Ok(p.as_os_str().encode_wide().chain([0]).collect())
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = CString::new(p.as_os_str().as_bytes()).map_err(|e| Error::new(e.to_string()))?;
        Ok(c.into_bytes_with_nul()
            .into_iter()
            .map(|b| b as c_char)
            .collect())
    }
}

impl Session {
    /// The model in the file `path`. Weights the model keeps in other files are read from beside it.
    pub fn open(path: &Path, opt: &Options) -> Result<Session> {
        Session::of_file(path, opt, None, None)
    }

    /// As `open`, without one of the library's own graph optimizers, named as its registry names
    /// it. The others still run.
    pub fn open_without(path: &Path, opt: &Options, optimizer: &CStr) -> Result<Session> {
        Session::of_file(path, opt, None, Some(optimizer))
    }

    /// The model in the file `path`, on Apple's GPU as far as Core ML knows its operations and on
    /// the CPU for the rest. An error where the library has no Core ML (`has_core_ml`).
    pub fn on_core_ml(path: &Path, opt: &Options, core_ml: &CoreMl) -> Result<Session> {
        Session::of_file(path, opt, Some(core_ml), None)
    }

    fn of_file(
        path: &Path,
        opt: &Options,
        core_ml: Option<&CoreMl>,
        without: Option<&CStr>,
    ) -> Result<Session> {
        let rt = runtime()?;
        let p = native_path(path)?;
        Session::create(rt, opt, core_ml, without, |so, out| {
            // SAFETY: `p` is a NUL-terminated path that outlives the call.
            unsafe { (rt.api.CreateSession)(rt.env, p.as_ptr(), so, out) }
        })
        .map_err(|e| Error(format!("{}: {e}", path.display())))
    }

    /// The model in `bytes`, which the library copies what it needs from.
    pub fn from_bytes(bytes: &[u8], opt: &Options) -> Result<Session> {
        let rt = runtime()?;
        Session::create(rt, opt, None, None, |so, out| {
            // SAFETY: the bytes outlive the call, and the library keeps no reference to them.
            unsafe {
                (rt.api.CreateSessionFromArray)(rt.env, bytes.as_ptr().cast(), bytes.len(), so, out)
            }
        })
    }

    fn create(
        rt: &'static Runtime,
        opt: &Options,
        core_ml: Option<&CoreMl>,
        without: Option<&CStr>,
        make: impl FnOnce(Obj, *mut Obj) -> Status,
    ) -> Result<Session> {
        let threads = c_int::try_from(opt.threads).map_err(|e| Error::new(e.to_string()))?;
        // SAFETY: every object is checked before use; `Held` and `Session` release them.
        unsafe {
            let mut so = null_mut();
            rt.check((rt.api.CreateSessionOptions)(&mut so))?;
            let so = Held(so, rt.api.ReleaseSessionOptions);
            rt.check((rt.api.SetSessionGraphOptimizationLevel)(
                so.0,
                sys::OPTIMIZE_ALL,
            ))?;
            rt.check((rt.api.SetIntraOpNumThreads)(so.0, threads))?;
            rt.check((rt.api.SetInterOpNumThreads)(so.0, 1))?;
            if let Some(name) = without {
                rt.check((rt.api.AddSessionConfigEntry)(
                    so.0,
                    c"optimization.disable_specified_optimizers".as_ptr(),
                    name.as_ptr(),
                ))?;
            }
            if let Some(c) = core_ml {
                rt.use_core_ml(so.0, c)?;
            }
            let mut s = Session {
                rt,
                ptr: null_mut(),
                inputs: Vec::new(),
                outputs: Vec::new(),
            };
            rt.check(make(so.0, &mut s.ptr))?;
            s.inputs = s.ports(
                rt.api.SessionGetInputCount,
                rt.api.SessionGetInputName,
                rt.api.SessionGetInputTypeInfo,
            )?;
            s.outputs = s.ports(
                rt.api.SessionGetOutputCount,
                rt.api.SessionGetOutputName,
                rt.api.SessionGetOutputTypeInfo,
            )?;
            Ok(s)
        }
    }

    unsafe fn ports(
        &self,
        count: unsafe extern "system" fn(Obj, *mut usize) -> Status,
        name: unsafe extern "system" fn(Obj, usize, Obj, *mut *mut c_char) -> Status,
        info: unsafe extern "system" fn(Obj, usize, *mut Obj) -> Status,
    ) -> Result<Vec<Port>> {
        let rt = self.rt;
        let mut n = 0;
        rt.check(count(self.ptr, &mut n))?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut c = null_mut();
            rt.check(name(self.ptr, i, rt.alloc, &mut c))?;
            let text = CStr::from_ptr(c).to_string_lossy().into_owned();
            rt.check((rt.api.AllocatorFree)(rt.alloc, c.cast()))?;
            let mut ti = null_mut();
            rt.check(info(self.ptr, i, &mut ti))?;
            let ti = Held(ti, rt.api.ReleaseTypeInfo);
            let mut kind = 0;
            rt.check((rt.api.GetOnnxTypeFromTypeInfo)(ti.0, &mut kind))?;
            let (ty, shape) = if kind == sys::TYPE_TENSOR {
                let mut t = null_mut(); // part of `ti`, not released on its own
                rt.check((rt.api.CastTypeInfoToTensorInfo)(ti.0, &mut t))?;
                let (ty, shape) = rt.type_and_shape(t)?;
                (Type::of(ty), shape)
            } else {
                (Type::Other(0), Vec::new())
            };
            out.push(Port {
                name: text,
                ty,
                shape,
            });
        }
        Ok(out)
    }

    pub fn inputs(&self) -> &[Port] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[Port] {
        &self.outputs
    }

    /// Runs the model and returns the outputs named, in that order; `&[]` for all of them.
    pub fn run(&self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        let c = |s: &str| CString::new(s).map_err(|e| Error::new(e.to_string()));
        let in_names = inputs
            .iter()
            .map(|(n, _)| c(n))
            .collect::<Result<Vec<_>>>()?;
        let out_names = if outputs.is_empty() {
            self.outputs
                .iter()
                .map(|p| c(&p.name))
                .collect::<Result<Vec<_>>>()?
        } else {
            outputs.iter().map(|n| c(n)).collect::<Result<Vec<_>>>()?
        };
        let ins: Vec<*const c_char> = in_names.iter().map(|n| n.as_ptr()).collect();
        let outs: Vec<*const c_char> = out_names.iter().map(|n| n.as_ptr()).collect();
        let vals: Vec<Obj> = inputs.iter().map(|(_, t)| t.value).collect();
        let mut got: Vec<Obj> = vec![null_mut(); outs.len()];
        // SAFETY: the arrays have the lengths given and outlive the call. On success every slot
        // holds a value that is ours; on failure the library leaves them null.
        unsafe {
            self.rt.check((self.rt.api.Run)(
                self.ptr,
                null(),
                ins.as_ptr(),
                vals.as_ptr(),
                vals.len(),
                outs.as_ptr(),
                outs.len(),
                got.as_mut_ptr(),
            ))?;
            // Every value is taken over before any error is returned, so none is leaked.
            let all: Vec<Result<Tensor>> =
                got.into_iter().map(|v| Tensor::adopt(self.rt, v)).collect();
            all.into_iter().collect()
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: made by the library and released once, here.
            unsafe { (self.rt.api.ReleaseSession)(self.ptr) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_packages_are_found_from_every_layouts_programs() {
        let capi = |lib: &str| Path::new(lib).join("site-packages/onnxruntime/capi");
        // the Windows app: brahma-expertd.exe beside python.exe, with Lib in the same folder
        assert!(python_packages(Path::new("runtime/python")).contains(&capi("runtime/python/Lib")));
        // a virtual environment on Windows
        assert!(python_packages(Path::new("venv/Scripts")).contains(&capi("venv/Lib")));
    }

    #[test]
    fn the_librarys_file_is_told_from_its_neighbours() {
        let (yes, no): (&[&str], &[&str]) = if cfg!(windows) {
            (&["onnxruntime.dll"], &["onnxruntime_providers_shared.dll"])
        } else if cfg!(target_os = "macos") {
            (
                &["libonnxruntime.dylib", "libonnxruntime.1.32.0.dylib"],
                &[
                    "libonnxruntime_providers_shared.dylib",
                    "libonnxruntime.dylib.dSYM",
                ],
            )
        } else {
            (
                &["libonnxruntime.so", "libonnxruntime.so.1.32.0"],
                &[
                    "libonnxruntime_providers_shared.so",
                    "libonnxruntime.so.1.orig",
                ],
            )
        };
        assert!(yes.iter().all(|n| is_library(n)));
        assert!(!no.iter().any(|n| is_library(n)));
    }

    #[test]
    fn shapes_count_their_elements() {
        assert_eq!(elements(&[]), Some(1));
        assert_eq!(elements(&[1, 3, 0, 64]), Some(0));
        assert_eq!(elements(&[2, 3]), Some(6));
        assert_eq!(elements(&[-1, 3]), None);
        assert_eq!(elements(&[i64::MAX, 4]), None);
    }
}
