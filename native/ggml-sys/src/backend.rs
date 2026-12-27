// SPDX-License-Identifier: AGPL-3.0-only
//! ggml's GPU backends (Metal, Vulkan, CUDA, ROCm): the devices this build and machine have,
//! weight matrices held in a device's memory, and products run there.
//!
//! Which backends are compiled in is the build's choice (build.rs, BRAHMA_GGML_GPU); this module is
//! the same everywhere and simply finds no GPU in a CPU-only build.
//!
//! A product is one small ggml graph (`out = w · x`) on the device: the activations go up, the
//! result comes back, the weights stay. ggml picks the device's kernel for the weight's format
//! (FP32, FP16, BF16, Q8_0 and the K-quants), with its own accumulation order, so results match the
//! CPU kernels to rounding, not bit for bit (like Brahma's other per-host kernels).
use std::collections::BTreeSet;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard, Once, Weak};
use std::time::{Duration, Instant};

use crate::ggml_type;

#[repr(C)]
pub struct ggml_tensor {
    _p: [u8; 0],
}
#[repr(C)]
pub(crate) struct ggml_context {
    _p: [u8; 0],
}
#[repr(C)]
pub(crate) struct ggml_cgraph {
    _p: [u8; 0],
}
type Dev = *mut c_void;
pub(crate) type Backend = *mut c_void;
pub(crate) type Buffer = *mut c_void;
type Buft = *mut c_void;
type Reg = *mut c_void;
type Gallocr = *mut c_void;

#[repr(C)]
pub(crate) struct ggml_init_params {
    pub(crate) mem_size: usize,
    pub(crate) mem_buffer: *mut c_void,
    pub(crate) no_alloc: bool,
}

#[repr(C)]
struct DevCaps {
    async_: bool,
    host_buffer: bool,
    buffer_from_host_ptr: bool,
    events: bool,
    mmap_support: bool,
    fast_async_host_input: bool,
}

#[repr(C)]
struct DevProps {
    name: *const c_char,
    description: *const c_char,
    memory_free: usize,
    memory_total: usize,
    ty: c_int,
    device_id: *const c_char,
    caps: DevCaps,
}

const DEV_CPU: c_int = 0;
const DEV_GPU: c_int = 1;
const DEV_IGPU: c_int = 2;
pub(crate) const BUFFER_USAGE_WEIGHTS: c_int = 1;
pub(crate) const STATUS_SUCCESS: c_int = 0;
/// The largest page of the systems we run on (Apple silicon's 16 KB).
const PAGE: usize = 16384;

extern "C" {
    pub(crate) fn ggml_init(p: ggml_init_params) -> *mut ggml_context;
    pub(crate) fn ggml_free(ctx: *mut ggml_context);
    pub(crate) fn ggml_tensor_overhead() -> usize;
    fn ggml_new_tensor_2d(
        ctx: *mut ggml_context,
        t: ggml_type,
        ne0: i64,
        ne1: i64,
    ) -> *mut ggml_tensor;
    pub(crate) fn ggml_set_input(t: *mut ggml_tensor);
    pub(crate) fn ggml_set_output(t: *mut ggml_tensor);
    fn ggml_mul_mat(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
    ) -> *mut ggml_tensor;
    fn ggml_silu(ctx: *mut ggml_context, a: *mut ggml_tensor) -> *mut ggml_tensor;
    fn ggml_relu(ctx: *mut ggml_context, a: *mut ggml_tensor) -> *mut ggml_tensor;
    fn ggml_sqr(ctx: *mut ggml_context, a: *mut ggml_tensor) -> *mut ggml_tensor;
    fn ggml_mul(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        b: *mut ggml_tensor,
    ) -> *mut ggml_tensor;
    fn ggml_rms_norm(ctx: *mut ggml_context, a: *mut ggml_tensor, eps: f32) -> *mut ggml_tensor;
    fn ggml_view_3d(
        ctx: *mut ggml_context,
        a: *mut ggml_tensor,
        ne0: i64,
        ne1: i64,
        ne2: i64,
        nb1: usize,
        nb2: usize,
        offset: usize,
    ) -> *mut ggml_tensor;
    fn ggml_flash_attn_ext(
        ctx: *mut ggml_context,
        q: *mut ggml_tensor,
        k: *mut ggml_tensor,
        v: *mut ggml_tensor,
        mask: *mut ggml_tensor,
        scale: f32,
        max_bias: f32,
        logit_softcap: f32,
    ) -> *mut ggml_tensor;
    fn ggml_flash_attn_ext_set_causal(a: *mut ggml_tensor, n_kv: i32);
    pub(crate) fn ggml_new_graph_custom(
        ctx: *mut ggml_context,
        size: usize,
        grads: bool,
    ) -> *mut ggml_cgraph;
    pub(crate) fn ggml_graph_overhead_custom(size: usize, grads: bool) -> usize;
    pub(crate) fn ggml_build_forward_expand(g: *mut ggml_cgraph, t: *mut ggml_tensor);

    fn ggml_backend_dev_count() -> usize;
    fn ggml_backend_dev_get(i: usize) -> Dev;
    fn ggml_backend_dev_name(d: Dev) -> *const c_char;
    fn ggml_backend_dev_description(d: Dev) -> *const c_char;
    fn ggml_backend_dev_memory(d: Dev, free: *mut usize, total: *mut usize);
    fn ggml_backend_dev_type(d: Dev) -> c_int;
    fn ggml_backend_dev_backend_reg(d: Dev) -> Reg;
    fn ggml_backend_dev_init(d: Dev, params: *const c_char) -> Backend;
    fn ggml_backend_dev_supports_op(d: Dev, op: *const ggml_tensor) -> bool;
    fn ggml_backend_dev_get_props(d: Dev, props: *mut DevProps);
    fn ggml_backend_dev_buffer_from_host_ptr(
        d: Dev,
        p: *mut c_void,
        size: usize,
        max: usize,
    ) -> Buffer;
    fn ggml_backend_buffer_get_base(b: Buffer) -> *mut c_void;
    fn ggml_backend_tensor_alloc(b: Buffer, t: *mut ggml_tensor, addr: *mut c_void) -> c_int;
    fn ggml_backend_reg_name(r: Reg) -> *const c_char;
    pub(crate) fn ggml_backend_free(b: Backend);
    fn ggml_backend_get_default_buffer_type(b: Backend) -> Buft;
    fn ggml_backend_graph_compute(b: Backend, g: *mut ggml_cgraph) -> c_int;
    pub(crate) fn ggml_backend_tensor_set(
        t: *mut ggml_tensor,
        data: *const c_void,
        off: usize,
        n: usize,
    );
    pub(crate) fn ggml_backend_tensor_get(
        t: *const ggml_tensor,
        data: *mut c_void,
        off: usize,
        n: usize,
    );
    fn ggml_backend_buffer_free(b: Buffer);
    pub(crate) fn ggml_backend_buffer_set_usage(b: Buffer, usage: c_int);
    pub(crate) fn ggml_backend_alloc_ctx_tensors(ctx: *mut ggml_context, b: Backend) -> Buffer;
    fn ggml_gallocr_new(buft: Buft) -> Gallocr;
    fn ggml_gallocr_free(g: Gallocr);
    fn ggml_gallocr_reserve(g: Gallocr, graph: *mut ggml_cgraph) -> bool;
    fn ggml_gallocr_alloc_graph(g: Gallocr, graph: *mut ggml_cgraph) -> bool;
}

/// The GPU backends this build compiled in (build.rs), e.g. "metal,vulkan"; empty for CPU only.
pub const COMPILED: &str = env!("BRAHMA_GGML_GPUS");

pub(crate) fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Brahma's name for a ggml backend registry: metal, vulkan, cuda, rocm.
fn api_of(reg: &str) -> String {
    match reg {
        "MTL" => "metal".into(),
        "ROCm" => "rocm".into(),
        r => r.to_ascii_lowercase(),
    }
}

/// One GPU ggml found.
#[derive(Debug, Clone, Default)]
pub struct DeviceInfo {
    /// metal, vulkan, cuda or rocm
    pub api: String,
    /// index among this api's devices (the N of "vulkan:N")
    pub index: usize,
    /// ggml's device name ("Vulkan0", "CUDA0", "MTL0")
    pub name: String,
    pub description: String,
    /// shares the host's memory (Apple silicon, Strix Halo, other APUs)
    pub integrated: bool,
    /// can use host memory in place as a device buffer (weights then exist once in RAM)
    pub host_ptr: bool,
    pub free: usize,
    pub total: usize,
    raw: usize,
}

/// Every GPU device of the compiled-in backends, in ggml's order (discrete before integrated
/// within a backend, as ggml lists them).
pub fn devices() -> Vec<DeviceInfo> {
    crate::init();
    let mut out: Vec<DeviceInfo> = Vec::new();
    for i in 0..unsafe { ggml_backend_dev_count() } {
        let d = unsafe { ggml_backend_dev_get(i) };
        let ty = unsafe { ggml_backend_dev_type(d) };
        if ty != DEV_GPU && ty != DEV_IGPU {
            continue;
        }
        let api = api_of(&cstr(unsafe {
            ggml_backend_reg_name(ggml_backend_dev_backend_reg(d))
        }));
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { ggml_backend_dev_memory(d, &mut free, &mut total) };
        let index = out.iter().filter(|x| x.api == api).count();
        let mut props: DevProps = unsafe { std::mem::zeroed() };
        unsafe { ggml_backend_dev_get_props(d, &mut props) };
        out.push(DeviceInfo {
            api,
            index,
            name: cstr(unsafe { ggml_backend_dev_name(d) }),
            description: cstr(unsafe { ggml_backend_dev_description(d) }),
            integrated: ty == DEV_IGPU,
            host_ptr: props.caps.buffer_from_host_ptr,
            free,
            total,
            raw: i,
        });
    }
    out
}

/// The device `spec` names: "auto" (the first discrete GPU, else the first integrated one),
/// "metal", "vulkan", "cuda", "rocm" (that backend's first device), "<api>:<index>", or
/// "ggml-cpu" (ggml's own CPU backend, a test device).
pub fn find(spec: &str) -> Result<DeviceInfo, String> {
    if spec.trim().eq_ignore_ascii_case("ggml-cpu") {
        return cpu_device();
    }
    let all = devices();
    let spec = spec.trim().to_ascii_lowercase();
    let pick = if spec == "auto" {
        all.iter()
            .find(|d| !d.integrated)
            .or_else(|| all.first())
            .cloned()
    } else {
        let (api, idx) = match spec.split_once(':') {
            Some((a, i)) => (
                a.to_string(),
                i.parse::<usize>()
                    .map_err(|_| format!("device {spec:?}: index {i:?} is not a number"))?,
            ),
            None => (spec.clone(), 0),
        };
        let api = if api == "hip" { "rocm".into() } else { api };
        all.iter().find(|d| d.api == api && d.index == idx).cloned()
    };
    pick.ok_or_else(|| {
        let have: Vec<String> = all
            .iter()
            .map(|d| format!("{}:{}", d.api, d.index))
            .collect();
        format!(
            "no GPU device {spec:?}: this build has [{}], found [{}]",
            COMPILED,
            have.join(", ")
        )
    })
}

fn cpu_device() -> Result<DeviceInfo, String> {
    crate::init();
    for i in 0..unsafe { ggml_backend_dev_count() } {
        let d = unsafe { ggml_backend_dev_get(i) };
        if unsafe { ggml_backend_dev_type(d) } != DEV_CPU {
            continue;
        }
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { ggml_backend_dev_memory(d, &mut free, &mut total) };
        let mut props: DevProps = unsafe { std::mem::zeroed() };
        unsafe { ggml_backend_dev_get_props(d, &mut props) };
        return Ok(DeviceInfo {
            api: "ggml-cpu".into(),
            index: 0,
            name: cstr(unsafe { ggml_backend_dev_name(d) }),
            description: cstr(unsafe { ggml_backend_dev_description(d) }),
            integrated: true,
            host_ptr: props.caps.buffer_from_host_ptr,
            free,
            total,
            raw: i,
        });
    }
    Err("no ggml-cpu device in this build".into())
}

pub(crate) struct Inner {
    pub(crate) backend: Backend,
    galloc: Gallocr,
    /// graph.rs: the scheduler for whole-model graphs, and the CPU backend beside a GPU for the
    /// operations it lacks. Null until the first one.
    pub(crate) sched: *mut c_void,
    pub(crate) cpu: Backend,
    pub(crate) threads: usize,
}

// SAFETY: only touched under its lock.
unsafe impl Send for Inner {}

impl Inner {
    /// Frees both, once.
    fn free(&mut self) {
        self.free_sched();
        if !self.backend.is_null() {
            unsafe {
                ggml_gallocr_free(self.galloc);
                ggml_backend_free(self.backend);
            }
            self.backend = ptr::null_mut();
        }
    }
}

/// An opened GPU: products run on it one at a time.
pub struct Device {
    pub info: DeviceInfo,
    dev: Dev,
    inner: Arc<Mutex<Inner>>,
}

/// Device memory held by live Weights (buffer addresses). A buffer is freed under this lock, once:
/// by its Weight, or by `release_all` at exit.
static BUFFERS: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
/// The opened Metal devices, for `release_all`.
static DEVICES: Mutex<Vec<Weak<Mutex<Inner>>>> = Mutex::new(Vec::new());

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Counts a buffer as live, so it is freed once: by its owner or at exit.
pub(crate) fn hold_buffer(buf: Buffer) {
    locked(&BUFFERS).insert(buf as usize);
}

pub(crate) fn free_buffer(buf: Buffer) {
    let mut live = locked(&BUFFERS);
    if live.remove(&(buf as usize)) {
        unsafe { ggml_backend_buffer_free(buf) };
    }
}

/// ggml's Metal backend aborts the process at exit if any device memory is still held, and it
/// always is: opened devices are kept for the life of the process, and Python doesn't free what a
/// module still refers to. So an exit handler gives it back. It has to run before the destructor
/// of ggml's device list, which `atexit`'s last-in, first-out order gives when it is registered
/// after the device is opened.
fn release_at_exit(inner: &Arc<Mutex<Inner>>) {
    static REGISTER: Once = Once::new();
    locked(&DEVICES).push(Arc::downgrade(inner));
    REGISTER.call_once(|| {
        unsafe { atexit(release_all) };
    });
}

extern "C" fn release_all() {
    let devices: Vec<_> = locked(&DEVICES)
        .drain(..)
        .filter_map(|d| d.upgrade())
        .collect();
    // Wait for graphs still running on other threads. A device that stays busy is left alone, and
    // so are the buffers it may be reading.
    let end = Instant::now() + Duration::from_secs(5);
    let mut held = Vec::new();
    for d in &devices {
        loop {
            if let Ok(g) = d.try_lock() {
                held.push(g);
                break;
            }
            if d.is_poisoned() {
                held.push(locked(d));
                break;
            }
            if Instant::now() > end {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    for buf in std::mem::take(&mut *locked(&BUFFERS)) {
        unsafe { ggml_backend_buffer_free(buf as Buffer) };
    }
    held.iter_mut().for_each(|g| g.free());
    // The devices stay locked, so a thread that outlives this waits instead of using freed memory.
    std::mem::forget(held);
    std::mem::forget(devices);
}

// SAFETY: the backend and allocator are only touched under `inner`'s lock; `dev` is a registry
// entry ggml never frees.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Device {
    pub fn open(info: DeviceInfo) -> Result<Device, String> {
        crate::init();
        let dev = unsafe { ggml_backend_dev_get(info.raw) };
        let backend = unsafe { ggml_backend_dev_init(dev, ptr::null()) };
        if backend.is_null() {
            return Err(format!("{}: ggml could not start the device", info.name));
        }
        let galloc = unsafe { ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)) };
        if galloc.is_null() {
            unsafe { ggml_backend_free(backend) };
            return Err(format!("{}: no compute allocator", info.name));
        }
        let inner = Arc::new(Mutex::new(Inner {
            backend,
            galloc,
            sched: ptr::null_mut(),
            cpu: ptr::null_mut(),
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        }));
        if info.api == "metal" {
            release_at_exit(&inner);
        }
        Ok(Device { info, dev, inner })
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, Inner> {
        locked(&self.inner)
    }

    /// The device's memory now: (free, total) bytes.
    pub fn memory(&self) -> (usize, usize) {
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { ggml_backend_dev_memory(self.dev, &mut free, &mut total) };
        (free, total)
    }

    /// Puts an `n` x `k` weight matrix of ggml type `t` (rows back to back, `bytes` in ggml's
    /// layout for `t`) in the device's memory, a copy. Refuses a format the device can't multiply.
    pub fn upload(&self, t: ggml_type, n: usize, k: usize, bytes: &[u8]) -> Result<Weight, String> {
        self.weight(t, n, k, bytes, false)
    }

    /// Like `upload`, but on a device that shares the host's memory (Apple silicon, APUs) the
    /// device reads `bytes` where they are, no copy, falling back to a copy elsewhere.
    ///
    /// # Safety
    /// With `Weight::shared` true the weight points into `bytes`: they must stay alive and
    /// unchanged until the Weight is dropped.
    pub unsafe fn upload_shared(
        &self,
        t: ggml_type,
        n: usize,
        k: usize,
        bytes: &[u8],
    ) -> Result<Weight, String> {
        self.weight(t, n, k, bytes, self.info.integrated && self.info.host_ptr)
    }

    /// Like `upload_shared`, on every device that can read host memory in place, Metal included
    /// (ggml calls it a discrete GPU, so `upload_shared` copies there): for what one graph reads,
    /// such as a chat's keys and values.
    ///
    /// # Safety
    /// As for `upload_shared`.
    pub unsafe fn borrow(
        &self,
        t: ggml_type,
        n: usize,
        k: usize,
        bytes: &[u8],
    ) -> Result<Weight, String> {
        self.weight(t, n, k, bytes, self.info.host_ptr)
    }

    fn weight(
        &self,
        t: ggml_type,
        n: usize,
        k: usize,
        bytes: &[u8],
        share: bool,
    ) -> Result<Weight, String> {
        let want = n * crate::row_bytes(t, k);
        if bytes.len() != want {
            return Err(format!(
                "upload: {} bytes for {n}x{k} of type {t}, expected {want}",
                bytes.len()
            ));
        }
        let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        unsafe {
            let ctx = ggml_init(ggml_init_params {
                mem_size: ggml_tensor_overhead(),
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            });
            if ctx.is_null() {
                return Err("upload: ggml_init failed".into());
            }
            let w = ggml_new_tensor_2d(ctx, t, k as i64, n as i64);
            if !self.supports_mul_mat(w, k) {
                ggml_free(ctx);
                return Err(format!(
                    "{}: no product kernel for ggml type {t}",
                    self.info.name
                ));
            }
            if share {
                let p = bytes.as_ptr() as *mut c_void;
                // from the start of the page: ggml's CPU backend takes only aligned memory
                let off = p as usize % PAGE;
                let start = (p as *mut u8).wrapping_sub(off) as *mut c_void;
                let buf = ggml_backend_dev_buffer_from_host_ptr(self.dev, start, want + off, want);
                if !buf.is_null() {
                    // the buffer may start below p (page alignment): place the tensor at p itself
                    let base = ggml_backend_buffer_get_base(buf);
                    let addr = (base as *mut u8).add(p as usize - base as usize) as *mut c_void;
                    if ggml_backend_tensor_alloc(buf, w, addr) == STATUS_SUCCESS {
                        ggml_backend_buffer_set_usage(buf, BUFFER_USAGE_WEIGHTS);
                        locked(&BUFFERS).insert(buf as usize);
                        return Ok(Weight {
                            ctx,
                            buf,
                            t: w,
                            n,
                            k,
                            ty: t,
                            nbytes: want,
                            shared: true,
                        });
                    }
                    ggml_backend_buffer_free(buf);
                }
            }
            let buf = ggml_backend_alloc_ctx_tensors(ctx, g.backend);
            if buf.is_null() {
                ggml_free(ctx);
                return Err(format!(
                    "{}: out of device memory for a {n}x{k} matrix ({} MB)",
                    self.info.name,
                    want >> 20
                ));
            }
            ggml_backend_buffer_set_usage(buf, BUFFER_USAGE_WEIGHTS);
            locked(&BUFFERS).insert(buf as usize);
            ggml_backend_tensor_set(w, bytes.as_ptr() as *const c_void, 0, bytes.len());
            Ok(Weight {
                ctx,
                buf,
                t: w,
                n,
                k,
                ty: t,
                nbytes: want,
                shared: false,
            })
        }
    }

    /// Whether the device has a kernel for w · (FP32 activations).
    unsafe fn supports_mul_mat(&self, w: *mut ggml_tensor, k: usize) -> bool {
        let ctx = ggml_init(ggml_init_params {
            mem_size: 3 * ggml_tensor_overhead(),
            mem_buffer: ptr::null_mut(),
            no_alloc: true,
        });
        if ctx.is_null() {
            return false;
        }
        let x = ggml_new_tensor_2d(ctx, crate::GGML_TYPE_F32, k as i64, 1);
        let y = ggml_mul_mat(ctx, w, x);
        let ok = ggml_backend_dev_supports_op(self.dev, y);
        ggml_free(ctx);
        ok
    }

    /// A graph to build and run on this device; `nodes` bounds the tensors it will make.
    pub fn graph<'a>(&self, nodes: usize) -> Result<Graph<'a, '_>, String> {
        let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let size = nodes.max(16);
        let ctx = unsafe {
            ggml_init(ggml_init_params {
                mem_size: size * ggml_tensor_overhead() + ggml_graph_overhead_custom(size, false),
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            })
        };
        if ctx.is_null() {
            return Err("graph: ggml_init failed".into());
        }
        let gf = unsafe { ggml_new_graph_custom(ctx, size, false) };
        Ok(Graph {
            dev: self,
            _lock: g,
            ctx,
            gf,
            inputs: Vec::new(),
            outputs: Vec::new(),
        })
    }

    /// out [m][n] = x [m][k] · wᵀ for each (weight, x, m, out), one graph and one device sync for
    /// them all (a layer's products that don't depend on each other).
    pub fn mul_mats(&self, jobs: &mut [Product<'_>]) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        let mut g = self.graph(3 * jobs.len())?;
        for j in jobs.iter_mut() {
            let x = g.input(j.x, j.w.k, j.m)?;
            let w = g.weight(j.w);
            let y = g.mul_mat(w, x);
            g.output(y, &mut *j.out)?;
        }
        g.run()
    }

    fn compute(&self, lock: &Inner, gf: *mut ggml_cgraph) -> Result<(), String> {
        unsafe {
            // Plan every graph. alloc_graph keeps the last plan when the node and leaf counts match,
            // and never compares which leaf is an input and which a weight. Two graphs that use a
            // weight twice at different places match on counts, and the old plan crashes the new one.
            if !ggml_gallocr_reserve(lock.galloc, gf) || !ggml_gallocr_alloc_graph(lock.galloc, gf)
            {
                return Err(format!(
                    "{}: out of device memory for activations",
                    self.info.name
                ));
            }
            Ok(())
        }
    }
}

/// A tensor of a Graph being built.
#[derive(Clone, Copy)]
pub struct T(pub(crate) *mut ggml_tensor);

/// One graph on a device: FP32 inputs, weights, the ops Brahma's FFN blocks need, FP32 outputs.
/// Holds the device's lock until run.
pub struct Graph<'a, 'd> {
    dev: &'d Device,
    _lock: std::sync::MutexGuard<'d, Inner>,
    ctx: *mut ggml_context,
    gf: *mut ggml_cgraph,
    inputs: Vec<(*mut ggml_tensor, &'a [f32])>,
    outputs: Vec<(*mut ggml_tensor, &'a mut [f32])>,
}

impl<'a, 'd> Graph<'a, 'd> {
    /// `rows` rows of `cols` FP32 values.
    pub fn input(&mut self, x: &'a [f32], cols: usize, rows: usize) -> Result<T, String> {
        if rows == 0 || x.len() != cols * rows {
            return Err(format!("graph input: {} values for {rows}x{cols}", x.len()));
        }
        let t =
            unsafe { ggml_new_tensor_2d(self.ctx, crate::GGML_TYPE_F32, cols as i64, rows as i64) };
        unsafe { ggml_set_input(t) };
        self.inputs.push((t, x));
        Ok(T(t))
    }

    pub fn weight(&mut self, w: &Weight) -> T {
        T(w.t)
    }

    /// [rows][n] = x [rows][k] · wᵀ
    pub fn mul_mat(&mut self, w: T, x: T) -> T {
        T(unsafe { ggml_mul_mat(self.ctx, w.0, x.0) })
    }

    pub fn silu(&mut self, a: T) -> T {
        T(unsafe { ggml_silu(self.ctx, a.0) })
    }

    pub fn relu(&mut self, a: T) -> T {
        T(unsafe { ggml_relu(self.ctx, a.0) })
    }

    pub fn sqr(&mut self, a: T) -> T {
        T(unsafe { ggml_sqr(self.ctx, a.0) })
    }

    /// Elementwise, `b` broadcast over `a`'s rows when it is one row.
    pub fn mul(&mut self, a: T, b: T) -> T {
        T(unsafe { ggml_mul(self.ctx, a.0, b.0) })
    }

    /// Each row scaled by rsqrt(mean(row²) + eps).
    pub fn rms_norm(&mut self, a: T, eps: f32) -> T {
        T(unsafe { ggml_rms_norm(self.ctx, a.0, eps) })
    }

    /// Flash attention of `rows` rows over `keys` cached positions, one sum over the keys per row and
    /// head: [rows][heads][head_dim]. `q` holds a row's queries first ([heads][head_dim]) from row
    /// `q0` on, `k` and `v` a position's [kv_heads][head_dim] a row, `mask` [rows][keys] in FP16 (0
    /// to look, -inf not to). `causal`: the mask hides later keys only, and row i sees the first
    /// `causal` + i (0: some other mask). Err when the device has no kernel for the shape or the
    /// cache's type.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        q: &Weight,
        q0: usize,
        k: &Weight,
        v: &Weight,
        mask: &Weight,
        causal: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<T, String> {
        let (rows, keys) = (mask.n, mask.k);
        let kv_heads = k.k / head_dim;
        if q.ty != crate::GGML_TYPE_F32
            || q0 + rows > q.n
            || heads * head_dim > q.k
            || keys > k.n
            || (k.ty, k.n, k.k) != (v.ty, v.n, v.k)
            || kv_heads == 0
            || heads % kv_heads != 0
        {
            return Err("attention: shapes don't match".into());
        }
        // [head_dim, rows, heads], a head's rows `w`'s row size apart
        let view = |w: &Weight, rows: usize, heads: usize, first: usize| {
            let (row, head) = (
                crate::row_bytes(w.ty, w.k),
                crate::row_bytes(w.ty, head_dim),
            );
            unsafe {
                ggml_view_3d(
                    self.ctx,
                    w.t,
                    head_dim as i64,
                    rows as i64,
                    heads as i64,
                    row,
                    head,
                    first * row,
                )
            }
        };
        unsafe {
            let y = ggml_flash_attn_ext(
                self.ctx,
                view(q, rows, heads, q0),
                view(k, keys, kv_heads, 0),
                view(v, keys, kv_heads, 0),
                mask.t,
                scale,
                0.0,
                0.0,
            );
            ggml_flash_attn_ext_set_causal(y, causal as i32);
            if !ggml_backend_dev_supports_op(self.dev.dev, y) {
                return Err(format!(
                    "{}: no attention kernel for {heads} heads of {head_dim} over ggml type {}",
                    self.dev.info.name, k.ty
                ));
            }
            Ok(T(y))
        }
    }

    /// Puts `t`, and what it is made from, next in the order the graph runs in. Metal runs steps that
    /// follow each other at once when none needs another's result.
    pub fn next(&mut self, t: T) {
        unsafe { ggml_build_forward_expand(self.gf, t.0) };
    }

    /// Reads `t` into `out` (its rows back to back) after run.
    pub fn output(&mut self, t: T, out: &'a mut [f32]) -> Result<(), String> {
        unsafe {
            ggml_set_output(t.0);
            ggml_build_forward_expand(self.gf, t.0);
        }
        self.outputs.push((t.0, out));
        Ok(())
    }

    /// Allocates, uploads the inputs, computes, reads the outputs.
    pub fn run(mut self) -> Result<(), String> {
        let res = (|| unsafe {
            self.dev.compute(&self._lock, self.gf)?;
            for &(t, x) in &self.inputs {
                ggml_backend_tensor_set(t, x.as_ptr() as *const c_void, 0, x.len() * 4);
            }
            match ggml_backend_graph_compute(self._lock.backend, self.gf) {
                STATUS_SUCCESS => {}
                s => {
                    return Err(format!(
                        "{}: graph failed (ggml status {s})",
                        self.dev.info.name
                    ))
                }
            }
            for (t, out) in self.outputs.iter_mut() {
                let want = crate::backend::nelements(*t);
                if want != out.len() {
                    return Err(format!(
                        "graph output: {} values for a tensor of {want}",
                        out.len()
                    ));
                }
                ggml_backend_tensor_get(*t, out.as_mut_ptr() as *mut c_void, 0, out.len() * 4);
            }
            Ok(())
        })();
        res
    }
}

impl Drop for Graph<'_, '_> {
    fn drop(&mut self) {
        unsafe { ggml_free(self.ctx) };
    }
}

extern "C" {
    fn atexit(f: extern "C" fn()) -> c_int;
    fn ggml_nelements(t: *const ggml_tensor) -> i64;
}

fn nelements(t: *mut ggml_tensor) -> usize {
    unsafe { ggml_nelements(t) as usize }
}

impl Drop for Device {
    fn drop(&mut self) {
        locked(&self.inner).free();
    }
}

/// One product of `Device::mul_mats`.
pub struct Product<'a> {
    pub w: &'a Weight,
    pub x: &'a [f32],
    pub m: usize,
    pub out: &'a mut [f32],
}

/// A weight matrix in a device's memory. Drop it before its Device.
pub struct Weight {
    ctx: *mut ggml_context,
    buf: Buffer,
    t: *mut ggml_tensor,
    pub n: usize,
    pub k: usize,
    pub ty: ggml_type,
    pub nbytes: usize,
    /// reads host memory in place (upload_shared on a device sharing the host's memory)
    pub shared: bool,
}

// SAFETY: the tensor's data lives in a device buffer only read by graphs run under the owning
// Device's lock; the metadata is never changed after upload.
unsafe impl Send for Weight {}
unsafe impl Sync for Weight {}

impl Drop for Weight {
    fn drop(&mut self) {
        free_buffer(self.buf);
        unsafe { ggml_free(self.ctx) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_cpu_is_found_by_name() {
        assert_eq!(find("ggml-cpu").unwrap().api, "ggml-cpu");
    }

    #[test]
    fn ggml_cpu_is_never_auto() {
        if let Ok(d) = find("auto") {
            assert_ne!(d.api, "ggml-cpu");
        }
        assert!(devices().iter().all(|d| d.api != "ggml-cpu"));
    }

    #[test]
    fn ggml_cpu_runs_a_small_mul_mat() {
        let dev = Device::open(find("ggml-cpu").unwrap()).unwrap();
        let (n, k) = (4, 8);
        let w: Vec<f32> = (0..n * k).map(|i| i as f32 * 0.25 - 3.0).collect();
        let x: Vec<f32> = (0..k).map(|i| 1.0 - i as f32 * 0.125).collect();
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dw = dev.upload(crate::GGML_TYPE_F32, n, k, &bytes).unwrap();
        let mut out = vec![0f32; n];
        dev.mul_mats(&mut [Product {
            w: &dw,
            x: &x,
            m: 1,
            out: &mut out,
        }])
        .unwrap();
        for j in 0..n {
            let want: f32 = (0..k).map(|i| w[j * k + i] * x[i]).sum();
            assert!((out[j] - want).abs() <= 1e-5);
        }
    }
}
