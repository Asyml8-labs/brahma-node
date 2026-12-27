// SPDX-License-Identifier: AGPL-3.0-only
//! Whole-model graphs on a ggml device: named weights in the device's memory, and a graph builder
//! with the operations the picture, video and music models need (brahma-generate).
//!
//! `backend::Graph` runs one small feed-forward graph on one device. A `Net` here runs a whole
//! denoising step through ggml's scheduler, which places an operation the GPU has no kernel for on
//! the CPU and copies its inputs over, so a model works on every backend.
//!
//! Shapes are in ggml's order, fastest axis first: a picture is [width, height, channels, batch], a
//! sequence [features, tokens, batch]. PyTorch's order is the reverse.
use std::any::Any;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::{Arc, MutexGuard};
use std::time::Instant;

use crate::backend::{
    cstr, free_buffer, ggml_backend_alloc_ctx_tensors, ggml_backend_buffer_set_usage,
    ggml_backend_tensor_get, ggml_backend_tensor_set, ggml_build_forward_expand, ggml_cgraph,
    ggml_context, ggml_free, ggml_graph_overhead_custom, ggml_init, ggml_init_params,
    ggml_new_graph_custom, ggml_set_input, ggml_set_output, ggml_tensor, ggml_tensor_overhead,
    hold_buffer, Backend, Buffer, Device, Inner, BUFFER_USAGE_WEIGHTS, STATUS_SUCCESS, T,
};
use crate::conv::{self, Conv};
use crate::matrix::{self, Attention, Product};
use crate::{ggml_type, GGML_TYPE_F32, GGML_TYPE_I32};

type Sched = *mut c_void;
type EvalCallback = extern "C" fn(t: *mut ggml_tensor, ask: bool, user: *mut c_void) -> bool;
type Ctx = *mut ggml_context;
pub(crate) type Tp = *mut ggml_tensor;
type CustomRun = unsafe extern "C" fn(Tp, c_int, c_int, *mut c_void);

/// The most tensors one graph may hold: Wan's and FLUX's transformers use about a third of it.
const NODES: usize = 32768;

extern "C" {
    fn ggml_new_tensor_4d(c: Ctx, t: ggml_type, a: i64, b: i64, d: i64, e: i64) -> Tp;
    fn ggml_nbytes(t: *const ggml_tensor) -> usize;
    fn ggml_op_desc(t: *const ggml_tensor) -> *const c_char;
    fn ggml_get_name(t: *const ggml_tensor) -> *const c_char;
    fn ggml_set_name(t: Tp, name: *const c_char) -> Tp;
    fn ggml_mul_mat(c: Ctx, a: Tp, b: Tp) -> Tp;
    fn ggml_add(c: Ctx, a: Tp, b: Tp) -> Tp;
    fn ggml_sub(c: Ctx, a: Tp, b: Tp) -> Tp;
    fn ggml_mul(c: Ctx, a: Tp, b: Tp) -> Tp;
    fn ggml_div(c: Ctx, a: Tp, b: Tp) -> Tp;
    fn ggml_scale_bias(c: Ctx, a: Tp, s: f32, b: f32) -> Tp;
    fn ggml_sqr(c: Ctx, a: Tp) -> Tp;
    fn ggml_sqrt(c: Ctx, a: Tp) -> Tp;
    fn ggml_sin(c: Ctx, a: Tp) -> Tp;
    fn ggml_silu(c: Ctx, a: Tp) -> Tp;
    fn ggml_relu(c: Ctx, a: Tp) -> Tp;
    fn ggml_tanh(c: Ctx, a: Tp) -> Tp;
    fn ggml_gelu(c: Ctx, a: Tp) -> Tp;
    fn ggml_gelu_erf(c: Ctx, a: Tp) -> Tp;
    fn ggml_gelu_quick(c: Ctx, a: Tp) -> Tp;
    fn ggml_soft_max(c: Ctx, a: Tp) -> Tp;
    fn ggml_norm(c: Ctx, a: Tp, eps: f32) -> Tp;
    fn ggml_rms_norm(c: Ctx, a: Tp, eps: f32) -> Tp;
    fn ggml_group_norm(c: Ctx, a: Tp, groups: c_int, eps: f32) -> Tp;
    fn ggml_l2_norm(c: Ctx, a: Tp, eps: f32) -> Tp;
    fn ggml_cont(c: Ctx, a: Tp) -> Tp;
    fn ggml_cast(c: Ctx, a: Tp, t: ggml_type) -> Tp;
    fn ggml_is_quantized(t: ggml_type) -> bool;
    fn ggml_reshape_4d(c: Ctx, a: Tp, n0: i64, n1: i64, n2: i64, n3: i64) -> Tp;
    fn ggml_view_4d(
        c: Ctx,
        a: Tp,
        n0: i64,
        n1: i64,
        n2: i64,
        n3: i64,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        offset: usize,
    ) -> Tp;
    fn ggml_permute(c: Ctx, a: Tp, x0: c_int, x1: c_int, x2: c_int, x3: c_int) -> Tp;
    fn ggml_concat(c: Ctx, a: Tp, b: Tp, dim: c_int) -> Tp;
    fn ggml_repeat_4d(c: Ctx, a: Tp, n0: i64, n1: i64, n2: i64, n3: i64) -> Tp;
    fn ggml_get_rows(c: Ctx, a: Tp, rows: Tp) -> Tp;
    fn ggml_upscale(c: Ctx, a: Tp, factor: c_int, mode: c_int) -> Tp;
    fn ggml_pad(c: Ctx, a: Tp, p0: c_int, p1: c_int, p2: c_int, p3: c_int) -> Tp;
    pub(crate) fn ggml_get_data(t: Tp) -> *mut c_void;
    fn ggml_is_contiguous(t: Tp) -> bool;
    fn ggml_custom_4d(
        c: Ctx,
        ty: ggml_type,
        ne0: i64,
        ne1: i64,
        ne2: i64,
        ne3: i64,
        args: *mut Tp,
        n_args: c_int,
        fun: CustomRun,
        n_tasks: c_int,
        data: *mut c_void,
    ) -> Tp;
    fn ggml_cpy(c: Ctx, a: Tp, b: Tp) -> Tp;
    fn ggml_rope_ext(
        c: Ctx,
        a: Tp,
        pos: Tp,
        factors: Tp,
        dims: c_int,
        mode: c_int,
        ctx_orig: c_int,
        base: f32,
        scale: f32,
        ext_factor: f32,
        attn_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Tp;
    fn ggml_conv_2d_direct(
        c: Ctx,
        kernel: Tp,
        x: Tp,
        s0: c_int,
        s1: c_int,
        p0: c_int,
        p1: c_int,
        d0: c_int,
        d1: c_int,
    ) -> Tp;
    fn ggml_im2col(
        c: Ctx,
        kernel: Tp,
        x: Tp,
        s0: c_int,
        s1: c_int,
        p0: c_int,
        p1: c_int,
        d0: c_int,
        d1: c_int,
        two_d: bool,
        ty: ggml_type,
    ) -> Tp;
    fn ggml_flash_attn_ext(
        c: Ctx,
        q: Tp,
        k: Tp,
        v: Tp,
        mask: Tp,
        scale: f32,
        max_bias: f32,
        logit_softcap: f32,
    ) -> Tp;
    fn ggml_prec_set_acc(t: Tp, prec: c_int) -> bool;
    fn ggml_prec_set_src(t: Tp, prec: c_int, src: c_int) -> bool;

    fn ggml_backend_cpu_init() -> Backend;
    fn ggml_backend_is_cpu(b: Backend) -> bool;
    fn ggml_backend_supports_op(b: Backend, t: *const ggml_tensor) -> bool;
    fn ggml_backend_cpu_set_n_threads(b: Backend, n: c_int);
    fn ggml_backend_sched_new(
        backends: *mut Backend,
        bufts: *mut *mut c_void,
        n: c_int,
        graph_size: usize,
        parallel: bool,
        op_offload: bool,
    ) -> Sched;
    pub(crate) fn ggml_backend_sched_free(s: Sched);
    fn ggml_backend_sched_reset(s: Sched);
    fn ggml_backend_sched_alloc_graph(s: Sched, g: *mut ggml_cgraph) -> bool;
    fn ggml_backend_sched_graph_compute(s: Sched, g: *mut ggml_cgraph) -> c_int;
    fn ggml_backend_sched_set_eval_callback(s: Sched, f: Option<EvalCallback>, user: *mut c_void);
}

const PREC_F32: c_int = 10;

/// The mirror of the start of ggml's `struct ggml_tensor`: its type and shape.
#[repr(C)]
struct Head {
    ty: ggml_type,
    buffer: *mut c_void,
    ne: [i64; 4],
    nb: [usize; 4],
}

impl T {
    fn head(&self) -> &Head {
        // SAFETY: a T points at a ggml_tensor whose context is alive while the graph is.
        unsafe { &*(self.0 as *const Head) }
    }
    /// Bytes from one entry to the next along each axis.
    pub(crate) fn steps(&self) -> [usize; 4] {
        self.head().nb
    }
    /// The shape, fastest axis first.
    pub fn shape(&self) -> [i64; 4] {
        self.head().ne
    }
    pub fn dim(&self, i: usize) -> i64 {
        self.head().ne[i]
    }
    pub fn ty(&self) -> ggml_type {
        self.head().ty
    }
}

/// Named weights in one device's memory. Drop them before the Device.
pub struct Tensors {
    ctx: Ctx,
    buf: Buffer,
    map: HashMap<String, T>,
    pub nbytes: usize,
}

// SAFETY: the data lives in a device buffer that is written before the first graph and then only
// read, by graphs run under the Device's lock.
unsafe impl Send for Tensors {}
unsafe impl Sync for Tensors {}

impl Tensors {
    pub fn get(&self, name: &str) -> Option<T> {
        self.map.get(name).copied()
    }

    /// Fills a weight. `bytes` are in ggml's layout for its type.
    pub fn set(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
        let t = self.get(name).ok_or_else(|| format!("no weight {name}"))?;
        let want = unsafe { ggml_nbytes(t.0) };
        if bytes.len() != want {
            return Err(format!("{name}: {} bytes, expected {want}", bytes.len()));
        }
        unsafe { ggml_backend_tensor_set(t.0, bytes.as_ptr() as *const c_void, 0, want) };
        Ok(())
    }
}

impl Drop for Tensors {
    fn drop(&mut self) {
        free_buffer(self.buf);
        unsafe { ggml_free(self.ctx) };
    }
}

/// Where a graph's time went: seconds and calls by operation, worst first with `table`.
#[derive(Default, Debug, Clone)]
pub struct Profile {
    pub ops: BTreeMap<String, (f64, u64)>,
    last: Option<Instant>,
}

impl Profile {
    pub fn table(&self) -> String {
        let total: f64 = self.ops.values().map(|v| v.0).sum();
        let mut v: Vec<_> = self.ops.iter().collect();
        v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let mut s = format!(
            "{:<28}{:>10}{:>8}{:>9}\n",
            "operation", "seconds", "share", "calls"
        );
        for (op, (t, n)) in v {
            s += &format!(
                "{op:<28}{t:>10.3}{:>7.1}%{n:>9}\n",
                100.0 * t / total.max(1e-9)
            );
        }
        s + &format!("{:<28}{total:>10.3}\n", "total")
    }
}

/// Times each operation: the scheduler computes one node at a time while this is set, so the sum
/// is a little over an unprofiled run.
extern "C" fn on_node(t: *mut ggml_tensor, ask: bool, user: *mut c_void) -> bool {
    // SAFETY: `user` is the &mut Profile that Net::run holds for the length of the compute.
    let p = unsafe { &mut *(user as *mut Profile) };
    if ask {
        p.last = Some(Instant::now());
    } else if let Some(t0) = p.last.take() {
        let op = match cstr(unsafe { ggml_op_desc(t) }) {
            // one of ours, named by what it does
            op if op == "CUSTOM" => cstr(unsafe { ggml_get_name(t) }),
            op => op,
        };
        let e = p.ops.entry(op).or_default();
        e.0 += t0.elapsed().as_secs_f64();
        e.1 += 1;
    }
    true
}

impl Device {
    /// Room for these weights (name, type, shape) in the device's memory, to be filled with `set`.
    pub fn tensors(&self, specs: &[(String, ggml_type, [i64; 4])]) -> Result<Tensors, String> {
        let g = self.lock();
        unsafe {
            let ctx = ggml_init(ggml_init_params {
                mem_size: (specs.len() + 1) * ggml_tensor_overhead(),
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            });
            if ctx.is_null() {
                return Err("weights: ggml_init failed".into());
            }
            let mut map = HashMap::with_capacity(specs.len());
            let mut nbytes = 0;
            for (name, ty, ne) in specs {
                let t = ggml_new_tensor_4d(ctx, *ty, ne[0], ne[1], ne[2], ne[3]);
                nbytes += ggml_nbytes(t);
                map.insert(name.clone(), T(t));
            }
            let buf = ggml_backend_alloc_ctx_tensors(ctx, g.backend);
            if buf.is_null() {
                ggml_free(ctx);
                return Err(format!(
                    "{}: out of device memory for {} MB of weights",
                    self.info.name,
                    nbytes >> 20
                ));
            }
            ggml_backend_buffer_set_usage(buf, BUFFER_USAGE_WEIGHTS);
            hold_buffer(buf);
            Ok(Tensors {
                ctx,
                buf,
                map,
                nbytes,
            })
        }
    }

    /// CPU threads for `net` graphs: all of the work on ggml-cpu, and what a GPU leaves to the CPU.
    pub fn set_threads(&self, n: usize) {
        let mut g = self.lock();
        g.threads = n.max(1);
        for b in [g.backend, g.cpu] {
            if !b.is_null() && unsafe { ggml_backend_is_cpu(b) } {
                unsafe { ggml_backend_cpu_set_n_threads(b, g.threads as c_int) };
            }
        }
    }

    /// A graph to build and run, holding the device until it is dropped.
    pub fn net(&self) -> Result<Net<'_>, String> {
        let mut g = self.lock();
        if g.sched.is_null() {
            let mut backends = vec![g.backend];
            if !unsafe { ggml_backend_is_cpu(g.backend) } {
                g.cpu = unsafe { ggml_backend_cpu_init() };
                if g.cpu.is_null() {
                    return Err("ggml could not start its CPU backend".into());
                }
                unsafe { ggml_backend_cpu_set_n_threads(g.cpu, g.threads.max(1) as c_int) };
                backends.push(g.cpu);
            }
            g.sched = unsafe {
                ggml_backend_sched_new(
                    backends.as_mut_ptr(),
                    ptr::null_mut(),
                    backends.len() as c_int,
                    NODES,
                    false,
                    false,
                )
            };
            if g.sched.is_null() {
                return Err(format!("{}: no graph scheduler", self.info.name));
            }
        }
        let ctx = unsafe {
            ggml_init(ggml_init_params {
                mem_size: NODES * ggml_tensor_overhead() + ggml_graph_overhead_custom(NODES, false),
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            })
        };
        if ctx.is_null() {
            return Err("net: ggml_init failed".into());
        }
        let gf = unsafe { ggml_new_graph_custom(ctx, NODES, false) };
        Ok(Net {
            name: &self.info.name,
            on_cpu: unsafe { ggml_backend_is_cpu(g.backend) },
            on_metal: self.info.api == "metal",
            shared: Arc::default(),
            kept: RefCell::default(),
            lock: g,
            ctx,
            gf,
            inputs: Vec::new(),
            outputs: Vec::new(),
        })
    }

    /// Gives back the working memory of the graphs run so far; the weights stay.
    pub fn trim(&self) {
        self.lock().free_sched();
    }
}

impl Inner {
    pub(crate) fn free_sched(&mut self) {
        if !self.sched.is_null() {
            unsafe { ggml_backend_sched_free(self.sched) };
            self.sched = ptr::null_mut();
        }
        if !self.cpu.is_null() {
            unsafe { crate::backend::ggml_backend_free(self.cpu) };
            self.cpu = ptr::null_mut();
        }
    }
}

/// One graph being built. The operations take and return `T`s; nothing is computed until `run`.
pub struct Net<'d> {
    name: &'d str,
    on_cpu: bool,
    on_metal: bool,
    shared: Arc<conv::Shared>,
    /// what the operations of `conv` and `matrix` read when the graph runs, by address: boxed, so they
    /// stay put
    kept: RefCell<Vec<Box<dyn Any>>>,
    lock: MutexGuard<'d, Inner>,
    ctx: Ctx,
    gf: *mut ggml_cgraph,
    inputs: Vec<(Tp, Vec<u8>)>,
    outputs: Vec<Tp>,
}

macro_rules! unary {
    ($($(#[$doc:meta])* $name:ident = $f:ident;)*) => {
        $($(#[$doc])* pub fn $name(&self, a: T) -> T { T(unsafe { $f(self.ctx, a.0) }) })*
    };
}
macro_rules! binary {
    ($($(#[$doc:meta])* $name:ident = $f:ident;)*) => {
        $($(#[$doc])* pub fn $name(&self, a: T, b: T) -> T { T(unsafe { $f(self.ctx, a.0, b.0) }) })*
    };
}

/// The numbers of `v` as this machine keeps them.
pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    as_bytes(v)
}

pub(crate) fn as_bytes<X: Copy>(v: &[X]) -> Vec<u8> {
    // SAFETY: only called for f32 and i32, which have no padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        .to_vec()
}

impl Net<'_> {
    fn new_input(&mut self, ty: ggml_type, n: usize, ne: [i64; 4], bytes: Vec<u8>) -> T {
        assert_eq!(
            n as i64,
            ne.iter().product::<i64>(),
            "input of shape {ne:?}"
        );
        let t = unsafe { ggml_new_tensor_4d(self.ctx, ty, ne[0], ne[1], ne[2], ne[3]) };
        unsafe { ggml_set_input(t) };
        self.inputs.push((t, bytes));
        T(t)
    }
    pub fn input(&mut self, x: &[f32], ne: [i64; 4]) -> T {
        self.new_input(GGML_TYPE_F32, x.len(), ne, as_bytes(x))
    }
    pub fn input_i32(&mut self, x: &[i32]) -> T {
        self.new_input(
            GGML_TYPE_I32,
            x.len(),
            [x.len() as i64, 1, 1, 1],
            as_bytes(x),
        )
    }

    unary! {
        sqr = ggml_sqr; sqrt = ggml_sqrt; sin = ggml_sin; silu = ggml_silu; relu = ggml_relu;
        tanh = ggml_tanh;
        /// The tanh approximation ("gelu_new", "gelu_tanh").
        gelu_tanh = ggml_gelu;
        /// The exact one.
        gelu = ggml_gelu_erf;
        /// x · sigmoid(1.702 x), what CLIP-L uses.
        gelu_quick = ggml_gelu_quick;
        softmax = ggml_soft_max;
        /// A contiguous copy, needed after `permute` or `view` by the operations that ask for one.
        cont = ggml_cont;
    }
    binary! {
        /// Elementwise; `b` is repeated over `a` where its size is 1 (or divides `a`'s).
        add = ggml_add; sub = ggml_sub; mul = ggml_mul; div = ggml_div;
        /// Rows of `a` picked by the I32 tensor `b`.
        get_rows = ggml_get_rows;
    }

    /// [w rows, x rows]: each row of x times wᵀ. FP32 weights are multiplied in FP32 on every device.
    pub fn mul_mat(&self, w: T, x: T) -> T {
        let y = self.product(w, x);
        if w.ty() == GGML_TYPE_F32 {
            self.in_fp32(y);
        }
        y
    }

    /// `mul_mat` for an `x` whose values overflow FP16, whatever type the weights have.
    pub fn mul_mat_wide(&self, w: T, x: T) -> T {
        let y = self.product(w, x);
        self.in_fp32(y);
        y
    }

    /// `w` for a product whose other side must not be rounded to 8 bits, which the CPU does to it for
    /// quantized weights: there `w` in FP32, unpacked for as long as the product needs it.
    pub fn unpacked(&self, w: T) -> T {
        if self.on_cpu && unsafe { ggml_is_quantized(w.ty()) } {
            return self.cast(w, GGML_TYPE_F32);
        }
        w
    }

    /// A GPU otherwise multiplies in FP16, even two FP32 matrices: Metal turns both into FP16, and
    /// Vulkan sums in it, which is all the second setting is for (it can't take the first).
    fn in_fp32(&self, y: T) {
        if self.on_cpu {
            return;
        }
        unsafe {
            ggml_prec_set_acc(y.0, PREC_F32);
            ggml_prec_set_src(y.0, PREC_F32, 1);
            if !ggml_backend_supports_op(self.lock.backend, y.0) {
                ggml_prec_set_src(y.0, 0, 1);
            }
        }
    }

    fn product(&self, w: T, x: T) -> T {
        let whole = |t: T| unsafe { ggml_is_contiguous(t.0) };
        if self.on_cpu && whole(w) && whole(x) {
            if let Some(product) = Product::new(w, x) {
                let ne = [w.dim(1), x.dim(1), x.dim(2), x.dim(3)];
                return self.ours(c"MATRIX", product, matrix::run::<Product>, ne, &[w, x]);
            }
        }
        T(unsafe { ggml_mul_mat(self.ctx, w.0, x.0) })
    }

    /// s·a + b
    pub fn affine(&self, a: T, s: f32, b: f32) -> T {
        T(unsafe { ggml_scale_bias(self.ctx, a.0, s, b) })
    }
    pub fn scale(&self, a: T, s: f32) -> T {
        self.affine(a, s, 0.0)
    }
    /// Layer norm over the fastest axis, without weights.
    pub fn norm(&self, a: T, eps: f32) -> T {
        T(unsafe { ggml_norm(self.ctx, a.0, eps) })
    }
    pub fn rms_norm(&self, a: T, eps: f32) -> T {
        T(unsafe { ggml_rms_norm(self.ctx, a.0, eps) })
    }
    pub fn l2_norm(&self, a: T, eps: f32) -> T {
        T(unsafe { ggml_l2_norm(self.ctx, a.0, eps) })
    }
    /// Group norm of a picture [w, h, c, n], without weights.
    pub fn group_norm(&self, a: T, groups: i32, eps: f32) -> T {
        let ([w, h, c, n], rows) = (a.shape(), i64::from(groups));
        if self.on_metal && c % rows == 0 {
            // ggml gives each group 32 threads there, however large it is; a row gets all it can use
            let flat = self.reshape(self.whole(a), [w * h * c / rows, rows, n, 1]);
            return self.reshape(self.norm(flat, eps), [w, h, c, n]);
        }
        T(unsafe { ggml_group_norm(self.ctx, a.0, groups, eps) })
    }
    pub fn cast(&self, a: T, ty: ggml_type) -> T {
        T(unsafe { ggml_cast(self.ctx, a.0, ty) })
    }
    pub fn reshape(&self, a: T, ne: [i64; 4]) -> T {
        T(unsafe { ggml_reshape_4d(self.ctx, a.0, ne[0], ne[1], ne[2], ne[3]) })
    }
    /// Axis `i` of `a` becomes axis `to[i]`; no copy.
    pub fn permute(&self, a: T, to: [i32; 4]) -> T {
        T(unsafe { ggml_permute(self.ctx, a.0, to[0], to[1], to[2], to[3]) })
    }
    /// `len` entries of axis `axis`, from `start`; no copy.
    pub fn slice(&self, a: T, axis: usize, start: i64, len: i64) -> T {
        let h = a.head();
        let mut ne = h.ne;
        assert!(
            start >= 0 && len > 0 && start + len <= ne[axis],
            "slice {start}+{len} of {ne:?}"
        );
        ne[axis] = len;
        let nb = h.nb;
        let off = start as usize * nb[axis];
        T(unsafe {
            ggml_view_4d(
                self.ctx, a.0, ne[0], ne[1], ne[2], ne[3], nb[1], nb[2], nb[3], off,
            )
        })
    }
    pub fn concat(&self, a: T, b: T, axis: i32) -> T {
        T(unsafe { ggml_concat(self.ctx, a.0, b.0, axis) })
    }
    pub fn repeat(&self, a: T, ne: [i64; 4]) -> T {
        T(unsafe { ggml_repeat_4d(self.ctx, a.0, ne[0], ne[1], ne[2], ne[3]) })
    }
    /// Zeros after the end of each axis.
    pub fn pad(&self, a: T, p: [i32; 4]) -> T {
        T(unsafe { ggml_pad(self.ctx, a.0, p[0], p[1], p[2], p[3]) })
    }
    /// Each pixel repeated `factor` times both ways.
    pub fn upscale_nearest(&self, a: T, factor: i32) -> T {
        T(unsafe { ggml_upscale(self.ctx, a.0, factor, 0) })
    }

    /// x [w, h, c, n] convolved with `kernel` [kw, kh, c, out], no bias. The patches are made in the
    /// kernel's own type and multiplied in it, so a model whose values overflow FP16 needs FP32 kernels.
    pub fn conv_2d(&self, kernel: T, x: T, stride: i32, pad: i32) -> T {
        let (k, s) = (kernel.shape(), x.shape());
        if self.on_cpu && kernel.ty() == GGML_TYPE_F32 && conv::fits(k, s, stride, pad) {
            let x = self.whole(x);
            let c = Conv::new(&self.shared, kernel, x);
            return self.custom(c, [s[0], s[1], k[3], s[3]], &[x, kernel]);
        }
        if self.on_metal {
            return self.on_the_fly(kernel, x, [stride, stride], [pad, pad], [1, 1]);
        }
        unsafe {
            let im = T(ggml_im2col(
                self.ctx,
                kernel.0,
                x.0,
                stride,
                stride,
                pad,
                pad,
                1,
                1,
                true,
                kernel.ty(),
            ));
            let p = im.shape(); // [kw·kh·c, w', h', n]
            let im = self.reshape(im, [p[0], p[1] * p[2] * p[3], 1, 1]);
            let w = self.reshape(kernel, [k[0] * k[1] * k[2], k[3], 1, 1]);
            let y = self.mul_mat(im, w); // [w'h'n, out]
            let y = self.reshape(y, [p[1], p[2], p[3], k[3]]);
            if p[3] == 1 {
                self.reshape(y, [p[1], p[2], k[3], 1])
            } else {
                self.cont(self.permute(y, [0, 1, 3, 2]))
            }
        }
    }

    /// A convolution that reads its patches straight from `x`. Copied out first, those of one layer of
    /// a 512-pixel picture take gigabytes.
    fn on_the_fly(&self, kernel: T, x: T, s: [i32; 2], p: [i32; 2], d: [i32; 2]) -> T {
        T(unsafe {
            ggml_conv_2d_direct(self.ctx, kernel.0, x.0, s[0], s[1], p[0], p[1], d[0], d[1])
        })
    }

    fn whole(&self, x: T) -> T {
        if unsafe { ggml_is_contiguous(x.0) } {
            x
        } else {
            self.cont(x)
        }
    }

    /// One of `conv`'s operations: a result of `ne` made from `args`.
    fn custom(&self, c: Box<Conv>, ne: [i64; 4], args: &[T]) -> T {
        self.ours(c"CONVOLUTION", c, Conv::run, ne, args)
    }

    /// A result of `ne` that `run` makes from `args` and `with`; profiles call it `name`.
    fn ours<X: 'static>(
        &self,
        name: &CStr,
        mut with: Box<X>,
        run: CustomRun,
        ne: [i64; 4],
        args: &[T],
    ) -> T {
        let data = ptr::from_mut(&mut *with).cast();
        self.kept.borrow_mut().push(with);
        let mut args: Vec<Tp> = args.iter().map(|t| t.0).collect();
        let (a, n) = (args.as_mut_ptr(), args.len() as c_int);
        let [w, h, c, m] = ne;
        T(unsafe {
            let y = ggml_custom_4d(self.ctx, GGML_TYPE_F32, w, h, c, m, a, n, run, -1, data);
            ggml_set_name(y, name.as_ptr())
        })
    }

    /// x + sin²(αx)/β for x [len, c], with one `alpha` and one 1/β for each of the c.
    pub fn snake(&self, x: T, alpha: T, over_beta: T) -> T {
        if self.on_cpu {
            let x = self.whole(x);
            let c = Conv::snake(&self.shared, x, alpha, over_beta);
            return self.custom(c, x.shape(), &[x, alpha, over_beta]);
        }
        let each = |t: T| self.reshape(t, [1, t.dim(0), 1, 1]);
        let s = self.sin(self.mul(x, each(alpha)));
        self.add(x, self.mul(self.mul(s, s), each(over_beta)))
    }

    /// x [len, c, n] convolved with `kernel` [k, c, out], no bias.
    pub fn conv_1d(&self, kernel: T, x: T, stride: i32, pad: i32, dilation: i32) -> T {
        let k = kernel.shape();
        if self.on_cpu && kernel.ty() == GGML_TYPE_F32 && stride == 1 && x.dim(2) == 1 {
            let x = self.whole(x);
            let c = Conv::sound(&self.shared, kernel, x, pad as usize, dilation as usize);
            let len = x.dim(0) + 2 * pad as i64 - dilation as i64 * (k[0] - 1);
            return self.custom(c, [len, k[2], 1, 1], &[x, kernel]);
        }
        if self.on_metal {
            let row = |t: T| self.reshape(t, [t.dim(0), 1, t.dim(1), t.dim(2)]);
            let (kernel, x) = (row(kernel), row(self.whole(x)));
            let y = self.on_the_fly(kernel, x, [stride, 1], [pad, 0], [dilation, 1]);
            return self.reshape(y, [y.dim(0), y.dim(2), y.dim(3), 1]);
        }
        unsafe {
            let im = T(ggml_im2col(
                self.ctx,
                kernel.0,
                x.0,
                stride,
                0,
                pad,
                0,
                dilation,
                0,
                false,
                kernel.ty(),
            ));
            let p = im.shape(); // [k·c, len', n]
            let im = self.reshape(im, [p[0], p[1] * p[2], 1, 1]);
            let w = self.reshape(kernel, [k[0] * k[1], k[2], 1, 1]);
            self.reshape(self.mul_mat(im, w), [p[1], k[2], p[2], 1])
        }
    }

    /// Rotary positions over the whole fastest axis of `a` [d, heads, tokens, n], one position a
    /// token. `halves` pairs entry i with i + d/2 (as Qwen does), otherwise with its neighbour.
    pub fn rope(&self, a: T, positions: T, base: f32, halves: bool) -> T {
        let (d, mode) = (a.dim(0) as c_int, if halves { 2 } else { 0 });
        let none = ptr::null_mut();
        T(unsafe {
            ggml_rope_ext(
                self.ctx,
                a.0,
                positions.0,
                none,
                d,
                mode,
                0,
                base,
                1.0,
                0.0,
                1.0,
                0.0,
                0.0,
            )
        })
    }

    /// Attention over q [d, tokens, heads, n], k and v [d, context, heads, n]; the result is
    /// [d·heads, tokens, n]. `mask` [context, tokens] (FP16: 0 to look, -inf not to).
    pub fn attention(&self, q: T, k: T, v: T, mask: Option<T>) -> T {
        let d = q.dim(0);
        if self.on_cpu {
            if let Some(attention) = Attention::new(q, k, v, mask) {
                let ne = [d * q.dim(2), q.dim(1), q.dim(3), 1];
                let args = [Some(q), Some(k), Some(v), mask];
                let args: Vec<T> = args.into_iter().flatten().collect();
                return self.ours(c"ATTENTION", attention, matrix::run::<Attention>, ne, &args);
            }
        }
        let m = mask.map_or(ptr::null_mut(), |m| m.0);
        let y = unsafe {
            let y = ggml_flash_attn_ext(
                self.ctx,
                q.0,
                k.0,
                v.0,
                m,
                1.0 / (d as f32).sqrt(),
                0.0,
                0.0,
            );
            ggml_prec_set_acc(y, PREC_F32);
            T(y)
        };
        let s = y.shape(); // [d, heads, tokens, n]
        self.reshape(y, [s[0] * s[1], s[2], s[3], 1])
    }

    /// Copies `a` into `weight`, one of the device's own tensors, when the graph runs: what a later
    /// graph reads there. The graph must read the old value before, in something `a` is made from.
    pub fn keep(&self, a: T, weight: T) {
        unsafe { ggml_build_forward_expand(self.gf, ggml_cpy(self.ctx, a.0, weight.0)) }
    }

    /// Marks a result to be read back; `run` returns the marked ones in this order.
    pub fn output(&mut self, t: T) {
        unsafe {
            ggml_set_output(t.0);
            ggml_build_forward_expand(self.gf, t.0);
        }
        self.outputs.push(t.0);
    }

    /// Computes the graph and returns its outputs. With `profile`, times every operation.
    pub fn run(mut self, profile: Option<&mut Profile>) -> Result<Vec<Vec<f32>>, String> {
        let s = self.lock.sched;
        unsafe {
            ggml_backend_sched_reset(s);
            if !ggml_backend_sched_alloc_graph(s, self.gf) {
                return Err(format!("{}: out of memory for this size", self.name));
            }
            for (t, x) in std::mem::take(&mut self.inputs) {
                ggml_backend_tensor_set(t, x.as_ptr() as *const c_void, 0, x.len());
            }
            match profile {
                Some(p) => {
                    let user = p as *mut Profile as *mut c_void;
                    ggml_backend_sched_set_eval_callback(s, Some(on_node), user);
                }
                None => ggml_backend_sched_set_eval_callback(s, None, ptr::null_mut()),
            }
            let st = ggml_backend_sched_graph_compute(s, self.gf);
            ggml_backend_sched_set_eval_callback(s, None, ptr::null_mut());
            if st != STATUS_SUCCESS {
                return Err(format!(
                    "{}: the graph failed (ggml status {st})",
                    self.name
                ));
            }
            Ok(self
                .outputs
                .iter()
                .map(|&t| {
                    let n = ggml_nbytes(t);
                    let mut out = vec![0f32; n / 4];
                    ggml_backend_tensor_get(t, out.as_mut_ptr() as *mut c_void, 0, n);
                    out
                })
                .collect())
        }
    }
}

impl Drop for Net<'_> {
    fn drop(&mut self) {
        unsafe { ggml_free(self.ctx) };
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::backend::find;

    fn cpu() -> Device {
        let d = Device::open(find("ggml-cpu").unwrap()).unwrap();
        d.set_threads(2);
        d
    }

    /// On every device of this machine: a GPU multiplies in FP16 unless it is told not to.
    #[test]
    fn values_too_large_for_fp16_come_through() {
        for d in everywhere() {
            let ws = [
                ("k".into(), GGML_TYPE_F32, [3, 3, 32, 32]),
                ("m".into(), GGML_TYPE_F32, [32, 40, 1, 1]),
                ("q".into(), crate::GGML_TYPE_F16, [32, 40, 1, 1]),
            ];
            let ws = d.tensors(&ws).unwrap();
            ws.set("k", &as_bytes(&[0.5f32; 9 * 32 * 32])).unwrap();
            ws.set("m", &as_bytes(&[0.5f32; 32 * 40])).unwrap();
            ws.set("q", &as_bytes(&[0x3800u16; 32 * 40])).unwrap(); // 0.5
            let mut g = d.net().unwrap();
            let x = g.input(&[1e6; 32 * 32 * 32], [32, 32, 32, 1]);
            let y = g.input(&[1e6; 32 * 64], [32, 64, 1, 1]);
            g.output(g.conv_2d(ws.get("k").unwrap(), x, 1, 1));
            g.output(g.mul_mat(ws.get("m").unwrap(), y));
            g.output(g.mul_mat_wide(ws.get("q").unwrap(), y));
            let got = g.run(None).unwrap();
            let name = &d.info.name;
            let off = got[0][33] / (9.0 * 32.0 * 0.5e6) - 1.0;
            assert!(off.abs() < 1e-3, "{name}: convolution, {off}");
            assert!(got[1].iter().all(|&v| v == 16e6), "{name}: FP32 weights");
            assert!(got[2].iter().all(|&v| v == 16e6), "{name}: FP16 weights");
        }
    }

    /// One feature thousands of times larger than its neighbours, as T5 has them: the CPU's product with
    /// 8-bit weights rounds the neighbours away, unless the weights are unpacked first.
    #[test]
    fn a_large_feature_leaves_the_others_exact() {
        const N: usize = 256;
        let w: Vec<f32> = (0..N * 8).map(|i| (i as f32 * 0.7).sin()).collect();
        let mut x: Vec<f32> = (0..N).map(|i| (i as f32 * 1.3).cos()).collect();
        x[5] = 5000.0;
        for ty in [crate::GGML_TYPE_Q8_0, crate::GGML_TYPE_Q4_K] {
            let rows = crate::quantize(ty, &w, 8, N).unwrap();
            let mut near = vec![0f32; N * 8];
            crate::dequantize_row(ty, &rows, &mut near);
            let want: Vec<f32> = near
                .chunks(N)
                .map(|w| w.iter().zip(&x).map(|(w, x)| w * x).sum())
                .collect();
            for d in everywhere() {
                let ws = d.tensors(&[("w".into(), ty, [N as i64, 8, 1, 1])]).unwrap();
                ws.set("w", &rows).unwrap();
                let mut g = d.net().unwrap();
                let y = g.input(&x, [N as i64, 1, 1, 1]);
                let w = g.unpacked(ws.get("w").unwrap());
                g.output(g.mul_mat_wide(w, y));
                for (got, want) in g.run(None).unwrap()[0].iter().zip(&want) {
                    assert!((got - want).abs() < 0.02, "{}: {got} {want}", d.info.name);
                }
            }
        }
    }

    /// Values in the memory of a device: a step with nothing there runs on the CPU.
    pub(crate) fn placed(d: &Device, values: &[(&str, &[f32], [i64; 4])]) -> Tensors {
        let specs = values
            .iter()
            .map(|(name, _, ne)| (name.to_string(), GGML_TYPE_F32, *ne));
        let ws = d.tensors(&specs.collect::<Vec<_>>()).unwrap();
        for (name, x, _) in values {
            ws.set(name, &as_bytes(x)).unwrap();
        }
        ws
    }

    pub(crate) fn everywhere() -> impl Iterator<Item = Device> {
        let gpus = crate::backend::devices().into_iter();
        gpus.map(|i| Device::open(i).unwrap()).chain([cpu()])
    }

    /// Strides, dilations, several pictures at once and both kernel types, against the plain sums.
    #[test]
    fn every_device_convolves_alike() {
        let near = |got: &[f32], want: &[f32], what: &str| {
            assert_eq!(got.len(), want.len(), "{what}");
            let most = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert!((g - w).abs() < 2e-3 * most, "{what}: {i}: {g}, not {w}");
            }
        };
        for d in everywhere() {
            for half in [false, true] {
                let ty = [GGML_TYPE_F32, crate::GGML_TYPE_F16][half as usize];
                // (kernel w, h), (picture w, h), channels in and out, pictures, stride, pad, dilation
                for (kw, kh, w, h, c, o, n, s, p, dl) in [
                    (3, 3, 21, 18, 5, 40, 2, 1, 1, 1),
                    (3, 3, 21, 18, 5, 7, 1, 2, 0, 1),
                    (3, 3, 45, 21, 33, 40, 2, 1, 1, 1),
                    (1, 1, 9, 8, 33, 70, 1, 1, 0, 1),
                    (7, 1, 90, 1, 6, 35, 1, 1, 9, 3),
                ] {
                    let sound = kh == 1 && kw > 1;
                    let x: Vec<f32> = (0..w * h * c * n)
                        .map(|i| (i * 7 % 13) as f32 - 6.0)
                        .collect();
                    let k: Vec<f32> = (0..kw * kh * c * o)
                        .map(|i| (i * 5 % 9) as f32 * 0.25 - 1.0)
                        .collect();
                    let k_ne = if sound { [kw, c, o, 1] } else { [kw, kh, c, o] };
                    let ws = d
                        .tensors(&[("k".into(), ty, k_ne.map(|v| v as i64))])
                        .unwrap();
                    let bytes = if half {
                        crate::quantize(ty, &k, k.len() / kw, kw).unwrap()
                    } else {
                        as_bytes(&k).to_vec()
                    };
                    ws.set("k", &bytes).unwrap();
                    let mut g = d.net().unwrap();
                    let x_ne = if sound { [w, c, n, 1] } else { [w, h, c, n] };
                    let xi = g.input(&x, x_ne.map(|v| v as i64));
                    let ki = ws.get("k").unwrap();
                    let y = if sound {
                        g.conv_1d(ki, xi, s as i32, p as i32, dl as i32)
                    } else {
                        g.conv_2d(ki, xi, s as i32, p as i32)
                    };
                    g.output(y);
                    let got = g.run(None).unwrap().remove(0);
                    let ph = if sound { 0 } else { p };
                    let ow = (w + 2 * p - dl * (kw - 1) - 1) / s + 1;
                    let oh = (h + 2 * ph - (kh - 1) - 1) / s + 1;
                    let mut want = vec![];
                    for (b, oc) in (0..n * o).map(|i| (i / o, i % o)) {
                        for (yy, xx) in (0..oh * ow).map(|i| (i / ow, i % ow)) {
                            let mut sum = 0.0;
                            for (ic, i) in (0..c * kh * kw).map(|i| (i / (kh * kw), i % (kh * kw)))
                            {
                                let (ky, kx) = (i / kw, i % kw);
                                let sy = (yy * s + ky).wrapping_sub(ph);
                                let sx = (xx * s + kx * dl).wrapping_sub(p);
                                if sy < h && sx < w {
                                    sum += k[((oc * c + ic) * kh + ky) * kw + kx]
                                        * x[((b * c + ic) * h + sy) * w + sx];
                                }
                            }
                            want.push(sum);
                        }
                    }
                    let what = format!("{} {kw}x{kh} on {w}x{h}, FP16 kernel: {half}", d.info.name);
                    near(&got, &want, &what);
                }
            }
        }
    }

    #[test]
    fn every_device_norms_groups_alike() {
        let (w, h, c, groups, n) = (13, 9, 64, 32, 2);
        let x: Vec<f32> = (0..w * h * c * n).map(|i| (i * 31 % 101) as f32).collect();
        for d in everywhere() {
            let ws = placed(&d, &[("x", &x, [w, h, c, n].map(|v| v as i64))]);
            let mut g = d.net().unwrap();
            g.output(g.group_norm(ws.get("x").unwrap(), groups, 1e-6));
            let got = g.run(None).unwrap().remove(0);
            let size = w * h * c / groups as usize;
            for (got, x) in got.chunks(size).zip(x.chunks(size)) {
                let mean = x.iter().sum::<f32>() / size as f32;
                let spread = x.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / size as f32;
                for (got, x) in got.iter().zip(x) {
                    let want = (x - mean) / (spread + 1e-6).sqrt();
                    assert!(
                        (got - want).abs() < 1e-3,
                        "{}: {got}, not {want}",
                        d.info.name
                    );
                }
            }
        }
    }

    /// Metal does a norm, a product and a sum in one pass, but not where the sum needs the norm itself.
    #[test]
    fn a_norm_scaled_by_its_own_part_and_moved() {
        let (width, rows) = (32, 5);
        let x: Vec<f32> = (0..width * rows).map(|i| (i * 31 % 101) as f32).collect();
        let (scale, shift) = (vec![0.5; width], vec![3.0; width]);
        for d in everywhere() {
            let one = [width as i64, 1, 1, 1];
            let ws = placed(
                &d,
                &[
                    ("x", &x, [width as i64, rows as i64, 1, 1]),
                    ("by", &scale, one),
                    ("to", &shift, one),
                ],
            );
            let [xi, by, to] = ["x", "by", "to"].map(|name| ws.get(name).unwrap());
            let mut g = d.net().unwrap();
            let y = g.norm(xi, 1e-6);
            g.output(g.add(g.add(y, g.mul(y, by)), to));
            let got = g.run(None).unwrap().remove(0);
            for (got, x) in got.chunks(width).zip(x.chunks(width)) {
                let mean = x.iter().sum::<f32>() / width as f32;
                let spread = x.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / width as f32;
                for (got, x) in got.iter().zip(x) {
                    let want = (x - mean) / (spread + 1e-6).sqrt() * 1.5 + 3.0;
                    assert!(
                        (got - want).abs() < 1e-3,
                        "{}: {got}, not {want}",
                        d.info.name
                    );
                }
            }
        }
    }

    #[test]
    fn a_convolution_matches_the_sums_written_out() {
        convolve(5, 4);
        // large enough for Winograd's way, with tiles cut off at both edges
        convolve(39, 21);
    }

    fn convolve(w: usize, h: usize) {
        let d = cpu();
        let (c, n, o) = (3usize, 2usize, 29usize);
        let x: Vec<f32> = (0..w * h * c * n)
            .map(|i| ((i * 7 % 13) as f32) - 6.0)
            .collect();
        let k: Vec<f32> = (0..9 * c * o)
            .map(|i| ((i * 5 % 11) as f32) * 0.1 - 0.5)
            .collect();
        let ne = [3, 3, c as i64, o as i64];
        let ws = d.tensors(&[("k".into(), GGML_TYPE_F32, ne)]).unwrap();
        ws.set("k", &as_bytes(&k)).unwrap();
        let mut g = d.net().unwrap();
        let xi = g.input(&x, [w as i64, h as i64, c as i64, n as i64]);
        let y = g.conv_2d(ws.get("k").unwrap(), xi, 1, 1);
        assert_eq!(y.shape(), [w as i64, h as i64, o as i64, n as i64]);
        g.output(y);
        let got = g.run(None).unwrap().remove(0);
        for (b, oc, yy, xx) in
            (0..n * o * h * w).map(|i| (i / (o * h * w), i / (h * w) % o, i / w % h, i % w))
        {
            let mut want = 0.0;
            for ic in 0..c {
                for ky in 0..3 {
                    for kx in 0..3 {
                        let (sy, sx) = ((yy + ky).wrapping_sub(1), (xx + kx).wrapping_sub(1));
                        if sy < h && sx < w {
                            want += k[((oc * c + ic) * 3 + ky) * 3 + kx]
                                * x[((b * c + ic) * h + sy) * w + sx];
                        }
                    }
                }
            }
            let v = got[((b * o + oc) * h + yy) * w + xx];
            assert!((v - want).abs() < 2e-4, "{v} {want}");
        }
    }

    /// The sound decoder's steps on every device: long and short kernels, wide dilations, few and many
    /// channels (a GPU splits a long sum over a small output).
    #[test]
    fn sound_convolution_and_snake_match_the_sums_written_out() {
        for d in everywhere() {
            for (len, c, o, taps, dilation) in [
                (301, 90, 29, 7, 3),
                (1500, 40, 2, 7, 1),
                (74, 64, 300, 7, 1),
                (200, 128, 128, 7, 9),
                (333, 128, 65, 1, 1),
            ] {
                sound(&d, len, c, o, taps, dilation);
            }
        }
    }

    fn sound(d: &Device, len: usize, c: usize, o: usize, taps: usize, dilation: usize) {
        let what = format!(
            "{}: {len} x {c} to {o}, {taps} taps {dilation} apart",
            d.info.name
        );
        let pad = (taps - 1) / 2 * dilation;
        let x: Vec<f32> = (0..len * c).map(|i| ((i * 7 % 13) as f32) - 6.0).collect();
        let k: Vec<f32> = (0..taps * c * o)
            .map(|i| ((i * 5 % 11) as f32) * 0.1 - 0.5)
            .collect();
        let each: Vec<f32> = (0..c).map(|i| 0.3 * i as f32 - 7.0).collect();
        let ws = placed(
            d,
            &[
                ("x", &x, [len as i64, c as i64, 1, 1]),
                ("k", &k, [taps as i64, c as i64, o as i64, 1]),
                ("a", &each, [c as i64, 1, 1, 1]),
            ],
        );
        let [xi, ki, a] = ["x", "k", "a"].map(|name| ws.get(name).unwrap());
        let mut g = d.net().unwrap();
        let y = g.conv_1d(ki, xi, 1, pad as i32, dilation as i32);
        let z = g.snake(xi, a, a);
        assert_eq!(y.shape(), [len as i64, o as i64, 1, 1]);
        g.output(y);
        g.output(z);
        let got = g.run(None).unwrap();
        let mut want = vec![0f32; len * o];
        for (oc, want) in want.chunks_mut(len).enumerate() {
            for (at, w) in k[oc * c * taps..][..c * taps].iter().enumerate() {
                let (row, tap) = (&x[at / taps * len..][..len], at % taps);
                for (t, want) in want.iter_mut().enumerate() {
                    let from = (t + tap * dilation).wrapping_sub(pad);
                    *want += w * row.get(from).unwrap_or(&0.0);
                }
            }
        }
        let most = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (i, (v, want)) in got[0].iter().zip(&want).enumerate() {
            assert!(
                (v - want).abs() < 2e-3 * most,
                "{what}: {i}: {v}, not {want}"
            );
        }
        for (i, v) in got[1].iter().enumerate() {
            let a = each[i / len];
            let want = x[i] + a * (a * x[i]).sin().powi(2);
            assert!(
                (v - want).abs() < 2e-3,
                "{what}: snake {i}: {v}, not {want}"
            );
        }
    }

    #[test]
    fn a_profile_counts_every_operation() {
        let d = cpu();
        let mut g = d.net().unwrap();
        let a = g.input(&[1.0, 2.0], [2, 1, 1, 1]);
        let b = g.silu(g.scale(a, 2.0));
        g.output(b);
        let mut p = Profile::default();
        let y = g.run(Some(&mut p)).unwrap().remove(0);
        assert!((y[0] - 2.0 / (1.0 + (-2f32).exp())).abs() < 1e-3);
        assert_eq!(p.ops.values().map(|v| v.1).sum::<u64>(), 2, "{:?}", p.ops);
    }
}
