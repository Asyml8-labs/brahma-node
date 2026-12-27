// SPDX-License-Identifier: AGPL-3.0-only
//! Google's MediaPipe models (TensorFlow Lite files, and `.task` bundles of them) as ONNX models,
//! translated in memory. The downloaded files stay the ones Google publishes and pins.
//!
//! Values keep TensorFlow's layout, with channels last. A convolution gets a Transpose on each side,
//! and ONNX Runtime removes the pairs that cancel out.

use std::collections::HashMap;

use crate::onnx::{Attr, Data, Graph, F32, I32, I64};

type Result<T> = std::result::Result<T, String>;

fn cut() -> String {
    "the model file is cut short or damaged".into()
}

fn le<const N: usize>(b: &[u8], at: usize) -> Result<[u8; N]> {
    let end = at.checked_add(N).ok_or_else(cut)?;
    b.get(at..end)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(cut)
}

fn u16_at(b: &[u8], at: usize) -> Result<usize> {
    Ok(u16::from_le_bytes(le(b, at)?) as usize)
}

fn i32_at(b: &[u8], at: usize) -> Result<i32> {
    Ok(i32::from_le_bytes(le(b, at)?))
}

fn u32_at(b: &[u8], at: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(le(b, at)?) as usize)
}

/// The file `name` of a `.task` bundle: a zip whose entries are stored, not compressed.
pub fn unbundle<'a>(zip: &'a [u8], name: &str) -> Result<&'a [u8]> {
    let end = zip
        .windows(4)
        .rposition(|w| w == b"PK\x05\x06")
        .ok_or_else(cut)?;
    let (count, mut at) = (u16_at(zip, end + 10)?, u32_at(zip, end + 16)?);
    for _ in 0..count {
        if le::<4>(zip, at)? != *b"PK\x01\x02" {
            return Err(cut());
        }
        let method = u16_at(zip, at + 10)?;
        let size = u32_at(zip, at + 24)?;
        let (n, extra, note) = (
            u16_at(zip, at + 28)?,
            u16_at(zip, at + 30)?,
            u16_at(zip, at + 32)?,
        );
        let head = u32_at(zip, at + 42)?;
        if zip.get(at + 46..at + 46 + n).ok_or_else(cut)? == name.as_bytes() {
            if method != 0 {
                return Err(format!("{name} is compressed in its bundle"));
            }
            let start = head + 30 + u16_at(zip, head + 26)? + u16_at(zip, head + 28)?;
            return zip.get(start..start.saturating_add(size)).ok_or_else(cut);
        }
        at += 46 + n + extra + note;
    }
    Err(format!("the bundle has no {name}"))
}

/// A FlatBuffers table.
#[derive(Clone, Copy)]
struct Table<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Table<'a> {
    fn root(b: &'a [u8]) -> Result<Table<'a>> {
        Ok(Table {
            b,
            at: u32_at(b, 0)?,
        })
    }

    /// Where field `i` is, if the table has it.
    fn field(&self, i: usize) -> Result<Option<usize>> {
        let v = self.at as i64 - i32_at(self.b, self.at)? as i64;
        let v = usize::try_from(v).map_err(|_| cut())?;
        if 4 + 2 * i >= u16_at(self.b, v)? {
            return Ok(None);
        }
        let off = u16_at(self.b, v + 4 + 2 * i)?;
        Ok((off != 0).then_some(self.at + off))
    }

    fn i32(&self, i: usize, or: i32) -> Result<i32> {
        self.field(i)?.map_or(Ok(or), |p| i32_at(self.b, p))
    }

    fn u8(&self, i: usize) -> Result<u8> {
        self.field(i)?.map_or(Ok(0), |p| Ok(le::<1>(self.b, p)?[0]))
    }

    fn table(&self, i: usize) -> Result<Option<Table<'a>>> {
        self.field(i)?
            .map(|p| {
                Ok(Table {
                    b: self.b,
                    at: p + u32_at(self.b, p)?,
                })
            })
            .transpose()
    }

    /// A vector field: its bytes, for elements of `size` bytes.
    fn vec(&self, i: usize, size: usize) -> Result<&'a [u8]> {
        let Some(p) = self.field(i)? else {
            return Ok(&[]);
        };
        let v = p + u32_at(self.b, p)?;
        let n = u32_at(self.b, v)?.checked_mul(size).ok_or_else(cut)?;
        self.b.get(v + 4..).and_then(|s| s.get(..n)).ok_or_else(cut)
    }

    fn ints(&self, i: usize) -> Result<Vec<i32>> {
        Ok(self
            .vec(i, 4)?
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn tables(&self, i: usize) -> Result<Vec<Table<'a>>> {
        let Some(p) = self.field(i)? else {
            return Ok(Vec::new());
        };
        let v = p + u32_at(self.b, p)?;
        (0..self.vec(i, 4)?.len() / 4)
            .map(|k| {
                let e = v + 4 + 4 * k;
                Ok(Table {
                    b: self.b,
                    at: e + u32_at(self.b, e)?,
                })
            })
            .collect()
    }
}

struct Info<'a> {
    shape: Vec<i64>,
    ty: u8,
    data: &'a [u8],
    sparsity: Option<Table<'a>>,
}

struct Const {
    shape: Vec<i64>,
    data: Data,
}

const FLOAT16: u8 = 1;

fn count(shape: &[i64]) -> usize {
    shape.iter().map(|&d| d.max(0) as usize).product()
}

/// The stored values of a constant, as the types ONNX Runtime computes with.
fn values(ty: u8, b: &[u8]) -> Result<Data> {
    Ok(match ty {
        0 => Data::F32(
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        FLOAT16 => Data::F32(
            b.chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
        ),
        2 => Data::I32(
            b.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        t => return Err(format!("the model has values of type {t}")),
    })
}

/// A sparse constant written out in full (TensorFlow Lite's SparsityParameters).
fn densify(t: &Info, s: Table) -> Result<Data> {
    let Data::F32(v) = values(t.ty, t.data)? else {
        return Err("a sparse constant is not of floats".into());
    };
    let (order, blocks) = (s.ints(0)?, s.ints(1)?);
    let rank = t.shape.len();
    struct Dim {
        size: usize,
        sparse: Option<(Vec<usize>, Vec<usize>)>,
    }
    let index = |d: &Table, i: usize| -> Result<Vec<usize>> {
        let kind = d.u8(i)?;
        let Some(v) = d.table(i + 1)? else {
            return Ok(Vec::new());
        };
        Ok(match kind {
            1 => v.ints(0)?.iter().map(|&x| x as usize).collect(),
            2 => v
                .vec(0, 2)?
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]) as usize)
                .collect(),
            _ => v.vec(0, 1)?.iter().map(|&x| x as usize).collect(),
        })
    };
    let mut dims = Vec::new();
    for d in s.tables(2)? {
        dims.push(if d.u8(0)? == 0 {
            Dim {
                size: d.i32(1, 0)? as usize,
                sparse: None,
            }
        } else {
            Dim {
                size: 0,
                sparse: Some((index(&d, 2)?, index(&d, 4)?)),
            }
        });
    }
    if order.len() != dims.len() || dims.len() != rank + blocks.len() {
        return Err(cut());
    }
    // the size of the block along each dimension, 1 where it has none
    let mut block = vec![1usize; rank];
    for (k, &d) in blocks.iter().enumerate() {
        *block.get_mut(d as usize).ok_or_else(cut)? = dims[rank + k].size;
    }
    let mut strides = vec![1usize; rank];
    for d in (1..rank).rev() {
        strides[d - 1] = strides[d] * t.shape[d] as usize;
    }
    let mut out = vec![0f32; count(&t.shape)];
    // walk the levels depth first; `pos` counts the entries of the level above
    let mut stack = vec![(0usize, 0usize, 0usize)];
    while let Some((level, pos, at)) = stack.pop() {
        if level == dims.len() {
            *out.get_mut(at).ok_or_else(cut)? = *v.get(pos).ok_or_else(cut)?;
            continue;
        }
        let d = order[level] as usize;
        let step = if d < rank {
            strides[d] * block[d]
        } else {
            strides[*blocks.get(d - rank).ok_or_else(cut)? as usize]
        };
        match &dims[level].sparse {
            None => {
                let n = dims[level].size;
                stack.extend((0..n).map(|i| (level + 1, pos * n + i, at + i * step)));
            }
            Some((segments, indices)) => {
                let (a, b) = (
                    *segments.get(pos).ok_or_else(cut)?,
                    *segments.get(pos + 1).ok_or_else(cut)?,
                );
                for p in a..b {
                    stack.push((level + 1, p, at + indices.get(p).ok_or_else(cut)? * step));
                }
            }
        }
    }
    Ok(Data::F32(out))
}

/// Constant convolution weights, reordered from `[a, h, w, c]` to `[c, a, h, w]` or `[a, c, h, w]`.
fn channels_first(c: &Const, last_is_out: bool) -> Result<(Vec<i64>, Data)> {
    let (Data::F32(v), &[a, h, w, ch]) = (&c.data, c.shape.as_slice()) else {
        return Err("a convolution's weights are not four-dimensional floats".into());
    };
    let (a, h, w, ch) = (a as usize, h as usize, w as usize, ch as usize);
    let mut out = Vec::with_capacity(v.len());
    let mut take = |i: usize, k: usize| {
        for y in 0..h {
            for x in 0..w {
                out.push(v[((i * h + y) * w + x) * ch + k]);
            }
        }
    };
    if last_is_out {
        (0..ch).for_each(|k| (0..a).for_each(|i| take(i, k)));
        Ok((
            vec![ch as i64, a as i64, h as i64, w as i64],
            Data::F32(out),
        ))
    } else {
        (0..a).for_each(|i| (0..ch).for_each(|k| take(i, k)));
        Ok((
            vec![a as i64, ch as i64, h as i64, w as i64],
            Data::F32(out),
        ))
    }
}

const FIRST: Attr = Attr::Ints(&[0, 3, 1, 2]);
const LAST: Attr = Attr::Ints(&[0, 2, 3, 1]);

fn name(i: i32) -> String {
    format!("t{i}")
}

/// The ONNX model that computes what the TensorFlow Lite model `file` does. Its inputs are named
/// `x0`, `x1`, ... and its outputs `y0`, `y1`, ... in the file's order, with the file's shapes.
pub fn to_onnx(file: &[u8]) -> Result<Vec<u8>> {
    if file.get(4..8) != Some(b"TFL3") {
        return Err("this is not a TensorFlow Lite model".into());
    }
    let model = Table::root(file)?;
    let codes = model.tables(1)?;
    let buffers = model.tables(4)?;
    let sub = *model.tables(2)?.first().ok_or_else(cut)?;
    let mut infos = Vec::new();
    for t in sub.tables(0)? {
        let buf = buffers.get(t.i32(2, 0)? as usize).ok_or_else(cut)?;
        infos.push(Info {
            shape: t.ints(0)?.iter().map(|&d| d as i64).collect(),
            ty: t.u8(1)?,
            data: buf.vec(0, 1)?,
            sparsity: t.table(6)?,
        });
    }
    let info = |i: i32| infos.get(i as usize).ok_or_else(cut);
    let onnx_type = |t: u8| match t {
        0 | FLOAT16 => Ok(F32),
        2 => Ok(I32),
        4 => Ok(I64),
        t => Err(format!("the model has values of type {t}")),
    };

    let mut g = Graph::default();
    let mut consts: HashMap<i32, Const> = HashMap::new();
    for (i, t) in infos.iter().enumerate() {
        if !t.data.is_empty() && t.sparsity.is_none() {
            let c = Const {
                shape: t.shape.clone(),
                data: values(t.ty, t.data)?,
            };
            consts.insert(i as i32, c);
        }
    }
    for (k, &i) in sub.ints(1)?.iter().enumerate() {
        let t = info(i)?;
        g.input(&format!("x{k}"), onnx_type(t.ty)?, &t.shape);
        g.node("Identity", &[&format!("x{k}")], &name(i), &[]);
    }

    let mut written: Vec<i32> = Vec::new();
    for op in sub.tables(3)? {
        let code = codes.get(op.i32(0, 0)? as usize).ok_or_else(cut)?;
        let code = (code.u8(0)? as i32).max(code.i32(3, 0)?);
        let (ins, outs) = (op.ints(1)?, op.ints(2)?);
        let (&x, &y) = (ins.first().ok_or_else(cut)?, outs.first().ok_or_else(cut)?);
        // DEQUANTIZE of half floats and DENSIFY only store weights smaller: done here, once
        if code == 6 || code == 124 {
            let t = info(x)?;
            let c = match (consts.get(&x), t.sparsity) {
                (Some(c), _) => Const {
                    shape: c.shape.clone(),
                    data: c.data.clone(),
                },
                (None, Some(s)) => Const {
                    shape: t.shape.clone(),
                    data: densify(t, s)?,
                },
                _ => return Err("the model converts a computed value".into()),
            };
            consts.insert(y, c);
            continue;
        }
        let opt = op.table(4)?;
        let num = |i: usize, or: i32| opt.map_or(Ok(or), |o| o.i32(i, or));
        let byte = |i: usize| opt.map_or(Ok(0), |o| o.u8(i));
        let list = |k: usize| -> Result<Vec<i64>> {
            match ins.get(k).and_then(|i| consts.get(i)).map(|c| &c.data) {
                Some(Data::I32(v)) => Ok(v.iter().map(|&x| x as i64).collect()),
                _ => Err(format!("operation {code} takes a computed list")),
            }
        };
        let out = name(y);
        let shape = info(y)?.shape.clone();
        // weights keep their name when they are used as they are; the reordered ones get their own
        let plain: &[i32] = match code {
            3 | 4 | 9 => &ins[..1],
            22 | 23 | 34 | 40 | 45 | 82 | 89 => &ins[..1],
            _ => &ins,
        };
        for &i in plain {
            if !written.contains(&i) {
                if let Some(c) = consts.get(&i) {
                    g.constant(&name(i), &c.shape, &c.data);
                    written.push(i);
                }
            }
        }
        // what an operation does to its result before anyone reads it
        let act = match code {
            0 | 18 | 41 | 42 | 9 => byte(0)?,
            2 => byte(1)?,
            3 => byte(3)?,
            4 => byte(4)?,
            17 => byte(5)?,
            _ => 0,
        };
        let raw = if act == 0 { out.clone() } else { g.fresh() };
        let n = |k: usize| name(ins[k]);
        match code {
            0 | 18 | 41 | 42 | 55 => {
                let f = match code {
                    0 => "Add",
                    18 => "Mul",
                    41 => "Sub",
                    42 => "Div",
                    _ => "Max",
                };
                g.node(f, &[&n(0), &n(1)], &raw, &[]);
            }
            2 => {
                let names: Vec<String> = ins.iter().map(|&i| name(i)).collect();
                let names: Vec<&str> = names.iter().map(String::as_str).collect();
                g.node(
                    "Concat",
                    &names,
                    &raw,
                    &[("axis", Attr::Int(num(0, 0)? as i64))],
                );
            }
            3 | 4 => {
                let w = consts
                    .get(&ins[1])
                    .ok_or("a convolution's weights are computed")?;
                let deep = code == 4;
                let (ws, wd) = channels_first(w, deep)?;
                // a depthwise kernel is [1, h, w, channels]: one group per input channel
                let group = if deep {
                    info(x)?.shape.get(3).copied().unwrap_or(1)
                } else {
                    1
                };
                let (dw, dh) = if deep {
                    (num(5, 1)?, num(6, 1)?)
                } else {
                    (num(4, 1)?, num(5, 1)?)
                };
                let (wn, a, b) = (g.fresh(), g.fresh(), g.fresh());
                g.constant(&wn, &ws, &wd);
                g.node("Transpose", &[&n(0)], &a, &[("perm", FIRST)]);
                let mut args = vec![a, wn];
                if let Some(c) = ins.get(2).and_then(|i| consts.get(i)) {
                    let bias = g.fresh();
                    g.constant(&bias, &c.shape, &c.data);
                    args.push(bias);
                }
                let args: Vec<&str> = args.iter().map(String::as_str).collect();
                g.node(
                    "Conv",
                    &args,
                    &b,
                    &[
                        (
                            "auto_pad",
                            Attr::Str(if byte(0)? == 0 { "SAME_UPPER" } else { "VALID" }),
                        ),
                        (
                            "strides",
                            Attr::Ints(&[num(2, 1)? as i64, num(1, 1)? as i64]),
                        ),
                        ("dilations", Attr::Ints(&[dh as i64, dw as i64])),
                        ("group", Attr::Int(group)),
                    ],
                );
                g.node("Transpose", &[&b], &raw, &[("perm", LAST)]);
            }
            17 => {
                let (a, b) = (g.fresh(), g.fresh());
                g.node("Transpose", &[&n(0)], &a, &[("perm", FIRST)]);
                g.node(
                    "MaxPool",
                    &[&a],
                    &b,
                    &[
                        (
                            "auto_pad",
                            Attr::Str(if byte(0)? == 0 { "SAME_UPPER" } else { "VALID" }),
                        ),
                        (
                            "strides",
                            Attr::Ints(&[num(2, 1)? as i64, num(1, 1)? as i64]),
                        ),
                        (
                            "kernel_shape",
                            Attr::Ints(&[num(4, 1)? as i64, num(3, 1)? as i64]),
                        ),
                    ],
                );
                g.node("Transpose", &[&b], &raw, &[("perm", LAST)]);
            }
            5 => {
                let (a, b) = (g.fresh(), g.fresh());
                g.node("Transpose", &[&n(0)], &a, &[("perm", FIRST)]);
                g.node(
                    "DepthToSpace",
                    &[&a],
                    &b,
                    &[("blocksize", Attr::Int(num(0, 1)? as i64))],
                );
                g.node("Transpose", &[&b], &raw, &[("perm", LAST)]);
            }
            23 => {
                let how = match (byte(2)? != 0, byte(3)? != 0) {
                    (true, _) => "align_corners",
                    (_, true) => "half_pixel",
                    _ => "asymmetric",
                };
                let &[bs, h, w, c] = shape.as_slice() else {
                    return Err(cut());
                };
                let (a, b, size) = (g.fresh(), g.fresh(), g.ints(&[bs, c, h, w]));
                g.node("Transpose", &[&n(0)], &a, &[("perm", FIRST)]);
                let attrs = [
                    ("mode", Attr::Str("linear")),
                    ("coordinate_transformation_mode", Attr::Str(how)),
                ];
                g.node("Resize", &[&a, "", "", &size], &b, &attrs);
                g.node("Transpose", &[&b], &raw, &[("perm", LAST)]);
            }
            9 => {
                let w = consts
                    .get(&ins[1])
                    .ok_or("a layer's weights are computed")?;
                let (wn, a, b) = (g.fresh(), g.fresh(), g.fresh());
                g.constant(&wn, &w.shape, &w.data);
                let flat = g.ints(&[-1, w.shape[1]]);
                g.node("Reshape", &[&n(0), &flat], &a, &[]);
                let mut args = vec![a, wn];
                if let Some(c) = ins.get(2).and_then(|i| consts.get(i)) {
                    let bias = g.fresh();
                    g.constant(&bias, &c.shape, &c.data);
                    args.push(bias);
                }
                let args: Vec<&str> = args.iter().map(String::as_str).collect();
                g.node("Gemm", &args, &b, &[("transB", Attr::Int(1))]);
                let back = g.ints(&shape);
                g.node("Reshape", &[&b, &back], &raw, &[]);
            }
            14 => g.node("Sigmoid", &[&n(0)], &raw, &[]),
            19 => g.node("Relu", &[&n(0)], &raw, &[]),
            54 => g.node("PRelu", &[&n(0), &n(1)], &raw, &[]),
            25 => {
                let beta = opt
                    .and_then(|o| o.field(0).ok().flatten())
                    .map_or(Ok([0; 4]), |p| le(file, p))?;
                if f32::from_le_bytes(beta) != 1.0 {
                    return Err("a softmax has a temperature".into());
                }
                g.node("Softmax", &[&n(0)], &raw, &[("axis", Attr::Int(-1))]);
            }
            22 => {
                let to = g.ints(&shape);
                g.node("Reshape", &[&n(0), &to], &raw, &[]);
            }
            34 => {
                let p = list(1)?;
                let ends: Vec<i64> = p
                    .iter()
                    .step_by(2)
                    .chain(p.iter().skip(1).step_by(2))
                    .copied()
                    .collect();
                let pads = g.ints(&ends);
                g.node("Pad", &[&n(0), &pads], &raw, &[]);
            }
            36 => g.node(
                "Gather",
                &[&n(0), &n(1)],
                &raw,
                &[("axis", Attr::Int(num(0, 0)? as i64))],
            ),
            40 | 82 | 89 => {
                let axes = list(1)?;
                let axes = g.ints(&axes);
                let f = match code {
                    40 => "ReduceMean",
                    82 => "ReduceMax",
                    _ => "ReduceMin",
                };
                g.node(
                    f,
                    &[&n(0), &axes],
                    &raw,
                    &[("keepdims", Attr::Int((byte(0)? != 0) as i64))],
                );
            }
            45 => {
                let (mut from, mut to, step) = (list(1)?, list(2)?, list(3)?);
                let (from_mask, to_mask, shrink) = (num(0, 0)?, num(1, 0)?, num(4, 0)?);
                if num(2, 0)? != 0 || num(3, 0)? != 0 || step.iter().any(|&s| s < 1) {
                    return Err("the model slices in a way that is not supported".into());
                }
                for d in 0..from.len() {
                    if from_mask >> d & 1 == 1 {
                        from[d] = 0;
                    }
                    if shrink >> d & 1 == 1 {
                        to[d] = if from[d] == -1 { i64::MAX } else { from[d] + 1 };
                    } else if to_mask >> d & 1 == 1 {
                        to[d] = i64::MAX;
                    }
                }
                let axes: Vec<i64> = (0..from.len() as i64).collect();
                let (a, b, c, d) = (g.ints(&from), g.ints(&to), g.ints(&axes), g.ints(&step));
                let (cut, back) = (g.fresh(), g.ints(&shape));
                g.node("Slice", &[&n(0), &a, &b, &c, &d], &cut, &[]);
                g.node("Reshape", &[&cut, &back], &raw, &[]);
            }
            88 => {
                let axis = num(1, 0)? as i64;
                for (k, &o) in outs.iter().enumerate() {
                    let i = g.fresh();
                    g.constant(&i, &[], &Data::I64(vec![k as i64]));
                    g.node(
                        "Gather",
                        &[&n(0), &i],
                        &name(o),
                        &[("axis", Attr::Int(axis))],
                    );
                }
            }
            c => {
                return Err(format!(
                    "the model uses operation {c}, which Brahma does not translate"
                ))
            }
        }
        match act {
            0 => {}
            1 => g.node("Relu", &[&raw], &out, &[]),
            3 => {
                let (lo, hi) = (g.fresh(), g.fresh());
                g.constant(&lo, &[], &Data::F32(vec![0.0]));
                g.constant(&hi, &[], &Data::F32(vec![6.0]));
                g.node("Clip", &[&raw, &lo, &hi], &out, &[]);
            }
            a => {
                return Err(format!(
                    "the model uses activation {a}, which Brahma does not translate"
                ))
            }
        }
    }
    for (k, &i) in sub.ints(2)?.iter().enumerate() {
        let t = info(i)?;
        g.node("Identity", &[&name(i)], &format!("y{k}"), &[]);
        g.output(&format!("y{k}"), onnx_type(t.ty)?, &t.shape);
    }
    Ok(g.model(18))
}
