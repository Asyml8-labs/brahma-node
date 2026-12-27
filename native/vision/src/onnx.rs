// SPDX-License-Identifier: AGPL-3.0-only
//! A small writer for ONNX model files: just what `tflite` needs to hand a translated model to
//! ONNX Runtime from memory.

/// A constant's values.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

/// A node attribute.
pub enum Attr<'a> {
    Int(i64),
    Ints(&'a [i64]),
    Float(f32),
    Str(&'a str),
}

pub const F32: u64 = 1;
pub const I32: u64 = 6;
pub const I64: u64 = 7;

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn int(out: &mut Vec<u8>, field: u64, v: i64) {
    varint(out, field << 3);
    varint(out, v as u64);
}

fn bytes(out: &mut Vec<u8>, field: u64, v: &[u8]) {
    varint(out, field << 3 | 2);
    varint(out, v.len() as u64);
    out.extend_from_slice(v);
}

/// A graph under construction.
#[derive(Default)]
pub struct Graph {
    body: Vec<u8>,
    names: usize,
}

impl Graph {
    /// A name no other value has.
    pub fn fresh(&mut self) -> String {
        self.names += 1;
        format!("_{}", self.names)
    }

    pub fn node(&mut self, op: &str, inputs: &[&str], output: &str, attrs: &[(&str, Attr)]) {
        let mut n = Vec::new();
        for i in inputs {
            bytes(&mut n, 1, i.as_bytes());
        }
        bytes(&mut n, 2, output.as_bytes());
        bytes(&mut n, 4, op.as_bytes());
        for (name, a) in attrs {
            let mut m = Vec::new();
            bytes(&mut m, 1, name.as_bytes());
            let kind = match a {
                Attr::Float(f) => {
                    varint(&mut m, 2 << 3 | 5);
                    m.extend_from_slice(&f.to_le_bytes());
                    1
                }
                Attr::Int(i) => {
                    int(&mut m, 3, *i);
                    2
                }
                Attr::Str(s) => {
                    bytes(&mut m, 4, s.as_bytes());
                    3
                }
                Attr::Ints(v) => {
                    for i in *v {
                        int(&mut m, 8, *i);
                    }
                    7
                }
            };
            int(&mut m, 20, kind);
            bytes(&mut n, 5, &m);
        }
        bytes(&mut self.body, 1, &n);
    }

    pub fn constant(&mut self, name: &str, shape: &[i64], data: &Data) {
        let mut t = Vec::new();
        for d in shape {
            int(&mut t, 1, *d);
        }
        let (ty, raw): (u64, Vec<u8>) = match data {
            Data::F32(v) => (F32, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::I32(v) => (I32, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::I64(v) => (I64, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        };
        int(&mut t, 2, ty as i64);
        bytes(&mut t, 8, name.as_bytes());
        bytes(&mut t, 9, &raw);
        bytes(&mut self.body, 5, &t);
    }

    /// A list of integers as a new constant; the name it got.
    pub fn ints(&mut self, v: &[i64]) -> String {
        let name = self.fresh();
        self.constant(&name, &[v.len() as i64], &Data::I64(v.to_vec()));
        name
    }

    fn port(&mut self, field: u64, name: &str, ty: u64, shape: &[i64]) {
        let mut dims = Vec::new();
        for d in shape {
            let mut m = Vec::new();
            int(&mut m, 1, *d);
            bytes(&mut dims, 1, &m);
        }
        let mut tensor = Vec::new();
        int(&mut tensor, 1, ty as i64);
        bytes(&mut tensor, 2, &dims);
        let mut kind = Vec::new();
        bytes(&mut kind, 1, &tensor);
        let mut p = Vec::new();
        bytes(&mut p, 1, name.as_bytes());
        bytes(&mut p, 2, &kind);
        bytes(&mut self.body, field, &p);
    }

    pub fn input(&mut self, name: &str, ty: u64, shape: &[i64]) {
        self.port(11, name, ty, shape);
    }

    pub fn output(&mut self, name: &str, ty: u64, shape: &[i64]) {
        self.port(12, name, ty, shape);
    }

    /// The finished model file.
    pub fn model(mut self, opset: i64) -> Vec<u8> {
        bytes(&mut self.body, 2, b"brahma");
        let mut set = Vec::new();
        bytes(&mut set, 1, b"");
        int(&mut set, 2, opset);
        let mut m = Vec::new();
        int(&mut m, 1, 8);
        bytes(&mut m, 7, &self.body);
        bytes(&mut m, 8, &set);
        m
    }
}
