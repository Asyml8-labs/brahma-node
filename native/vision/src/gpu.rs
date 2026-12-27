// SPDX-License-Identifier: AGPL-3.0-only
//! A model that starts on the CPU and moves to Apple's GPU once that has proved itself.
//!
//! Core ML compiles a model before its first run, which can take a minute, and how much of the
//! model it then runs well depends on the Mac. So the CPU answers from the start. Meanwhile a
//! thread readies the GPU, gives it a picture the CPU has answered, and compares: the GPU takes
//! over if it says the same and is faster. Elsewhere than on Apple silicon the CPU does it all.
//!
//! The GPU gets the model from `x.apple.onnx` beside `x.onnx`: the same model in operations that
//! Core ML takes (scripts/apple_graphs.py).

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use brahma_onnx::{CoreMl, Options, Session, Tensor};
use serde_json::{json, Value};

use crate::camera::lock;
use crate::scene::ms;
use crate::{said, Result};

pub type Inputs = Vec<(&'static str, Tensor)>;
/// Makes the GPU's session for inputs of these shapes.
type Ready = Box<dyn Fn(&Inputs) -> Result<Session> + Send + Sync>;
/// Whether two answers say the same.
type Same = fn(&[Tensor], &[Tensor]) -> bool;

/// What our picture models call the dimensions of their one input.
pub const PICTURE: &[&[&str]] = &[&["batch_size", "", "height", "width"]];

enum Place {
    /// Only the CPU: there is no GPU for this, or it lost.
    Cpu,
    /// The CPU, until it has run once: a first run is slower than the rest.
    New,
    /// The CPU, while a thread readies the GPU.
    Trying,
    /// The GPU, for inputs of these shapes.
    Gpu(Arc<Session>, Vec<Vec<i64>>),
}

struct State {
    place: Place,
    cpu: Option<Arc<Session>>,
    /// What the last trial found, for `status`.
    cpu_ms: Option<f64>,
    gpu_ms: Option<f64>,
    note: Option<String>,
}

pub struct Net {
    path: PathBuf,
    outputs: &'static [&'static str],
    ready: Option<Arc<Ready>>,
    same: Same,
    state: Arc<Mutex<State>>,
}

fn shapes(inputs: &Inputs) -> Vec<Vec<i64>> {
    inputs.iter().map(|i| i.1.shape().to_vec()).collect()
}

fn answer(s: &Session, inputs: &Inputs, outputs: &[&str]) -> Result<Vec<Tensor>> {
    let inputs: Vec<_> = inputs.iter().map(|(n, t)| (*n, t)).collect();
    s.run(&inputs, outputs).map_err(said)
}

impl Net {
    /// The model in `path`. `dims` names the dimensions of its inputs that vary, in the inputs'
    /// order; `same` says whether two answers agree.
    pub fn open(
        path: &Path,
        outputs: &'static [&'static str],
        dims: &'static [&'static [&'static str]],
        same: Same,
    ) -> Result<Net> {
        let cpu = Session::open(path, &Options::default()).map_err(said)?;
        let ready = (cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && brahma_onnx::has_core_ml())
        .then(|| {
            let path = path.to_owned();
            Box::new(move |inputs: &Inputs| core_ml(&path, dims, inputs)) as Ready
        });
        Ok(Net::new(path, cpu, outputs, ready, same))
    }

    fn new(
        path: &Path,
        cpu: Session,
        outputs: &'static [&'static str],
        ready: Option<Ready>,
        same: Same,
    ) -> Net {
        Net {
            path: path.to_owned(),
            outputs,
            state: Arc::new(Mutex::new(State {
                place: if ready.is_some() {
                    Place::New
                } else {
                    Place::Cpu
                },
                cpu: Some(Arc::new(cpu)),
                cpu_ms: None,
                gpu_ms: None,
                note: None,
            })),
            ready: ready.map(Arc::new),
            same,
        }
    }

    pub fn run(&self, inputs: Inputs) -> Result<Arc<Vec<Tensor>>> {
        let gpu = match &lock(&self.state).place {
            Place::Gpu(s, fit) if *fit == shapes(&inputs) => Some(s.clone()),
            _ => None,
        };
        if let Some(s) = gpu {
            match answer(&s, &inputs, self.outputs) {
                Ok(out) => return Ok(Arc::new(out)),
                Err(e) => {
                    let mut state = lock(&self.state);
                    state.place = Place::Cpu;
                    state.note = Some(format!("the GPU stopped: {e}"));
                }
            }
        }
        let held = lock(&self.state).cpu.clone();
        let cpu = match held {
            Some(s) => s,
            None => {
                // the GPU had taken over; it does not have this shape, or it stopped
                let s = Session::open(&self.path, &Options::default()).map_err(said)?;
                let s = Arc::new(s);
                let mut state = lock(&self.state);
                state.cpu = Some(s.clone());
                if matches!(state.place, Place::Gpu(..)) {
                    state.place = Place::New;
                }
                s
            }
        };
        let t = Instant::now();
        let out = Arc::new(answer(&cpu, &inputs, self.outputs)?);
        self.consider(inputs, &out, ms(t));
        Ok(out)
    }

    /// Starts the GPU's trial on the CPU's second answer.
    fn consider(&self, inputs: Inputs, want: &Arc<Vec<Tensor>>, cpu_ms: f64) {
        let mut state = lock(&self.state);
        let first = state.cpu_ms.is_none();
        state.cpu_ms = Some(cpu_ms);
        let (Place::New, false, Some(ready)) = (&state.place, first, &self.ready) else {
            return;
        };
        state.place = Place::Trying;
        let (ready, want, shared) = (ready.clone(), want.clone(), Arc::downgrade(&self.state));
        let (outputs, same) = (self.outputs, self.same);
        let trial = move || {
            let run = || try_out(&ready, &inputs, outputs, &want, same, cpu_ms);
            // a trial that breaks down must not leave the model "trying" for good
            let tried = catch_unwind(AssertUnwindSafe(run))
                .unwrap_or_else(|_| Err((None, "the GPU's trial broke down".into())));
            // nobody left to tell: the model was let go of meanwhile
            let Some(shared) = shared.upgrade() else {
                return;
            };
            let mut state = lock(&shared);
            match tried {
                Ok((session, gpu_ms)) => {
                    state.gpu_ms = Some(gpu_ms);
                    state.note = None;
                    state.place = Place::Gpu(Arc::new(session), shapes(&inputs));
                    state.cpu = None;
                }
                Err((gpu_ms, why)) => {
                    state.gpu_ms = gpu_ms;
                    state.note = Some(why);
                    state.place = Place::Cpu;
                }
            }
        };
        let name = "camera-gpu".to_string();
        if let Err(e) = std::thread::Builder::new().name(name).spawn(trial) {
            state.note = Some(e.to_string());
            state.place = Place::Cpu;
        }
    }

    /// Where the model runs: "cpu", "gpu", or "trying" while the GPU is on trial.
    pub fn status(&self) -> Value {
        let s = lock(&self.state);
        let on = match s.place {
            Place::Gpu(..) => "gpu",
            Place::Trying => "trying",
            Place::Cpu | Place::New => "cpu",
        };
        json!({"on": on, "cpu_ms": s.cpu_ms, "gpu_ms": s.gpu_ms, "note": s.note})
    }
}

/// The GPU's session and its time for a run, or why it is not to be used.
fn try_out(
    ready: &Ready,
    inputs: &Inputs,
    outputs: &[&str],
    want: &[Tensor],
    same: Same,
    cpu_ms: f64,
) -> std::result::Result<(Session, f64), (Option<f64>, String)> {
    let plain = |e| (None, e);
    let gpu = ready(inputs).map_err(plain)?;
    let got = answer(&gpu, inputs, outputs).map_err(plain)?;
    if !same(want, &got) {
        return Err(plain("the GPU gave another answer than the CPU".into()));
    }
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        answer(&gpu, inputs, outputs).map_err(plain)?;
        best = best.min(ms(t));
    }
    if best < cpu_ms {
        Ok((gpu, best))
    } else {
        Err((
            Some(best),
            format!("the GPU took {best} ms and the CPU {cpu_ms} ms"),
        ))
    }
}

/// The file with the model as Core ML takes it; the model's own if that is written so already.
fn apple(path: &Path) -> PathBuf {
    let ours = path.with_extension("apple.onnx");
    if ours.is_file() {
        ours
    } else {
        path.to_owned()
    }
}

fn core_ml(path: &Path, names: &[&[&str]], inputs: &Inputs) -> Result<Session> {
    let mut dims: Vec<(&str, i64)> = Vec::new();
    for ((_, t), names) in inputs.iter().zip(names) {
        for (name, size) in names.iter().zip(t.shape()) {
            if !name.is_empty() && !dims.iter().any(|d| d.0 == *name) {
                dims.push((name, *size));
            }
        }
    }
    let path = apple(path);
    let bytes = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let cache = cache(&path, bytes.len(), &dims)?;
    let c = CoreMl {
        dims: &dims,
        cache: &cache,
    };
    Session::on_core_ml(&path, &Options::default(), &c).map_err(|e| {
        // what a broken attempt left there would break the next one
        let _ = std::fs::remove_dir_all(&cache);
        said(e)
    })
}

/// The folder for a compiled model: one for each model file, sizes and library version. Of the
/// others of this model it keeps the two newest, and none of another file or library.
fn cache(path: &Path, bytes: u64, dims: &[(&str, i64)]) -> Result<PathBuf> {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let (version, _) = brahma_onnx::version().map_err(said)?;
    let kind = format!("{stem}_{bytes}_{version}_");
    let sizes: Vec<String> = dims.iter().map(|d| d.1.to_string()).collect();
    let name = format!("{kind}{}", sizes.join("x"));
    let all = path.with_file_name("core-ml");
    let mut kept = Vec::new();
    for old in std::fs::read_dir(&all).into_iter().flatten().flatten() {
        let is = old.file_name().to_string_lossy().into_owned();
        if is.starts_with(&kind) && is != name {
            kept.push((old.metadata().and_then(|m| m.modified()).ok(), old.path()));
        } else if is.starts_with(&format!("{stem}_")) && is != name {
            let _ = std::fs::remove_dir_all(old.path());
        }
    }
    kept.sort();
    for (_, old) in kept.iter().rev().skip(2) {
        let _ = std::fs::remove_dir_all(old);
    }
    let dir = all.join(name);
    std::fs::create_dir_all(&dir).map_err(said)?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::{Data, Graph, F32};

    fn have() -> bool {
        match brahma_onnx::version() {
            Ok(_) => true,
            Err(e) if std::env::var_os("BRAHMA_ONNXRUNTIME").is_some_and(|v| !v.is_empty()) => {
                panic!("{e}")
            }
            Err(e) => {
                eprintln!("skipped: {e}");
                false
            }
        }
    }

    fn open(model: &[u8]) -> Session {
        Session::from_bytes(model, &Options { threads: 1 }).unwrap()
    }

    fn all_same(a: &[Tensor], b: &[Tensor]) -> bool {
        a.iter()
            .zip(b)
            .all(|(a, b)| a.shape() == b.shape() && a.data::<f32>() == b.data::<f32>())
    }

    /// y = x * by, after so much work of no use.
    fn model(work: usize, by: f32) -> Vec<u8> {
        let mut g = Graph::default();
        g.input("x", F32, &[256, 256]);
        g.constant("by", &[], &Data::F32(vec![by]));
        g.constant("none", &[], &Data::F32(vec![0.0]));
        g.node("Mul", &["x", "none"], "w0", &[]);
        for i in 0..work {
            let (from, to) = (format!("w{i}"), format!("w{}", i + 1));
            g.node("MatMul", &[&from, "x"], &to, &[]);
        }
        g.node("Mul", &["x", "by"], "m", &[]);
        g.node("Add", &["m", &format!("w{work}")], "y", &[]);
        g.output("y", F32, &[256, 256]);
        g.model(17)
    }

    /// Where a model ends up, and what it answers there, when the GPU is `other`.
    fn trial(cpu: Vec<u8>, other: Result<Vec<u8>>) -> (Value, f32) {
        let ready: Ready = Box::new(move |_| other.clone().map(|m| open(&m)));
        let net = Net::new(Path::new(""), open(&cpu), &["y"], Some(ready), all_same);
        let x = || {
            let x = Tensor::new(&[256, 256], vec![0.5f32; 256 * 256]).unwrap();
            vec![("x", x)]
        };
        net.run(x()).unwrap();
        assert_eq!(net.status()["on"], "cpu");
        net.run(x()).unwrap();
        for _ in 0..1000 {
            if net.status()["on"] != "trying" {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let y = net.run(x()).unwrap()[0].data::<f32>().unwrap()[0];
        (net.status(), y)
    }

    #[test]
    fn the_gpu_takes_over_only_when_it_is_right_and_faster() {
        if !have() {
            return;
        }
        let (won, y) = trial(model(60, 2.0), Ok(model(0, 2.0)));
        assert_eq!((&won["on"], y), (&json!("gpu"), 1.0), "{won}");
        assert!(won["gpu_ms"].as_f64() < won["cpu_ms"].as_f64());

        let (slow, y) = trial(model(0, 2.0), Ok(model(60, 2.0)));
        assert_eq!((&slow["on"], y), (&json!("cpu"), 1.0), "{slow}");
        assert!(slow["note"].as_str().unwrap().contains("ms"));

        let (wrong, y) = trial(model(60, 2.0), Ok(model(0, 3.0)));
        assert_eq!((&wrong["on"], y), (&json!("cpu"), 1.0), "{wrong}");
        assert!(wrong["note"].as_str().unwrap().contains("another answer"));

        let (none, _) = trial(model(0, 2.0), Err("no GPU".into()));
        assert_eq!(
            (&none["on"], &none["note"]),
            (&json!("cpu"), &json!("no GPU"))
        );

        // not a model at all: opening it panics
        let (broke, y) = trial(model(0, 2.0), Ok(b"no model".to_vec()));
        assert_eq!((&broke["on"], y), (&json!("cpu"), 1.0), "{broke}");
        assert!(broke["note"].as_str().unwrap().contains("broke down"));
    }
}
