// SPDX-License-Identifier: AGPL-3.0-only
//! Runs a small model (tests/data/make.py) on the real library. Without one installed the tests
//! say so and pass, unless BRAHMA_ONNXRUNTIME is set, which asks for them.

use brahma_onnx::{CoreMl, Options, Session, Tensor, Type};

const STEP: &[u8] = include_bytes!("data/step.onnx");

fn ready() -> bool {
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

#[test]
fn a_cache_goes_from_run_to_run() {
    if !ready() {
        return;
    }
    let s = Session::from_bytes(STEP, &Options { threads: 1 }).unwrap();
    assert_eq!(s.inputs()[0].name, "past");
    assert_eq!(s.inputs()[0].shape, [1, -1, 2]);
    assert_eq!(s.inputs()[2].ty, Type::Bool);
    assert_eq!(s.outputs().len(), 5);

    let mut past = Tensor::new(&[1, 0, 2], Vec::<f32>::new()).unwrap();
    let off = Tensor::scalar(false).unwrap();
    for n in 1..=3i64 {
        let row = Tensor::new(&[1, 1, 2], vec![n as f32, 0.5]).unwrap();
        let mut out = s
            .run(
                &[("past", &past), ("row", &row), ("flip", &off)],
                &["total", "present"],
            )
            .unwrap();
        past = out.pop().unwrap();
        assert_eq!(past.shape(), [1, n, 2]);
        let want = (1..=n).map(|i| i as f32 + 0.5).sum::<f32>();
        assert_eq!(out[0].data::<f32>().unwrap(), [want]);
    }
    assert_eq!(past.data::<f32>().unwrap(), [1.0, 0.5, 2.0, 0.5, 3.0, 0.5]);
}

#[test]
fn every_type_reads_back_from_threads() {
    if !ready() {
        return;
    }
    let s = Session::from_bytes(STEP, &Options::default()).unwrap();
    std::thread::scope(|t| {
        for k in 1..=4 {
            let s = &s;
            t.spawn(move || {
                let past = Tensor::new(&[1, 1, 2], vec![k as f32, 0.0]).unwrap();
                let row = Tensor::new(&[1, 1, 2], vec![1.0f32, 1.0]).unwrap();
                let on = Tensor::scalar(true).unwrap();
                let out = s
                    .run(&[("past", &past), ("row", &row), ("flip", &on)], &[])
                    .unwrap();
                let v = -(k as f32) - 2.0;
                assert_eq!(out[1].data::<f32>().unwrap(), [v]);
                assert_eq!(out[2].data::<half::f16>().unwrap()[0].to_f32(), v);
                assert_eq!(out[3].data::<i64>().unwrap(), [v as i64]);
                assert_eq!(out[4].data::<bool>().unwrap(), [false]);
                assert!(out[4].data::<f32>().is_err());
            });
        }
    });
}

#[test]
fn mistakes_are_errors() {
    if !ready() {
        return;
    }
    assert!(Tensor::new(&[2, 2], vec![1f32]).is_err());
    assert!(Tensor::new(&[-1], vec![1f32]).is_err());
    assert!(Session::from_bytes(b"not a model", &Options::default()).is_err());
    let e = Session::open("no/such/model.onnx".as_ref(), &Options::default())
        .err()
        .unwrap();
    assert!(e.to_string().contains("no/such/model.onnx"), "{e}");
    let s = Session::from_bytes(STEP, &Options::default()).unwrap();
    let row = Tensor::new(&[1, 1, 2], vec![0f32; 2]).unwrap();
    assert!(s.run(&[("row", &row)], &["total"]).is_err());
    assert!(s.run(&[("row", &row)], &["nothing"]).is_err());
}

/// Off a Mac the library says that it has no Core ML; on one the answers are the CPU's.
#[test]
fn core_ml_is_there_or_says_so() {
    if !ready() {
        return;
    }
    let cache = std::env::temp_dir().join(format!("brahma-core-ml-{}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    let core_ml = CoreMl {
        dims: &[("n", 1)],
        cache: &cache,
    };
    let model = cache.join("step.onnx");
    std::fs::write(&model, STEP).unwrap();
    let s = Session::on_core_ml(&model, &Options { threads: 1 }, &core_ml);
    if brahma_onnx::has_core_ml() {
        let past = Tensor::new(&[1, 1, 2], vec![1.0f32, 2.0]).unwrap();
        let row = Tensor::new(&[1, 1, 2], vec![3.0f32, 0.5]).unwrap();
        let off = Tensor::scalar(false).unwrap();
        let inputs = [("past", &past), ("row", &row), ("flip", &off)];
        let out = s.unwrap().run(&inputs, &["total"]).unwrap();
        assert_eq!(out[0].data::<f32>().unwrap(), [6.5]);
    } else {
        let why = s.err().unwrap().to_string();
        assert!(why.contains("CoreML"), "{why}");
    }
    let _ = std::fs::remove_dir_all(&cache);
}

#[test]
fn a_model_opens_without_an_optimizer() {
    if !ready() {
        return;
    }
    let model = std::env::temp_dir().join(format!("brahma-without-{}.onnx", std::process::id()));
    std::fs::write(&model, STEP).unwrap();
    let s = Session::open_without(
        &model,
        &Options { threads: 1 },
        c"SimplifiedLayerNormFusion",
    );
    let _ = std::fs::remove_file(&model);
    let past = Tensor::new(&[1, 1, 2], vec![1.0f32, 2.0]).unwrap();
    let row = Tensor::new(&[1, 1, 2], vec![3.0f32, 0.5]).unwrap();
    let off = Tensor::scalar(false).unwrap();
    let inputs = [("past", &past), ("row", &row), ("flip", &off)];
    let out = s.unwrap().run(&inputs, &["total"]).unwrap();
    assert_eq!(out[0].data::<f32>().unwrap(), [6.5]);
}
