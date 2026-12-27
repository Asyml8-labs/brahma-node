// SPDX-License-Identifier: AGPL-3.0-only
//! Makes one file with a model from its folder and prints where the time went (developer tool):
//!   make vega|flux DIR OUT.ppm STEPS SEED PROMPT WIDTH HEIGHT [REDRAW.ppm STRENGTH]
//!   make wan DIR OUT.ppm STEPS SEED PROMPT WIDTH HEIGHT FRAMES     (the frames below each other)
//!   make ace DIR OUT.f32 STEPS SEED PROMPT SECONDS LYRICS          (left then right, 48 kHz)
//!   make convert SOURCE DIR     (FLUX)   or   make convert DIR     (the video model, in place)
//! MAKE_DEVICE (ggml-cpu, auto, metal, ..), MAKE_THREADS, MAKE_RUNS (one after another, the seed one
//! higher each time) and MAKE_PROFILE=1: one more run that times every operation, which slows it.
use std::io::Write as _;
use std::{env, fs, path::Path, time::Instant};

use brahma_generate::ace::{Ace, MusicJob};
use brahma_generate::flux::{self, Flux};
use brahma_generate::vega::Vega;
use brahma_generate::wan::{self, VideoJob, Wan};
use brahma_generate::{Image, ImageJob, Run};
use brahma_ggml_sys::backend::{find, Device};

fn read_ppm(path: &str) -> Image {
    let b = fs::read(path).unwrap();
    let head: Vec<_> = b.splitn(4, |c| *c == b'\n').collect();
    let size = String::from_utf8_lossy(head[1]).to_string();
    let (w, h) = size.split_once(' ').unwrap();
    Image {
        width: w.parse().unwrap(),
        height: h.parse().unwrap(),
        rgb: head[3].to_vec(),
    }
}

fn ppm(frames: &[Image]) -> Vec<u8> {
    let f = &frames[0];
    let mut out = format!("P6\n{} {}\n255\n", f.width, f.height * frames.len()).into_bytes();
    frames.iter().for_each(|f| out.extend(&f.rgb));
    out
}

fn main() {
    let a: Vec<String> = env::args().skip(1).collect();
    let var = |k: &str, d: &str| env::var(k).unwrap_or_else(|_| d.into());
    let threads: usize = var("MAKE_THREADS", "4").parse().unwrap();
    let dir = Path::new(&a[1]);
    let mut t = Instant::now();
    if a[0] == "convert" {
        match a.get(2) {
            Some(to) => flux::convert(dir, Path::new(to), threads, &|s| println!("{s}")),
            None => wan::convert(dir, threads),
        }
        .unwrap();
        return println!("convert {:.1}", t.elapsed().as_secs_f64());
    }
    let dev = Device::open(find(&var("MAKE_DEVICE", "ggml-cpu")).unwrap()).unwrap();
    dev.set_threads(threads);
    let out = a[2].clone();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let (steps, seed, prompt) = (n(3), n(4) as u32, a[5].clone());
    let image = |seed| ImageJob {
        prompt: prompt.clone(),
        width: n(6),
        height: n(7),
        steps,
        seed,
        redraw: a.get(8).map(|p| (read_ppm(p), a[9].parse().unwrap())),
    };
    type Once<'a> = Box<dyn Fn(u32, &mut Run) -> Vec<u8> + 'a>;
    let once: Once = match a[0].as_str() {
        "flux" => {
            let m = Flux::load(&dev, dir, threads).unwrap();
            Box::new(move |seed, run| ppm(&[m.image(&dev, &image(seed), run).unwrap()]))
        }
        "vega" => {
            let m = Vega::load(&dev, dir, threads).unwrap();
            Box::new(move |seed, run| ppm(&[m.image(&dev, &image(seed), run).unwrap()]))
        }
        "wan" => {
            let m = Wan::load(&dev, dir, threads).unwrap();
            Box::new(move |seed, run| {
                let job = VideoJob {
                    prompt: prompt.clone(),
                    width: n(6),
                    height: n(7),
                    frames: n(8),
                    steps,
                    seed,
                };
                ppm(&m.video(&dev, &job, run).unwrap())
            })
        }
        _ => {
            let m = Ace::load(&dev, dir, threads).unwrap();
            Box::new(move |seed, run| {
                let job = MusicJob {
                    prompt: prompt.clone(),
                    lyrics: a[7].clone(),
                    seconds: a[6].parse().unwrap(),
                    steps,
                    seed,
                };
                let s = m.music(&dev, &job, run).unwrap().channels.concat();
                s.iter().flat_map(|v| v.to_le_bytes()).collect()
            })
        }
    };
    println!("load {:.2}", t.elapsed().as_secs_f64());
    let mut make = |seed, profile: bool| {
        let last = std::cell::Cell::new(Instant::now());
        let step = |_: usize, _: usize| {
            print!(
                " {:.3}",
                last.replace(Instant::now()).elapsed().as_secs_f64()
            );
            let _ = std::io::stdout().flush();
        };
        let mut run = Run {
            on_step: Some(&step),
            profile: profile.then(Vec::new),
            ..Run::default()
        };
        print!("steps");
        t = Instant::now();
        let made = once(seed, &mut run);
        println!("\ntotal {:.2} {:.2?}", t.elapsed().as_secs_f64(), run.times);
        for (part, p) in run.profile.iter().flatten() {
            println!("{part}\n{}", p.table());
        }
        made
    };
    let runs: u32 = var("MAKE_RUNS", "1").parse().unwrap();
    let mut made = vec![];
    for i in 0..runs {
        made = make(seed + i, false);
    }
    if env::var_os("MAKE_PROFILE").is_some() {
        made = make(seed + runs.saturating_sub(1), true);
    }
    fs::write(&out, made).unwrap();
}
