// SPDX-License-Identifier: AGPL-3.0-only
//! ACE-Step 1.5 XL turbo: music from a description and, if wanted, lyrics. A transformer over 25
//! latents a second, Qwen3 for the words, and an autoencoder that makes 1,920 stereo samples of one
//! latent.
use std::path::Path;

use brahma_engine::tokenizer::Tokenizer;
use brahma_ggml_sys::backend::{Device, T};
use brahma_ggml_sys::graph::{Profile, Tensors};
use brahma_ggml_sys::{ggml_type, GGML_TYPE_F16, GGML_TYPE_F32};

use crate::nn::{sinusoid, Build};
use crate::rng::Rng;
use crate::weights::{load, usual, Entry, Files, Put};
use crate::{err, finite, read_json, Result, Run};

const LATENT: usize = 64;
const RATE: usize = 25;
/// Latents the transformer takes together.
const PATCH: usize = 2;
const TEXT_TOKENS: usize = 256;
const LYRIC_TOKENS: usize = 2048;
/// How far a layer with a window looks, either way.
const WINDOW: usize = 128;
/// The voice to imitate is 30 s of silence: none.
const TIMBRE: usize = 30 * RATE;
const ROPE: f32 = 1e6;
const EPS: f32 = 1e-6;
/// The peak of every piece, -1 dBFS.
const PEAK: f32 = 0.891_250_9;

/// One piece of music to make.
pub struct MusicJob {
    pub prompt: String,
    pub lyrics: String,
    pub seconds: f32,
    pub steps: usize,
    pub seed: u32,
}

/// Sound: one row of samples a channel, within ±1.
pub struct Sound {
    pub rate: usize,
    pub channels: Vec<Vec<f32>>,
}

pub struct Ace {
    words: Words,
    flow: Flow,
    vae: SoundVae,
}

/// Attention with rotary places `at`, or over `from` without; k and v may have fewer heads than q.
fn attn(b: &Build, name: &str, x: T, from: T, at: Option<T>, mask: Option<T>) -> T {
    let d = b.weight(&format!("{name}.norm_q.weight")).dim(0);
    let split = |k: &str, x: T| {
        let y = b.linear(&format!("{name}.to_{k}"), x);
        let y = b.reshape(y, [d, y.dim(0) / d, y.dim(1), 1]);
        let y = match (k, at) {
            ("v", _) => y,
            (_, None) => b.rms(&format!("{name}.norm_{k}"), y, EPS),
            (_, Some(at)) => b.rope(b.rms(&format!("{name}.norm_{k}"), y, EPS), at, ROPE, true),
        };
        b.permute(y, [0, 2, 1, 3])
    };
    let y = b.attention(split("q", x), split("k", from), split("v", from), mask);
    b.linear(&format!("{name}.to_out.0"), y)
}

fn mlp(b: &Build, name: &str, x: T) -> T {
    let gate = b.silu(b.linear(&format!("{name}.gate_proj"), x));
    let y = b.mul(gate, b.linear(&format!("{name}.up_proj"), x));
    b.linear(&format!("{name}.down_proj"), y)
}

/// The layers of an encoder and its last norm; layer i looks where `mask(i)` lets it.
fn encoder(b: &Build, name: &str, mut x: T, at: T, mask: impl Fn(usize) -> Option<T>) -> T {
    for i in 0.. {
        let n = format!("{name}layers.{i}");
        if !b.has(&format!("{n}.input_layernorm.weight")) {
            break;
        }
        let h = b.rms(&format!("{n}.input_layernorm"), x, EPS);
        x = b.add(
            x,
            attn(b, &format!("{n}.self_attn"), h, h, Some(at), mask(i)),
        );
        let h = b.rms(&format!("{n}.post_attention_layernorm"), x, EPS);
        x = b.add(x, mlp(b, &format!("{n}.mlp"), h));
    }
    b.rms(&format!("{name}norm"), x, EPS)
}

fn places(b: &mut Build, n: usize) -> T {
    b.input_i32(&(0..n as i32).collect::<Vec<_>>())
}

/// A mask that lets token i look at token j where `sees(i, j)`.
fn mask(b: &mut Build, n: usize, sees: impl Fn(usize, usize) -> bool) -> T {
    let look = |i| {
        if sees(i / n, i % n) {
            0.0
        } else {
            f32::NEG_INFINITY
        }
    };
    let m: Vec<f32> = (0..n * n).map(look).collect();
    let m = b.input(&m, [n as i64, n as i64, 1, 1]);
    b.cast(m, GGML_TYPE_F16)
}

/// Every other layer, from the first, looks no farther than the window; nothing to hide in a piece
/// shorter than that.
fn window(b: &mut Build, n: usize) -> impl Fn(usize) -> Option<T> {
    let m = (n > WINDOW + 1).then(|| mask(b, n, |i, j| i.abs_diff(j) <= WINDOW));
    move |i| m.filter(|_| i % 2 == 0)
}

/// Qwen3 and the encoders that turn its words into what the transformer reads.
pub struct Words {
    tok: Tokenizer,
    end: i32,
    w: Tensors,
    /// what the timbre encoder makes of silence
    timbre: Vec<f32>,
    /// the autoencoder's latents of silence
    silence: Vec<f32>,
}

impl Words {
    pub fn load(dev: &Device, dir: &Path, ty: ggml_type, threads: usize) -> Result<Words> {
        let (cond, text) = (dir.join("condition_encoder"), dir.join("text_encoder"));
        let tok = std::fs::read_to_string(dir.join("tokenizer/tokenizer.json"))?;
        let tok = Tokenizer::from_json(&tok)?;
        let end = tok
            .token_id("<|endoftext|>")
            .ok_or_else(|| err("ACE-Step: no end token"))?;
        let put = |name: &str, e: &Entry| Some(Put::new(name, usual(e, ty, ty)));
        let cond = Files::open_dir(&cond)?;
        let silence = cond.f32("silence_latent")?;
        // the timbre never changes, so its encoder runs once and goes
        let w = load(dev, &cond, threads, |name, e| {
            name.starts_with("timbre_encoder.").then(|| put(name, e))?
        })?;
        let timbre = timbre(dev, &w, &silence[..TIMBRE * LATENT])?;
        drop(w);
        let w = load(
            dev,
            &cond.with(Files::open_dir(&text)?),
            threads,
            |name, e| {
                if name.starts_with("timbre_encoder.")
                    || name == "silence_latent"
                    || name == "null_condition_emb"
                {
                    return None;
                }
                let mut p = put(name, e)?;
                // Qwen3's names for what the other encoders have too
                for (a, b) in [
                    ("q_proj", "to_q"),
                    ("k_proj", "to_k"),
                    ("v_proj", "to_v"),
                    ("o_proj", "to_out.0"),
                    ("q_norm", "norm_q"),
                    ("k_norm", "norm_k"),
                ] {
                    p.name = p
                        .name
                        .replace(&format!(".self_attn.{a}."), &format!(".self_attn.{b}."));
                }
                Some(p)
            },
        )?;
        Ok(Words {
            tok,
            end: end as i32,
            w,
            timbre,
            silence,
        })
    }

    /// At most `max` ids, the end token last.
    fn tokens(&self, text: &str, max: usize) -> Vec<i32> {
        let mut ids: Vec<i32> = self
            .tok
            .encode(text, true)
            .iter()
            .map(|&i| i as i32)
            .collect();
        if ids.len() > max {
            ids.truncate(max - 1);
            ids.push(self.end);
        }
        ids
    }

    /// What the transformer reads, 2,048 numbers a token: the lyrics, the voice, the description.
    pub fn encode(
        &self,
        dev: &Device,
        prompt: &str,
        lyrics: &str,
        seconds: f32,
    ) -> Result<Vec<f32>> {
        let prompt = format!(
            "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n\
             # Caption\n{prompt}\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n\
             - duration: {} seconds\n<|endoftext|>\n",
            seconds as usize
        );
        let lyrics = format!("# Languages\nen\n\n# Lyric\n{lyrics}<|endoftext|>");
        let text = self.tokens(&prompt, TEXT_TOKENS);
        let lyrics = self.tokens(&lyrics, LYRIC_TOKENS);
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let ids = b.input_i32(&text);
        let at = places(&mut b, text.len());
        let before = mask(&mut b, text.len(), |i, j| j <= i);
        let x = b.get_rows(b.weight("embed_tokens.weight"), ids);
        let text = encoder(&b, "", x, at, |_| Some(before));
        let text = b.linear("text_projector", text);

        let ids = b.input_i32(&lyrics);
        let at = places(&mut b, lyrics.len());
        let near = window(&mut b, lyrics.len());
        let x = b.get_rows(b.weight("embed_tokens.weight"), ids);
        let x = b.linear("lyric_encoder.embed_tokens", x);
        let lyrics = encoder(&b, "lyric_encoder.", x, at, near);

        let timbre = b.input(&self.timbre, [self.timbre.len() as i64, 1, 1, 1]);
        let all = b.concat(b.concat(lyrics, timbre, 1), text, 1);
        b.output(all);
        Ok(b.g.run(None).map_err(err)?.remove(0))
    }
}

fn timbre(dev: &Device, w: &Tensors, latents: &[f32]) -> Result<Vec<f32>> {
    let n = latents.len() / LATENT;
    let mut b = Build {
        g: dev.net().map_err(err)?,
        w,
    };
    let x = b.input(latents, [LATENT as i64, n as i64, 1, 1]);
    let at = places(&mut b, n);
    let near = window(&mut b, n);
    let x = b.linear("timbre_encoder.embed_tokens", x);
    let x = encoder(&b, "timbre_encoder.", x, at, near);
    let first = b.cont(b.slice(x, 1, 0, 1));
    b.output(first);
    Ok(b.g.run(None).map_err(err)?.remove(0))
}

/// The transformer.
pub struct Flow {
    w: Tensors,
}

/// Rows of `cols` numbers as columns.
fn transpose(x: &mut Vec<f32>, cols: usize) {
    let rows = x.len() / cols;
    *x = (0..x.len())
        .map(|i| x[i % rows * cols + i / rows])
        .collect();
}

impl Flow {
    pub fn load(dev: &Device, dir: &Path, ty: ggml_type, threads: usize) -> Result<Flow> {
        let w = load(dev, &Files::open_dir(dir)?, threads, |name, e| {
            let mut p = Put::new(name, usual(e, ty, ty));
            // both convolutions step as far as they are wide: matrices over a patch
            if name == "proj_in_conv.weight" {
                p.shape = Some(vec![e.shape[0], e.shape[1] * e.shape[2]]);
            } else if name == "proj_out_conv.weight" {
                let patch = e.shape[1] * e.shape[2];
                p.shape = Some(vec![patch, e.shape[0]]);
                p.edit = Some(Box::new(move |x| {
                    transpose(x, patch);
                    Ok(())
                }));
            } else if name.ends_with("scale_shift_table") {
                p.ty = GGML_TYPE_F32;
            }
            Some(p)
        })?;
        Ok(Flow { w })
    }

    /// The direction from music to noise at time `t` (1 noise, 0 music) for latents `x`, 64 numbers
    /// each, beside the latents of silence.
    pub fn run(
        &self,
        dev: &Device,
        x: &[f32],
        silence: &[f32],
        t: f32,
        words: &[f32],
        profile: Option<&mut Profile>,
    ) -> Result<Vec<f32>> {
        let len = x.len() / LATENT;
        let n = len.div_ceil(PATCH);
        // a token is `PATCH` moments of three things: silence, "make this" and the latents
        let mut tokens = Vec::with_capacity(n * 3 * LATENT * PATCH);
        for i in 0..n {
            for ch in 0..3 * LATENT {
                tokens.extend((i * PATCH..(i + 1) * PATCH).map(|at| match ch / LATENT {
                    _ if at >= len => 0.0,
                    0 => silence[at % (silence.len() / LATENT) * LATENT + ch],
                    1 => 1.0,
                    _ => x[at * LATENT + ch % LATENT],
                }));
            }
        }
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let x = b.input(&tokens, [(3 * LATENT * PATCH) as i64, n as i64, 1, 1]);
        let width = b.weight("condition_embedder.weight").dim(0);
        let words = b.input(words, [width, words.len() as i64 / width, 1, 1]);
        let words = b.linear("condition_embedder", words);
        let at = places(&mut b, n);
        let near = window(&mut b, n);
        // the second clock tells how far a step jumps, which this model leaves at 0
        let mut clock = |name: &str, t: f32| {
            let t = b.input(&sinusoid(&[t * 1000.0], 256), [256, 1, 1, 1]);
            let t = b.linear(
                &format!("{name}.linear_2"),
                b.silu(b.linear(&format!("{name}.linear_1"), t)),
            );
            (t, b.linear(&format!("{name}.time_proj"), b.silu(t)))
        };
        let (now, jump) = (clock("time_embed", t), clock("time_embed_r", 0.0));
        let time = b.add(now.0, jump.0);
        let d = time.dim(0);
        let mods = b.reshape(b.add(now.1, jump.1), [d, 6, 1, 1]);
        // the norm of x, moved by columns `i` (shift) and `i + 1` (scale)
        let moved = |b: &Build, name: &str, x: T, m: T, i: i64| {
            let x = b.rms(name, x, EPS);
            b.add(
                b.add(x, b.mul(x, b.slice(m, 1, i + 1, 1))),
                b.slice(m, 1, i, 1),
            )
        };
        let mut x = b.linear("proj_in_conv", x);
        for i in 0.. {
            let l = format!("layers.{i}");
            let Some(table) = b.w.get(&format!("{l}.scale_shift_table")) else {
                break;
            };
            let m = b.add(mods, b.reshape(table, [d, 6, 1, 1]));
            let h = moved(&b, &format!("{l}.self_attn_norm"), x, m, 0);
            let y = attn(&b, &format!("{l}.self_attn"), h, h, Some(at), near(i));
            x = b.add(x, b.mul(y, b.slice(m, 1, 2, 1)));
            let h = b.rms(&format!("{l}.cross_attn_norm"), x, EPS);
            x = b.add(
                x,
                attn(&b, &format!("{l}.cross_attn"), h, words, None, None),
            );
            let h = moved(&b, &format!("{l}.mlp_norm"), x, m, 3);
            let y = mlp(&b, &format!("{l}.mlp"), h);
            x = b.add(x, b.mul(y, b.slice(m, 1, 5, 1)));
        }
        let table = b.reshape(b.weight("scale_shift_table"), [d, 2, 1, 1]);
        let x = moved(&b, "norm_out", x, b.add(table, time), 0);
        let y = b.mul_mat(b.weight("proj_out_conv.weight"), x);
        let y = b.reshape(y, [PATCH as i64, LATENT as i64, n as i64, 1]);
        let bias = b.reshape(b.weight("proj_out_conv.bias"), [1, LATENT as i64, 1, 1]);
        let y = b.add(y, bias);
        // one row of 64 a moment again
        let y = b.cont(b.permute(y, [1, 0, 2, 3]));
        b.output(y);
        let mut y = b.g.run(profile).map_err(err)?.remove(0);
        y.truncate(len * LATENT);
        Ok(y)
    }
}

/// The autoencoder's decoder.
pub struct SoundVae {
    w: Tensors,
    /// how much longer each block makes the sound
    grows: Vec<usize>,
    pub rate: usize,
}

/// Latents decoded at once, and how many more on either side their sound depends on.
const TILE: usize = 64;
const AROUND: usize = 10;

impl SoundVae {
    pub fn load(dev: &Device, dir: &Path, threads: usize) -> Result<SoundVae> {
        let c = read_json(&dir.join("config.json"))?;
        let grows: Option<Vec<usize>> = c["downsampling_ratios"].as_array().and_then(|v| {
            v.iter()
                .rev()
                .map(|x| x.as_u64().map(|x| x as usize))
                .collect()
        });
        let files = Files::open_dir(dir)?;
        let f = &files;
        let w = load(dev, f, threads, |name, e| {
            if name.starts_with("encoder.") || name.ends_with(".weight_g") {
                return None;
            }
            let mut p = Put::new(name, GGML_TYPE_F32);
            if let Some(n) = name.strip_suffix(".weight_v") {
                p.name = format!("{n}.weight");
                let up = n.ends_with(".conv_t1");
                let (first, rest) = (e.shape[0], e.shape[1] * e.shape[2]);
                if up {
                    p.shape = Some(vec![rest, first]);
                }
                let n = n.to_string();
                p.edit = Some(Box::new(move |x| {
                    // the kernel is stored as a length and a direction
                    let g = f.f32(&format!("{n}.weight_g"))?;
                    for (row, g) in x.chunks_exact_mut(rest).zip(g) {
                        let k = g / row.iter().map(|v| v * v).sum::<f32>().sqrt();
                        row.iter_mut().for_each(|v| *v *= k);
                    }
                    if up {
                        transpose(x, rest);
                    }
                    Ok(())
                }));
            } else if !name.ends_with(".bias") {
                p.shape = Some(vec![e.shape[1]]);
                // the snakes' numbers are stored as logarithms, and β is divided by
                let over = name.ends_with(".beta");
                p.edit = Some(Box::new(move |x| {
                    x.iter_mut().for_each(|v| {
                        *v = if over {
                            1.0 / (v.exp() + 1e-9)
                        } else {
                            v.exp()
                        }
                    });
                    Ok(())
                }));
            }
            Some(p)
        })?;
        Ok(SoundVae {
            w,
            grows: grows.ok_or_else(|| err("ACE-Step's VAE config: no downsampling_ratios"))?,
            rate: c["sampling_rate"].as_u64().unwrap_or(48_000) as usize,
        })
    }

    /// The sound of `x`, 64 numbers a latent: one row of samples a channel.
    pub fn decode(&self, dev: &Device, x: &[f32], run: &mut Run) -> Result<Vec<Vec<f32>>> {
        let len = x.len() / LATENT;
        let hop: usize = self.grows.iter().product();
        let mut out: Vec<Vec<f32>> = Vec::new();
        for start in (0..len).step_by(TILE) {
            run.check()?;
            let (from, end) = (start.saturating_sub(AROUND), (start + TILE).min(len));
            let to = (end + AROUND).min(len);
            let y = run.time("decode", |p| {
                self.piece(dev, &x[from * LATENT..to * LATENT], p)
            })?;
            let rows = y.chunks_exact((to - from) * hop);
            out.resize(rows.len(), Vec::new());
            for (out, y) in out.iter_mut().zip(rows) {
                out.extend_from_slice(&y[(start - from) * hop..(end - from) * hop]);
            }
        }
        Ok(out)
    }

    fn piece(&self, dev: &Device, x: &[f32], profile: Option<&mut Profile>) -> Result<Vec<f32>> {
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let x = b.input(x, [LATENT as i64, (x.len() / LATENT) as i64, 1, 1]);
        let turned = |b: &Build, x: T| b.cont(b.permute(x, [1, 0, 2, 3]));
        let conv = |b: &Build, name: &str, x: T, dilation: i32| {
            let k = b.weight(&format!("{name}.weight"));
            let y = b.conv_1d(k, x, 1, (k.dim(0) as i32 - 1) / 2 * dilation, dilation);
            match b.w.get(&format!("{name}.bias")) {
                Some(w) => b.add(y, b.reshape(w, [1, w.dim(0), 1, 1])),
                None => y,
            }
        };
        let snake = |b: &Build, name: &str, x: T| {
            let w = |k: &str| b.weight(&format!("{name}.{k}"));
            b.snake(x, w("alpha"), w("beta"))
        };
        let x = turned(&b, x);
        let mut x = conv(&b, "decoder.conv1", x, 1);
        for (i, &grow) in self.grows.iter().enumerate() {
            let n = format!("decoder.block.{i}");
            x = snake(&b, &format!("{n}.snake1"), x);
            x = self.longer(&b, &format!("{n}.conv_t1"), turned(&b, x), grow as i64);
            for (unit, dilation) in [(1, 1), (2, 3), (3, 9)] {
                let u = format!("{n}.res_unit{unit}");
                let y = conv(
                    &b,
                    &format!("{u}.conv1"),
                    snake(&b, &format!("{u}.snake1"), x),
                    dilation,
                );
                let y = conv(
                    &b,
                    &format!("{u}.conv2"),
                    snake(&b, &format!("{u}.snake2"), y),
                    1,
                );
                x = b.add(x, y);
            }
        }
        let y = conv(&b, "decoder.conv2", snake(&b, "decoder.snake1", x), 1);
        b.output(y);
        Ok(b.g.run(profile).map_err(err)?.remove(0))
    }

    /// The transposed convolution of x [c, len] to [len·by, out]. Its kernel is twice as long as its
    /// step, so every moment gives the first half of one piece and the second half of the next.
    fn longer(&self, b: &Build, name: &str, x: T, by: i64) -> T {
        let len = x.dim(1);
        let y = b.mul_mat(b.weight(&format!("{name}.weight")), x);
        let outs = y.dim(0) / (2 * by);
        let y = b.reshape(y, [2 * by, outs, len, 1]);
        let half = |i: i64| {
            let y = b.cont(b.permute(b.slice(y, 0, i * by, by), [0, 2, 1, 3]));
            b.reshape(y, [by * len, outs, 1, 1])
        };
        let (first, second) = (half(0), half(1));
        let none = b.scale(b.cont(b.slice(first, 0, 0, by)), 0.0);
        let y = b.add(b.concat(first, none, 0), b.concat(none, second, 0));
        let y = b.cont(b.slice(y, 0, (by + 1) / 2, by * len));
        let bias = b.weight(&format!("{name}.bias"));
        b.add(y, b.reshape(bias, [1, outs, 1, 1]))
    }
}

/// The times of `steps` steps from 1 (noise) towards 0 and the 0, most of them near the noise.
fn schedule(steps: usize) -> Vec<f32> {
    let t = (0..=steps).map(|i| 1.0 - i as f32 / steps as f32);
    t.map(|t| 3.0 * t / (1.0 + 2.0 * t)).collect()
}

/// Err for samples that hardly move around an offset. Music lies around 0; a model whose sums went
/// wrong somewhere gives finite numbers too, and they make a file with nothing to hear.
fn moving(x: &[f32]) -> Result<()> {
    let mean = x.iter().map(|v| *v as f64).sum::<f64>() / x.len() as f64;
    let spread = x.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / x.len() as f64;
    if mean.abs() > spread.sqrt() {
        return Err(err("the music came out as a constant, with no sound in it"));
    }
    Ok(())
}

impl Ace {
    pub fn load(dev: &Device, dir: &Path, threads: usize) -> Result<Ace> {
        Ok(Ace {
            words: Words::load(dev, dir, GGML_TYPE_F16, threads)?,
            flow: Flow::load(dev, &dir.join("transformer"), GGML_TYPE_F16, threads)?,
            vae: SoundVae::load(dev, &dir.join("vae"), threads)?,
        })
    }

    pub fn music(&self, dev: &Device, job: &MusicJob, run: &mut Run) -> Result<Sound> {
        run.check()?;
        let words = run.time("text", |_| {
            self.words
                .encode(dev, &job.prompt, &job.lyrics, job.seconds)
        })?;
        let len = (job.seconds * RATE as f32).ceil() as usize;
        let mut x = Rng::new(job.seed).randn(len * LATENT);
        let times = schedule(job.steps);
        for (i, t) in times.windows(2).enumerate() {
            run.check()?;
            let v = run.time("denoise", |p| {
                self.flow.run(dev, &x, &self.words.silence, t[0], &words, p)
            })?;
            for (x, v) in x.iter_mut().zip(v) {
                *x += (t[1] - t[0]) * v;
            }
            finite("the music", &x)?;
            run.stepped(i + 1, job.steps)?;
        }
        let mut channels = self.vae.decode(dev, &x, run)?;
        let mut peak = 1e-6f32;
        for c in &channels {
            finite("the music", c)?;
            moving(c)?;
            peak = c.iter().fold(peak, |p, v| p.max(v.abs()));
        }
        channels
            .iter_mut()
            .flatten()
            .for_each(|v| *v *= PEAK / peak);
        Ok(Sound {
            rate: self.vae.rate,
            channels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_schedule_is_ace_steps() {
        let t = schedule(8);
        assert_eq!((t.len(), t[0], t[8]), (9, 1.0, 0.0));
        // 3t / (1 + 2t) at 7/8 and 1/8
        assert!((t[1] - 0.954_545_5).abs() < 1e-6 && (t[7] - 0.3).abs() < 1e-6);
    }

    #[test]
    fn a_constant_signal_is_no_music() {
        let wave = |offset: f32, loud: f32| -> Vec<f32> {
            let wave = |i: i32| offset + loud * (i as f32 * 0.05).sin();
            (0..48_000).map(wave).collect()
        };
        assert!(moving(&wave(0.0, 0.1)).is_ok());
        assert!(moving(&wave(0.001, 0.01)).is_ok());
        assert!(moving(&vec![0.0; 48_000]).is_ok());
        // what a Mac made while its attention gave the heads the wrong keys
        assert!(moving(&wave(0.81, 0.006)).is_err());
        assert!(moving(&wave(-0.36, 0.0)).is_err());
    }

    #[test]
    fn transposed() {
        let mut x: Vec<f32> = (0..6).map(|i| i as f32).collect();
        transpose(&mut x, 3);
        assert_eq!(x, [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }
}
