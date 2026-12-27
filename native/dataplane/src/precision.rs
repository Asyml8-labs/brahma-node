// SPDX-License-Identifier: AGPL-3.0-only
//! Expert kernel precision on a node: which precision the hosted set is computed at, decided
//! before the node serves and then kept.
//!
//! Accuracy first. `auto`: the exact kernel (FP32, or FP16 weights in FP32 arithmetic where the
//! native kernels run them: the same numbers from half the RAM) when the hosted set fits the RAM
//! budget at its size, or when there is no budget. Short of RAM: a half-precision kernel (FP16
//! where it is at least as fast as BF16, since FP16 keeps 3 more mantissa bits, else BF16), unless
//! FP32 kernels for part of the set (the rest reloads on a miss) cost no more, which keeps FP32's
//! numbers. INT8 (Q8 blocks, 0.56x the FP16 size) only under `auto-int8`, and only when it is
//! `INT8_GAIN` times faster than that choice. Each option costs its measured row time plus its
//! miss rate times a reload, the miss rate as if every hosted expert were equally likely. When the
//! hosted set does not fit at half precision either: the most exact ggml block format it fits at
//! (Q8_0, then Q6_K, Q5_K, Q4_K; Rust kernels only): a partial cache reloads and re-quantizes on
//! every miss, which costs more than the bits it keeps. When it fits at none, half precision, which
//! stays mapped from the expert files. (A model whose files are stored in ggml blocks always runs at
//! that format: its plan is `Mode::Fixed`.)
//!
//! The precision is chosen before the node serves its first expert call and then kept until it
//! restarts (`locked`): placement that later adds or drops experts only resizes the cache, so a
//! chat never sees its experts' numbers change mid-way.
//!
//! `plan` is a pure function. The node feeds it what only the node knows (the hosted set's RAM in
//! primary-model experts, its local copies included; the kernel costs it measured on this host
//! with its own kernels; whether it has served), through `brahma._native.plan_precision`, and
//! consumes the plan: its own kernels' dtype and cache size, and the precision its `set` tells
//! brahma-expertd to serve at. Kernel costs are measured only when the plan needs them
//! (`Outcome::Need`): timing kernels costs seconds.

use crate::store::Precision;

/// `auto-int8`: INT8 must be this much faster than the accurate choice.
pub const INT8_GAIN: f64 = 1.5;

/// ggml block formats a node may quantize FP16 files to, most exact first. (MXFP4 is only for models
/// stored at it.)
pub const GGML: [Precision; 4] = [
    Precision::Q8_0,
    Precision::Q6K,
    Precision::Q5K,
    Precision::Q4K,
];

/// RAM per expert relative to its FP16 file (kernels.RAM_FACTOR): INT8 is 1 byte and a 4-byte
/// scale per 32 weights, a ggml format its bytes per weight over two.
pub fn ram_factor(p: Precision) -> f64 {
    match p {
        Precision::Fp32 => 2.0,
        Precision::Fp16 | Precision::Bf16 => 1.0,
        Precision::Int8 => 1.125 / 2.0,
        Precision::Q8_0 => 34.0 / 32.0 / 2.0,
        Precision::Q6K => 210.0 / 256.0 / 2.0,
        Precision::Q5K => 176.0 / 256.0 / 2.0,
        Precision::Q4K => 144.0 / 256.0 / 2.0,
        Precision::Mxfp4 => 17.0 / 32.0 / 2.0,
    }
}

/// Columns a ggml format needs whole blocks of: Q8_0 and MXFP4 work in 32s, the K-quants in 256s.
pub fn ggml_block(p: Precision) -> usize {
    match p {
        Precision::Q8_0 | Precision::Mxfp4 => 32,
        _ => 256,
    }
}

/// This expert shape is whole blocks of the ggml format.
pub fn ggml_fits(p: Precision, hidden: usize, ffn: usize) -> bool {
    let b = ggml_block(p);
    hidden % b == 0 && ffn % b == 0
}

/// The upper-case name logs use.
pub fn label(p: Precision) -> String {
    p.name().to_uppercase()
}

/// `--expert-precision`: a fixed precision, or one of the two plans.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Fixed(Precision),
    Auto,
    AutoInt8,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Mode, String> {
        match s {
            "auto" => Ok(Mode::Auto),
            "auto-int8" => Ok(Mode::AutoInt8),
            "fp32" | "fp16" | "bf16" | "int8" | "q8_0" | "q6_k" | "q5_k" | "q4_k" | "mxfp4" => {
                Precision::parse(s).map(Mode::Fixed).map_err(|e| e.0)
            }
            other => Err(format!("unknown expert precision {other:?}")),
        }
    }
}

/// Seconds per one-row call and per reload (a cache miss), measured by the node on this host for
/// one expert of its shape (kernels.precision_costs, bf16_cost, int8_cost).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Costs {
    pub fp32_row: f64,
    pub fp16_row: f64,
    /// a miss at FP32 (the half-precision kernels reload at the same cost)
    pub reload: f64,
    pub bf16_row: f64,
    /// (row, reload); only measured under `auto-int8` with a shape of whole 32-blocks
    pub int8: Option<(f64, f64)>,
}

/// What the plan reads.
#[derive(Clone, Debug)]
pub struct Inputs {
    pub mode: Mode,
    /// the node has served an expert call (or was locked before): keep `current`
    pub locked: bool,
    pub current: Precision,
    /// 0: no budget
    pub budget_mb: f64,
    /// the hosted set's RAM in primary-model experts (its count with one model)
    pub hosted_units: f64,
    /// one primary-model expert's FP16 size
    pub expert_mb: f64,
    /// the exact kernel on this host: FP32, or FP16 where the native kernels compute it in FP32
    pub exact: Precision,
    /// 0 when the shape is unknown
    pub hidden: usize,
    pub ffn: usize,
    /// the Rust kernels are loaded (ggml formats need them)
    pub native: bool,
    pub costs: Option<Costs>,
}

/// The plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub precision: Precision,
    /// from now on the precision is kept
    pub locked: bool,
    /// experts the cache holds at this precision within the budget (None: no budget)
    pub slots: Option<usize>,
    /// why a short-RAM choice was made, one cost line per option (None when no costs were read)
    pub reason: Option<String>,
    /// the hosted set did not fit at half precision: the ggml format chosen and why
    pub ggml: Option<String>,
}

/// What the plan needs before it can decide.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Plan(Plan),
    /// measure these costs and plan again with them: "fp" (FP32 and FP16 rows, reload), "bf16",
    /// "int8"
    Need(Vec<&'static str>),
}

fn slots(budget_mb: f64, expert_mb: f64, p: Precision) -> usize {
    let per = expert_mb * ram_factor(p);
    if per <= 0.0 {
        return usize::MAX;
    }
    ((budget_mb / per) as usize).max(1)
}

fn units(i: &Inputs) -> f64 {
    i.hosted_units.max(1.0)
}

fn fits(i: &Inputs, p: Precision) -> bool {
    units(i) * i.expert_mb * ram_factor(p) <= i.budget_mb
}

fn int8_wanted(i: &Inputs) -> bool {
    i.mode == Mode::AutoInt8 && i.hidden % 32 == 0 && i.ffn % 32 == 0
}

/// The hosted set does not fit at the exact kernel: (choice, reason), or the costs to measure.
fn short_ram(i: &Inputs) -> Result<(Precision, Option<String>), Vec<&'static str>> {
    if i.hidden == 0 || i.ffn == 0 {
        return Ok((Precision::Bf16, None));
    }
    let Some(c) = i.costs.filter(|c| !int8_wanted(i) || c.int8.is_some()) else {
        let mut need = vec!["fp", "bf16"];
        if int8_wanted(i) {
            need.push("int8");
        }
        return Err(need);
    };
    let (half, th) = if c.fp16_row <= c.bf16_row {
        (Precision::Fp16, c.fp16_row)
    } else {
        (Precision::Bf16, c.bf16_row)
    };
    let mut rows = vec![
        (Precision::Fp32, c.fp32_row, c.reload),
        (half, th, c.reload),
    ];
    if int8_wanted(i) {
        let (row, reload) = c.int8.unwrap_or((f64::INFINITY, f64::INFINITY));
        rows.push((Precision::Int8, row, reload));
    }
    let hosted = units(i);
    let mut cost = Vec::new();
    let mut why = Vec::new();
    for (p, row, reload) in rows {
        let miss = (1.0 - slots(i.budget_mb, i.expert_mb, p) as f64 / hosted).max(0.0);
        cost.push((p, row + miss * reload));
        why.push(format!(
            "{} row {:.3} ms + {:.0}% misses x {:.2} ms",
            label(p),
            row * 1e3,
            miss * 100.0,
            reload * 1e3
        ));
    }
    let of = |p: Precision| cost.iter().find(|(q, _)| *q == p).map(|(_, c)| *c);
    let mut pick = if of(Precision::Fp32) <= of(half) {
        Precision::Fp32
    } else {
        half
    };
    if let (Some(c8), Some(cp)) = (of(Precision::Int8), of(pick)) {
        if c8 * INT8_GAIN <= cp {
            pick = Precision::Int8;
        }
    }
    Ok((pick, Some(why.join("; "))))
}

/// `half` (FP16 or BF16) when the whole hosted set fits the budget at it, else the most exact
/// ggml format at which it does: (choice, why it stepped down). A ggml expert is an owned copy in RAM
/// and half precision stays mapped from its file, so a set too big for every format keeps `half` and the
/// system pages it: brahma-expertd holds the whole hosted set, and copies of it would not fit.
fn ggml_if_short(i: &Inputs, half: Precision) -> (Precision, Option<String>) {
    if fits(i, half) || !i.native || i.hidden == 0 || i.ffn == 0 {
        return (half, None);
    }
    let Some(pick) = GGML
        .iter()
        .copied()
        .find(|g| ggml_fits(*g, i.hidden, i.ffn) && fits(i, *g))
    else {
        return (half, None);
    };
    let why = format!(
        "{} experts don't fit {:.0} MB at {}; {} ({:.2} bytes a weight)",
        units(i),
        i.budget_mb,
        label(half),
        label(pick),
        2.0 * ram_factor(pick)
    );
    (pick, Some(why))
}

/// Plan the kernel precision (see the module header).
pub fn plan(i: &Inputs) -> Outcome {
    let locked = i.locked;
    let (mut reason, mut ggml) = (None, None);
    let precision = match i.mode {
        Mode::Fixed(p) => p,
        _ if locked => i.current,
        _ if i.budget_mb <= 0.0 => i.exact,
        _ if fits(i, i.exact) => i.exact,
        _ => match short_ram(i) {
            Err(need) => return Outcome::Need(need),
            Ok((p, why)) => {
                reason = why;
                if matches!(p, Precision::Fp16 | Precision::Bf16) {
                    let (g, why) = ggml_if_short(i, p);
                    ggml = why;
                    g
                } else {
                    p
                }
            }
        },
    };
    let slots = (i.budget_mb > 0.0).then(|| slots(i.budget_mb, i.expert_mb, precision));
    Outcome::Plan(Plan {
        precision,
        locked,
        slots,
        reason,
        ggml,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use Precision::*;

    /// A node of 1024 x 512 experts, 3 MB each at FP16, exact = FP32 (the torch kernels).
    fn node(hosted: f64, budget: f64, mode: Mode) -> Inputs {
        Inputs {
            mode,
            locked: false,
            current: Fp32,
            budget_mb: budget,
            hosted_units: hosted,
            expert_mb: 3.0,
            exact: Fp32,
            hidden: 1024,
            ffn: 512,
            native: false,
            costs: None,
        }
    }

    fn costs(t32: f64, t16: f64, reload: f64, tbf: f64, int8: Option<(f64, f64)>) -> Costs {
        Costs {
            fp32_row: t32,
            fp16_row: t16,
            reload,
            bf16_row: tbf,
            int8,
        }
    }

    fn pick(i: &Inputs) -> Plan {
        match plan(i) {
            Outcome::Plan(p) => p,
            Outcome::Need(n) => panic!("needs {n:?}"),
        }
    }

    #[test]
    fn auto_is_exact_when_the_set_fits_and_half_precision_when_it_does_not() {
        // tests/test_precision_accuracy.py, test_auto_is_fp32_when_the_set_fits_and_...
        let c = costs(0.05e-3, 0.15e-3, 2e-3, 0.08e-3, Some((0.03e-3, 3e-3)));
        let p = pick(&node(10.0, 0.0, Mode::Auto));
        assert_eq!((p.precision, p.slots), (Fp32, None)); // no budget: exact, no cache bound
        let p = pick(&node(100.0, 600.0, Mode::Auto)); // fits at FP32: 100 x 6 MB
        assert_eq!((p.precision, p.slots, p.reason), (Fp32, Some(100), None));
        // fits only at half precision; never INT8 under plain auto
        let i = Inputs {
            costs: Some(c),
            ..node(100.0, 310.0, Mode::Auto)
        };
        assert_eq!(pick(&i).precision, Bf16);
        assert_eq!(pick(&i).slots, Some(103));
        // FP16 where it is as fast as BF16 (3 more mantissa bits)
        let i = Inputs {
            costs: Some(costs(0.05e-3, 0.15e-3, 2e-3, 0.2e-3, None)),
            ..node(100.0, 310.0, Mode::Auto)
        };
        assert_eq!(pick(&i).precision, Fp16);
        // FP32 with a partial cache when that costs no more (keeps FP32's numbers)
        let i = Inputs {
            costs: Some(costs(0.05e-3, 5e-3, 0.05e-3, 5e-3, None)),
            ..node(100.0, 310.0, Mode::Auto)
        };
        let p = pick(&i);
        assert_eq!((p.precision, p.slots), (Fp32, Some(51)));
    }

    #[test]
    fn costs_are_asked_for_only_when_the_set_is_short_of_ram() {
        assert!(matches!(
            plan(&node(100.0, 600.0, Mode::Auto)),
            Outcome::Plan(_)
        ));
        assert_eq!(
            plan(&node(100.0, 310.0, Mode::Auto)),
            Outcome::Need(vec!["fp", "bf16"])
        );
        assert_eq!(
            plan(&node(100.0, 310.0, Mode::AutoInt8)),
            Outcome::Need(vec!["fp", "bf16", "int8"])
        );
        // auto-int8 with the costs but no INT8 cost: still asks for it
        let i = Inputs {
            costs: Some(costs(1.0, 1.0, 1.0, 1.0, None)),
            ..node(100.0, 310.0, Mode::AutoInt8)
        };
        assert_eq!(plan(&i), Outcome::Need(vec!["fp", "bf16", "int8"]));
        // INT8 needs whole 32-blocks: a shape without them never asks
        let i = Inputs {
            hidden: 96,
            ffn: 48,
            ..node(100.0, 310.0, Mode::AutoInt8)
        };
        assert_eq!(plan(&i), Outcome::Need(vec!["fp", "bf16"]));
        // an unknown shape: BF16 without measuring
        let i = Inputs {
            hidden: 0,
            ..node(100.0, 310.0, Mode::Auto)
        };
        assert_eq!(pick(&i).precision, Bf16);
    }

    #[test]
    fn auto_steps_down_to_the_most_exact_ggml_format_that_fits() {
        // 100 experts of 3 MB (FP16): BF16 300 MB, Q8_0 159 MB, Q6_K 123 MB, Q5_K 103 MB, Q4_K 84 MB
        let c = costs(0.05e-3, 0.15e-3, 2e-3, 0.08e-3, None);
        let at = |budget: f64, native: bool| Inputs {
            native,
            costs: Some(c),
            ..node(100.0, budget, Mode::Auto)
        };
        for (budget, want) in [
            (310.0, Bf16),
            (200.0, Q8_0),
            (130.0, Q6K),
            (110.0, Q5K),
            (90.0, Q4K),
            (40.0, Bf16), // fits at none: mapped files, not copies that overrun the RAM
        ] {
            let p = pick(&at(budget, true));
            assert_eq!(p.precision, want, "{budget}");
            assert_eq!(p.ggml.is_some(), want != Bf16, "{budget}");
        }
        assert_eq!(pick(&at(200.0, false)).precision, Bf16); // no Rust kernels: no ggml formats
                                                             // a shape that is not whole 256-blocks only has Q8_0
        let i = Inputs {
            hidden: 96,
            ffn: 160,
            ..at(170.0, true)
        };
        assert_eq!(pick(&i).precision, Q8_0);
        // and when Q8_0 does not fit either, the mapped half precision
        let i = Inputs {
            budget_mb: 90.0,
            ..i
        };
        assert_eq!(pick(&i).precision, Bf16);
        // nor whole 32-blocks: no ggml format at all
        let i = Inputs {
            hidden: 100,
            ffn: 50,
            ..at(90.0, true)
        };
        assert_eq!(pick(&i).precision, Bf16);
    }

    #[test]
    fn int8_only_when_opted_in_and_clearly_faster() {
        let i8 = |row: f64, mode: Mode| Inputs {
            costs: Some(costs(0.05e-3, 0.5e-3, 2e-3, 0.08e-3, Some((row, 3e-3)))),
            ..node(100.0, 310.0, mode)
        };
        assert_eq!(pick(&i8(0.06e-3, Mode::AutoInt8)).precision, Bf16); // 1.33x: not clearly
        assert_eq!(pick(&i8(0.04e-3, Mode::AutoInt8)).precision, Int8); // 2x: clearly faster
        assert_eq!(pick(&i8(0.04e-3, Mode::Auto)).precision, Bf16);
    }

    #[test]
    fn short_ram_precision_follows_measured_costs() {
        // tests/test_components.py, test_short_ram_precision_follows_measured_costs: 768 experts
        let at = |budget: f64, c: Costs, mode: Mode| Inputs {
            costs: Some(c),
            ..node(768.0, budget, mode)
        };
        let slow = Some((f64::INFINITY, 3e-3));
        // Graviton: FP16 rows ~110x slower; 682 of 768 fit at FP32, so 11% misses at 2 ms each
        let p = pick(&at(
            4096.0,
            costs(0.168e-3, 18.4e-3, 2e-3, f64::INFINITY, slow),
            Mode::Auto,
        ));
        assert_eq!(p.precision, Fp32);
        assert!(p.reason.unwrap().contains("FP32 row 0.168 ms"));
        // Apple silicon: FP16 ~3x slower, but the set fits only at FP16 and FP32 would miss half
        let p = pick(&at(
            2400.0,
            costs(0.12e-3, 0.36e-3, 2e-3, f64::INFINITY, slow),
            Mode::Auto,
        ));
        assert_eq!(p.precision, Fp16);
        // Graviton with BF16 instructions: BF16 rows about FP32's speed, and every expert fits
        let g = |int8| costs(0.168e-3, 18.4e-3, 2e-3, 0.15e-3, int8);
        let p = pick(&at(4096.0, g(slow), Mode::Auto));
        assert_eq!(p.precision, Bf16);
        assert!(p.reason.unwrap().contains("BF16 row 0.150 ms"));
        // a native INT8 kernel is never chosen under plain auto, however fast
        assert_eq!(
            pick(&at(4096.0, g(Some((0.05e-3, 3e-3))), Mode::Auto)).precision,
            Bf16
        );
        // under auto-int8 it must beat the accurate choice 1.5x: 0.09 ms vs BF16's 0.15 ms
        let p = pick(&at(4096.0, g(Some((0.09e-3, 3e-3))), Mode::AutoInt8));
        assert_eq!(p.precision, Int8);
        assert!(p.reason.unwrap().contains("INT8 row 0.090 ms"));
        let p = pick(&at(4096.0, g(Some((0.12e-3, 3e-3))), Mode::AutoInt8)); // only 1.25x
        assert_eq!(p.precision, Bf16);
        // ...and it holds more of a set too big for BF16: 1213 slots at 3.0 x 0.5625 MB, BF16 682
        let p = pick(&at(2048.0, g(Some((0.16e-3, 3e-3))), Mode::AutoInt8));
        assert_eq!((p.precision, p.slots), (Int8, Some(1213)));
        // the torch INT8 fallback (no native kernel) is slow: never chosen
        let p = pick(&at(2048.0, g(Some((2.5e-3, 3e-3))), Mode::AutoInt8));
        assert_ne!(p.precision, Int8);
    }

    #[test]
    fn precision_never_changes_once_the_node_has_served() {
        let c = costs(0.05e-3, 0.15e-3, 2e-3, 0.08e-3, None);
        let p = pick(&Inputs {
            costs: Some(c),
            ..node(10.0, 310.0, Mode::Auto)
        });
        assert_eq!(p.precision, Fp32);
        // served, and placement then adds experts that no longer fit: FP32 kept, the cache resized
        let p = pick(&Inputs {
            locked: true,
            current: Fp32,
            costs: Some(c),
            ..node(100.0, 310.0, Mode::Auto)
        });
        assert_eq!((p.precision, p.locked, p.slots), (Fp32, true, Some(51)));
        // a fixed precision is what it says, locked or not
        let p = pick(&Inputs {
            locked: true,
            ..node(100.0, 310.0, Mode::Fixed(Q4K))
        });
        assert_eq!(p.precision, Q4K);
    }

    #[test]
    fn native_fp16_is_the_exact_kernel_when_it_runs() {
        let i = Inputs {
            exact: Fp16,
            ..node(100.0, 310.0, Mode::Auto)
        };
        let p = pick(&i); // 100 x 3 MB at FP16 fits 310 MB
        assert_eq!((p.precision, p.slots), (Fp16, Some(103)));
        assert_eq!(pick(&node(1.0, 0.0, Mode::Auto)).precision, Fp32);
    }

    #[test]
    fn modes_and_ram_factors() {
        assert_eq!(Mode::parse("auto"), Ok(Mode::Auto));
        assert_eq!(Mode::parse("auto-int8"), Ok(Mode::AutoInt8));
        assert_eq!(Mode::parse("q6_k"), Ok(Mode::Fixed(Q6K)));
        assert!(Mode::parse("fp8").is_err());
        // kernels.RAM_FACTOR
        for (p, f) in [
            (Fp32, 2.0),
            (Fp16, 1.0),
            (Bf16, 1.0),
            (Int8, 0.5625),
            (Q8_0, 34.0 / 64.0),
        ] {
            assert!((ram_factor(p) - f).abs() < 1e-12, "{p:?}");
        }
        assert!((ram_factor(Q4K) * 2.0 - 0.5625).abs() < 1e-12);
        let c = Costs {
            fp32_row: 0.05e-3,
            fp16_row: 0.15e-3,
            reload: 2e-3,
            bf16_row: 0.08e-3,
            int8: None,
        };
        let p = pick(&Inputs {
            costs: Some(c),
            ..node(100.0, 310.0, Mode::Auto)
        });
        assert!(p.reason.unwrap().starts_with(
            "FP32 row 0.050 ms + 49% misses x 2.00 ms; BF16 row 0.080 ms + 0% misses"
        ));
    }
}
