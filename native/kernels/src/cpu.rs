// SPDX-License-Identifier: AGPL-3.0-only
//! Runtime CPU feature detection.
//!
//! Kernels are compiled for the baseline target and pick their instructions at run time:
//! `is_aarch64_feature_detected!` / `is_x86_feature_detected!` once per process. Every kernel has a
//! portable generic form, used when a feature is missing and by the tests as the reference.
//!
//! `BRAHMA_NATIVE_DISABLE` (comma-separated: `i8mm,bf16,dotprod,fp16,neon,avx2,fma,f16c`, or `all`) turns
//! features off, to test the slower paths on a machine that has the fast ones.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    /// AArch64 Advanced SIMD (always present on aarch64).
    pub neon: bool,
    /// SDOT/UDOT (FEAT_DotProd).
    pub dotprod: bool,
    /// SMMLA (FEAT_I8MM).
    pub i8mm: bool,
    /// BFDOT/BFMMLA (FEAT_BF16).
    pub bf16: bool,
    /// Half-precision arithmetic (FEAT_FP16). FCVTL widening does not need it.
    pub fp16: bool,
    pub avx2: bool,
    pub fma: bool,
    /// x86 half -> single conversion (VCVTPH2PS), present on every AVX2 CPU in practice.
    pub f16c: bool,
}

/// Whether this CPU runs a build of ggml for the `fast` level (BRAHMA_GGML_CPU, ggml-sys/build.rs): the
/// desktop app ships two brahma-expertds and starts that one where this is true (brahma/controlclient.py).
pub fn fast_ggml() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        base_ggml()
            && has!("avx512f")
            && has!("avx512bw")
            && has!("avx512cd")
            && has!("avx512dq")
            && has!("avx512vl")
            && has!("avx512vnni")
    }
    #[cfg(target_arch = "aarch64")]
    {
        let f = Features::hardware();
        f.dotprod && f.fp16 && f.i8mm && f.bf16
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    false
}

/// The `base` level's: what the x86 app needs at all.
#[cfg(target_arch = "x86_64")]
fn base_ggml() -> bool {
    use std::arch::is_x86_feature_detected as has;
    has!("avx2") && has!("fma") && has!("f16c") && has!("bmi2")
}

impl Features {
    /// No SIMD at all: the generic kernels.
    pub const fn generic() -> Self {
        Features {
            neon: false,
            dotprod: false,
            i8mm: false,
            bf16: false,
            fp16: false,
            avx2: false,
            fma: false,
            f16c: false,
        }
    }

    /// What this CPU has, minus anything `BRAHMA_NATIVE_DISABLE` turns off. Cached.
    pub fn detect() -> Self {
        static F: OnceLock<Features> = OnceLock::new();
        *F.get_or_init(|| {
            let mut f = Self::hardware();
            if let Ok(v) = std::env::var("BRAHMA_NATIVE_DISABLE") {
                f = f.without(&v);
            }
            f
        })
    }

    /// What this CPU has.
    pub fn hardware() -> Self {
        #[allow(unused_mut)]
        let mut f = Self::generic();
        #[cfg(target_arch = "aarch64")]
        {
            f.neon = std::arch::is_aarch64_feature_detected!("neon");
            f.dotprod = f.neon && std::arch::is_aarch64_feature_detected!("dotprod");
            f.i8mm = f.neon && std::arch::is_aarch64_feature_detected!("i8mm");
            f.bf16 = f.neon && std::arch::is_aarch64_feature_detected!("bf16");
            f.fp16 = f.neon && std::arch::is_aarch64_feature_detected!("fp16");
        }
        #[cfg(target_arch = "x86_64")]
        {
            f.avx2 = std::arch::is_x86_feature_detected!("avx2");
            f.fma = std::arch::is_x86_feature_detected!("fma");
            f.f16c = std::arch::is_x86_feature_detected!("f16c");
        }
        f
    }

    /// These features with the comma-separated names in `list` turned off ("all": every one).
    pub fn without(mut self, list: &str) -> Self {
        for name in list.split(',').map(|s| s.trim().to_ascii_lowercase()) {
            match name.as_str() {
                "all" | "generic" => return Self::generic(),
                "neon" => {
                    // everything on aarch64 builds on NEON
                    self.neon = false;
                    self.dotprod = false;
                    self.i8mm = false;
                    self.bf16 = false;
                    self.fp16 = false;
                }
                "dotprod" => self.dotprod = false,
                "i8mm" => self.i8mm = false,
                "bf16" => self.bf16 = false,
                "fp16" => self.fp16 = false,
                "avx2" => self.avx2 = false,
                "fma" => self.fma = false,
                "f16c" => self.f16c = false,
                _ => {}
            }
        }
        self
    }

    pub fn names(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        for (on, n) in [
            (self.neon, "neon"),
            (self.dotprod, "dotprod"),
            (self.i8mm, "i8mm"),
            (self.bf16, "bf16"),
            (self.fp16, "fp16"),
            (self.avx2, "avx2"),
            (self.fma, "fma"),
            (self.f16c, "f16c"),
        ] {
            if on {
                v.push(n);
            }
        }
        v
    }

    /// Which instructions each weight dtype's kernel uses with these features.
    pub fn paths(&self) -> [(&'static str, &'static str); 4] {
        // x86_64: FP32 needs AVX2+FMA; the FP16/BF16 row kernels also widen with F16C
        let x86 = self.avx2 && self.fma && self.f16c;
        [
            (
                "fp32",
                if self.neon {
                    "neon-fma"
                } else if self.avx2 && self.fma {
                    "avx2-fma"
                } else {
                    "generic"
                },
            ),
            (
                "fp16",
                if self.neon {
                    "neon-fcvtl-fma"
                } else if x86 {
                    "avx2-f16c-fma"
                } else {
                    "generic"
                },
            ),
            (
                "bf16",
                if self.neon {
                    "neon-widen-fma" // BFMMLA is the opt-in bf16-mmla form
                } else if x86 {
                    "avx2-widen-fma"
                } else {
                    "generic"
                },
            ),
            (
                "int8",
                if self.i8mm {
                    "neon-smmla"
                } else if self.dotprod {
                    "neon-sdot"
                } else if self.avx2 && self.fma {
                    "avx2-maddubs"
                } else {
                    "generic"
                },
            ),
        ]
    }
}
