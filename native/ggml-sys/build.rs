// SPDX-License-Identifier: AGPL-3.0-only
//! Builds the vendored ggml (ggml/, MIT) as static libraries.
//!
//! CPU only (the default where no GPU toolchain is found): the core (quantizers, type sizes,
//! backend registry) and the CPU backend (vec_dot kernels), with the `cc` crate. The file list and
//! flags are the ones ggml's CMakeLists.txt uses with GGML_LLAMAFILE on (its FP32 and FP16 matrix
//! kernels run the picture, video and music models on the CPU), GGML_OPENMP and GGML_BACKEND_DL
//! off, so this needs only a C/C++ compiler, not cmake. No OpenMP: Brahma's own pool
//! runs the threads.
//!
//! With GPU backends: ggml's own CMake build (it compiles Metal shaders into the library, Vulkan
//! shaders with glslc, CUDA with nvcc and HIP with hipcc), the same options otherwise. Which backends:
//!
//!   BRAHMA_GGML_GPU=auto (default)   every backend whose toolchain this machine has: Metal on
//!                                     Apple silicon, CUDA where nvcc is found, HIP where ROCm's
//!                                     hipcc is, Vulkan where glslc and the Vulkan loader are
//!   BRAHMA_GGML_GPU=metal,vulkan,..   exactly these (metal, vulkan, cuda, hip); the build fails
//!                                     if one can't be built
//!   BRAHMA_GGML_GPU=none              CPU only
//!
//! BRAHMA_GGML_CPU picks the processors the result runs on:
//!
//!   native (default)   this machine's, which is how install.sh builds on every node. Never for a
//!                      binary that ships: on a CPU without the builder's instructions it is killed
//!   base               the oldest the desktop app supports: AVX2, FMA and F16C (Intel since 2013,
//!                      AMD since 2015), or ARMv8.2 with dotprod (every Apple silicon Mac)
//!   fast               also AVX-512 with VNNI, or i8mm and BF16 (Apple M2 and later). The app ships
//!                      both and starts this one where brahma_kernels::cpu::fast_ggml says so
//!   generic            the target's own baseline (the phone builds)
//!
//! CUDA_ARCHITECTURES / AMDGPU_TARGETS, when set, pick the GPU
//! targets (ggml's defaults otherwise: the building machine's GPUs for HIP, a broad CUDA set).
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const BASE: &[&str] = &[
    "ggml.c",
    "ggml.cpp",
    "ggml-alloc.c",
    "ggml-backend.cpp",
    "ggml-backend-meta.cpp",
    "ggml-backend-dl.cpp",
    "ggml-backend-reg.cpp",
    "ggml-opt.cpp",
    "ggml-threading.cpp",
    "ggml-quants.c",
    "gguf.cpp",
];
const CPU: &[&str] = &[
    "ggml-cpu.c",
    "ggml-cpu.cpp",
    "repack.cpp",
    "hbm.cpp",
    "quants.c",
    "traits.cpp",
    "amx/amx.cpp",
    "amx/mmq.cpp",
    "tiled/tiled.cpp",
    "tiled/tiled-kernel.cpp",
    "llamafile/sgemm.cpp",
    "binary-ops.cpp",
    "unary-ops.cpp",
    "vec.cpp",
    "ops.cpp",
];

const GPUS: &[&str] = &["metal", "vulkan", "cuda", "hip"];

fn main() {
    println!("cargo:rerun-if-changed=ggml");
    for v in [
        "BRAHMA_GGML_CPU",
        "BRAHMA_GGML_GPU",
        "CUDA_PATH",
        "ROCM_PATH",
        "VULKAN_SDK",
        "CUDA_ARCHITECTURES",
        "AMDGPU_TARGETS",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let cpu = Cpu::from_env();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let gpus = choose_gpus(&os, &arch);
    // the backends compiled in, for brahma-engine's device listing and its errors
    println!("cargo:rustc-env=BRAHMA_GGML_GPUS={}", gpus.join(","));
    if gpus.is_empty() {
        build_cpu(cpu, &arch, &os, &out);
    } else {
        build_cmake(&gpus, cpu, &arch, &os, &out);
    }
}

/// The processors to build for (BRAHMA_GGML_CPU, see the crate docs).
#[derive(Clone, Copy, PartialEq)]
enum Cpu {
    Native,
    Base,
    Fast,
    Generic,
}

impl Cpu {
    fn from_env() -> Self {
        match env::var("BRAHMA_GGML_CPU").as_deref() {
            Err(_) | Ok("" | "native") => Cpu::Native,
            Ok("base") => Cpu::Base,
            Ok("fast") => Cpu::Fast,
            Ok("generic") => Cpu::Generic,
            Ok(v) => panic!("BRAHMA_GGML_CPU: {v:?} is not native, base, fast or generic"),
        }
    }

    /// The flags for gcc and clang.
    fn flags(self, arch: &str) -> &'static [&'static str] {
        match (self, arch) {
            (Cpu::Native, "x86_64" | "x86") => &["-march=native"],
            (Cpu::Native, "aarch64") => &["-mcpu=native"],
            (Cpu::Base, "x86_64") => &["-march=x86-64-v3"],
            (Cpu::Fast, "x86_64") => &["-march=x86-64-v4", "-mavx512vnni"],
            (Cpu::Base, "aarch64") => &["-march=armv8.2-a+dotprod+fp16"],
            (Cpu::Fast, "aarch64") => &["-march=armv8.2-a+dotprod+fp16+i8mm+bf16"],
            _ => &[],
        }
    }

    /// The same for ggml's CMake build, which passes its own flags.
    fn cmake(self, arch: &str) -> Vec<String> {
        match (self, arch) {
            (Cpu::Base | Cpu::Fast, "x86_64") => {
                let mut on = vec!["SSE42", "AVX", "AVX2", "BMI2", "FMA", "F16C"];
                if self == Cpu::Fast {
                    on.extend(["AVX512", "AVX512_VNNI"]);
                }
                on.iter().map(|f| format!("-DGGML_{f}=ON")).collect()
            }
            (Cpu::Base | Cpu::Fast, "aarch64") => {
                let march = self.flags(arch)[0].trim_start_matches("-march=");
                vec![format!("-DGGML_CPU_ARM_ARCH={march}")]
            }
            _ => vec![],
        }
    }
}

fn which(tool: &str, extra: &[PathBuf]) -> Option<PathBuf> {
    let path = env::var_os("PATH").unwrap_or_default();
    env::split_paths(&path)
        .chain(extra.iter().cloned())
        .map(|d| d.join(tool))
        .find(|p| p.is_file())
}

fn env_dir(var: &str, default: &str, sub: &str) -> PathBuf {
    PathBuf::from(env::var(var).unwrap_or_else(|_| default.into())).join(sub)
}

/// The GPU backends to build (see the crate docs).
fn choose_gpus(os: &str, arch: &str) -> Vec<&'static str> {
    let want = env::var("BRAHMA_GGML_GPU").unwrap_or_else(|_| "auto".into());
    let want = want.trim().to_ascii_lowercase();
    if want == "none" || want.is_empty() {
        return vec![];
    }
    if want != "auto" {
        let mut v = Vec::new();
        for w in want.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            match GPUS.iter().find(|g| **g == w) {
                Some(g) => v.push(*g),
                None => {
                    panic!("BRAHMA_GGML_GPU: unknown backend {w:?} (one of {GPUS:?}, auto, none)")
                }
            }
        }
        if which("cmake", &[]).is_none() {
            panic!("BRAHMA_GGML_GPU={want} needs cmake on PATH");
        }
        return v;
    }
    if which("cmake", &[]).is_none() {
        println!("cargo:warning=ggml: cmake not found, building the CPU backend only");
        return vec![];
    }
    let mut v = Vec::new();
    if os == "macos" && arch == "aarch64" {
        v.push("metal");
    }
    if os != "macos" {
        if which("nvcc", &[env_dir("CUDA_PATH", "/usr/local/cuda", "bin")]).is_some() {
            v.push("cuda");
        }
        if which("hipcc", &[env_dir("ROCM_PATH", "/opt/rocm", "bin")]).is_some() {
            v.push("hip");
        }
        let sdk = env::var("VULKAN_SDK")
            .ok()
            .map(|d| PathBuf::from(d).join("bin"));
        let glslc = which("glslc", &sdk.into_iter().collect::<Vec<_>>()).is_some();
        let headers = Path::new("/usr/include/vulkan/vulkan.h").is_file()
            || env::var_os("VULKAN_SDK").is_some();
        if glslc && headers {
            v.push("vulkan");
        }
    }
    v
}

/// ggml's CMake build with these GPU backends, every resulting static library linked.
fn build_cmake(gpus: &[&str], cpu: Cpu, arch: &str, os: &str, out: &Path) {
    let build = out.join("ggml-build");
    let on = |b: bool| if b { "ON" } else { "OFF" };
    let has = |g: &str| gpus.contains(&g);
    let mut cfg = Command::new("cmake");
    cfg.arg("-S")
        .arg("ggml")
        .arg("-B")
        .arg(&build)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg("-DCMAKE_POSITION_INDEPENDENT_CODE=ON")
        .arg("-DBUILD_SHARED_LIBS=OFF")
        .arg("-DGGML_BACKEND_DL=OFF")
        .arg("-DGGML_OPENMP=OFF")
        .arg("-DGGML_LLAMAFILE=ON")
        .arg("-DGGML_BLAS=OFF")
        .arg("-DGGML_CCACHE=OFF")
        .arg("-DGGML_BUILD_TESTS=OFF")
        .arg("-DGGML_BUILD_EXAMPLES=OFF")
        .arg("-DGGML_CUDA_NCCL=OFF")
        .arg(format!("-DGGML_NATIVE={}", on(cpu == Cpu::Native)))
        .arg(format!("-DGGML_METAL={}", on(has("metal"))))
        .arg(format!("-DGGML_METAL_EMBED_LIBRARY={}", on(has("metal"))))
        .arg(format!("-DGGML_VULKAN={}", on(has("vulkan"))))
        .arg(format!("-DGGML_CUDA={}", on(has("cuda"))))
        .arg(format!("-DGGML_HIP={}", on(has("hip"))));
    cfg.args(cpu.cmake(arch));
    if let Ok(a) = env::var("CUDA_ARCHITECTURES") {
        cfg.arg(format!("-DCMAKE_CUDA_ARCHITECTURES={a}"));
    }
    if let Ok(a) = env::var("AMDGPU_TARGETS") {
        cfg.arg(format!("-DGPU_TARGETS={a}"));
    }
    if has("hip") {
        // HIP's CMake support wants ROCm's clang as the HIP compiler
        let rocm = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        cfg.arg(format!("-DCMAKE_HIP_COMPILER={rocm}/llvm/bin/clang"))
            .arg(format!("-DCMAKE_PREFIX_PATH={rocm}"));
    }
    if os == "ios" {
        // cross-compiling for the iPhone and iPad app (devices/apple/engine/build_xcframework.sh)
        let target = env::var("TARGET").unwrap_or_default();
        let sim = target.ends_with("-sim");
        let min = env::var("IPHONEOS_DEPLOYMENT_TARGET").unwrap_or_else(|_| "18.0".into());
        cfg.arg("-DCMAKE_SYSTEM_NAME=iOS")
            .arg(format!(
                "-DCMAKE_OSX_SYSROOT={}",
                if sim { "iphonesimulator" } else { "iphoneos" }
            ))
            .arg("-DCMAKE_OSX_ARCHITECTURES=arm64")
            .arg(format!("-DCMAKE_OSX_DEPLOYMENT_TARGET={min}"));
    }
    run(&mut cfg, "cmake configure");
    let jobs = env::var("NUM_JOBS").unwrap_or_else(|_| "4".into());
    run(
        Command::new("cmake")
            .arg("--build")
            .arg(&build)
            .arg("--config")
            .arg("Release")
            .arg("-j")
            .arg(jobs),
        "cmake build",
    );
    // Brahma's own repackers (src/repack.cpp) aren't part of ggml's CMake build
    println!("cargo:rerun-if-changed=src/repack.cpp");
    // in a folder of its own: cc adds its output folder to the link search path, and OUT_DIR may
    // still hold a CPU-only libggml.a from a build without BRAHMA_GGML_GPU
    let rp_out = out.join("brahma-repack");
    fs::create_dir_all(&rp_out).unwrap();
    let mut rp = cc::Build::new();
    rp.out_dir(&rp_out)
        .cpp(true)
        .file("src/repack.cpp")
        .include("ggml/include")
        .include("ggml/src")
        .include("ggml/src/ggml-cpu")
        .define("NDEBUG", None)
        .opt_level(3)
        .warnings(false);
    if rp.get_compiler().is_like_msvc() {
        rp.flag("/std:c++17").flag("/utf-8");
    } else {
        rp.flag_if_supported("-std=gnu++17");
        rp.flags(cpu.flags(arch));
    }
    rp.compile("brahma_repack");
    // registry first, backends, then the CPU backend and the base they all call
    let mut libs = vec!["ggml".to_string()];
    libs.extend(gpus.iter().map(|g| format!("ggml-{g}")));
    libs.push("ggml-cpu".into());
    libs.push("ggml-base".into());
    for l in &libs {
        let f = find_lib(&build, l).unwrap_or_else(|| panic!("ggml build made no {l} library"));
        println!(
            "cargo:rustc-link-search=native={}",
            f.parent().unwrap().display()
        );
        println!("cargo:rustc-link-lib=static={l}");
    }
    let cxx = if os == "macos" || os == "ios" {
        "c++"
    } else if os == "android" {
        "c++_shared" // the NDK's libc++, shipped beside the app's libraries
    } else {
        "stdc++"
    };
    if os != "windows" {
        println!("cargo:rustc-link-lib={cxx}");
    }
    if os == "macos" || os == "ios" {
        // ggml's CMake build turns GGML_ACCELERATE on for Apple, so its CPU code calls vDSP
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
    if has("metal") {
        for f in ["Foundation", "Metal", "MetalKit"] {
            println!("cargo:rustc-link-lib=framework={f}");
        }
        // ggml-metal checks the OS version with @available, which clang compiles into a call to
        // ___isPlatformVersionAtLeast from its runtime library. rustc links with -nodefaultlibs, so
        // without naming that library the Python module fails to load ("symbol not found in flat
        // namespace"), though the build itself succeeds.
        if let Some(dir) = clang_rt_dir() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            let rt = if os == "ios" {
                "clang_rt.ios"
            } else {
                "clang_rt.osx"
            };
            println!("cargo:rustc-link-lib=static={rt}");
        } else {
            println!(
                "cargo:warning=ggml: clang's runtime library not found; Metal may fail to load"
            );
        }
    }
    if has("vulkan") {
        if let Ok(sdk) = env::var("VULKAN_SDK") {
            println!("cargo:rustc-link-search=native={sdk}/lib");
        }
        println!(
            "cargo:rustc-link-lib={}",
            if os == "windows" {
                "vulkan-1"
            } else {
                "vulkan"
            }
        );
    }
    if has("cuda") {
        let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".into());
        for d in ["lib64", "lib", "lib64/stubs", "lib/x64"] {
            println!("cargo:rustc-link-search=native={cuda}/{d}");
        }
        for l in ["cudart", "cublas", "cublasLt", "cuda"] {
            println!("cargo:rustc-link-lib={l}");
        }
    }
    if has("hip") {
        let rocm = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        println!("cargo:rustc-link-search=native={rocm}/lib");
        for l in ["amdhip64", "hipblas", "rocblas"] {
            println!("cargo:rustc-link-lib={l}");
        }
    }
    if os != "windows" && os != "macos" && os != "ios" {
        println!("cargo:rustc-link-lib=m");
        if os != "android" {
            // Android's libc has the threads; it ships no libpthread
            println!("cargo:rustc-link-lib=pthread");
        }
        println!("cargo:rustc-link-lib=dl");
    }
}

fn find_lib(dir: &Path, name: &str) -> Option<PathBuf> {
    let want = [format!("lib{name}.a"), format!("{name}.lib")];
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).ok()?.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p
                .file_name()
                .is_some_and(|f| want.iter().any(|w| f == w.as_str()))
            {
                return Some(p);
            }
        }
    }
    None
}

/// The folder that holds clang's runtime library for Apple targets (libclang_rt.osx.a), from the C
/// compiler that built ggml.
fn clang_rt_dir() -> Option<PathBuf> {
    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    let o = Command::new(cc).arg("--print-resource-dir").output().ok()?;
    if !o.status.success() {
        return None;
    }
    let dir = PathBuf::from(String::from_utf8(o.stdout).ok()?.trim()).join("lib/darwin");
    dir.is_dir().then_some(dir)
}

fn run(c: &mut Command, what: &str) {
    let st = c.status().unwrap_or_else(|e| panic!("{what}: {e}"));
    if !st.success() {
        panic!("{what} failed ({st})");
    }
}

/// The CPU-only build with the `cc` crate.
fn build_cpu(cpu: Cpu, arch: &str, os: &str, out: &Path) {
    let (arch, os) = (arch.to_string(), os.to_string());
    let out = out.to_path_buf();
    // ggml.c includes this header, which ggml's CMake writes from its version and git commit
    let commit = fs::read_to_string("ggml/VENDOR")
        .ok()
        .and_then(|v| {
            v.split_whitespace()
                .skip_while(|w| *w != "commit")
                .nth(1)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "unknown".into());
    fs::write(out.join("ggml-version.h"), format!(
        "#pragma once\n#define GGML_VERSION \"1.2.0\"\n#define GGML_COMMIT \"{commit}\"\n\
         #define GGML_VERSION_MAJOR (1)\n#define GGML_VERSION_MINOR (2)\n#define GGML_VERSION_PATCH (0)\n",
    )).unwrap();

    let src = PathBuf::from("ggml/src");
    let arch_dir = match arch.as_str() {
        "x86_64" | "x86" => Some("x86"),
        "aarch64" | "arm" => Some("arm"),
        _ => None,
    };
    let mut files: Vec<PathBuf> = BASE.iter().map(|f| src.join(f)).collect();
    files.extend(CPU.iter().map(|f| src.join("ggml-cpu").join(f)));
    if let Some(d) = arch_dir {
        files.push(src.join("ggml-cpu/arch").join(d).join("quants.c"));
        files.push(src.join("ggml-cpu/arch").join(d).join("repack.cpp"));
    }

    files.push(PathBuf::from("src/repack.cpp"));
    println!("cargo:rerun-if-changed=src/repack.cpp");

    let (c, cpp): (Vec<_>, Vec<_>) = files
        .into_iter()
        .partition(|f| f.extension().is_some_and(|e| e == "c"));
    let setup = |b: &mut cc::Build, cxx: bool| {
        b.cpp(cxx)
            .include(&out)
            .include("ggml/include")
            .include("ggml/src")
            .include("ggml/src/ggml-cpu")
            .define("GGML_SCHED_MAX_COPIES", "4")
            .define("GGML_USE_CPU", None)
            .define("GGML_USE_LLAMAFILE", None)
            .define("NDEBUG", None)
            .opt_level(3)
            .warnings(false);
        if os != "windows" {
            b.define("_GNU_SOURCE", None).define("_XOPEN_SOURCE", "600");
        }
        if os == "macos" || os == "ios" {
            b.define("_DARWIN_C_SOURCE", None);
        }
        if b.get_compiler().is_like_msvc() {
            // ggml's CMake for MSVC: C11, C++17 (MSVC defaults to C++14) and UTF-8 sources
            b.flag(if cxx { "/std:c++17" } else { "/std:c11" })
                .flag("/utf-8")
                .define("_CRT_SECURE_NO_WARNINGS", None);
            if arch == "x86_64" {
                msvc(b, cpu);
            }
        } else {
            b.flag_if_supported(if cxx { "-std=gnu++17" } else { "-std=gnu11" });
            b.flags(cpu.flags(&arch));
        }
    };
    let mut bc = cc::Build::new();
    setup(&mut bc, false);
    let objs = bc.files(&c).compile_intermediates();
    // one archive for both languages: the C and C++ halves call each other
    let mut bx = cc::Build::new();
    setup(&mut bx, true);
    bx.files(&cpp).objects(&objs).compile("ggml");
    if os == "windows" {
        // ggml-cpu reads the CPU name from the registry (RegOpenKeyExA and friends)
        println!("cargo:rustc-link-lib=advapi32");
    }
    if os != "windows" && os != "macos" && os != "ios" {
        println!("cargo:rustc-link-lib=m");
        if os != "android" {
            // Android's libc has the threads; it ships no libpthread
            println!("cargo:rustc-link-lib=pthread");
        }
    }
}

/// MSVC has no -march, so pick /arch, for this machine's CPU as ggml's FindSIMD.cmake does or for
/// the level asked for, and define the macros MSVC leaves out (it sets __AVX2__ and __AVX512F__,
/// never __BMI2__).
fn msvc(b: &mut cc::Build, cpu: Cpu) {
    let (avx512, avx2, bmi2) = match cpu {
        Cpu::Native => this_machine(),
        Cpu::Base => (false, true, true),
        Cpu::Fast => (true, true, true),
        Cpu::Generic => (false, false, false),
    };
    if avx512 {
        b.flag("/arch:AVX512").define("GGML_AVX512", None);
    } else if avx2 {
        b.flag("/arch:AVX2")
            .define("GGML_AVX2", None)
            .define("GGML_FMA", None)
            .define("GGML_F16C", None);
    }
    if bmi2 {
        b.define("__BMI2__", None).define("GGML_BMI2", None);
    }
}

/// Whether the building CPU has (AVX-512, AVX2 with FMA and F16C, BMI2).
fn this_machine() -> (bool, bool, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        (
            has!("avx512f") && has!("avx512bw") && has!("avx512dq") && has!("avx512vl"),
            has!("avx2") && has!("fma") && has!("f16c"),
            has!("bmi2"),
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    (false, false, false)
}
