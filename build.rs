//! Build-time backend selection.
//!
//! Mirrors the C++ project's `MANDEL_BACKENDS`:
//!   * Cargo features `vulkan` and `cuda` request the backends (both default).
//!   * CUDA is dropped with a warning when `nvcc` is not found.
//!   * Vulkan is dropped with a warning when `glslc` is not found.
//!   * The CPU backend is always present.
//!
//! When available, the GLSL compute shaders are compiled to SPIR-V and the
//! CUDA kernels to per-architecture cubins and PTX in `OUT_DIR`; the Rust code
//! embeds them. `CUDAARCHS` selects the CUDA architectures (native when unset).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[&str] = &[
    "compute_common.glsl",
    "compute_iter.comp",
    "compute_buddha.comp",
    "compute_paint.comp",
    "compute_max.comp",
];

fn main() {
    println!("cargo:rustc-check-cfg=cfg(mandel_have_cuda)");
    println!("cargo:rustc-check-cfg=cfg(mandel_have_vulkan)");
    println!("cargo:rerun-if-changed=build.rs");

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let mut enabled = vec!["cpu"];

    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        match build_cuda(&out) {
            Ok(()) => {
                println!("cargo:rustc-cfg=mandel_have_cuda");
                enabled.push("cuda");
            }
            Err(error) => {
                println!("cargo:warning=mandel-rs: CUDA backend disabled: {error}");
            }
        }
    }

    if env::var_os("CARGO_FEATURE_VULKAN").is_some() {
        match build_vulkan(&out) {
            Ok(()) => {
                println!("cargo:rustc-cfg=mandel_have_vulkan");
                enabled.push("vulkan");
            }
            Err(error) => {
                println!("cargo:warning=mandel-rs: Vulkan backend disabled: {error}");
            }
        }
    }

    println!(
        "cargo:warning=mandel-rs: compute backends: {}",
        enabled.join(", ")
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArchKind {
    Real,
    Virtual,
    Both,
}

fn build_cuda(out: &Path) -> Result<(), String> {
    let nvcc = find_program("nvcc").ok_or_else(|| "nvcc not found (set NVCC=...)".to_string())?;

    let version = Command::new(&nvcc)
        .arg("--version")
        .output()
        .map_err(|e| format!("cannot run {}: {e}", nvcc.display()))?;
    if !version.status.success() {
        return Err("nvcc --version failed".to_string());
    }

    let archs = Command::new(&nvcc)
        .arg("--list-gpu-arch")
        .output()
        .map_err(|e| format!("cannot run nvcc --list-gpu-arch: {e}"))?;
    let supported: Vec<u32> = String::from_utf8_lossy(&archs.stdout)
        .split_whitespace()
        .filter_map(|word| word.strip_prefix("compute_"))
        .filter_map(|number| number.parse::<u32>().ok())
        .collect();

    // CUDAARCHS is the standard CMake variable's environment form. A bare
    // architecture means real and virtual code, as CMake documents; -real and
    // -virtual select one kind, +PTX is PyTorch's spelling of "both". With it
    // unset the build targets this machine's cards (native).
    let selection = cuda_arch_selection(&nvcc, &supported)?;

    let source = Path::new("src/cuda/fractal.cu");
    let mut cubins: Vec<(u32, PathBuf)> = Vec::new();
    let mut ptx: Vec<(u32, PathBuf)> = Vec::new();

    for &(arch, kind) in &selection {
        if matches!(kind, ArchKind::Real | ArchKind::Both) {
            let output = out.join(format!("fractal_{arch}.cubin"));
            let status = Command::new(&nvcc)
                .arg("-cubin")
                .arg("-std=c++17")
                .arg("--expt-relaxed-constexpr")
                .arg("--fmad=false")
                .arg(format!("-arch=sm_{arch}"))
                .arg("-o")
                .arg(&output)
                .arg(source)
                .status()
                .map_err(|e| format!("cannot run nvcc: {e}"))?;

            if status.success() {
                cubins.push((arch, output));
            } else {
                println!("cargo:warning=mandel-rs: nvcc could not build sm_{arch}; skipping");
            }
        }

        if matches!(kind, ArchKind::Virtual | ArchKind::Both) {
            let output = out.join(format!("fractal_{arch}.ptx"));
            let status = Command::new(&nvcc)
                .arg("-ptx")
                .arg("-std=c++17")
                .arg("--expt-relaxed-constexpr")
                .arg("--fmad=false")
                .arg(format!("-arch=compute_{arch}"))
                .arg("-o")
                .arg(&output)
                .arg(source)
                .status()
                .map_err(|e| format!("cannot run nvcc: {e}"))?;

            if status.success() {
                // cuModuleLoadData wants a null-terminated PTX string.
                let mut bytes = fs::read(&output)
                    .map_err(|e| format!("cannot read {}: {e}", output.display()))?;
                bytes.push(0);
                fs::write(&output, bytes)
                    .map_err(|e| format!("cannot write {}: {e}", output.display()))?;
                ptx.push((arch, output));
            } else {
                println!(
                    "cargo:warning=mandel-rs: nvcc could not build compute_{arch} PTX; skipping"
                );
            }
        }
    }

    if cubins.is_empty() && ptx.is_empty() {
        return Err("nvcc produced no cubins or PTX".to_string());
    }

    let mut generated =
        String::from("// generated by build.rs\npub const CUDA_IMAGES: &[(u32, &[u8])] = &[\n");
    for (arch, path) in &cubins {
        generated.push_str(&format!(
            "    ({arch}, include_bytes!(\"{}\")),\n",
            path.display()
        ));
    }
    generated.push_str("];\n\npub const CUDA_PTX: &[(u32, &[u8])] = &[\n");
    for (arch, path) in &ptx {
        generated.push_str(&format!(
            "    ({arch}, include_bytes!(\"{}\")),\n",
            path.display()
        ));
    }
    generated.push_str("];\n");
    fs::write(out.join("cuda_images.rs"), generated)
        .map_err(|e| format!("cannot write cuda_images.rs: {e}"))?;

    println!("cargo:rerun-if-changed={}", source.display());
    println!("cargo:rerun-if-env-changed=CUDAARCHS");
    let cubin_list = cubins
        .iter()
        .map(|(arch, _)| format!("sm_{arch}"))
        .collect::<Vec<_>>()
        .join(", ");
    let ptx_list = ptx
        .iter()
        .map(|(arch, _)| format!("compute_{arch}"))
        .collect::<Vec<_>>()
        .join(", ");
    println!(
        "cargo:warning=mandel-rs: CUDA cubins: {}; PTX: {}",
        if cubin_list.is_empty() {
            "none"
        } else {
            cubin_list.as_str()
        },
        if ptx_list.is_empty() {
            "none"
        } else {
            ptx_list.as_str()
        }
    );
    Ok(())
}

fn cuda_arch_selection(nvcc: &Path, supported: &[u32]) -> Result<Vec<(u32, ArchKind)>, String> {
    let value = env::var("CUDAARCHS").unwrap_or_default();
    let value = value.trim();
    let mut chosen: Vec<(u32, ArchKind)> = Vec::new();

    if value.is_empty() || value == "native" {
        for cap in native_capabilities(nvcc)? {
            push_arch(&mut chosen, cap, ArchKind::Both);
        }
    } else if value == "all" || value == "all-major" {
        let mut all = supported.to_vec();
        all.sort_unstable();
        all.dedup();
        let top = *all.last().ok_or_else(|| {
            format!("nvcc --list-gpu-arch returned nothing for CUDAARCHS={value}")
        })?;
        let reals = if value == "all-major" {
            first_per_major(&all)
        } else {
            all.clone()
        };
        for arch in reals {
            push_arch(&mut chosen, arch, ArchKind::Real);
        }
        push_arch(&mut chosen, top, ArchKind::Virtual);
    } else {
        for token in value.split(|c: char| c == ';' || c == ',' || c.is_whitespace()) {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            let (arch, kind) = normalize_arch(token)?;
            if !supported.is_empty() && !supported.contains(&arch) {
                println!(
                    "cargo:warning=mandel-rs: CUDAARCHS: {arch} is not listed by \
                     nvcc --list-gpu-arch; dropping it"
                );
                continue;
            }
            push_arch(&mut chosen, arch, kind);
        }
    }

    if chosen.is_empty() {
        return Err(format!(
            "CUDAARCHS='{value}' selects no usable CUDA architecture"
        ));
    }
    chosen.sort_unstable_by_key(|(arch, _)| *arch);
    Ok(chosen)
}

fn push_arch(chosen: &mut Vec<(u32, ArchKind)>, arch: u32, kind: ArchKind) {
    if let Some(existing) = chosen.iter_mut().find(|entry| entry.0 == arch) {
        if existing.1 != kind {
            existing.1 = ArchKind::Both;
        }
    } else {
        chosen.push((arch, kind));
    }
}

fn normalize_arch(token: &str) -> Result<(u32, ArchKind), String> {
    let mut value = token.trim();
    let lower = value.to_ascii_lowercase();
    let mut kind = ArchKind::Both;
    if lower.ends_with("+ptx") {
        value = &value[..value.len() - 4];
    } else if lower.ends_with("-virtual") {
        kind = ArchKind::Virtual;
        value = &value[..value.len() - 8];
    } else if lower.ends_with("-real") {
        kind = ArchKind::Real;
        value = &value[..value.len() - 5];
    }
    if let Some(stripped) = value
        .strip_prefix("sm_")
        .or_else(|| value.strip_prefix("compute_"))
    {
        value = stripped;
    }
    let number = value.replace('.', "");
    if number.is_empty() || !number.chars().all(|c| c.is_ascii_digit()) {
        return Err(format!("CUDAARCHS: '{token}' is not a CUDA architecture"));
    }
    let arch = number
        .parse::<u32>()
        .map_err(|_| format!("CUDAARCHS: '{token}' is not a CUDA architecture"))?;
    Ok((arch, kind))
}

fn native_capabilities(nvcc: &Path) -> Result<Vec<u32>, String> {
    let mut caps = Vec::new();

    if let Some(dir) = nvcc.parent() {
        let query = dir.join("__nvcc_device_query");
        if query.is_file() {
            if let Ok(output) = Command::new(&query).output() {
                if output.status.success() {
                    caps = parse_capabilities(&String::from_utf8_lossy(&output.stdout));
                }
            }
        }
    }

    if caps.is_empty() {
        if let Ok(output) = Command::new("nvidia-smi")
            .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
            .output()
        {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout).replace('.', "");
                caps = parse_capabilities(&text);
            }
        }
    }

    caps.sort_unstable();
    caps.dedup();
    if caps.is_empty() {
        Err(
            "CUDAARCHS is unset and this machine's GPU could not be queried; \
             set CUDAARCHS (e.g. 89)"
                .to_string(),
        )
    } else {
        Ok(caps)
    }
}

fn parse_capabilities(text: &str) -> Vec<u32> {
    text.split_whitespace()
        .filter(|word| !word.is_empty() && word.chars().all(|c| c.is_ascii_digit()))
        .filter_map(|word| word.parse::<u32>().ok())
        .collect()
}

// all-major: the baseline architecture of each major version (75, 80, 90,
// 100, 110, 120 on CUDA 13.4), as nvcc -arch=all-major picks.
fn first_per_major(archs: &[u32]) -> Vec<u32> {
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for &arch in archs {
        let major = arch / 10;
        if !seen.contains(&major) {
            seen.push(major);
            out.push(arch);
        }
    }
    out
}

fn build_vulkan(out: &Path) -> Result<(), String> {
    let glslc =
        find_program("glslc").ok_or_else(|| "glslc not found (install shaderc)".to_string())?;
    let shader_dir = Path::new("shaders");

    for shader in SHADERS {
        println!(
            "cargo:rerun-if-changed={}",
            shader_dir.join(shader).display()
        );
    }

    let compile = |name: &str, source: &str, defines: &[String]| -> Result<(), String> {
        let mut command = Command::new(&glslc);
        command
            .arg("--target-env=vulkan1.1")
            .arg("-I")
            .arg(shader_dir);
        for define in defines {
            command.arg(format!("-D{define}"));
        }
        command
            .arg("-o")
            .arg(out.join(format!("{name}.spv")))
            .arg(shader_dir.join(source));
        let output = command
            .output()
            .map_err(|e| format!("cannot run glslc: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "glslc failed for {name}: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        Ok(())
    };

    for bits in [32, 64] {
        for (id, name) in [(0, "mandelbrot"), (1, "julia"), (4, "logistic")] {
            compile(
                &format!("iter_{name}_{bits}"),
                "compute_iter.comp",
                &[format!("SET_ID={id}"), format!("REAL_BITS={bits}")],
            )?;
        }
        for (id, name) in [(2, "buddha"), (3, "antibuddha")] {
            compile(
                &format!("buddha_{name}_{bits}"),
                "compute_buddha.comp",
                &[format!("SET_ID={id}"), format!("REAL_BITS={bits}")],
            )?;
        }
        compile(
            &format!("paint_escape_{bits}"),
            "compute_paint.comp",
            &[format!("PAINT_HITS=0"), format!("REAL_BITS={bits}")],
        )?;
        compile(
            &format!("paint_hits_{bits}"),
            "compute_paint.comp",
            &[format!("PAINT_HITS=1"), format!("REAL_BITS={bits}")],
        )?;
        compile(
            &format!("max_{bits}"),
            "compute_max.comp",
            &[format!("REAL_BITS={bits}")],
        )?;
    }

    Ok(())
}

fn find_program(name: &str) -> Option<PathBuf> {
    if let Some(path) = env::var_os(name.to_ascii_uppercase()) {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    let path = env::var_os("PATH")?;
    for dir in env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}
