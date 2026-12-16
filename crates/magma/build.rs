//! Compiles every `shaders/*.comp` to SPIR-V with `glslc` and generates a table of the results.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Of these, the kernels for the IQ4 types need the code book as a constant.
#[allow(dead_code)]
mod grids {
    include!("src/quant/grids.rs");
}

// Matmul workgroup shapes, tuned on an RX 6700 XT (RADV) with `magma bench`. They can be
// overridden at build time for experiments, e.g. `MAGMA_TUNE_DECODE=2,1,8 cargo build`.
// sets * rows * tokens must not exceed the workgroup sizes `MATMUL_LOCAL*`
// (src/backend/vk/device.rs), which must be multiples of `sets`.

/// (rows, tokens, sets of rows) handled by one matmul workgroup when decoding a single token.
const MATMUL_DECODE: (u32, u32, u32) = (2, 1, 4);
/// (rows, tokens, sets of rows) handled by one matmul workgroup when evaluating a batch of
/// tokens.
const MATMUL_BATCH: (u32, u32, u32) = (4, 4, 2);

fn main() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let shader_dir = Path::new("shaders");
    let glslc = env::var_os("GLSLC").unwrap_or_else(|| "glslc".into());
    // On macOS the Metal backend does without it.
    let optional = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos");

    println!("cargo::rerun-if-changed=shaders");
    println!("cargo::rerun-if-changed=src/quant/grids.rs");
    println!("cargo::rerun-if-env-changed=GLSLC");

    let mut names: Vec<String> = fs::read_dir(shader_dir)
        .expect("shaders directory")
        .filter_map(|e| {
            let path = e.expect("directory entry").path();
            (path.extension()? == "comp").then(|| path.file_stem()?.to_str().map(str::to_string))?
        })
        .collect();
    names.sort();

    fs::write(out_dir.join("tables.glsl"), tables()).expect("write the code book");

    // Matmul kernels are built in two shapes, the first also for stacks of experts (see shaders/include/matmul.glsl):
    // (name suffix, rows per workgroup, tokens per workgroup).
    println!("cargo::rerun-if-env-changed=MAGMA_TUNE_DECODE");
    println!("cargo::rerun-if-env-changed=MAGMA_TUNE_BATCH");
    let tune = |var: &str, default: (u32, u32, u32)| -> (u32, u32, u32) {
        env::var(var)
            .ok()
            .and_then(|v| {
                let mut parts = v.split(',').map(|p| p.trim().parse::<u32>().ok());
                Some((parts.next()??, parts.next()??, parts.next().unwrap_or(Some(default.2))?))
            })
            .unwrap_or(default)
    };
    let decode = tune("MAGMA_TUNE_DECODE", MATMUL_DECODE);
    let batch = tune("MAGMA_TUNE_BATCH", MATMUL_BATCH);
    let shapes = [("", decode, None), ("_batch", batch, None), ("_experts", decode, Some("-DEXPERTS"))];
    let mut jobs: Vec<(String, String, Vec<String>)> = Vec::new();
    for name in &names {
        if name.starts_with("matmul_") {
            for (suffix, (rows, toks, sets), more) in shapes {
                let mut defines = vec![format!("-DROWS={rows}"), format!("-DTOKS={toks}"), format!("-DSETS={sets}")];
                defines.extend(more.map(str::to_string));
                jobs.push((name.clone(), format!("{name}{suffix}"), defines));
            }
        } else {
            jobs.push((name.clone(), name.clone(), Vec::new()));
        }
    }

    let mut table = format!(
        "/// (rows, tokens, sets of rows) per workgroup of the decode-shaped matmul kernels.\n\
         pub const MATMUL_DECODE: (u32, u32, u32) = {decode:?};\n\
         /// (rows, tokens, sets of rows) per workgroup of the `_batch` matmul kernels.\n\
         pub const MATMUL_BATCH: (u32, u32, u32) = {batch:?};\n\
         pub static SHADERS: &[(&str, &[u8])] = &[\n"
    );
    for (source, name, defines) in &jobs {
        let src = shader_dir.join(format!("{source}.comp"));
        let dst = out_dir.join(format!("{name}.spv"));
        let result = Command::new(&glslc)
            .args(["--target-env=vulkan1.2", "-O", "-Werror", "-fshader-stage=compute"])
            .args(defines)
            .arg("-I")
            .arg(shader_dir)
            .arg("-I")
            .arg(&out_dir)
            .arg(&src)
            .arg("-o")
            .arg(&dst)
            .output();
        match result {
            Ok(out) if out.status.success() => {}
            Ok(out) => panic!(
                "glslc failed on {}:\n{}",
                src.display(),
                String::from_utf8_lossy(&out.stderr)
            ),
            // Leaves the table empty, which the Vulkan backend reports when it is used.
            Err(e) if optional && e.kind() == std::io::ErrorKind::NotFound && env::var_os("GLSLC").is_none() => break,
            Err(e) => panic!(
                "could not run `{}` ({e}). Install shaderc, enter the dev shell with \
                 `nix develop`, or point the GLSLC environment variable at the compiler.",
                Path::new(&glslc).display()
            ),
        }
        writeln!(
            table,
            "    ({name:?}, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.spv\"))),"
        )
        .unwrap();
    }
    table.push_str("];\n");
    fs::write(out_dir.join("shaders.rs"), table).expect("write shader table");
}

/// The code book of the IQ4 types as a GLSL constant.
fn tables() -> String {
    let values = grids::IQ4_VALUES.map(|v| format!("{v}.0"));
    format!("const float IQ4_VALUES[16] = float[]({});\n", values.join(","))
}
