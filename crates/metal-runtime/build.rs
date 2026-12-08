//! AOT-compiles all native Metal 4 (`.metal`) compute shaders into a single embedded
//! `cohere_transcribe_metal4.metallib` at build time (`clade:DES-405`).
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{
    env,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn tool_command(env_var: &str, xcrun_tool: &str) -> Command {
    println!("cargo:rerun-if-env-changed={env_var}");
    if let Ok(bin) = env::var(env_var)
        && !bin.trim().is_empty()
    {
        return Command::new(bin.trim());
    }
    let mut cmd = Command::new("xcrun");
    cmd.arg(xcrun_tool);
    cmd
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let shaders_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap_or_default());
    let module_cache_dir = out_dir.join("metal-module-cache");
    let _ = fs::create_dir_all(&module_cache_dir);

    println!("cargo:rerun-if-changed={}", shaders_dir.display());

    let mut shader_files: Vec<PathBuf> = fs::read_dir(&shaders_dir)
        .expect("failed to read crates/metal-runtime/shaders directory")
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension() == Some(OsStr::new("metal")))
        .collect();
    shader_files.sort();

    assert!(
        !shader_files.is_empty(),
        "no .metal shader files found in {}",
        shaders_dir.display()
    );

    let cache_flag = format!("-fmodules-cache-path={}", module_cache_dir.display());
    let metal4_supported = tool_command("COHERE_TRANSCRIBE_METAL_BIN", "metal")
        .args(["-std=metal4.0", &cache_flag, "-x", "metal", "-E", "-"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());

    let std_flag = if metal4_supported {
        "-std=metal4.0"
    } else {
        "-std=metal3.2"
    };

    let mut air_files = Vec::with_capacity(shader_files.len());
    for shader in &shader_files {
        println!("cargo:rerun-if-changed={}", shader.display());
        let stem = shader
            .file_stem()
            .and_then(OsStr::to_str)
            .expect("invalid shader filename");
        let air_path = out_dir.join(format!("{stem}.air"));
        compile_metal_to_air(shader, &shaders_dir, &air_path, std_flag, &cache_flag);
        air_files.push(air_path);
    }

    let metallib_path = out_dir.join("cohere_transcribe_metal4.metallib");
    let status = tool_command("COHERE_TRANSCRIBE_METALLIB_BIN", "metallib")
        .args(&air_files)
        .arg("-o")
        .arg(&metallib_path)
        .status()
        .expect("failed to invoke metallib");
    assert!(
        status.success(),
        "metallib failed while linking {}",
        metallib_path.display()
    );
}

fn compile_metal_to_air(
    shader: &Path,
    include_dir: &Path,
    air_path: &Path,
    std_flag: &str,
    cache_flag: &str,
) {
    let status = tool_command("COHERE_TRANSCRIBE_METAL_BIN", "metal")
        .args([
            std_flag,
            "-O2",
            "-ffast-math",
            cache_flag,
            "-I",
            include_dir.to_str().unwrap_or("."),
            "-c",
        ])
        .arg(shader)
        .arg("-o")
        .arg(air_path)
        .status()
        .expect("failed to invoke metal compiler");
    assert!(
        status.success(),
        "metal ({std_flag}) failed for {}",
        shader.display()
    );
}
