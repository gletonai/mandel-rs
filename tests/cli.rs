//! End-to-end tests for the headless renderer.
//!
//! These run the built binary as a child process, so they exercise argument
//! parsing, the render worker path and PPM output without needing a display.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mandel-rs")
}

fn temp_path(name: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("mandel-rs-test-{}-{name}.ppm", std::process::id()));
    path
}

#[test]
fn version_flag_prints_a_version() {
    let output = Command::new(bin())
        .arg("--version")
        .output()
        .expect("failed to run mandel-rs");
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.starts_with("mandel-rs "),
        "unexpected --version output: {stdout:?}"
    );
    assert!(stdout.trim().len() > "mandel-rs ".len());
}

#[test]
fn headless_mandelbrot_is_a_valid_ppm() {
    let path = temp_path("mandelbrot");
    let output = Command::new(bin())
        .args([
            "--render",
            path.to_str().unwrap(),
            "--set",
            "mandelbrot",
            "--width",
            "64",
            "--height",
            "48",
            "--iter",
            "32",
        ])
        .output()
        .expect("failed to run mandel-rs");
    assert!(
        output.status.success(),
        "render failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let data = fs::read(&path).expect("renderer did not create the PPM");
    let _ = fs::remove_file(&path);

    let header = b"P6\n64 48\n255\n";
    assert!(data.starts_with(header));
    assert_eq!(data.len(), header.len() + 64 * 48 * 3);

    let pixels = &data[header.len()..];
    assert!(
        pixels.chunks_exact(3).any(|p| p[1] > 200),
        "expected a bright in-set pixel"
    );
    assert!(
        pixels.chunks_exact(3).any(|p| p[1] < 10),
        "expected a dark escaping pixel"
    );
}

#[test]
fn julia_with_a_parameter_differs_from_c_zero() {
    let render = |name: &str, c0: &str| -> Vec<u8> {
        let path = temp_path(name);
        let output = Command::new(bin())
            .args([
                "--render",
                path.to_str().unwrap(),
                "--set",
                "julia",
                "--c0",
                c0,
                "--width",
                "48",
                "--height",
                "32",
                "--iter",
                "32",
            ])
            .output()
            .expect("failed to run mandel-rs");
        assert!(
            output.status.success(),
            "render failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let data = fs::read(&path).expect("renderer did not create the PPM");
        let _ = fs::remove_file(&path);
        data
    };

    assert_ne!(
        render("julia-zero", "0,0"),
        render("julia-rabbit", "-0.8,0.156"),
        "c0 must affect the Julia render"
    );
}

#[test]
fn unknown_set_exits_with_an_error() {
    let output = Command::new(bin())
        .args(["--render", "/nonexistent/x.ppm", "--set", "not-a-fractal"])
        .output()
        .expect("failed to run mandel-rs");
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("unknown set"),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
