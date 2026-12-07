//! mandel-rs: a Rust/GTK4 reimplementation of the `mandel` fractal explorer.
//!
//! Two modes:
//!   * default: open the GTK4 window;
//!   * `--render out.ppm`: render one frame headlessly (no display needed).

mod backend;
#[cfg(mandel_have_cuda)]
mod cuda;
mod fractal;
mod ui;
#[cfg(mandel_have_vulkan)]
mod vulkan;

use backend::ComputeApi;
use fractal::{samples_for, Complex, Job, Precision, SetKind};
use gtk4::gio::prelude::ApplicationExtManual;
use gtk4::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("mandel-rs {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    if args.iter().any(|a| a == "--render") {
        if let Err(error) = headless(&args) {
            eprintln!("mandel-rs: {error}");
            std::process::exit(1);
        }
        return;
    }

    if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
        eprintln!(
            "mandel-rs: no DISPLAY/WAYLAND_DISPLAY; use --render out.ppm for a headless frame"
        );
    }

    let app = gtk4::Application::builder()
        .application_id("org.letonga.mandel-rs")
        .build();
    app.connect_activate(ui::build);
    let _ = app.run();
}

fn headless(args: &[String]) -> Result<(), String> {
    let output = option(args, "--render").ok_or("--render needs an output path")?;

    let set = match option(args, "--set") {
        Some(name) => SetKind::from_name(name).ok_or_else(|| format!("unknown set '{name}'"))?,
        None => SetKind::Mandelbrot,
    };
    let precision = match option(args, "--precision") {
        Some(name) => {
            Precision::from_name(name).ok_or_else(|| format!("unknown precision '{name}'"))?
        }
        None => Precision::Float,
    };

    let width = parse_option(args, "--width")?.unwrap_or(960u32).max(1);
    let height = parse_option(args, "--height")?.unwrap_or(600u32).max(1);
    let max_iter = parse_option(args, "--iter")?.unwrap_or(64u32).max(1);
    let zoom = parse_option(args, "--zoom")?.unwrap_or(5.0f64);
    let c0 = parse_complex(option(args, "--c0"), (0.0, 0.0))?;
    let z0 = parse_complex(option(args, "--z0"), (0.0, 0.0))?;
    let chunks = parse_option::<u32>(args, "--chunks")?
        .unwrap_or(if set.is_hit_based() { 8 } else { 1 })
        .max(1);

    let auto = match option(args, "--backend") {
        None => true,
        Some(name) => name.eq_ignore_ascii_case("auto"),
    };
    let requested = match option(args, "--backend") {
        Some(name) if !name.eq_ignore_ascii_case("auto") => Some(
            ComputeApi::from_name(name)
                .ok_or_else(|| format!("unknown backend '{name}' (cpu, cuda, vulkan, auto)"))?,
        ),
        _ => None,
    };
    let api = requested.unwrap_or_else(|| backend::preferred_api(&backend::probe_backends()));
    let mut backend = match backend::make_backend(api) {
        Ok(backend) => backend,
        Err(error) if auto => {
            eprintln!("mandel-rs: {error}; falling back to CPU");
            backend::make_backend(ComputeApi::Cpu)?
        }
        Err(error) => return Err(error),
    };
    let mut image = Vec::new();
    let started = Instant::now();

    for chunk in 0..chunks {
        let begin = max_iter * chunk / chunks;
        let end = max_iter * (chunk + 1) / chunks;
        image = backend.run(&Job {
            generation: 0,
            set,
            precision,
            z0,
            c0,
            zoom,
            width,
            height,
            begin,
            end,
            samples: samples_for(width, height, end, set == SetKind::AntiBuddhabrot, 1.0),
            seed: (begin as u64)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(0x9e37_79b9),
        })?;
    }

    let elapsed = started.elapsed();

    let file = File::create(output).map_err(|e| format!("cannot create {output}: {e}"))?;
    let mut out = BufWriter::new(file);
    out.write_all(format!("P6\n{width} {height}\n255\n").as_bytes())
        .map_err(|e| e.to_string())?;
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for pixel in image.chunks_exact(4) {
        rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
    }
    out.write_all(&rgb).map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;

    println!(
        "wrote {output} ({width}x{height}, {}, {}, {}, {} chunk(s), {:.0} ms)",
        set.name(),
        precision.name(),
        backend.name(),
        chunks,
        elapsed.as_secs_f64() * 1000.0
    );
    Ok(())
}

fn option<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    if let Some(index) = args.iter().position(|arg| arg == name) {
        return args.get(index + 1).map(String::as_str);
    }
    // Also accept --name=value.
    let prefix = format!("{name}=");
    args.iter().find_map(|arg| arg.strip_prefix(&prefix))
}

fn parse_option<T: std::str::FromStr>(args: &[String], name: &str) -> Result<Option<T>, String> {
    match option(args, name) {
        Some(raw) => raw
            .parse::<T>()
            .map(Some)
            .map_err(|_| format!("invalid value for {name}: '{raw}'")),
        None => Ok(None),
    }
}

fn parse_complex(raw: Option<&str>, default: Complex) -> Result<Complex, String> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let (re, im) = raw
        .split_once(',')
        .or_else(|| raw.split_once('+'))
        .ok_or_else(|| format!("expected 're,im', got '{raw}'"))?;
    let re = re
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid real part in '{raw}'"))?;
    let im = im
        .trim()
        .trim_end_matches('i')
        .trim_start_matches('i')
        .parse::<f64>()
        .map_err(|_| format!("invalid imaginary part in '{raw}'"))?;
    Ok((re, im))
}
