//! Fractal computation.
//!
//! This is a CPU port of the Vulkan/CUDA kernels in the C++ `mandel` project.
//! The maths and the chunked/progressive behaviour follow the shaders in
//! `shaders/compute_iter.comp`, `compute_paint.comp` and the CUDA kernels:
//!
//! * Mandelbrot / Julia use per-pixel escape-time iteration.
//! * Buddhabrot / Anti-Buddhabrot sample random orbits and accumulate hits.
//! * LogisticMap iterates the (real-c) quadratic map and scatter-plots hits.
//!
//! Pixels are produced as BGRA bytes because that is the byte order Cairo
//! expects for a little-endian `ARgb32` image surface.
//!
//! Rendering is split into chunks. A [`Renderer`] keeps the per-pixel state
//! between chunks, so the UI can display growing iteration counts without
//! recomputing everything from scratch.

use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

pub type Complex = (f64, f64);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SetKind {
    Mandelbrot,
    Julia,
    Buddhabrot,
    AntiBuddhabrot,
    LogisticMap,
}

impl SetKind {
    pub const ALL: [SetKind; 5] = [
        SetKind::Mandelbrot,
        SetKind::Julia,
        SetKind::Buddhabrot,
        SetKind::AntiBuddhabrot,
        SetKind::LogisticMap,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SetKind::Mandelbrot => "Mandelbrot",
            SetKind::Julia => "Julia",
            SetKind::Buddhabrot => "BuddhaBrot",
            SetKind::AntiBuddhabrot => "Anti-BuddhaBrot",
            SetKind::LogisticMap => "LogisticMap",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "mandelbrot" | "mandel" | "m" => Some(SetKind::Mandelbrot),
            "julia" | "j" => Some(SetKind::Julia),
            "buddhabrot" | "buddha" | "b" => Some(SetKind::Buddhabrot),
            "anti-buddhabrot" | "antibuddhabrot" | "anti" | "a" => Some(SetKind::AntiBuddhabrot),
            "logisticmap" | "logistic" | "l" => Some(SetKind::LogisticMap),
            _ => None,
        }
    }

    /// True for the sets that build their image from accumulated hits.
    pub fn is_hit_based(self) -> bool {
        matches!(
            self,
            SetKind::Buddhabrot | SetKind::AntiBuddhabrot | SetKind::LogisticMap
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Precision {
    Float,
    Double,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Precision::Float => "float",
            Precision::Double => "double",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "float" | "f32" | "single" => Some(Precision::Float),
            "double" | "f64" => Some(Precision::Double),
            _ => None,
        }
    }
}

/// One chunk of work handed to the renderer.
#[derive(Clone, Debug)]
pub struct Job {
    pub generation: u64,
    pub set: SetKind,
    pub precision: Precision,
    pub z0: Complex,
    pub c0: Complex,
    /// Zoom factor: the larger, the smaller the visible region.
    pub zoom: f64,
    pub width: u32,
    pub height: u32,
    /// Iteration range covered by this chunk.
    pub begin: u32,
    pub end: u32,
    /// Random orbits per pixel for this chunk (Buddhabrot sets); every backend
    /// receives this same value.
    pub samples: u32,
    /// Seed for the random-orbit samplers.
    pub seed: u64,
}

/// A finished image, ready to be wrapped in a Cairo surface.
pub struct Frame {
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
    pub end: u32,
    pub compute_ms: f64,
}

// ---------------------------------------------------------------------------
// Minimal real-number abstraction so one implementation serves f32 and f64.
// ---------------------------------------------------------------------------

trait Real: Copy + Send + Sync + PartialEq + 'static {
    const ZERO: Self;
    const TWO: Self;
    const FOUR: Self;

    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn bigger(self, other: Self) -> bool;
}

macro_rules! impl_real {
    ($ty:ty) => {
        impl Real for $ty {
            const ZERO: Self = 0.0;
            const TWO: Self = 2.0;
            const FOUR: Self = 4.0;

            #[inline]
            fn from_f64(v: f64) -> Self {
                v as $ty
            }
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline]
            fn add(self, other: Self) -> Self {
                self + other
            }
            #[inline]
            fn sub(self, other: Self) -> Self {
                self - other
            }
            #[inline]
            fn mul(self, other: Self) -> Self {
                self * other
            }
            #[inline]
            fn bigger(self, other: Self) -> bool {
                self > other
            }
        }
    };
}

impl_real!(f32);
impl_real!(f64);

#[inline]
fn escaped<T: Real>(zx: T, zy: T) -> bool {
    zx.mul(zx).add(zy.mul(zy)).bigger(T::FOUR)
}

#[derive(Clone, Copy)]
struct Point<T: Real> {
    zx: T,
    zy: T,
    /// Escape iteration reached so far (Mandelbrot/Julia).
    iterations: u32,
    /// How far the logistic replay has progressed.
    path_iterations: u32,
    /// Accumulated hits (Buddhabrot / Anti-Buddhabrot / LogisticMap).
    hits: u32,
}

impl<T: Real> Default for Point<T> {
    fn default() -> Self {
        Self {
            zx: T::ZERO,
            zy: T::ZERO,
            iterations: 0,
            path_iterations: 0,
            hits: 0,
        }
    }
}

struct State<T: Real> {
    width: u32,
    height: u32,
    set: SetKind,
    points: Vec<Point<T>>,
}

impl<T: Real> State<T> {
    fn new(width: u32, height: u32, set: SetKind) -> Self {
        let count = width as usize * height as usize;
        Self {
            width,
            height,
            set,
            points: vec![Point::default(); count],
        }
    }

    fn run(&mut self, job: &Job) -> Vec<u8> {
        match self.set {
            SetKind::Mandelbrot | SetKind::Julia => self.run_escape_time(job),
            SetKind::Buddhabrot | SetKind::AntiBuddhabrot => self.run_buddhabrot(job),
            SetKind::LogisticMap => self.run_logistic(job),
        }
    }

    /// Geometry shared by the escape-time sets.
    ///
    /// The C++ code stores the image with row 0 at the bottom; GTK/Cairo images
    /// have row 0 at the top. `c0y` here is therefore the *top* row's imaginary
    /// coordinate and y increases downwards in the complex plane.
    fn geometry(job: &Job) -> (f64, f64, f64) {
        let d = job.zoom / job.width.max(job.height).max(1) as f64;
        let c0x = job.c0.0 - 0.5 * job.width as f64 * d;
        let c0y = job.c0.1 + 0.5 * job.height as f64 * d;
        (c0x, c0y, d)
    }

    fn run_escape_time(&mut self, job: &Job) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let (c0x, c0y, d) = Self::geometry(job);
        let set = self.set;

        // Mandelbrot varies c per pixel (the shifted grid); Julia holds c
        // constant at the unshifted centre value.
        let (tc0x, tc0y) = if set == SetKind::Mandelbrot {
            (T::from_f64(c0x), T::from_f64(c0y))
        } else {
            (T::from_f64(job.c0.0), T::from_f64(job.c0.1))
        };
        let td = T::from_f64(d);
        // For Julia the per-pixel grid is z; shift it so (0, 0) is the frame
        // centre. For Mandelbrot the grid is c and the starting z is fixed.
        let (z0x, z0y) = if set == SetKind::Julia {
            (job.z0.0 - 0.5 * w as f64 * d, job.z0.1 + 0.5 * h as f64 * d)
        } else {
            (job.z0.0, job.z0.1)
        };
        let tz0x = T::from_f64(z0x);
        let tz0y = T::from_f64(z0y);
        let begin = job.begin;
        let end = job.end;

        self.points
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let ty = T::from_f64(y as f64);
                for (x, p) in row.iter_mut().enumerate() {
                    let tx = T::from_f64(x as f64);
                    let (cx, cy) = if set == SetKind::Mandelbrot {
                        (tc0x.add(tx.mul(td)), tc0y.sub(ty.mul(td)))
                    } else {
                        (tc0x, tc0y)
                    };

                    let (mut zx, mut zy) = if begin == 0 {
                        if set == SetKind::Mandelbrot {
                            (tz0x, tz0y)
                        } else {
                            (tz0x.add(tx.mul(td)), tz0y.sub(ty.mul(td)))
                        }
                    } else {
                        (p.zx, p.zy)
                    };

                    let mut i = begin;
                    if begin == 0 || begin == p.iterations {
                        loop {
                            if i >= end || escaped(zx, zy) {
                                p.iterations = i;
                                p.zx = zx;
                                p.zy = zy;
                                break;
                            }
                            let t = zx.mul(zx).sub(zy.mul(zy)).add(cx);
                            zy = T::TWO.mul(zx).mul(zy).add(cy);
                            zx = t;
                            i += 1;
                        }
                    }
                }
            });

        let denom = end.max(1) as f32;
        let points = &self.points;
        let mut out = vec![0u8; w * h * 4];
        out.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
            for (x, px) in row.chunks_exact_mut(4).enumerate() {
                let p = &points[y * w + x];
                write_color(px, p.iterations as f32 / denom, false);
            }
        });
        out
    }

    fn run_buddhabrot(&mut self, job: &Job) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let (c0x, c0y, d) = Self::geometry(job);
        if d <= 0.0 || w == 0 || h == 0 {
            return vec![0u8; w * h * 4];
        }

        let anti = self.set == SetKind::AntiBuddhabrot;
        // The caller scales the orbit count with the iteration budget and the
        // resolution; every backend gets the same samples-per-pixel value.
        let budget = (job.samples.max(1) as usize)
            .saturating_mul(w)
            .saturating_mul(h)
            .clamp(1, 1_000_000_000);
        let end = job.end.max(1);

        // Every backend samples the same visible rectangle with the same
        // samples-per-pixel value.
        let cx = job.c0.0;
        let cy = job.c0.1;
        let rx = w as f64 * d;
        let ry = h as f64 * d;
        let minx = cx - rx;
        let maxx = cx + rx;
        let miny = cy - ry;
        let maxy = cy + ry;

        let hits: Vec<AtomicU32> = (0..w * h).map(|_| AtomicU32::new(0)).collect();

        (0..budget).into_par_iter().for_each(|k| {
            let mut rng = Rng::new(
                job.seed
                    .wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let cr = minx + (maxx - minx) * rng.uniform();
            let ci = miny + (maxy - miny) * rng.uniform();

            let mut zx = job.z0.0;
            let mut zy = job.z0.1;
            let mut it = 0u32;
            while it < end {
                if zx * zx + zy * zy > 4.0 {
                    break;
                }
                let t = zx * zx - zy * zy + cr;
                zy = 2.0 * zx * zy + ci;
                zx = t;
                it += 1;
            }

            let (accumulate, limit) = if anti {
                (it >= end, end)
            } else {
                // Very short orbits mostly add a uniform z1=c disc that the
                // GPU's sample count can outshine but a CPU budget cannot.
                (it < end && it >= 5, it)
            };
            if !accumulate {
                return;
            }

            zx = job.z0.0;
            zy = job.z0.1;
            for i in 0..limit {
                let px = ((zx - c0x) / d).floor();
                let py = ((c0y - zy) / d).floor();
                // Every orbit starts at the z0 parameter; that first point is
                // identical for all orbits and would dominate the max-hit
                // normalisation. It carries no image information.
                if i > 0 && px >= 0.0 && px < w as f64 && py >= 0.0 && py < h as f64 {
                    hits[py as usize * w + px as usize].fetch_add(1, Ordering::Relaxed);
                }
                let t = zx * zx - zy * zy + cr;
                zy = 2.0 * zx * zy + ci;
                zx = t;
            }
        });

        let mut max_hits = 0u32;
        for (p, added) in self.points.iter_mut().zip(hits.iter()) {
            p.hits = p.hits.saturating_add(added.load(Ordering::Relaxed));
            max_hits = max_hits.max(p.hits);
        }
        self.paint_hits(max_hits)
    }

    fn run_logistic(&mut self, job: &Job) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let (c0x, c0y, d) = Self::geometry(job);
        if d <= 0.0 || w == 0 || h == 0 {
            return vec![0u8; w * h * 4];
        }

        let tc0x = T::from_f64(c0x);
        let tc0y = T::from_f64(c0y);
        let td = T::from_f64(d);
        // The logistic orbit starts from the constant z0, not a per-pixel grid.
        let tz0x = T::from_f64(job.z0.0);
        let tz0y = T::from_f64(job.z0.1);
        let begin = job.begin;
        let end = job.end;

        let hits: Vec<AtomicU32> = (0..w * h).map(|_| AtomicU32::new(0)).collect();

        self.points
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let ty = T::from_f64(y as f64);
                for (x, p) in row.iter_mut().enumerate() {
                    let tx = T::from_f64(x as f64);
                    let c_real = tc0x.add(tx.mul(td));

                    // First pass: ordinary Mandelbrot iteration (complex c,
                    // constant z0). The C++ code runs mandelbrotKernel before
                    // the logistic scatter; its escape counts gate the scatter.
                    let cy = tc0y.sub(ty.mul(td));
                    let (mut zx, mut zy) = if begin == 0 {
                        (tz0x, tz0y)
                    } else {
                        (p.zx, p.zy)
                    };

                    let mut i = begin;
                    if begin == 0 || begin == p.iterations {
                        loop {
                            if i >= end || escaped(zx, zy) {
                                p.iterations = i;
                                p.zx = zx;
                                p.zy = zy;
                                break;
                            }
                            let t = zx.mul(zx).sub(zy.mul(zy)).add(c_real);
                            zy = T::TWO.mul(zx).mul(zy).add(cy);
                            zx = t;
                            i += 1;
                        }
                    }

                    // Second pass: the logistic map itself. c is real (one value
                    // per column) and z starts from the constant z0 for every
                    // pixel; this produces the classic bifurcation tree.
                    if p.iterations < end && p.path_iterations < end {
                        let mut lzx = tz0x;
                        let mut lzy = tz0y;
                        let mut pi = 0u32;
                        while pi < end {
                            if pi > 0 && pi >= p.path_iterations {
                                let hx = ((c_real.to_f64() - c0x) / d).floor();
                                let hy = ((c0y - lzx.to_f64()) / d).floor();
                                if hx >= 0.0 && hx < w as f64 && hy >= 0.0 && hy < h as f64 {
                                    hits[hy as usize * w + hx as usize]
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            let t = lzx.mul(lzx).sub(lzy.mul(lzy)).add(c_real);
                            lzy = T::TWO.mul(lzx).mul(lzy);
                            lzx = t;
                            pi += 1;
                        }
                        p.path_iterations = end;
                    }
                }
            });

        let mut max_hits = 0u32;
        for (p, added) in self.points.iter_mut().zip(hits.iter()) {
            p.hits = p.hits.saturating_add(added.load(Ordering::Relaxed));
            max_hits = max_hits.max(p.hits);
        }
        self.paint_hits(max_hits)
    }

    fn paint_hits(&self, max_hits: u32) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let denom = max_hits.max(1) as f32;
        let points = &self.points;
        let mut out = vec![0u8; w * h * 4];
        out.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
            for (x, px) in row.chunks_exact_mut(4).enumerate() {
                let p = &points[y * w + x];
                write_color(px, p.hits as f32 / denom, true);
            }
        });
        out
    }
}

#[inline]
fn write_color(dst: &mut [u8], intensity: f32, sqrt: bool) {
    let mut i = intensity;
    if sqrt {
        i = i.sqrt();
    }
    let i = i.clamp(0.0, 1.0);
    dst[0] = (0.7 * i * 255.0) as u8; // B (Cairo ARgb32 on little-endian)
    dst[1] = (i * 255.0) as u8; // G
    dst[2] = (0.3 * i * 255.0) as u8; // R
    dst[3] = 255; // A
}

/// Random orbits per pixel for a chunk. The budget is scaled by the iteration
/// limit and the resolution so the work per chunk stays roughly constant, then
/// by the user's quality multiplier. Anti-Buddhabrot gets twice the base
/// because bounded starting points are rare.
pub fn samples_for(width: u32, height: u32, end: u32, anti: bool, quality: f64) -> u32 {
    const REF_PIXELS: f64 = 1920.0 * 1080.0;
    const REF_ITER: f64 = 64.0;
    const BASE_SAMPLES: f64 = 8.0;

    const MAX_ORBITS_PER_CHUNK: f64 = 1_000_000_000.0;

    let pixels = (width.max(1) as f64) * (height.max(1) as f64);
    let iter = end.max(1) as f64;
    let mut samples = quality * BASE_SAMPLES * (REF_ITER / iter) * (REF_PIXELS / pixels);
    if anti {
        samples *= 2.0;
    }
    // One work cap for every backend, not a per-backend default.
    samples = samples.min(MAX_ORBITS_PER_CHUNK / pixels);
    samples.round().clamp(1.0, 8192.0) as u32
}

/// splitmix64: cheap, deterministic, and good enough for orbit sampling.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1).
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }
}

// ---------------------------------------------------------------------------
// Renderer with persistent per-pixel state.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
struct StateKey {
    set: SetKind,
    precision: Precision,
    width: u32,
    height: u32,
    z0x: f64,
    z0y: f64,
    c0x: f64,
    c0y: f64,
    zoom: f64,
}

impl StateKey {
    fn of(job: &Job) -> Self {
        Self {
            set: job.set,
            precision: job.precision,
            width: job.width,
            height: job.height,
            z0x: job.z0.0,
            z0y: job.z0.1,
            c0x: job.c0.0,
            c0y: job.c0.1,
            zoom: job.zoom,
        }
    }
}

enum StateStore {
    F32(State<f32>),
    F64(State<f64>),
}

pub struct Renderer {
    state: Option<StateStore>,
    key: Option<StateKey>,
}

impl Default for Renderer {
    fn default() -> Self {
        Self::new()
    }
}

impl Renderer {
    pub fn new() -> Self {
        Self {
            state: None,
            key: None,
        }
    }

    /// Compute one chunk and return a full BGRA image.
    pub fn run(&mut self, job: &Job) -> Vec<u8> {
        let key = StateKey::of(job);
        let mut local = job.clone();
        if self.state.is_none() || self.key != Some(key) || job.begin == 0 {
            self.state = Some(match job.precision {
                Precision::Float => StateStore::F32(State::new(job.width, job.height, job.set)),
                Precision::Double => StateStore::F64(State::new(job.width, job.height, job.set)),
            });
            self.key = Some(key);
            // A fresh state has no partial progress to continue from.
            local.begin = 0;
        }

        match self.state.as_mut().expect("state was just initialized") {
            StateStore::F32(state) => state.run(&local),
            StateStore::F64(state) => state.run(&local),
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry shared by the CPU and GPU backends.
// ---------------------------------------------------------------------------

/// Pixel-grid origins for a job, using the same top-down convention as the
/// CPU renderer: `c0y`/`z0y` describe the top row and y increases downwards in
/// the complex plane.
pub struct Geometry {
    pub d: f64,
    /// Top-left corner of the c grid (Mandelbrot/logistic pixel parameters).
    pub c0x: f64,
    pub c0y: f64,
    /// Top-left corner of the z grid (Julia/logistic starting values).
    pub z0x: f64,
    pub z0y: f64,
    /// The visible rectangle, used to sample Buddhabrot starting points.
    pub minx: f64,
    pub maxx: f64,
    pub miny: f64,
    pub maxy: f64,
}

pub fn geometry(job: &Job) -> Geometry {
    let d = job.zoom / job.width.max(job.height).max(1) as f64;
    let half_w = 0.5 * job.width as f64 * d;
    let half_h = 0.5 * job.height as f64 * d;
    Geometry {
        d,
        c0x: job.c0.0 - half_w,
        c0y: job.c0.1 + half_h,
        z0x: job.z0.0 - half_w,
        z0y: job.z0.1 + half_h,
        minx: job.c0.0 - half_w,
        maxx: job.c0.0 + half_w,
        miny: job.c0.1 - half_h,
        maxy: job.c0.1 + half_h,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(set: SetKind, width: u32, height: u32) -> Job {
        Job {
            generation: 0,
            set,
            precision: Precision::Double,
            z0: (0.0, 0.0),
            c0: (0.0, 0.0),
            zoom: 4.0,
            width,
            height,
            begin: 0,
            end: 64,
            samples: 16,
            seed: 12345,
        }
    }

    #[test]
    fn mandelbrot_centre_is_bounded() {
        let mut r = Renderer::new();
        let img = r.run(&job(SetKind::Mandelbrot, 64, 64));
        assert_eq!(img.len(), 64 * 64 * 4);
        // Centre pixel (32, 32) of a 64x64 image at zoom 4 is c=0. Painted
        // BGRA at full intensity: B=0.7, G=1.0, R=0.3.
        let idx = (32 * 64 + 32) * 4;
        assert_eq!(img[idx], (0.7 * 255.0) as u8);
        assert_eq!(
            img[idx + 1],
            255,
            "bounded point should paint at full intensity"
        );
        assert_eq!(img[idx + 2], (0.3 * 255.0) as u8);
    }

    #[test]
    fn mandelbrot_corner_escapes() {
        let mut r = Renderer::new();
        let img = r.run(&job(SetKind::Mandelbrot, 64, 64));
        let idx = 0; // top-left, well outside the set
        assert!(img[idx] < 64 && img[idx + 1] < 64 && img[idx + 2] < 64);
    }

    #[test]
    fn julia_uses_a_centred_z_grid() {
        // c = 0 makes the filled Julia set the unit disc. The top-left pixel
        // must map to z = (-2, +2), not (0, 0), and the centre to z = 0.
        let mut r = Renderer::new();
        let img = r.run(&job(SetKind::Julia, 64, 64));
        let centre = (32 * 64 + 32) * 4;
        assert_eq!(img[centre + 1], 255, "centre pixel (z=0) must stay bounded");
        assert!(
            img[1] < 16,
            "top-left pixel (z=-2+2i) must escape, got green={}",
            img[1]
        );
    }

    #[test]
    fn chunks_continue_where_the_previous_one_stopped() {
        let mut a = Renderer::new();
        let mut b = Renderer::new();
        let mut one = job(SetKind::Mandelbrot, 128, 96);
        one.end = 64;
        let reference = a.run(&one);

        let mut first = job(SetKind::Mandelbrot, 128, 96);
        first.end = 32;
        let _ = b.run(&first);
        let mut second = job(SetKind::Mandelbrot, 128, 96);
        second.begin = 32;
        second.end = 64;
        let chunked = b.run(&second);

        assert_eq!(reference, chunked);
    }

    #[test]
    fn float_and_double_produce_valid_images() {
        for precision in [Precision::Float, Precision::Double] {
            let mut r = Renderer::new();
            let mut j = job(SetKind::Julia, 40, 30);
            j.precision = precision;
            j.c0 = (-0.8, 0.156);
            let img = r.run(&j);
            assert_eq!(img.len(), 40 * 30 * 4);
            assert!(img.chunks_exact(4).all(|p| p[3] == 255));
        }
    }

    #[test]
    fn buddhabrot_accumulates() {
        let mut r = Renderer::new();
        let mut j = job(SetKind::Buddhabrot, 64, 64);
        j.end = 16;
        let first = r.run(&j);
        assert_eq!(first.len(), 64 * 64 * 4);
        j.begin = 16;
        j.end = 32;
        let second = r.run(&j);
        assert_eq!(first.len(), second.len());
        // The green channel carries the hit intensity.
        assert!(
            second.chunks_exact(4).any(|p| p[1] > 0),
            "second accumulation chunk should contain hits"
        );
    }
}
