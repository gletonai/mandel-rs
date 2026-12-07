# mandel-rs

A Rust + GTK4 (gtk-rs) reinterpretation of the C++/Qt6/Vulkan `mandel` fractal
explorer in `../mandel`.

It renders the same five visualisations — Mandelbrot, Julia, Buddhabrot,
Anti-Buddhabrot and LogisticMap — with the same default view, colour ramp,
progressive chunked iteration and mouse/keyboard controls. The UI is a GTK4
window with a Cairo drawing area instead of `QMainWindow` + `QVulkanWindow`.

Compute runs through interchangeable backends, selected at build time and at
runtime like the C++ app:

- **CPU** — rayon, both `f32` and `f64`.
- **CUDA** — `cudarc`, per-architecture SASS cubins (and PTX) compiled by
  `build.rs`.
- **Vulkan compute** — `ash`, GLSL compute shaders compiled to SPIR-V by
  `build.rs`.

## Building

```sh
# CPU + CUDA + Vulkan; a GPU backend is dropped with a warning when its
# toolchain is missing.
cargo build --release
./target/release/mandel-rs

# CPU only
cargo build --release --no-default-features

# One GPU backend
cargo build --release --no-default-features --features cuda
cargo build --release --no-default-features --features vulkan
```

Requirements: a Rust toolchain and GTK4 development files (`gtk4` pkg-config
module, 4.6 or newer). On Gentoo that is `gui-libs/gtk` with headers.
`glslc` (shaderc) is needed for Vulkan and `nvcc` (CUDA toolkit) for CUDA; the
build script disables a backend with a `cargo:warning` if its tool is missing,
matching the C++ build's handling of a missing CUDA toolkit.

`CUDAARCHS` selects the CUDA architectures `build.rs` compiles, using the
standard CMake variable's environment form. Unset means this machine's cards
(`native`); it also accepts `all`, `all-major`, or a `;`/`,`/space separated
list of `89`, `8.9`, `sm_89`, `89-real`, `89-virtual`, `8.9+PTX`. A bare
architecture builds both a cubin and PTX; the runtime prefers a matching cubin
and falls back to PTX.

```sh
CUDAARCHS=89 cargo build --release --no-default-features --features cuda
```

On a build machine whose GPU cannot be queried, set `CUDAARCHS` explicitly
(for example `all`); otherwise the CUDA backend is disabled with a warning.

## Controls

| Input | Action |
|---|---|
| Left drag | Pan the primary parameter (`c0`, or `z0` for Julia) |
| Right drag | Pan the secondary parameter (`z0`, or `c0` for Julia) |
| Middle drag + wheel | Change the iteration budget |
| Wheel | Zoom (clamped to float/double epsilon limits) |
| Mouse buttons 8 / 9 (X1/X2) | Decrease / increase iterations |
| Left double-click | Reset `c0` |
| Right double-click | Reset `z0` |

Keyboard shortcuts match the Qt build:

| Key | Action |
|---|---|
| `Q` | Quit |
| `F` / `D` | Float / double precision |
| `H` | Toggle the HUD |
| `M` `J` `B` `A` `L` | Mandelbrot / Julia / Buddhabrot / Anti-Buddhabrot / LogisticMap |
| `R` | Reset view |
| `+` / `-` (also keypad) | Increase / decrease orbit quality (Buddhabrot sets) |
| `F11` | Fullscreen |

Orbit quality scales the same dynamic budget for all backends: fewer
orbits/pixel as the iteration limit or the resolution grows, with the resulting
value shown in the HUD.

The **Menu** button in the header bar exposes the same actions. When more than
one backend is compiled, the menu also has a **Backend** group with CPU, CUDA
and Vulkan entries; unavailable GPU entries are disabled.

## Runtime backend selection

The startup backend is chosen like `backend_probe.cpp`:

1. `MANDEL_COMPUTE=cpu|cuda|vulkan` when that backend is compiled and usable.
2. CUDA if available.
3. Vulkan compute if available.
4. CPU.

The HUD reports the active backend and whether it can run FP64 kernels. Double
is disabled automatically on a Vulkan device without `shaderFloat64`. Switching
backends from the menu reinitializes the worker; if a GPU backend cannot be
created it falls back to CPU and reports the error in the HUD/console.

## Headless rendering

No display is needed for a single frame:

```sh
./target/release/mandel-rs --render out.ppm
./target/release/mandel-rs --render buddha.ppm --set buddhabrot \
    --width 1600 --height 1000 --iter 128 --chunks 16 --backend cuda
./target/release/mandel-rs --render julia.ppm --set julia \
    --c0=-0.8,0.156 --precision double --backend vulkan
./target/release/mandel-rs --render auto.ppm --backend auto
./target/release/mandel-rs --version
```

Options: `--set`, `--precision float|double` (default `float`), `--width`, `--height`, `--iter`,
`--zoom`, `--c0 re,im`, `--z0 re,im`, `--chunks`,
`--backend cpu|cuda|vulkan|auto` (default `auto`: CUDA, then Vulkan, then CPU). Output is binary PPM (`P6`);
convert it with ImageMagick or `pnmtopng` if needed. This is the easiest way to
exercise the GPU backends without the GUI.

## How the port maps onto the C++ code

| C++ / Qt | Rust / GTK |
|---|---|
| `window.cpp` menus, shortcuts | header-bar popover + `EventControllerKey` |
| `glwidget.cpp` state/input | `AppState` + gestures/scroll controllers in `src/ui.rs` |
| `renderer_vulkan.cpp` presentation | `gtk4::DrawingArea` draw func + Cairo image surface |
| HUD texture (`QPainter` → RGBA image) | Cairo text drawn directly over the image |
| `backend_probe.cpp` | `probe_backends()` / `preferred_api()` in `src/backend.rs` |
| `compute_cuda.cpp` / `gpumandel.cu` | `src/cuda.rs` + `src/cuda/fractal.cu` (SASS cubins via `nvcc`) |
| `compute_vulkan.cpp` + `shaders/` | `src/vulkan.rs` + `shaders/` (SPIR-V via `glslc`) |
| CPU fallback | `src/fractal.rs`, generic over `f32`/`f64`, rayon rows |
| progressive chunks (`GLWidget::makeObject`) | `src/backend.rs` worker + 8 ms `glib::timeout` poll |

The per-pixel state (`Point`), chunk boundaries, coordinate mapping, colour
ramp `(0.3·I, I, 0.7·I)` and normalisation rules follow the shaders. The image
row order is flipped once so the GTK/Cairo top-down buffer matches what the
Vulkan presentation pass showed.

## Differences from the Qt build

- **CPU sampler is cheaper than the GPU one.** The CUDA and Vulkan backends use
  the C++ sample counts (2048 orbits per pixel per Buddhabrot chunk, 4096 for
  Anti-Buddhabrot). The CPU backend uses 8 orbits per pixel (16 for Anti),
  capped at 8 million per chunk, and samples the visible rectangle. Very short
  Buddhabrot orbits (escape time < 5) are skipped on all backends because they
  only add a uniform `z1=c` disc.
- **Readback instead of external-memory interop.** The C++ renderer samples a
  `VkImage` that CUDA writes through external memory. Here both GPU backends
  write a packed BGRA buffer and copy it to the host for Cairo. No `VkImage`
  import, DMA-BUF or CUDA surface objects are involved.
- **Vulkan FP64 is device-dependent.** Double is disabled when the selected
  Vulkan device lacks `shaderFloat64`; CPU and CUDA always support it.
- **LogisticMap** follows the C++ structure: a standard Mandelbrot pass
  (complex `c`, constant `z0`) supplies the escape-count gate, then a
  scatter-only pass iterates the real-`c` map from the constant `z0`, producing
  the classic bifurcation tree. The initial `z0` transient is skipped so it does
  not draw a spurious horizontal line, and the scatter accumulates across
  chunks rather than only on the first chunk (a quirk of the C++ gate).
- **Cross-backend rounding.** CUDA is built with `--fmad=false` and the
  logistic GLSL uses `precise` (SPIR-V NoContraction). At double precision
  CPU/CUDA/Vulkan produced identical pixels for the tested views; the default
  float kernel (also the default in the C++ app) can still round chaotic-map
  orbits differently, so LogisticMap may vary by a few percent of pixels.
  `--precision double` gives the exact cross-backend match.
- Side mouse buttons depend on the compositor/backend delivering button
  numbers 8 and 9.

![preview](screenshots/overview.png)

Rendered by `mandel-rs --render` on the CPU (Mandelbrot, Julia, BuddhaBrot,
Anti-BuddhaBrot, LogisticMap).

![GUI running on CUDA](screenshots/gui-cuda.png)

GTK4 window under Xvfb, rendering through the CUDA backend on an RTX 4070.

## Layout

```
Cargo.toml
build.rs                  feature detection, glslc/nvcc compilation
screenshots/overview.png  preview of the five modes
shaders/                  Vulkan compute GLSL
src/
  main.rs                 CLI entry point, headless PPM renderer
  fractal.rs              fractal maths, CPU renderer, geometry, tests
  backend.rs              probe, selection, fallback, worker
  cuda.rs                 CUDA backend (cudarc)
  cuda/fractal.cu         CUDA kernels
  vulkan.rs               Vulkan compute backend (ash)
  ui.rs                   GTK4 window, drawing, HUD, input, menus
```

Run the tests with `cargo test --release`; they exercise the fractal maths and
the headless CPU renderer without opening a window. The GPU backends are best
checked with `--render ... --backend cuda|vulkan|auto`.
