//! Compute backend selection, probing and the render worker.
//!
//! This mirrors the C++ project's build-time `MANDEL_BACKENDS` and runtime
//! backend selection:
//!
//! * Features `cuda` / `vulkan` decide what is compiled (both are default).
//! * `probe_backends()` reports what can actually run here.
//! * `MANDEL_COMPUTE=cuda|vulkan|cpu` overrides the startup choice.
//! * The UI can switch at runtime; the worker owns the active backend and
//!   falls back to CPU when a GPU backend cannot be created or fails.

use crate::fractal::{Frame, Job, Renderer};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ComputeApi {
    Cpu,
    Cuda,
    Vulkan,
}

impl ComputeApi {
    pub fn name(self) -> &'static str {
        match self {
            ComputeApi::Cpu => "CPU",
            ComputeApi::Cuda => "CUDA",
            ComputeApi::Vulkan => "Vulkan",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "cpu" | "rayon" => Some(ComputeApi::Cpu),
            "cuda" | "nvidia" => Some(ComputeApi::Cuda),
            "vulkan" | "vk" => Some(ComputeApi::Vulkan),
            _ => None,
        }
    }
}

/// One compute implementation. The worker thread owns it, so it need not be
/// `Send`; GPU handles and mapped pointers never cross a thread boundary.
pub trait Backend {
    fn api(&self) -> ComputeApi;
    /// Human-readable name for the HUD, e.g. "Vulkan / GeForce RTX 4070".
    fn name(&self) -> String;
    fn supports_double(&self) -> bool;
    /// Compute one chunk and return a BGRA image (`width * height * 4`).
    fn run(&mut self, job: &Job) -> Result<Vec<u8>, String>;
}

// ---------------------------------------------------------------------------
// CPU backend
// ---------------------------------------------------------------------------

pub struct CpuBackend {
    renderer: Renderer,
}

impl CpuBackend {
    pub fn new() -> Self {
        Self {
            renderer: Renderer::new(),
        }
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for CpuBackend {
    fn api(&self) -> ComputeApi {
        ComputeApi::Cpu
    }

    fn name(&self) -> String {
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        format!("CPU / rayon ({threads} threads)")
    }

    fn supports_double(&self) -> bool {
        true
    }

    fn run(&mut self, job: &Job) -> Result<Vec<u8>, String> {
        Ok(self.renderer.run(job))
    }
}

// ---------------------------------------------------------------------------
// Probe
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct VulkanProbe {
    pub supported: bool,
    pub double_supported: bool,
    pub device: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct BackendProbe {
    pub cuda_compiled: bool,
    pub cuda_supported: bool,
    pub vulkan_compiled: bool,
    pub vulkan_supported: bool,
    pub vulkan_double_supported: bool,
    pub vulkan_device: Option<String>,
}

impl BackendProbe {
    pub fn available(&self, api: ComputeApi) -> bool {
        match api {
            ComputeApi::Cpu => true,
            ComputeApi::Cuda => self.cuda_compiled && self.cuda_supported,
            ComputeApi::Vulkan => self.vulkan_compiled && self.vulkan_supported,
        }
    }

    pub fn double_supported(&self, api: ComputeApi) -> bool {
        match api {
            ComputeApi::Cpu | ComputeApi::Cuda => true,
            ComputeApi::Vulkan => self.vulkan_double_supported,
        }
    }
}

/// Number of backends compiled into this binary (CPU always counts).
pub fn compiled_backend_count() -> usize {
    1 + cfg!(mandel_have_cuda) as usize + cfg!(mandel_have_vulkan) as usize
}

#[cfg(mandel_have_cuda)]
fn cuda_available() -> bool {
    crate::cuda::is_available()
}

#[cfg(not(mandel_have_cuda))]
fn cuda_available() -> bool {
    false
}

#[cfg(mandel_have_vulkan)]
fn vulkan_probe(prefer_nvidia: bool) -> VulkanProbe {
    crate::vulkan::probe(prefer_nvidia)
}

#[cfg(not(mandel_have_vulkan))]
fn vulkan_probe(_prefer_nvidia: bool) -> VulkanProbe {
    VulkanProbe::default()
}

pub fn probe_backends() -> BackendProbe {
    let cuda_compiled = cfg!(mandel_have_cuda);
    let cuda_supported = cuda_compiled && cuda_available();
    let vulkan_compiled = cfg!(mandel_have_vulkan);
    let vulkan = vulkan_probe(cuda_supported);

    BackendProbe {
        cuda_compiled,
        cuda_supported,
        vulkan_compiled,
        vulkan_supported: vulkan_compiled && vulkan.supported,
        vulkan_double_supported: vulkan.double_supported,
        vulkan_device: vulkan.device,
    }
}

/// Startup backend: `MANDEL_COMPUTE` if available, then CUDA, then Vulkan,
/// then CPU.
pub fn preferred_api(probe: &BackendProbe) -> ComputeApi {
    if let Ok(requested) = std::env::var("MANDEL_COMPUTE") {
        if let Some(api) = ComputeApi::from_name(&requested) {
            if probe.available(api) {
                return api;
            }
            eprintln!(
                "mandel-rs: MANDEL_COMPUTE={requested} is unavailable; choosing automatically"
            );
        } else {
            eprintln!("mandel-rs: unknown MANDEL_COMPUTE={requested}");
        }
    }

    if probe.available(ComputeApi::Cuda) {
        ComputeApi::Cuda
    } else if probe.available(ComputeApi::Vulkan) {
        ComputeApi::Vulkan
    } else {
        ComputeApi::Cpu
    }
}

// ---------------------------------------------------------------------------
// Backend construction
// ---------------------------------------------------------------------------

pub fn make_backend(api: ComputeApi) -> Result<Box<dyn Backend>, String> {
    match api {
        ComputeApi::Cpu => Ok(Box::new(CpuBackend::new())),
        ComputeApi::Cuda => {
            #[cfg(mandel_have_cuda)]
            {
                Ok(Box::new(crate::cuda::CudaBackend::new()?))
            }
            #[cfg(not(mandel_have_cuda))]
            {
                Err("CUDA backend was not compiled in".to_string())
            }
        }
        ComputeApi::Vulkan => {
            #[cfg(mandel_have_vulkan)]
            {
                let prefer_nvidia = cuda_available();
                Ok(Box::new(crate::vulkan::VulkanBackend::new(prefer_nvidia)?))
            }
            #[cfg(not(mandel_have_vulkan))]
            {
                Err("Vulkan backend was not compiled in".to_string())
            }
        }
    }
}

fn make_backend_with_fallback(api: ComputeApi) -> (Box<dyn Backend>, Option<String>) {
    match make_backend(api) {
        Ok(backend) => (backend, None),
        Err(error) => {
            let cpu = CpuBackend::new();
            let message = format!("{} unavailable: {error}; using CPU", api.name());
            eprintln!("mandel-rs: {message}");
            (Box::new(cpu), Some(message))
        }
    }
}

// ---------------------------------------------------------------------------
// Worker and events
// ---------------------------------------------------------------------------

pub struct BackendInfo {
    pub api: ComputeApi,
    pub name: String,
    pub double_supported: bool,
    pub error: Option<String>,
}

pub enum Event {
    Frame(Frame),
    Backend(BackendInfo),
}

enum Command {
    Run(Job),
    Switch(ComputeApi),
}

pub struct Worker {
    commands: Sender<Command>,
    events: Receiver<Event>,
}

impl Worker {
    pub fn spawn() -> Self {
        let (command_tx, command_rx) = mpsc::channel::<Command>();
        let (event_tx, event_rx) = mpsc::channel::<Event>();

        thread::Builder::new()
            .name("mandel-render".into())
            .spawn(move || worker_loop(command_rx, event_tx))
            .expect("failed to spawn render worker");

        Self {
            commands: command_tx,
            events: event_rx,
        }
    }

    pub fn request(&self, job: Job) {
        let _ = self.commands.send(Command::Run(job));
    }

    pub fn switch(&self, api: ComputeApi) {
        let _ = self.commands.send(Command::Switch(api));
    }

    pub fn try_event(&self) -> Option<Event> {
        self.events.try_recv().ok()
    }
}

fn info_for(backend: &dyn Backend, error: Option<String>) -> BackendInfo {
    BackendInfo {
        api: backend.api(),
        name: backend.name(),
        double_supported: backend.supports_double(),
        error,
    }
}

fn worker_loop(commands: Receiver<Command>, events: Sender<Event>) {
    let mut backend: Option<Box<dyn Backend>> = None;

    loop {
        let command = match commands.recv() {
            Ok(command) => command,
            Err(_) => break,
        };

        match command {
            Command::Switch(api) => {
                let (new_backend, error) = make_backend_with_fallback(api);
                let info = info_for(new_backend.as_ref(), error);
                backend = Some(new_backend);
                if events.send(Event::Backend(info)).is_err() {
                    break;
                }
            }

            Command::Run(job) => {
                if backend.is_none() {
                    let probe = probe_backends();
                    let (new_backend, error) = make_backend_with_fallback(preferred_api(&probe));
                    let info = info_for(new_backend.as_ref(), error);
                    backend = Some(new_backend);
                    if events.send(Event::Backend(info)).is_err() {
                        break;
                    }
                }

                let started = Instant::now();
                let active = backend.as_mut().expect("backend initialized above");
                let failed_api = active.api();
                let failed_name = active.name();

                match active.run(&job) {
                    Ok(bgra) => {
                        let frame = Frame {
                            generation: job.generation,
                            width: job.width,
                            height: job.height,
                            bgra,
                            end: job.end,
                            compute_ms: started.elapsed().as_secs_f64() * 1000.0,
                        };
                        if events.send(Event::Frame(frame)).is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        // A backend that failed once is replaced by CPU so the
                        // remaining chunks can proceed.
                        let mut cpu = CpuBackend::new();
                        let message = format!(
                            "{} ({}) failed: {error}; falling back to CPU",
                            failed_api.name(),
                            failed_name
                        );
                        eprintln!("mandel-rs: {message}");
                        let info = info_for(&cpu, Some(message));

                        match cpu.run(&job) {
                            Ok(bgra) => {
                                let frame = Frame {
                                    generation: job.generation,
                                    width: job.width,
                                    height: job.height,
                                    bgra,
                                    end: job.end,
                                    compute_ms: started.elapsed().as_secs_f64() * 1000.0,
                                };
                                backend = Some(Box::new(cpu));
                                if events.send(Event::Backend(info)).is_err() {
                                    break;
                                }
                                if events.send(Event::Frame(frame)).is_err() {
                                    break;
                                }
                            }
                            Err(cpu_error) => {
                                let mut info = info;
                                info.error = Some(format!(
                                    "{}; CPU fallback also failed: {cpu_error}",
                                    info.error.unwrap_or_default()
                                ));
                                backend = Some(Box::new(cpu));
                                if events.send(Event::Backend(info)).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
