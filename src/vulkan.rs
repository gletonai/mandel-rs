//! Vulkan compute backend (ash).
//!
//! The GLSL compute shaders are compiled to SPIR-V by `build.rs`. The backend
//! keeps the per-pixel state in an SSBO between progressive chunks and reads
//! the packed BGRA result back through a host-visible buffer.

use crate::backend::{Backend, ComputeApi, VulkanProbe};
use crate::fractal::{geometry, Geometry, Job, Precision, SetKind};
use ash::util::read_spv;
use ash::{vk, Device, Entry, Instance};
use std::ffi::CStr;
use std::io::Cursor;

// ---------------------------------------------------------------------------
// Shader binaries
// ---------------------------------------------------------------------------

const SPV_ITER_MANDELBROT_32: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/iter_mandelbrot_32.spv"));
const SPV_ITER_JULIA_32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/iter_julia_32.spv"));
const SPV_ITER_LOGISTIC_32: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/iter_logistic_32.spv"));
const SPV_BUDDHA_32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/buddha_buddha_32.spv"));
const SPV_ANTIBUDDHA_32: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/buddha_antibuddha_32.spv"));
const SPV_PAINT_ESCAPE_32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/paint_escape_32.spv"));
const SPV_PAINT_HITS_32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/paint_hits_32.spv"));
const SPV_MAX_32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/max_32.spv"));

const SPV_ITER_MANDELBROT_64: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/iter_mandelbrot_64.spv"));
const SPV_ITER_JULIA_64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/iter_julia_64.spv"));
const SPV_ITER_LOGISTIC_64: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/iter_logistic_64.spv"));
const SPV_BUDDHA_64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/buddha_buddha_64.spv"));
const SPV_ANTIBUDDHA_64: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/buddha_antibuddha_64.spv"));
const SPV_PAINT_ESCAPE_64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/paint_escape_64.spv"));
const SPV_PAINT_HITS_64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/paint_hits_64.spv"));
const SPV_MAX_64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/max_64.spv"));

const PUSH_CONSTANT_SIZE: u32 = 96;

// Layouts must match the `Params` blocks in shaders/compute_*.comp.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ParamsF {
    z0x: f32,
    z0y: f32,
    c0x: f32,
    c0y: f32,
    d: f32,
    minx: f32,
    maxx: f32,
    miny: f32,
    maxy: f32,
    n: u32,
    big_n: u32,
    w: u32,
    h: u32,
    seed: u32,
    samples: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ParamsD {
    z0x: f64,
    z0y: f64,
    c0x: f64,
    c0y: f64,
    d: f64,
    minx: f64,
    maxx: f64,
    miny: f64,
    maxy: f64,
    n: u32,
    big_n: u32,
    w: u32,
    h: u32,
    seed: u32,
    samples: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    width: u32,
    height: u32,
    precision: Precision,
    set: SetKind,
}

struct PrecisionPipelines {
    mandelbrot: vk::Pipeline,
    julia: vk::Pipeline,
    logistic: vk::Pipeline,
    buddha: vk::Pipeline,
    antibuddha: vk::Pipeline,
    paint_escape: vk::Pipeline,
    paint_hits: vk::Pipeline,
    max_hits: vk::Pipeline,
}

struct Buffers {
    points: vk::Buffer,
    points_mem: vk::DeviceMemory,
    points_size: vk::DeviceSize,
    out: vk::Buffer,
    out_mem: vk::DeviceMemory,
    max: vk::Buffer,
    max_mem: vk::DeviceMemory,
    out_ptr: *mut u8,
}

// ---------------------------------------------------------------------------
// Probe and device selection
// ---------------------------------------------------------------------------

pub fn probe(prefer_nvidia: bool) -> VulkanProbe {
    match unsafe { probe_inner(prefer_nvidia) } {
        Ok(probe) => probe,
        Err(error) => {
            eprintln!("mandel-rs: Vulkan probe failed: {error}");
            VulkanProbe::default()
        }
    }
}

unsafe fn probe_inner(prefer_nvidia: bool) -> Result<VulkanProbe, String> {
    let entry = Entry::load().map_err(|error| format!("libvulkan: {error}"))?;
    let instance = create_instance(&entry)?;

    let result = (|| {
        let (_, properties, features, _) = select_device(&instance, prefer_nvidia)?;
        let device = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "Vulkan device".to_string());
        Ok(VulkanProbe {
            supported: true,
            double_supported: features.shader_float64 != 0,
            device: Some(device),
        })
    })();

    instance.destroy_instance(None);
    result
}

unsafe fn create_instance(entry: &Entry) -> Result<Instance, String> {
    let name = CStr::from_bytes_with_nul(b"mandel-rs\0").expect("static CStr");
    let application = vk::ApplicationInfo::default()
        .application_name(name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(name)
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::make_api_version(0, 1, 1, 0));
    let info = vk::InstanceCreateInfo::default().application_info(&application);
    entry
        .create_instance(&info, None)
        .map_err(|error| format!("Vulkan instance: {error:?}"))
}

unsafe fn select_device(
    instance: &Instance,
    prefer_nvidia: bool,
) -> Result<
    (
        vk::PhysicalDevice,
        vk::PhysicalDeviceProperties,
        vk::PhysicalDeviceFeatures,
        u32,
    ),
    String,
> {
    let devices = instance
        .enumerate_physical_devices()
        .map_err(|error| format!("Vulkan device enumeration: {error:?}"))?;

    let mut best: Option<(
        i32,
        vk::PhysicalDevice,
        vk::PhysicalDeviceProperties,
        vk::PhysicalDeviceFeatures,
        u32,
    )> = None;

    for physical in devices {
        let properties = instance.get_physical_device_properties(physical);
        let features = instance.get_physical_device_features(physical);
        let families = instance.get_physical_device_queue_family_properties(physical);

        let Some(family) = families
            .iter()
            .position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
        else {
            continue;
        };

        let nvidia = properties.vendor_id == 0x10DE;
        let mut score = 0;
        if nvidia {
            score += if prefer_nvidia { 100 } else { 10 };
        }
        if features.shader_float64 != 0 {
            score += 5;
        }

        if best
            .as_ref()
            .map_or(true, |(best_score, ..)| score > *best_score)
        {
            best = Some((score, physical, properties, features, family as u32));
        }
    }

    best.map(|(_, physical, properties, features, family)| (physical, properties, features, family))
        .ok_or_else(|| "no Vulkan device with a compute queue".to_string())
}

// ---------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------

pub struct VulkanBackend {
    #[allow(dead_code)]
    entry: Entry,
    instance: Instance,
    device: Device,
    queue: vk::Queue,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    pipelines_f32: PrecisionPipelines,
    pipelines_f64: Option<PrecisionPipelines>,
    double_supported: bool,
    device_name: String,
    key: Option<Key>,
    buffers: Option<Buffers>,
    host: Vec<u8>,
}

impl VulkanBackend {
    pub fn new(prefer_nvidia: bool) -> Result<Self, String> {
        unsafe { Self::new_inner(prefer_nvidia) }
    }

    unsafe fn new_inner(prefer_nvidia: bool) -> Result<Self, String> {
        let entry = Entry::load().map_err(|error| format!("libvulkan: {error}"))?;
        let instance = create_instance(&entry)?;
        let (physical, properties, features, queue_family) =
            select_device(&instance, prefer_nvidia)?;

        let double_supported = features.shader_float64 != 0;
        let device_name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "Vulkan device".to_string());

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);
        let enabled_features =
            vk::PhysicalDeviceFeatures::default().shader_float64(double_supported);
        let queue_infos = [queue_info];
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_features(&enabled_features);
        let device = instance
            .create_device(physical, &device_info, None)
            .map_err(|error| format!("Vulkan device: {error:?}"))?;
        let queue = device.get_device_queue(queue_family, 0);

        let memory_properties = instance.get_physical_device_memory_properties(physical);

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = device
            .create_command_pool(&pool_info, None)
            .map_err(|error| format!("Vulkan command pool: {error:?}"))?;
        let command_buffers = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .map_err(|error| format!("Vulkan command buffer: {error:?}"))?;
        let command_buffer = command_buffers[0];

        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|error| format!("Vulkan fence: {error:?}"))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout = device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(|error| format!("Vulkan descriptor layout: {error:?}"))?;

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(PUSH_CONSTANT_SIZE);
        let pipeline_layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(&[push_range]),
                None,
            )
            .map_err(|error| format!("Vulkan pipeline layout: {error:?}"))?;

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(3)];
        let descriptor_pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .map_err(|error| format!("Vulkan descriptor pool: {error:?}"))?;
        let descriptor_sets = device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&[set_layout]),
            )
            .map_err(|error| format!("Vulkan descriptor set: {error:?}"))?;
        let descriptor_set = descriptor_sets[0];

        let pipelines_f32 = create_precision_pipelines(&device, pipeline_layout, 32)?;
        let pipelines_f64 = if double_supported {
            Some(create_precision_pipelines(&device, pipeline_layout, 64)?)
        } else {
            None
        };

        Ok(Self {
            entry,
            instance,
            device,
            queue,
            memory_properties,
            command_pool,
            command_buffer,
            fence,
            set_layout,
            pipeline_layout,
            descriptor_pool,
            descriptor_set,
            pipelines_f32,
            pipelines_f64,
            double_supported,
            device_name,
            key: None,
            buffers: None,
            host: Vec::new(),
        })
    }

    fn configure(&mut self, job: &Job) -> Result<(), String> {
        let key = Key {
            width: job.width,
            height: job.height,
            precision: job.precision,
            set: job.set,
        };
        if self.key == Some(key) {
            return Ok(());
        }

        unsafe {
            if let Some(buffers) = self.buffers.take() {
                self.destroy_buffers(buffers);
            }

            let total = job.width as u64 * job.height as u64;
            let stride = match job.precision {
                Precision::Float => 20,
                Precision::Double => 32,
            };
            let points_size = total * stride;

            let (points, points_mem) = create_buffer(
                &self.device,
                &self.memory_properties,
                points_size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let (out, out_mem) = create_buffer(
                &self.device,
                &self.memory_properties,
                total * 4,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let (max, max_mem) = create_buffer(
                &self.device,
                &self.memory_properties,
                4,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;

            let out_ptr = self
                .device
                .map_memory(out_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .map_err(|error| format!("Vulkan map memory: {error:?}"))?
                as *mut u8;

            self.buffers = Some(Buffers {
                points,
                points_mem,
                points_size,
                out,
                out_mem,
                max,
                max_mem,
                out_ptr,
            });
            self.host = vec![0u8; total as usize * 4];
            self.key = Some(key);
            self.update_descriptors()?;
        }

        Ok(())
    }

    unsafe fn update_descriptors(&self) -> Result<(), String> {
        let buffers = self
            .buffers
            .as_ref()
            .ok_or_else(|| "Vulkan buffers not configured".to_string())?;

        let points_info = vk::DescriptorBufferInfo::default()
            .buffer(buffers.points)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let out_info = vk::DescriptorBufferInfo::default()
            .buffer(buffers.out)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let max_info = vk::DescriptorBufferInfo::default()
            .buffer(buffers.max)
            .offset(0)
            .range(vk::WHOLE_SIZE);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&points_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&out_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&max_info)),
        ];
        self.device.update_descriptor_sets(&writes, &[]);
        Ok(())
    }

    fn params_f(job: &Job, geometry: &Geometry) -> ParamsF {
        let (z0x, z0y, c0x, c0y) = match job.set {
            SetKind::Mandelbrot | SetKind::LogisticMap => {
                (job.z0.0, job.z0.1, geometry.c0x, geometry.c0y)
            }
            SetKind::Julia => (geometry.z0x, geometry.z0y, job.c0.0, job.c0.1),
            _ => (geometry.z0x, geometry.z0y, geometry.c0x, geometry.c0y),
        };
        let samples = match job.set {
            SetKind::Buddhabrot => 2048,
            SetKind::AntiBuddhabrot => 4096,
            _ => 0,
        };

        ParamsF {
            z0x: z0x as f32,
            z0y: z0y as f32,
            c0x: c0x as f32,
            c0y: c0y as f32,
            d: geometry.d as f32,
            minx: geometry.minx as f32,
            maxx: geometry.maxx as f32,
            miny: geometry.miny as f32,
            maxy: geometry.maxy as f32,
            n: job.begin,
            big_n: job.end,
            w: job.width,
            h: job.height,
            seed: job.seed as u32,
            samples,
        }
    }

    fn params_d(job: &Job, geometry: &Geometry) -> ParamsD {
        let (z0x, z0y, c0x, c0y) = match job.set {
            SetKind::Mandelbrot | SetKind::LogisticMap => {
                (job.z0.0, job.z0.1, geometry.c0x, geometry.c0y)
            }
            SetKind::Julia => (geometry.z0x, geometry.z0y, job.c0.0, job.c0.1),
            _ => (geometry.z0x, geometry.z0y, geometry.c0x, geometry.c0y),
        };
        let samples = match job.set {
            SetKind::Buddhabrot => 2048,
            SetKind::AntiBuddhabrot => 4096,
            _ => 0,
        };

        ParamsD {
            z0x,
            z0y,
            c0x,
            c0y,
            d: geometry.d,
            minx: geometry.minx,
            maxx: geometry.maxx,
            miny: geometry.miny,
            maxy: geometry.maxy,
            n: job.begin,
            big_n: job.end,
            w: job.width,
            h: job.height,
            seed: job.seed as u32,
            samples,
        }
    }

    unsafe fn record(&mut self, job: &Job, geometry: &Geometry) -> Result<(), String> {
        self.device
            .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
            .map_err(|error| format!("Vulkan command reset: {error:?}"))?;

        self.device
            .begin_command_buffer(
                self.command_buffer,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|error| format!("Vulkan begin command buffer: {error:?}"))?;

        self.device.cmd_bind_descriptor_sets(
            self.command_buffer,
            vk::PipelineBindPoint::COMPUTE,
            self.pipeline_layout,
            0,
            &[self.descriptor_set],
            &[],
        );

        match job.precision {
            Precision::Float => {
                let params = Self::params_f(job, geometry);
                self.record_dispatches(job, &bytes_of(&params), &self.pipelines_f32)?;
            }
            Precision::Double => {
                let pipelines = self
                    .pipelines_f64
                    .as_ref()
                    .ok_or_else(|| "Vulkan device does not support double precision".to_string())?;
                let params = Self::params_d(job, geometry);
                self.record_dispatches(job, &bytes_of(&params), pipelines)?;
            }
        }

        barrier(
            &self.device,
            self.command_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::HOST_READ,
        );

        self.device
            .end_command_buffer(self.command_buffer)
            .map_err(|error| format!("Vulkan end command buffer: {error:?}"))?;
        Ok(())
    }

    unsafe fn record_dispatches(
        &self,
        job: &Job,
        params: &[u8],
        pipelines: &PrecisionPipelines,
    ) -> Result<(), String> {
        let buffers = self
            .buffers
            .as_ref()
            .ok_or_else(|| "Vulkan buffers not configured".to_string())?;

        if job.begin == 0 {
            self.device.cmd_fill_buffer(
                self.command_buffer,
                buffers.points,
                0,
                buffers.points_size,
                0,
            );
            barrier(
                &self.device,
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
        }

        let (gx, gy) = (job.width.div_ceil(8), job.height.div_ceil(8));
        let pixel_groups = (gx, gy);

        match job.set {
            SetKind::Mandelbrot | SetKind::Julia => {
                let pipeline = if job.set == SetKind::Mandelbrot {
                    pipelines.mandelbrot
                } else {
                    pipelines.julia
                };
                self.dispatch(pipeline, params, pixel_groups);
                compute_barrier(&self.device, self.command_buffer);
                self.dispatch(pipelines.paint_escape, params, pixel_groups);
            }
            SetKind::Buddhabrot | SetKind::AntiBuddhabrot => {
                let pipeline = if job.set == SetKind::Buddhabrot {
                    pipelines.buddha
                } else {
                    pipelines.antibuddha
                };
                let groups = ((job.width * job.height).div_ceil(64), 1);
                self.dispatch(pipeline, params, groups);
                compute_barrier(&self.device, self.command_buffer);

                self.device
                    .cmd_fill_buffer(self.command_buffer, buffers.max, 0, 4, 0);
                barrier(
                    &self.device,
                    self.command_buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
                self.dispatch(pipelines.max_hits, params, pixel_groups);
                compute_barrier(&self.device, self.command_buffer);
                self.dispatch(pipelines.paint_hits, params, pixel_groups);
            }
            SetKind::LogisticMap => {
                // Mandelbrot pass first (it supplies the escape-count gate),
                // then the scatter-only logistic pass.
                self.dispatch(pipelines.mandelbrot, params, pixel_groups);
                compute_barrier(&self.device, self.command_buffer);
                self.dispatch(pipelines.logistic, params, pixel_groups);
                compute_barrier(&self.device, self.command_buffer);

                self.device
                    .cmd_fill_buffer(self.command_buffer, buffers.max, 0, 4, 0);
                barrier(
                    &self.device,
                    self.command_buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
                self.dispatch(pipelines.max_hits, params, pixel_groups);
                compute_barrier(&self.device, self.command_buffer);
                self.dispatch(pipelines.paint_hits, params, pixel_groups);
            }
        }

        Ok(())
    }

    unsafe fn dispatch(&self, pipeline: vk::Pipeline, params: &[u8], groups: (u32, u32)) {
        if groups.0 == 0 || groups.1 == 0 {
            return;
        }
        self.device.cmd_bind_pipeline(
            self.command_buffer,
            vk::PipelineBindPoint::COMPUTE,
            pipeline,
        );
        self.device.cmd_push_constants(
            self.command_buffer,
            self.pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            params,
        );
        self.device
            .cmd_dispatch(self.command_buffer, groups.0, groups.1, 1);
    }

    unsafe fn submit_and_wait(&self) -> Result<(), String> {
        self.device
            .reset_fences(&[self.fence])
            .map_err(|error| format!("Vulkan fence reset: {error:?}"))?;
        let command_buffers = [self.command_buffer];
        let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
        let submits = [submit];
        self.device
            .queue_submit(self.queue, &submits, self.fence)
            .map_err(|error| format!("Vulkan submit: {error:?}"))?;
        self.device
            .wait_for_fences(&[self.fence], true, u64::MAX)
            .map_err(|error| format!("Vulkan fence wait: {error:?}"))?;
        Ok(())
    }

    unsafe fn destroy_buffers(&self, buffers: Buffers) {
        self.device.unmap_memory(buffers.out_mem);
        self.device.destroy_buffer(buffers.points, None);
        self.device.free_memory(buffers.points_mem, None);
        self.device.destroy_buffer(buffers.out, None);
        self.device.free_memory(buffers.out_mem, None);
        self.device.destroy_buffer(buffers.max, None);
        self.device.free_memory(buffers.max_mem, None);
    }

    unsafe fn destroy_pipelines(&self, pipelines: &PrecisionPipelines) {
        for pipeline in [
            pipelines.mandelbrot,
            pipelines.julia,
            pipelines.logistic,
            pipelines.buddha,
            pipelines.antibuddha,
            pipelines.paint_escape,
            pipelines.paint_hits,
            pipelines.max_hits,
        ] {
            self.device.destroy_pipeline(pipeline, None);
        }
    }
}

impl Backend for VulkanBackend {
    fn api(&self) -> ComputeApi {
        ComputeApi::Vulkan
    }

    fn name(&self) -> String {
        format!("Vulkan / {}", self.device_name)
    }

    fn supports_double(&self) -> bool {
        self.double_supported
    }

    fn run(&mut self, job: &Job) -> Result<Vec<u8>, String> {
        let geometry = geometry(job);
        self.configure(job)?;

        unsafe {
            self.record(job, &geometry)?;
            self.submit_and_wait()?;

            let buffers = self
                .buffers
                .as_ref()
                .ok_or_else(|| "Vulkan buffers not configured".to_string())?;
            let image = std::slice::from_raw_parts(buffers.out_ptr, self.host.len());
            self.host.copy_from_slice(image);
        }

        Ok(self.host.clone())
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(buffers) = self.buffers.take() {
                self.destroy_buffers(buffers);
            }
            self.destroy_pipelines(&self.pipelines_f32);
            if let Some(pipelines) = self.pipelines_f64.take() {
                self.destroy_pipelines(&pipelines);
            }
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn bytes_of<T>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>()) }
}

unsafe fn barrier(
    device: &Device,
    command_buffer: vk::CommandBuffer,
    source_stage: vk::PipelineStageFlags,
    destination_stage: vk::PipelineStageFlags,
    source_access: vk::AccessFlags,
    destination_access: vk::AccessFlags,
) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(source_access)
        .dst_access_mask(destination_access);
    device.cmd_pipeline_barrier(
        command_buffer,
        source_stage,
        destination_stage,
        vk::DependencyFlags::empty(),
        &[barrier],
        &[],
        &[],
    );
}

unsafe fn compute_barrier(device: &Device, command_buffer: vk::CommandBuffer) {
    barrier(
        device,
        command_buffer,
        vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::AccessFlags::SHADER_WRITE,
        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
    );
}

unsafe fn create_buffer(
    device: &Device,
    memory_properties: &vk::PhysicalDeviceMemoryProperties,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    properties: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
    let buffer = device
        .create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
        .map_err(|error| format!("Vulkan buffer: {error:?}"))?;

    let requirements = device.get_buffer_memory_requirements(buffer);
    let mut memory_type = None;
    for index in 0..memory_properties.memory_type_count {
        let supported = requirements.memory_type_bits & (1 << index) != 0;
        if supported
            && memory_properties.memory_types[index as usize]
                .property_flags
                .contains(properties)
        {
            memory_type = Some(index);
            break;
        }
    }

    let Some(memory_type) = memory_type else {
        device.destroy_buffer(buffer, None);
        return Err("Vulkan: no suitable memory type".to_string());
    };

    let memory = device
        .allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type),
            None,
        )
        .map_err(|error| {
            device.destroy_buffer(buffer, None);
            format!("Vulkan memory: {error:?}")
        })?;

    device
        .bind_buffer_memory(buffer, memory, 0)
        .map_err(|error| format!("Vulkan bind memory: {error:?}"))?;

    Ok((buffer, memory))
}

unsafe fn create_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    spv: &[u8],
) -> Result<vk::Pipeline, String> {
    let code = read_spv(&mut Cursor::new(spv)).map_err(|error| format!("SPIR-V read: {error}"))?;
    let module = device
        .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
        .map_err(|error| format!("Vulkan shader module: {error:?}"))?;

    let entry = CStr::from_bytes_with_nul(b"main\0").expect("static CStr");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);

    let result = device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
    device.destroy_shader_module(module, None);

    match result {
        Ok(mut pipelines) => Ok(pipelines.remove(0)),
        Err((_, error)) => Err(format!("Vulkan compute pipeline: {error:?}")),
    }
}

unsafe fn create_precision_pipelines(
    device: &Device,
    layout: vk::PipelineLayout,
    bits: u32,
) -> Result<PrecisionPipelines, String> {
    let (mandelbrot, julia, logistic, buddha, antibuddha, paint_escape, paint_hits, max_hits) =
        if bits == 32 {
            (
                SPV_ITER_MANDELBROT_32,
                SPV_ITER_JULIA_32,
                SPV_ITER_LOGISTIC_32,
                SPV_BUDDHA_32,
                SPV_ANTIBUDDHA_32,
                SPV_PAINT_ESCAPE_32,
                SPV_PAINT_HITS_32,
                SPV_MAX_32,
            )
        } else {
            (
                SPV_ITER_MANDELBROT_64,
                SPV_ITER_JULIA_64,
                SPV_ITER_LOGISTIC_64,
                SPV_BUDDHA_64,
                SPV_ANTIBUDDHA_64,
                SPV_PAINT_ESCAPE_64,
                SPV_PAINT_HITS_64,
                SPV_MAX_64,
            )
        };

    Ok(PrecisionPipelines {
        mandelbrot: create_pipeline(device, layout, mandelbrot)?,
        julia: create_pipeline(device, layout, julia)?,
        logistic: create_pipeline(device, layout, logistic)?,
        buddha: create_pipeline(device, layout, buddha)?,
        antibuddha: create_pipeline(device, layout, antibuddha)?,
        paint_escape: create_pipeline(device, layout, paint_escape)?,
        paint_hits: create_pipeline(device, layout, paint_hits)?,
        max_hits: create_pipeline(device, layout, max_hits)?,
    })
}
