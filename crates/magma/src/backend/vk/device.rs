//! Vulkan instance, device selection and the logical device.

use std::ffi::{CStr, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;

use super::buffer::Buffer;
use super::kernel::{Kernel, MATMUL_BATCH, MATMUL_DECODE, Recorder, Runner, SHADERS};
use crate::backend::gpu::{Device, GpuOptions, MatmulShape, Placement};
use crate::error::{Error, Result};

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

pub(crate) fn vk_err(what: &str) -> impl FnOnce(vk::Result) -> Error + '_ {
    move |e| Error::Gpu(format!("{what}: {e}"))
}

/// Invocations per workgroup of the decode-shaped and of the batch-shaped matmul kernels.
const MATMUL_LOCAL: u32 = 64;
const MATMUL_LOCAL_BATCH: u32 = 32;

// Each invocation below `rows * tokens` reduces one output of its set.
const _: () = assert!(MATMUL_DECODE.0 * MATMUL_DECODE.1 * MATMUL_DECODE.2 <= MATMUL_LOCAL);
const _: () = assert!(MATMUL_BATCH.0 * MATMUL_BATCH.1 * MATMUL_BATCH.2 <= MATMUL_LOCAL_BATCH);
const _: () = assert!(MATMUL_LOCAL % MATMUL_DECODE.2 == 0);
const _: () = assert!(MATMUL_LOCAL_BATCH % MATMUL_BATCH.2 == 0);

/// Counts validation messages of severity warning or error.
struct DebugState {
    issues: AtomicUsize,
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: Vulkan passes a valid callback-data pointer for the duration of the call, and
    // `user` is the `DebugState` owned by the `Gpu` that registered this callback, which
    // outlives the messenger.
    let (message, state) = unsafe {
        let data = &*data;
        let message = if data.p_message.is_null() {
            std::borrow::Cow::Borrowed("")
        } else {
            CStr::from_ptr(data.p_message).to_string_lossy()
        };
        (message, &*(user as *const DebugState))
    };
    state.issues.fetch_add(1, Ordering::Relaxed);
    eprintln!("[vulkan {severity:?}] {message}");
    vk::FALSE
}

/// A logical device with one compute queue. Shared by everything that owns GPU objects.
pub struct Gpu {
    // Kept alive for the lifetime of the instance: it owns the loaded library.
    _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) device: ash::Device,
    pub(crate) push_descriptor: ash::khr::push_descriptor::Device,
    pub(crate) queue: vk::Queue,
    pub(crate) queue_family: u32,
    pub(crate) memory: vk::PhysicalDeviceMemoryProperties,
    pub(crate) limits: vk::PhysicalDeviceLimits,
    name: String,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT, Box<DebugState>)>,
}

impl Device for Gpu {
    const NAME: &'static str = "vulkan";
    const PIPELINE_NAME: &'static str = "vulkan+rpc";
    const TITLE: &'static str = "Vulkan";
    const GRID_AFTER_WEIGHTS: bool = true;

    /// Batches use the kernels that share weight decoding between tokens, also when they are
    /// smaller than a workgroup's share of tokens; single tokens the ones that share
    /// activation loads between rows.
    const MATMUL: &'static [MatmulShape] = &[
        MatmulShape {
            suffix: "",
            min_tokens: 1,
            rows: MATMUL_DECODE.0,
            tokens: MATMUL_DECODE.1,
            sets: MATMUL_DECODE.2,
            local: MATMUL_LOCAL,
        },
        MatmulShape {
            suffix: "_batch",
            min_tokens: 2,
            rows: MATMUL_BATCH.0,
            tokens: MATMUL_BATCH.1,
            sets: MATMUL_BATCH.2,
            local: MATMUL_LOCAL_BATCH,
        },
    ];

    /// The matmul kernels work on tokens in groups of this many: a step of five tokens costs
    /// about as much as one of eight (`magma bench --branches` shows it).
    const TOKEN_GROUP: usize = 4;

    const ATTN_TOKENS: usize = 1;

    type Buffer = Buffer;
    type Kernel = Kernel;
    type Recorder<'a> = Recorder<'a>;
    type Runner = Runner;

    /// Without a device index, picks a discrete GPU if there is one. Validation needs the
    /// Khronos validation layer.
    fn new(options: &GpuOptions) -> Result<Self> {
        if SHADERS.is_empty() {
            return Err(Error::Gpu(
                "this build has no Vulkan shaders, because there was no `glslc` (from shaderc) to compile them; \
                 build again with the GLSLC environment variable naming it"
                    .into(),
            ));
        }
        // SAFETY: loading the system Vulkan loader runs its initialisers; there is no other
        // way to obtain an entry point.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| {
            Error::Gpu(format!(
                "could not load the Vulkan loader (libvulkan): {e}. Is a Vulkan driver installed \
                 and the loader on the library path?"
            ))
        })?;

        let mut layers = Vec::new();
        let mut extensions = Vec::new();
        if options.validation {
            // SAFETY: plain enumeration call on a valid entry.
            let available = unsafe { entry.enumerate_instance_layer_properties() }
                .map_err(vk_err("enumerating instance layers"))?;
            let found = available
                .iter()
                .any(|l| l.layer_name_as_c_str() == Ok(VALIDATION_LAYER));
            if !found {
                return Err(Error::Gpu(
                    "validation was requested but VK_LAYER_KHRONOS_validation is not installed \
                     (inside `nix develop` it is)"
                        .into(),
                ));
            }
            layers.push(VALIDATION_LAYER.as_ptr());
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }

        let app = vk::ApplicationInfo::default()
            .application_name(c"magma")
            .api_version(vk::API_VERSION_1_2);
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        // SAFETY: `info` and everything it points to live until the call returns.
        let instance = unsafe { entry.create_instance(&info, None) }
            .map_err(vk_err("creating the Vulkan instance"))?;

        // From here on, failures must destroy what was created; `Partial` does that on drop.
        let mut partial = Partial {
            instance: Some(instance),
            debug: None,
        };
        let instance = partial.instance.as_ref().expect("just set");

        if options.validation {
            let state = Box::new(DebugState {
                issues: AtomicUsize::new(0),
            });
            let loader = ash::ext::debug_utils::Instance::new(&entry, instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback))
                .user_data(&*state as *const DebugState as *mut c_void);
            // SAFETY: the callback and its user data stay valid until the messenger is
            // destroyed (the boxed state is stored next to it).
            let messenger = unsafe { loader.create_debug_utils_messenger(&info, None) }
                .map_err(vk_err("creating the debug messenger"))?;
            partial.debug = Some((loader, messenger, state));
        }

        // SAFETY: enumeration and property queries on a valid instance.
        let physical = unsafe { instance.enumerate_physical_devices() }
            .map_err(vk_err("enumerating physical devices"))?;
        let mut candidates = Vec::new();
        for (index, &pd) in physical.iter().enumerate() {
            // SAFETY: `pd` comes from this instance.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = props
                .device_name_as_c_str()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            match check_device(instance, pd, &props) {
                Ok(queue_family) => candidates.push((index, pd, props, name, queue_family)),
                Err(reason) => {
                    if options.device_index == Some(index) {
                        return Err(Error::Gpu(format!("device {index} ({name}) is unusable: {reason}")));
                    }
                }
            }
        }
        let chosen = match options.device_index {
            Some(i) => candidates.into_iter().find(|c| c.0 == i).ok_or_else(|| {
                Error::Gpu(format!("there is no Vulkan device with index {i} ({} found)", physical.len()))
            })?,
            None => {
                let rank = |t: vk::PhysicalDeviceType| match t {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                    _ => 3,
                };
                candidates
                    .into_iter()
                    .min_by_key(|c| rank(c.2.device_type))
                    .ok_or_else(|| {
                        Error::Gpu(
                            "no usable Vulkan device (need Vulkan 1.2, a compute queue and \
                             VK_KHR_push_descriptor)"
                                .into(),
                        )
                    })?
            }
        };
        let (_, pd, props, name, queue_family) = chosen;

        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let device_extensions = [ash::khr::push_descriptor::NAME.as_ptr()];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&device_extensions);
        // SAFETY: `pd` belongs to `instance`; the create info outlives the call.
        let device = unsafe { instance.create_device(pd, &info, None) }
            .map_err(vk_err("creating the logical device"))?;
        // SAFETY: queue family and index 0 were requested above.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        // SAFETY: property query on a valid physical device.
        let memory = unsafe { instance.get_physical_device_memory_properties(pd) };
        let push_descriptor = ash::khr::push_descriptor::Device::new(instance, &device);

        Ok(Self {
            instance: partial.instance.take().expect("still owned"),
            debug: partial.debug.take(),
            _entry: entry,
            device,
            push_descriptor,
            queue,
            queue_family,
            memory,
            limits: props.limits,
            name,
        })
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn validation_issues(&self) -> usize {
        self.debug
            .as_ref()
            .map_or(0, |d| d.2.issues.load(Ordering::Relaxed))
    }

    /// Total size of device-local heaps, in bytes.
    fn device_local_bytes(&self) -> u64 {
        self.memory.memory_heaps[..self.memory.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .sum()
    }
    fn buffer(self: &Arc<Self>, size: u64, placement: Placement) -> Result<Buffer> {
        Buffer::new(self, size, placement)
    }

    /// `local` becomes specialization constant 0.
    fn kernel(self: &Arc<Self>, name: &str, n_bindings: usize, push_size: usize, local: Option<u32>) -> Result<Kernel> {
        Kernel::new(self, name, n_bindings, push_size, local)
    }

    fn runner(self: &Arc<Self>) -> Result<Runner> {
        Runner::new(self)
    }
}

impl Gpu {
    /// Index of a memory type allowed by `type_bits` having all of `flags`.
    pub(crate) fn memory_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory.memory_type_count).find(|&i| {
            type_bits & (1 << i) != 0
                && self.memory.memory_types[i as usize].property_flags.contains(flags)
        })
    }
}

/// Returns the compute queue family if the device can run the backend.
fn check_device(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
) -> std::result::Result<u32, String> {
    if props.api_version < vk::API_VERSION_1_2 {
        return Err("Vulkan 1.2 is not supported".into());
    }
    // SAFETY: queries on a physical device of this instance.
    let extensions = unsafe { instance.enumerate_device_extension_properties(pd) }
        .map_err(|e| format!("enumerating extensions: {e}"))?;
    if !extensions
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::push_descriptor::NAME))
    {
        return Err("VK_KHR_push_descriptor is not supported".into());
    }
    if props.limits.max_compute_work_group_invocations < 64
        || props.limits.max_compute_work_group_size[0] < 64
    {
        return Err("compute workgroups of 64 invocations are not supported".into());
    }
    // SAFETY: as above.
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    families
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .map(|i| i as u32)
        .ok_or_else(|| "no compute queue".to_string())
}

/// Owns the instance (and debug messenger) while `Gpu::new` can still fail.
struct Partial {
    instance: Option<ash::Instance>,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT, Box<DebugState>)>,
}

impl Drop for Partial {
    fn drop(&mut self) {
        // SAFETY: the messenger and instance were created by us and nothing else uses them
        // once construction has failed.
        unsafe {
            if let Some((loader, messenger, _)) = self.debug.take() {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            if let Some(instance) = self.instance.take() {
                instance.destroy_instance(None);
            }
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: every object created from the device holds an `Arc<Gpu>`, so by the time
        // this runs they have all been destroyed. Waiting for idle makes sure no submitted
        // work still references the device.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            if let Some((loader, messenger, _)) = self.debug.take() {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
