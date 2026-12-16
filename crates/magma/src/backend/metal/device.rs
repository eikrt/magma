//! Device selection and the library of kernels.

use std::fmt::Write as _;
use std::sync::{Arc, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::sel;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLCompileOptions, MTLCopyAllDevices, MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily, MTLLanguageVersion, MTLLibrary,
    MTLResidencySet, MTLResidencySetDescriptor,
};

use super::buffer::Buffer;
use super::kernel::{Kernel, Recorder, Runner};
use crate::backend::gpu::{Device, GpuOptions, MatmulShape, Placement};
use crate::error::{Error, Result};
use crate::quant::grids;

const SOURCES: &[&str] = &[
    include_str!("../../../shaders/metal/common.metal"),
    include_str!("../../../shaders/metal/matmul.metal"),
    include_str!("../../../shaders/metal/attention.metal"),
    include_str!("../../../shaders/metal/elementwise.metal"),
    include_str!("../../../shaders/metal/delta.metal"),
    include_str!("../../../shaders/metal/experts.metal"),
    include_str!("../../../shaders/metal/streams.metal"),
    include_str!("../../../shaders/metal/sparse.metal"),
];

pub(super) fn metal_err(what: &str) -> impl FnOnce(Retained<NSError>) -> Error + '_ {
    move |e| Error::Gpu(format!("{what}: {}", e.localizedDescription()))
}

/// Memory that is left to Metal itself: commands fail without any.
const COMMAND_BYTES: u64 = 256 << 20;
/// Memory that optional buffers leave free.
const SPARE_BYTES: u64 = 2 * COMMAND_BYTES;

pub struct Gpu {
    pub(super) device: Retained<ProtocolObject<dyn MTLDevice>>,
    /// The compiled kernels, or why they are not.
    library: OnceLock<std::result::Result<Retained<ProtocolObject<dyn MTLLibrary>>, String>>,
    name: String,
    /// All buffers, which the system then keeps in memory. Without it, it compresses or swaps
    /// out weights that were loaded and not used yet, to read them back for the first step.
    /// Needs macOS 15.
    pub(super) resident: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
}

// SAFETY: residency sets, too, can be changed from any thread; devices and libraries can be used from any thread (Metal's documentation says so of
// both), and neither is modified after creation.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    /// The kernels, compiled on first use.
    pub(super) fn library(&self) -> Result<&ProtocolObject<dyn MTLLibrary>> {
        let compile = || {
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version3_0);
            let source = shape_macros() + &tables() + &SOURCES.join("\n");
            self.device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
                .map_err(|e| e.localizedDescription().to_string())
        };
        match self.library.get_or_init(compile) {
            Ok(library) => Ok(library),
            Err(e) => Err(Error::Gpu(format!("compiling the Metal kernels: {e}"))),
        }
    }
}

/// The shapes as macros for the kernels' source.
fn shape_macros() -> String {
    let mut text = String::new();
    for (name, s) in ["DECODE", "BATCH", "PROMPT", "SHARED"].iter().zip(Gpu::MATMUL.iter().chain(&Gpu::SHARED_EXPERTS)) {
        writeln!(
            text,
            "#define {name}_ROWS {}\n#define {name}_TOKS {}\n#define {name}_SETS {}\n#define {name}_GROUPS {}",
            s.rows,
            s.tokens,
            s.sets,
            s.local / 32
        )
        .expect("writing to a string");
    }
    text
}

/// The code books of the weight types that have one, as constants for the kernels' source.
/// Grid entries are spelled out as the magnitudes of their elements, four to a word.
fn tables() -> String {
    let mut text = String::new();
    let mut table = |name: &str, words: Vec<u32>| {
        writeln!(text, "constant uint {name}[] = {{{}}};", join(&words)).expect("writing to a string");
    };
    for (name, grid) in [
        ("IQ2_GRID_256", &grids::IQ2_GRID_256[..]),
        ("IQ2_GRID_512", &grids::IQ2_GRID_512),
        ("IQ2_GRID_1024", &grids::IQ2_GRID_1024),
    ] {
        let value = |entry: u16, j: usize| grids::IQ2_VALUES[(entry >> (2 * j)) as usize & 3];
        let words = |&entry: &u16| [0, 4].map(|at| u32::from_le_bytes(std::array::from_fn(|j| value(entry, at + j))));
        table(name, grid.iter().flat_map(words).collect());
    }
    let value = |entry: u16, j: usize| grids::IQ3_VALUES[(entry >> (3 * j)) as usize & 7];
    let word = |&entry: &u16| u32::from_le_bytes(std::array::from_fn(|j| value(entry, j)));
    table("IQ3_GRID_256", grids::IQ3_GRID_256.iter().map(word).collect());
    writeln!(text, "constant char IQ4_VALUES[] = {{{}}};", join(&grids::IQ4_VALUES)).expect("writing to a string");
    text
}

fn join(values: &[impl ToString]) -> String {
    values.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
}

impl Device for Gpu {
    const NAME: &'static str = "metal";
    const PIPELINE_NAME: &'static str = "metal+rpc";
    const TITLE: &'static str = "Metal";

    /// One or two tokens go through a kernel that multiplies row by row, which is as fast as
    /// the weights can be read; more go through ones that decode the weights once for a tile
    /// of tokens, small or large. Tuned on an M5 with `magma bench`; a simdgroup of the tile
    /// kernels has registers for eight 8x8 blocks of results, and is many times slower with
    /// more.
    const MATMUL: &'static [MatmulShape] = &[
        MatmulShape {
            suffix: "",
            min_tokens: 1,
            rows: 1,
            tokens: 1,
            sets: 2,
            local: 64,
        },
        MatmulShape {
            suffix: "_batch",
            min_tokens: 3,
            rows: 64,
            tokens: 8,
            sets: 1,
            local: 64,
        },
        MatmulShape {
            suffix: "_prompt",
            min_tokens: 9,
            rows: 64,
            tokens: 16,
            sets: 1,
            local: 128,
        },
    ];

    /// Decoding the weights takes most of the time, above all for types with a grid.
    const SHARED_EXPERTS: Option<MatmulShape> = Some(MatmulShape {
        suffix: "_shared",
        min_tokens: 8,
        rows: 64,
        tokens: 8,
        sets: 1,
        local: 64,
    });

    /// The tokens of the small tile.
    const TOKEN_GROUP: usize = 8;

    /// So that they read the cache once for all of them.
    const ATTN_TOKENS: usize = 8;

    type Buffer = Buffer;
    type Kernel = Kernel;
    type Recorder<'a> = Recorder<'a>;
    type Runner = Runner;

    /// Metal's validation is a property of the whole process, so it cannot be turned on here,
    /// only asked for.
    fn new(options: &GpuOptions) -> Result<Self> {
        if options.validation && std::env::var_os("MTL_DEBUG_LAYER").is_none_or(|v| v == "0") {
            return Err(Error::Gpu(
                "validation was requested, but Metal only validates programs that are started with MTL_DEBUG_LAYER=1 \
                 in their environment (and MTL_SHADER_VALIDATION=1 for the kernels)"
                    .into(),
            ));
        }
        let device = match options.device_index {
            None => MTLCreateSystemDefaultDevice().ok_or_else(|| Error::Gpu("there is no Metal device".into()))?,
            Some(i) => {
                let devices = MTLCopyAllDevices();
                if i >= devices.count() {
                    return Err(Error::Gpu(format!("there is no Metal device with index {i} ({} found)", devices.count())));
                }
                devices.objectAtIndex(i)
            }
        };
        let name = device.name().to_string();
        // The first with 32 threads per simdgroup, SIMD matrices and unified memory on a Mac.
        if !device.supportsFamily(MTLGPUFamily::Apple7) {
            return Err(Error::Gpu(format!("{name} is not supported: the Metal backend needs Apple silicon (M1 or later)")));
        }
        let resident = if device.respondsToSelector(sel!(newResidencySetWithDescriptor:error:)) {
            device.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new()).ok()
        } else {
            None
        };
        Ok(Self {
            device,
            resident,
            library: OnceLock::new(),
            name,
        })
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn device_local_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// Beyond it, commands fail or the whole system slows down.
    fn memory_limit(&self) -> Option<u64> {
        Some(self.device_local_bytes().saturating_sub(COMMAND_BYTES))
    }

    fn can_spare(&self, size: u64) -> bool {
        self.device.currentAllocatedSize() as u64 + size + SPARE_BYTES <= self.device_local_bytes()
    }

    /// Metal ends the process when validation fails.
    fn validation_issues(&self) -> usize {
        0
    }

    fn buffer(self: &Arc<Self>, size: u64, _placement: Placement) -> Result<Buffer> {
        Buffer::new(self, size)
    }

    /// Without `local`, the kernel's source says how many threads a threadgroup has.
    fn kernel(self: &Arc<Self>, name: &str, n_bindings: usize, push_size: usize, local: Option<u32>) -> Result<Kernel> {
        Kernel::new(self, name, n_bindings, push_size, local)
    }

    fn runner(self: &Arc<Self>) -> Result<Runner> {
        Runner::new(self)
    }
}
