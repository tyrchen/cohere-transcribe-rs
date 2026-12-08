//! Core `objc2-metal` wrappers: [`MetalContext`], [`MetalResidencySet`], [`MetalBuffer`],
//! [`ScratchArena`], and single-command-buffer [`CommandBatch`].

use std::{collections::HashMap, ffi::c_void, ptr::NonNull, sync::Mutex};

use dispatch2::DispatchData;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResource, MTLResourceOptions, MTLSize,
};

use crate::{EMBEDDED_METALLIB, MetalError};

/// Shared Metal GPU device, command queue, embedded AOT shader library, and pipeline cache.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipelines: Mutex<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    supports_nax: bool,
}

impl std::fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalContext")
            .field("device_name", &self.device_name())
            .field("metallib_kb", &(EMBEDDED_METALLIB.len() / 1024))
            .field("supports_nax", &self.supports_nax)
            .finish()
    }
}

// SAFETY: MTLDevice, MTLCommandQueue, and MTLLibrary are thread-safe Apple Metal protocol objects.
unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    /// Initializes the default Apple Silicon Metal GPU device and loads the embedded `.metallib`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new() -> Result<Self, MetalError> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| MetalError::Init("failed to create MTLCommandQueue".to_owned()))?;
        let data = DispatchData::from_bytes(EMBEDDED_METALLIB);
        let library = device
            .newLibraryWithData_error(&data)
            .map_err(|e| MetalError::Init(format!("failed to load embedded metallib: {e}")))?;

        let name = device.name().to_string();
        let has_nax_fn = library
            .newFunctionWithName(&NSString::from_str("bf16_gemm_nax"))
            .is_some();
        let supports_nax = has_nax_fn && (name.contains("M5") || name.contains("M6"));

        Ok(Self {
            device,
            queue,
            library,
            pipelines: Mutex::new(HashMap::new()),
            supports_nax,
        })
    }

    /// Human-readable GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Recommended maximum GPU working set in MiB.
    #[must_use]
    pub fn recommended_max_working_set_mib(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize() / (1024 * 1024)
    }

    /// Embedded AOT `.metallib` size in KiB.
    #[must_use]
    pub fn aot_metallib_kb(&self) -> usize {
        EMBEDDED_METALLIB.len() / 1024
    }

    /// Whether Metal 4 NAX tensor matmul acceleration is active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.supports_nax
    }

    /// Allocates a unified-memory `MTLBuffer` (`StorageModeShared`) of `byte_len` bytes (minimum
    /// 16).
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn alloc_buffer(&self, byte_len: usize) -> Result<MetalBuffer, MetalError> {
        let size = byte_len.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| MetalError::Init(format!("failed to allocate {size}-byte MTLBuffer")))?;
        Ok(MetalBuffer {
            raw,
            byte_len: size,
        })
    }

    /// Allocates a unified-memory `MTLBuffer` initialized with `bytes`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<MetalBuffer, MetalError> {
        let buf = self.alloc_buffer(bytes.len())?;
        if !bytes.is_empty() {
            buf.write_bytes(0, bytes)?;
        }
        Ok(buf)
    }

    /// Allocates a unified-memory `MTLBuffer` initialized with `slice` of `T`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn buffer_from_slice<T: Copy>(&self, slice: &[T]) -> Result<MetalBuffer, MetalError> {
        let byte_len = std::mem::size_of_val(slice);
        let buf = self.alloc_buffer(byte_len)?;
        if byte_len > 0 {
            let src = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) };
            buf.write_bytes(0, src)?;
        }
        Ok(buf)
    }

    /// Creates a new [`MetalResidencySet`] and attaches it to the command queue upon commit.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if descriptor/set creation fails.
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        let desc = MTLResidencySetDescriptor::new();
        unsafe {
            desc.setInitialCapacity(initial_capacity.max(16));
        }
        let set = self
            .device
            .newResidencySetWithDescriptor_error(&desc)
            .map_err(|e| MetalError::Init(format!("failed to create MTLResidencySet: {e}")))?;
        Ok(MetalResidencySet {
            set,
            total_bytes: 0,
        })
    }

    /// Attaches a committed [`MetalResidencySet`] to the command queue.
    pub fn attach_residency_set(&self, residency: &MetalResidencySet) {
        self.queue.addResidencySet(&residency.set);
    }

    /// Detaches a [`MetalResidencySet`] from the command queue (releasing wired GPU pages).
    pub fn detach_residency_set(&self, residency: &MetalResidencySet) {
        self.queue.removeResidencySet(&residency.set);
    }

    /// Compiles/retrieves a cached `MTLComputePipelineState` for `name`.
    ///
    /// # Errors
    /// Returns [`MetalError::MissingKernel`] or [`MetalError::Init`].
    pub fn pipeline(
        &self,
        name: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError> {
        let mut guard = self
            .pipelines
            .lock()
            .map_err(|_| MetalError::Init("pipeline mutex poisoned".to_owned()))?;
        if let Some(p) = guard.get(name) {
            return Ok(p.clone());
        }
        let func = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| MetalError::MissingKernel(name.to_owned()))?;
        let pso = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| MetalError::Init(format!("pipeline compile failed for '{name}': {e}")))?;
        guard.insert(name.to_owned(), pso.clone());
        Ok(pso)
    }

    /// Starts a new [`CommandBatch`] encoding multiple compute dispatches into one
    /// `MTLCommandBuffer`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if command buffer or encoder creation fails.
    pub fn begin_batch(&self) -> Result<CommandBatch, MetalError> {
        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| MetalError::Init("failed to create MTLCommandBuffer".to_owned()))?;
        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
            MetalError::Init("failed to create MTLComputeCommandEncoder".to_owned())
        })?;
        Ok(CommandBatch { cmd, enc })
    }
}

/// Unified-memory Metal buffer wrapper with safe typed read/write helpers.
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    byte_len: usize,
}

impl std::fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    /// Total allocated size in bytes.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Exposes the raw `MTLBuffer` protocol reference inside this crate.
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    /// Writes `data` at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `byte_offset + data.len() > byte_len`.
    pub fn write_bytes(&self, byte_offset: usize, data: &[u8]) -> Result<(), MetalError> {
        if byte_offset.saturating_add(data.len()) > self.byte_len {
            return Err(MetalError::Shape(format!(
                "write out of bounds: offset={byte_offset} len={} capacity={}",
                data.len(),
                self.byte_len
            )));
        }
        let ptr = self.raw.contents().as_ptr().cast::<u8>();
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(byte_offset), data.len());
        }
        Ok(())
    }

    /// Reads `T` elements into a new `Vec<T>` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn read_vec<T: Copy + Default>(
        &self,
        byte_offset: usize,
        count: usize,
    ) -> Result<Vec<T>, MetalError> {
        let bytes = count.saturating_mul(std::mem::size_of::<T>());
        if byte_offset.saturating_add(bytes) > self.byte_len {
            return Err(MetalError::Shape(format!(
                "read out of bounds: offset={byte_offset} bytes={bytes} capacity={}",
                self.byte_len
            )));
        }
        let mut out = vec![T::default(); count];
        if bytes > 0 {
            let ptr = self.raw.contents().as_ptr().cast::<u8>();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ptr.add(byte_offset),
                    out.as_mut_ptr().cast::<u8>(),
                    bytes,
                );
            }
        }
        Ok(out)
    }

    /// Writes a typed slice `T` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn write_slice<T: Copy>(&self, byte_offset: usize, slice: &[T]) -> Result<(), MetalError> {
        let bytes = std::mem::size_of_val(slice);
        let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), bytes) };
        self.write_bytes(byte_offset, raw)
    }
}

/// Manages GPU residency (`MTLResidencySet`) for all persistent model weights and static KV caches.
pub struct MetalResidencySet {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    total_bytes: u64,
}

impl std::fmt::Debug for MetalResidencySet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalResidencySet")
            .field("total_mib", &(self.total_bytes / (1024 * 1024)))
            .finish()
    }
}

unsafe impl Send for MetalResidencySet {}
unsafe impl Sync for MetalResidencySet {}

impl MetalResidencySet {
    /// Adds `buf` to the residency set.
    pub fn add_buffer(&mut self, buf: &MetalBuffer) {
        let res: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(buf.raw());
        let alloc: &ProtocolObject<dyn objc2_metal::MTLAllocation> = ProtocolObject::from_ref(res);
        self.set.addAllocation(alloc);
        self.total_bytes = self.total_bytes.saturating_add(buf.byte_len() as u64);
    }

    /// Commits residency and requests GPU pages.
    pub fn commit(&self) {
        self.set.commit();
        self.set.requestResidency();
    }

    /// Total resident bytes tracked in this set.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Total resident MiB tracked in this set.
    #[must_use]
    pub const fn total_mib(&self) -> u64 {
        self.total_bytes / (1024 * 1024)
    }
}

/// Pre-allocated bump-reset scratch arena inside a single `MTLBuffer` (zero runtime allocations).
#[derive(Debug)]
pub struct ScratchArena {
    buf: MetalBuffer,
    cursor: usize,
}

/// A view (`buffer`, `byte_offset`, `byte_len`) into a [`ScratchArena`] or standalone
/// [`MetalBuffer`].
#[derive(Debug, Clone, Copy)]
pub struct BufferSlice<'a> {
    /// Backing Metal buffer.
    pub buffer: &'a MetalBuffer,
    /// Byte offset inside `buffer`.
    pub offset: usize,
    /// Logical byte length.
    pub len: usize,
}

impl<'a> BufferSlice<'a> {
    /// Wraps an entire [`MetalBuffer`] at offset 0.
    #[must_use]
    pub const fn whole(buffer: &'a MetalBuffer) -> Self {
        Self {
            buffer,
            offset: 0,
            len: buffer.byte_len(),
        }
    }
}

impl ScratchArena {
    /// Allocates a static GPU scratch arena of `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn new(ctx: &MetalContext, byte_len: usize) -> Result<Self, MetalError> {
        Ok(Self {
            buf: ctx.alloc_buffer(byte_len)?,
            cursor: 0,
        })
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Current cursor offset (for scoped save/restore).
    #[must_use]
    pub const fn mark(&self) -> usize {
        self.cursor
    }

    /// Restores the bump cursor to a previously saved mark.
    pub fn restore(&mut self, mark: usize) {
        self.cursor = mark;
    }

    /// Allocates a 256-byte-aligned slice of `byte_len` bytes from the arena.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if the arena capacity would be exceeded.
    pub fn alloc(&mut self, byte_len: usize) -> Result<usize, MetalError> {
        let aligned = (self.cursor + 255) & !255;
        let end = aligned.saturating_add(byte_len.max(16));
        if end > self.buf.byte_len() {
            return Err(MetalError::Shape(format!(
                "ScratchArena overflow: need {end} bytes, capacity {} bytes",
                self.buf.byte_len()
            )));
        }
        self.cursor = end;
        Ok(aligned)
    }

    /// Returns the underlying buffer.
    #[must_use]
    pub const fn buffer(&self) -> &MetalBuffer {
        &self.buf
    }
}

/// Encodes many compute dispatches into a single `MTLCommandBuffer` and commits once.
pub struct CommandBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl std::fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandBatch").finish()
    }
}

impl CommandBatch {
    /// Binds a compute pipeline state.
    pub fn set_pipeline(&self, pso: &ProtocolObject<dyn MTLComputePipelineState>) {
        self.enc.setComputePipelineState(pso);
    }

    /// Binds a buffer at `index` with `offset`.
    pub fn set_buffer(&self, index: usize, buf: &MetalBuffer, offset: usize) {
        unsafe {
            self.enc
                .setBuffer_offset_atIndex(Some(buf.raw()), offset, index);
        }
    }

    /// Binds inline scalar bytes (`constant T&`) at `index`.
    pub fn set_bytes<T: Copy>(&self, index: usize, val: &T) {
        let ptr = NonNull::from(val).cast::<c_void>();
        unsafe {
            self.enc
                .setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
        }
    }

    /// Dispatches exact thread grid (`dispatchThreads`).
    pub fn dispatch_threads(&self, grid: (usize, usize, usize), tg: (usize, usize, usize)) {
        let g = MTLSize {
            width: grid.0.max(1),
            height: grid.1.max(1),
            depth: grid.2.max(1),
        };
        let t = MTLSize {
            width: tg.0.max(1),
            height: tg.1.max(1),
            depth: tg.2.max(1),
        };
        self.enc.dispatchThreads_threadsPerThreadgroup(g, t);
    }

    /// Dispatches explicit threadgroup count (`dispatchThreadgroups`).
    pub fn dispatch_threadgroups(&self, groups: (usize, usize, usize), tg: (usize, usize, usize)) {
        let g = MTLSize {
            width: groups.0.max(1),
            height: groups.1.max(1),
            depth: groups.2.max(1),
        };
        let t = MTLSize {
            width: tg.0.max(1),
            height: tg.1.max(1),
            depth: tg.2.max(1),
        };
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(g, t);
    }

    /// Ends encoding, commits the command buffer, and waits synchronously until GPU completion.
    pub fn commit_and_wait(self) {
        self.enc.endEncoding();
        self.cmd.commit();
        self.cmd.waitUntilCompleted();
    }
}
