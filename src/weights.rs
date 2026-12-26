//! Locked read-only weight residency mapping and shared file advisory locking.
//!
//! Maps model files read-only (`mmap`), applies best-effort huge page hints (`madvise`),
//! locks weights permanently into physical RAM (`mlock`), and holds shared advisory locks
//! (`flock(LOCK_SH)`) to prevent concurrent garbage collection deletions (ADR-037, ADR-040).

use std::collections::BTreeMap;
use std::fs::File;
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use jero_core::QuantType;
use jero_core::ipc::shm::DEFAULT_LIMIT_MEMLOCK_BYTES;
use jero_core::{
    ArchRecipe, GGUF_MAGIC, GgufFile, K3Error, ModelMetadata, ModelWeights, SafeTensorsFile,
    TensorDescriptor, TensorView,
};
#[cfg(feature = "jero-kernels-rvv")]
use jero_kernels_rvv::repack::{
    Aligned128, BlockScaledTileLayout, PackedNibbleMatrix, RepackedWeight, repack_into_tile_range,
    repack_nibble_into_tile_range,
};

use crate::affinity::WorkerPool;
use crate::capability::{
    extract_sidecar_usize, verify_model_capabilities, verify_safetensors_capabilities_with_sidecar,
};
use crate::memory::{
    MemoryFootprint, MemoryInspector, MemoryResidencyMode, SystemMemoryInspector,
    check_demand_paged_admission_with, check_memory_admission_with, system_page_size,
};

/// Detected binary container format backing [`LockedModelWeights`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelContainerFormat {
    /// GGUF v3 binary container (`GGUF` magic `0x4655_4747`).
    Gguf,
    /// Hugging Face `SafeTensors` binary container.
    SafeTensors,
}

impl ModelContainerFormat {
    /// Detects the binary container format from raw leading file bytes (`GGUF` magic vs `SafeTensors`).
    #[must_use]
    pub fn detect(bytes: &[u8]) -> Self {
        if bytes.len() >= 4
            && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == GGUF_MAGIC
        {
            Self::Gguf
        } else {
            Self::SafeTensors
        }
    }
}

/// Zero-copy parsed container view over either a [`GgufFile`] or a [`SafeTensorsFile`].
#[derive(Debug)]
pub enum ParsedModelContainer<'a> {
    /// Parsed GGUF v3 checkpoint.
    Gguf(GgufFile<'a>),
    /// Parsed `SafeTensors` checkpoint.
    SafeTensors(SafeTensorsFile<'a>),
}

impl<'a> ParsedModelContainer<'a> {
    /// Parses a memory-mapped checkpoint slice by inspecting magic bytes (`GGUF` vs `SafeTensors`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] or [`K3Error::CapabilityMismatch`] on malformed input.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, K3Error> {
        match ModelContainerFormat::detect(bytes) {
            ModelContainerFormat::Gguf => Ok(Self::Gguf(GgufFile::parse(bytes)?)),
            ModelContainerFormat::SafeTensors => {
                Ok(Self::SafeTensors(SafeTensorsFile::from_bytes(bytes)?))
            }
        }
    }

    /// Returns the detected container format.
    #[must_use]
    pub const fn format(&self) -> ModelContainerFormat {
        match self {
            Self::Gguf(_) => ModelContainerFormat::Gguf,
            Self::SafeTensors(_) => ModelContainerFormat::SafeTensors,
        }
    }

    /// Returns the extracted [`ModelMetadata`] regardless of container format.
    #[must_use]
    pub const fn metadata(&self) -> &ModelMetadata {
        match self {
            Self::Gguf(gguf) => gguf.metadata(),
            Self::SafeTensors(st) => st.metadata(),
        }
    }

    /// Returns the inner [`GgufFile`] when this container is GGUF.
    #[must_use]
    pub const fn as_gguf(&self) -> Option<&GgufFile<'a>> {
        match self {
            Self::Gguf(gguf) => Some(gguf),
            Self::SafeTensors(_) => None,
        }
    }

    /// Returns the inner [`SafeTensorsFile`] when this container is `SafeTensors`.
    #[must_use]
    pub const fn as_safetensors(&self) -> Option<&SafeTensorsFile<'a>> {
        match self {
            Self::Gguf(_) => None,
            Self::SafeTensors(st) => Some(st),
        }
    }
}

impl ModelWeights for ParsedModelContainer<'_> {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        match self {
            Self::Gguf(gguf) => gguf.tensor(name),
            Self::SafeTensors(st) => st.tensor(name),
        }
    }

    fn tensor_count(&self) -> usize {
        match self {
            Self::Gguf(gguf) => gguf.tensor_count(),
            Self::SafeTensors(st) => st.tensor_count(),
        }
    }

    fn total_weight_bytes(&self) -> usize {
        match self {
            Self::Gguf(gguf) => gguf.total_weight_bytes(),
            Self::SafeTensors(st) => st.total_weight_bytes(),
        }
    }
}

static ACTIVE_LOCKED_MODEL_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Telemetry summary describing model-scoped repacked weight residency and reuse counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RepackSummary {
    /// Number of 2D linear matrices currently retained in the model-scoped repack store.
    pub tensors_repacked: usize,
    /// Total resident heap bytes held by repacked matrix buffers (`0` when cleared or downgraded).
    pub resident_bytes: usize,
    /// Number of full load/prepare repack passes executed for this model instance (`<= 1` across repeated prompts).
    pub build_count: usize,
    /// Number of lookup/prepare calls satisfied from already-resident repacked tensors.
    pub hit_count: usize,
    /// Number of lookup/prepare calls that missed before population.
    pub miss_count: usize,
    /// `true` when eager repacking was disabled under memory/memlock pressure (`eager_repack_enabled == false`).
    pub downgraded: bool,
}

/// Model-scoped repacked weight representation retained for a single [`LockedModelWeights`] instance.
#[cfg(feature = "jero-kernels-rvv")]
#[derive(Debug)]
pub enum RepackedTensorEntry {
    /// Compact 4-bit nibble tile layout (`Q4_0`, `IQ4_NL`, `Q4_1`, `Q4_K_M`) for `XSMTVDotII` / `smt.vpack.vv`.
    Nibble(PackedNibbleMatrix),
    /// Block-scaled `i8` tile layout (`Q8_0`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, etc.).
    BlockScaled(RepackedWeight),
}

/// Returns whether a `BlockScaled` repacked representation for `quant` allocates
/// an asymmetric block-`mins` `f32` buffer alongside `scales`.
#[must_use]
pub(crate) const fn block_scaled_quant_has_mins(quant: QuantType) -> bool {
    matches!(
        quant,
        QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q4_1 | QuantType::Q5_1 | QuantType::Q2_K
    )
}

/// Disambiguates `(rows, cols)` for a 2D weight tensor using GGUF `[cols, rows]` layout rules.
#[must_use]
pub(crate) fn matrix_dims_for_repack(shape: &[usize], quant: QuantType) -> Option<(usize, usize)> {
    if shape.len() != 2 {
        return None;
    }
    let (d0, d1) = (shape[0], shape[1]);
    let blk = quant.block_elements().max(1);
    if d1 % blk == 0 && d0 % blk != 0 {
        Some((d0, d1))
    } else {
        Some((d1, d0))
    }
}

/// Returns whether a tensor descriptor should be included in model repack estimation/preparation.
#[cfg(feature = "jero-kernels-rvv")]
#[must_use]
pub(crate) fn is_repackable_tensor_spec(name: &str, shape: &[usize], quant: QuantType) -> bool {
    if shape.len() != 2 {
        return false;
    }
    if name.contains("token_embd")
        || name.contains("position_embd")
        || name.ends_with("norm.weight")
    {
        return false;
    }
    let supported_quant = matches!(
        quant,
        QuantType::Q4_0
            | QuantType::IQ4_NL
            | QuantType::Q4_1
            | QuantType::Q4_K_M
            | QuantType::Q8_0
            | QuantType::Q5_0
            | QuantType::Q5_1
            | QuantType::Q2_K
            | QuantType::Q3_K
            | QuantType::Q5_K
            | QuantType::Q6_K
            | QuantType::TQ1_0
            | QuantType::TQ2_0
            | QuantType::I2_S
    );
    if !supported_quant {
        return false;
    }
    let blk = quant.block_elements().max(1);
    shape[0].is_multiple_of(blk) || shape[1].is_multiple_of(blk)
}

#[cfg(feature = "jero-kernels-rvv")]
impl RepackedTensorEntry {
    /// Returns the approximate resident heap payload size in bytes for this entry.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        match self {
            Self::Nibble(m) => m.resident_bytes(),
            Self::BlockScaled(w) => {
                let group = w.group_size();
                if w.n_tiles() == 0 || group == 0 {
                    return w.aligned_bytes();
                }
                let meta_scales = w.n_tiles() * (w.k_padded() / group) * 8 * size_of::<f32>();
                let meta_mins = if block_scaled_quant_has_mins(w.quant()) {
                    meta_scales
                } else {
                    0
                };
                w.aligned_bytes()
                    .saturating_add(meta_scales)
                    .saturating_add(meta_mins)
            }
        }
    }

    /// Returns a reference to the compact [`PackedNibbleMatrix`] if present.
    #[must_use]
    pub const fn as_nibble(&self) -> Option<&PackedNibbleMatrix> {
        match self {
            Self::Nibble(m) => Some(m),
            Self::BlockScaled(_) => None,
        }
    }

    /// Returns a reference to the [`RepackedWeight`] if present.
    #[must_use]
    pub const fn as_block_scaled(&self) -> Option<&RepackedWeight> {
        match self {
            Self::Nibble(_) => None,
            Self::BlockScaled(w) => Some(w),
        }
    }
}

/// Placeholder entry when the crate is built with `--no-default-features`.
#[cfg(not(feature = "jero-kernels-rvv"))]
#[derive(Debug)]
pub struct RepackedTensorEntry {
    bytes: usize,
}

#[cfg(not(feature = "jero-kernels-rvv"))]
impl RepackedTensorEntry {
    /// Returns the resident byte count (`0`).
    #[must_use]
    pub const fn resident_bytes(&self) -> usize {
        self.bytes
    }
}

/// Thread-safe, lifetime-bound repacked tensor store owned by a single [`LockedModelWeights`].
///
/// Keyed by both tensor index (`Vec<Option<Arc<RepackedTensorEntry>>>`) and tensor name (`tensor_index`),
/// allowing multiple prompt passes (`--repeat N` or worker requests) to reuse load-time repacked weights
/// without redundant rebuilds and releasing 100% of repacked memory when dropped.
#[derive(Debug)]
pub struct RepackedTensorStore {
    slots: RwLock<Vec<Option<Arc<RepackedTensorEntry>>>>,
    build_lock: Mutex<()>,
    populated: AtomicBool,
    eager_admitted: bool,
    budget_downgraded: AtomicBool,
    repack_arena_budget: Option<usize>,
    build_count: AtomicUsize,
    hit_count: AtomicUsize,
    miss_count: AtomicUsize,
    resident_bytes: AtomicUsize,
    tensors_repacked: AtomicUsize,
}

impl RepackedTensorStore {
    fn new(tensor_count: usize, eager_admitted: bool, repack_arena_budget: Option<usize>) -> Self {
        Self {
            slots: RwLock::new(vec![None; tensor_count]),
            build_lock: Mutex::new(()),
            populated: AtomicBool::new(false),
            eager_admitted,
            budget_downgraded: AtomicBool::new(false),
            repack_arena_budget,
            build_count: AtomicUsize::new(0),
            hit_count: AtomicUsize::new(0),
            miss_count: AtomicUsize::new(0),
            resident_bytes: AtomicUsize::new(0),
            tensors_repacked: AtomicUsize::new(0),
        }
    }

    /// Returns whether eager repacking was admitted by pre-flight memory/memlock checks.
    #[must_use]
    pub const fn eager_admitted(&self) -> bool {
        self.eager_admitted
    }

    /// Returns the optional admitted repack arena ceiling in bytes.
    #[must_use]
    pub const fn repack_arena_budget(&self) -> Option<usize> {
        self.repack_arena_budget
    }

    /// Downgrades eager repacking and releases all cached repacked tensor allocations.
    pub fn downgrade_and_evict(&self) {
        let _build_guard = self
            .build_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.budget_downgraded.store(true, Ordering::Release);
        self.populated.store(false, Ordering::Release);
        let mut guard = self
            .slots
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in guard.iter_mut() {
            *slot = None;
        }
        self.resident_bytes.store(0, Ordering::Release);
        self.tensors_repacked.store(0, Ordering::Release);
    }

    /// Returns a snapshot of residency and cache reuse telemetry.
    #[must_use]
    pub fn summary(&self) -> RepackSummary {
        RepackSummary {
            tensors_repacked: self.tensors_repacked.load(Ordering::Acquire),
            resident_bytes: self.resident_bytes.load(Ordering::Acquire),
            build_count: self.build_count.load(Ordering::Acquire),
            hit_count: self.hit_count.load(Ordering::Acquire),
            miss_count: self.miss_count.load(Ordering::Acquire),
            downgraded: !self.eager_admitted || self.budget_downgraded.load(Ordering::Acquire),
        }
    }

    /// Retrieves a repacked tensor entry by canonical GGUF tensor index.
    #[must_use]
    pub fn get_by_index(&self, index: usize) -> Option<Arc<RepackedTensorEntry>> {
        let guard = self
            .slots
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let found = guard
            .get(index)
            .and_then(|slot| slot.as_ref().map(Arc::clone));
        if found.is_some() {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
        } else {
            self.miss_count.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// Clears all retained repacked tensor buffers immediately and resets resident byte accounting to `0`.
    pub fn clear(&self) {
        let mut guard = self
            .slots
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in guard.iter_mut() {
            *slot = None;
        }
        self.populated.store(false, Ordering::Release);
        self.budget_downgraded.store(false, Ordering::Release);
        self.resident_bytes.store(0, Ordering::Release);
        self.tensors_repacked.store(0, Ordering::Release);
    }
}

/// Lifetime-bound model view pairing [`LockedModelWeights`] with its [`RepackedTensorStore`].
///
/// Implements [`ModelWeights`] so recipes and evaluation loops share a single model-scoped
/// cache across repeated prompts and release all cached allocations atomically when the owning
/// [`LockedModelWeights`] drops.
#[derive(Debug, Clone, Copy)]
pub struct ModelView<'a> {
    weights: &'a LockedModelWeights,
}

impl<'a> ModelView<'a> {
    /// Returns the backing [`LockedModelWeights`].
    #[must_use]
    pub const fn weights(&self) -> &'a LockedModelWeights {
        self.weights
    }

    /// Returns parsed GGUF [`ModelMetadata`].
    #[must_use]
    pub const fn metadata(&self) -> &'a ModelMetadata {
        self.weights.metadata()
    }

    /// Returns the model-scoped [`RepackedTensorStore`].
    #[must_use]
    pub const fn repack_store(&self) -> &'a RepackedTensorStore {
        self.weights.repack_store()
    }

    /// Looks up a repacked tensor entry by canonical tensor name, incrementing hit/miss telemetry.
    #[must_use]
    pub fn repacked_tensor(&self, name: &str) -> Option<Arc<RepackedTensorEntry>> {
        self.weights.repacked_tensor(name)
    }

    /// Returns the current [`RepackSummary`] snapshot.
    #[must_use]
    pub fn repack_summary(&self) -> RepackSummary {
        self.weights.repack_summary()
    }

    /// Returns `true` when the mapped file exceeds available RAM at load time.
    #[must_use]
    pub const fn is_oversized_mmap(&self) -> bool {
        self.weights.is_oversized_mmap()
    }

    /// Returns the hot page-cache working-set budget in bytes for oversized `mmap` mode.
    #[must_use]
    pub const fn hot_cache_budget_bytes(&self) -> u64 {
        self.weights.hot_cache_budget_bytes()
    }

    /// Returns the total byte length of page-aligned streaming tail spans eligible for eviction.
    #[must_use]
    pub const fn evictable_tail_bytes(&self) -> usize {
        self.weights.evictable_tail_bytes()
    }

    /// Returns the number of streaming tail page reclamation passes executed on this mapping.
    #[must_use]
    pub fn tail_reclaim_count(&self) -> usize {
        self.weights.tail_reclaim_count()
    }

    /// Advises the OS kernel to drop clean streaming tail pages beyond the hot working-set budget.
    #[must_use]
    pub fn reclaim_streaming_tail_pages(&self) -> usize {
        self.weights.reclaim_streaming_tail_pages()
    }

    /// Issues router-guided `MADV_WILLNEED` hints for active `MoE` expert byte spans.
    #[must_use]
    pub fn prefetch_moe_expert_spans(&self, spans: &[MoeExpertPrefetchSpan]) -> usize {
        self.weights.prefetch_moe_expert_spans(spans)
    }

    /// Returns the number of `MoE` prefetch hint batches issued on this mapping.
    #[must_use]
    pub fn moe_prefetch_calls(&self) -> usize {
        self.weights.moe_prefetch_calls()
    }

    /// Returns the cumulative page-aligned bytes hinted via `MADV_WILLNEED` for `MoE` experts.
    #[must_use]
    pub fn moe_prefetched_bytes(&self) -> usize {
        self.weights.moe_prefetched_bytes()
    }
}

impl ModelWeights for ModelView<'_> {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        self.weights.tensor(name)
    }

    fn tensor_count(&self) -> usize {
        self.weights.tensor_count()
    }

    fn total_weight_bytes(&self) -> usize {
        self.weights.total_weight_bytes()
    }
}

const SPARSE_MOE_RECLAIM_INTERVAL_SWEEPS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorAccessKind {
    CriticalHot,
    DenseSequential,
    SparseRandom,
}

fn classify_tensor_access(desc: &TensorDescriptor) -> TensorAccessKind {
    let name = desc.name();
    if desc.shape().len() <= 1
        || name.contains("norm")
        || name.contains("bias")
        || name.contains("gate_inp")
        || name.contains("router")
        || name == "output.weight"
        || name == "lm_head.weight"
    {
        return TensorAccessKind::CriticalHot;
    }
    if desc.shape().len() >= 3
        || name.contains("_exps")
        || name.contains("experts")
        || name.contains("token_embd")
        || name.contains("embed_tokens")
        || name.contains("ple_embd")
        || crate::memory::is_gemma3n_ple_tensor_name(name)
        || name.contains("position_embd")
    {
        return TensorAccessKind::SparseRandom;
    }
    TensorAccessKind::DenseSequential
}

#[inline]
const fn align_down_page(value: usize, page_size: usize) -> usize {
    match value.checked_div(page_size) {
        Some(q) => q * page_size,
        None => value,
    }
}

#[inline]
const fn align_up_page(value: usize, page_size: usize) -> usize {
    if page_size == 0 {
        return value;
    }
    let rem = value % page_size;
    if rem == 0 {
        value
    } else {
        value.saturating_add(page_size - rem)
    }
}

fn page_aligned_interior(
    start: usize,
    end: usize,
    file_len: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    let clamped_end = end.min(file_len);
    if page_size == 0 || start >= clamped_end {
        return None;
    }
    let aligned_start = align_up_page(start, page_size);
    let aligned_end = align_down_page(clamped_end, page_size);
    if aligned_end > aligned_start {
        Some((aligned_start, aligned_end - aligned_start))
    } else {
        None
    }
}

fn coalesce_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.len() <= 1 {
        return ranges;
    }
    ranges.sort_unstable_by_key(|&(start, len)| (start, len));
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (start, len) in ranges {
        if len == 0 {
            continue;
        }
        let end = start.saturating_add(len);
        if let Some(last) = merged.last_mut() {
            let last_end = last.0.saturating_add(last.1);
            if start <= last_end {
                last.1 = last_end.max(end).saturating_sub(last.0);
                continue;
            }
        }
        merged.push((start, len));
    }
    merged
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MmapPagingPlan {
    is_oversized: bool,
    dense_overflow: bool,
    hot_cache_budget_bytes: u64,
    random_ranges: Vec<(usize, usize)>,
    sequential_ranges: Vec<(usize, usize)>,
    evictable_tail_ranges: Vec<(usize, usize)>,
    evictable_tail_bytes: usize,
}

impl MmapPagingPlan {
    #[allow(clippy::too_many_lines)]
    fn compute(
        metadata: &ModelMetadata,
        file_len: usize,
        page_size: usize,
        available_bytes: u64,
        anon_reserve_bytes: u64,
        is_locked: bool,
    ) -> Self {
        let file_len_u64 = u64::try_from(file_len).unwrap_or(u64::MAX);
        if is_locked || page_size == 0 {
            return Self {
                is_oversized: false,
                dense_overflow: false,
                hot_cache_budget_bytes: file_len_u64,
                random_ranges: Vec::new(),
                sequential_ranges: Vec::new(),
                evictable_tail_ranges: Vec::new(),
                evictable_tail_bytes: 0,
            };
        }

        let is_oversized = available_bytes > 0 && file_len_u64 > available_bytes;
        if !is_oversized {
            let seq_len = align_down_page(file_len, page_size);
            let sequential_ranges = if seq_len >= page_size {
                vec![(0, seq_len)]
            } else {
                Vec::new()
            };
            return Self {
                is_oversized: false,
                dense_overflow: false,
                hot_cache_budget_bytes: file_len_u64,
                random_ranges: Vec::new(),
                sequential_ranges,
                evictable_tail_ranges: Vec::new(),
                evictable_tail_bytes: 0,
            };
        }

        let usable_avail = available_bytes.saturating_sub(anon_reserve_bytes);
        let hot_cache_budget_bytes = (usable_avail / 4).saturating_mul(3);

        let mut critical_descs: Vec<&TensorDescriptor> = Vec::new();
        let mut dense_descs: Vec<&TensorDescriptor> = Vec::new();
        let mut sparse_descs: Vec<&TensorDescriptor> = Vec::new();
        let mut raw_random: Vec<(usize, usize)> = Vec::new();
        let mut raw_sequential: Vec<(usize, usize)> = Vec::new();
        let mut critical_bytes = 0_u64;
        let mut dense_bytes = 0_u64;

        for desc in metadata.tensors() {
            let start = desc.absolute_offset();
            let end = start.saturating_add(desc.byte_len());
            let byte_len_u64 = u64::try_from(desc.byte_len()).unwrap_or(u64::MAX);
            match classify_tensor_access(desc) {
                TensorAccessKind::CriticalHot => {
                    critical_bytes = critical_bytes.saturating_add(byte_len_u64);
                    critical_descs.push(desc);
                    if let Some(span) = page_aligned_interior(start, end, file_len, page_size) {
                        raw_sequential.push(span);
                    }
                }
                TensorAccessKind::DenseSequential => {
                    dense_bytes = dense_bytes.saturating_add(byte_len_u64);
                    dense_descs.push(desc);
                    if let Some(span) = page_aligned_interior(start, end, file_len, page_size) {
                        raw_sequential.push(span);
                    }
                }
                TensorAccessKind::SparseRandom => {
                    sparse_descs.push(desc);
                    if let Some(span) = page_aligned_interior(start, end, file_len, page_size) {
                        raw_random.push(span);
                    }
                }
            }
        }

        let dense_overflow = critical_bytes.saturating_add(dense_bytes) > hot_cache_budget_bytes;
        let mut rem_budget = hot_cache_budget_bytes;
        let mut raw_evictable: Vec<(usize, usize)> = Vec::new();

        for group in [critical_descs, dense_descs, sparse_descs] {
            for desc in group {
                let len = desc.byte_len();
                let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
                if len_u64 <= rem_budget {
                    rem_budget = rem_budget.saturating_sub(len_u64);
                } else {
                    let keep_bytes = usize::try_from(rem_budget).unwrap_or(usize::MAX).min(len);
                    rem_budget = 0;
                    let start = desc.absolute_offset().saturating_add(keep_bytes);
                    let end = desc.absolute_offset().saturating_add(len);
                    if let Some(span) = page_aligned_interior(start, end, file_len, page_size) {
                        raw_evictable.push(span);
                    }
                }
            }
        }

        if metadata.tensors().is_empty() && file_len_u64 > hot_cache_budget_bytes {
            let start = usize::try_from(hot_cache_budget_bytes).unwrap_or(file_len);
            if let Some(span) = page_aligned_interior(start, file_len, file_len, page_size) {
                raw_evictable.push(span);
            }
        }

        let random_ranges = coalesce_ranges(raw_random);
        let sequential_ranges = coalesce_ranges(raw_sequential);
        let evictable_tail_ranges = coalesce_ranges(raw_evictable);
        let evictable_tail_bytes = evictable_tail_ranges
            .iter()
            .fold(0_usize, |acc, &(_, len)| acc.saturating_add(len));

        Self {
            is_oversized: true,
            dense_overflow,
            hot_cache_budget_bytes,
            random_ranges,
            sequential_ranges,
            evictable_tail_ranges,
            evictable_tail_bytes,
        }
    }
}

#[cfg(not(miri))]
fn advise_range_access(ptr: *mut u8, start: usize, len: usize, random: bool) {
    if len == 0 {
        return;
    }
    // SAFETY: Caller guarantees `[ptr + start .. ptr + start + len]` is within the live mmap range.
    unsafe {
        let target = ptr.add(start).cast::<libc::c_void>();
        #[cfg(target_os = "linux")]
        {
            let advice = if random {
                libc::MADV_RANDOM
            } else {
                libc::MADV_SEQUENTIAL
            };
            libc::madvise(target, len, advice);
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            let advice = if random {
                libc::POSIX_MADV_RANDOM
            } else {
                libc::POSIX_MADV_SEQUENTIAL
            };
            libc::posix_madvise(target, len, advice);
        }
    }
}

#[cfg(not(miri))]
fn advise_willneed(ptr: *mut u8, start: usize, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: Caller guarantees `[ptr + start .. ptr + start + len]` is within the live mmap range.
    unsafe {
        let target = ptr.add(start).cast::<libc::c_void>();
        #[cfg(target_os = "linux")]
        {
            libc::madvise(target, len, libc::MADV_WILLNEED);
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            libc::posix_madvise(target, len, libc::POSIX_MADV_WILLNEED);
        }
    }
}

#[cfg(not(miri))]
fn apply_initial_paging_hints(ptr: *mut u8, file_len: usize, plan: &MmapPagingPlan) {
    #[cfg(target_os = "linux")]
    if plan.is_oversized {
        // SAFETY: `[ptr .. ptr + file_len]` is the live read-only mmap region.
        unsafe {
            libc::madvise(ptr.cast::<libc::c_void>(), file_len, libc::MADV_NOHUGEPAGE);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file_len;

    for &(start, len) in &plan.random_ranges {
        advise_range_access(ptr, start, len, true);
    }
    for &(start, len) in &plan.sequential_ranges {
        advise_range_access(ptr, start, len, false);
    }
}

#[cfg(not(miri))]
fn drop_clean_pages(file: &File, ptr: *mut u8, start: usize, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: Caller guarantees `[ptr + start .. ptr + start + len]` is a page-aligned sub-span
    // of the live read-only mmap backed by `file`.
    unsafe {
        let target = ptr.add(start).cast::<libc::c_void>();
        #[cfg(target_os = "linux")]
        {
            libc::madvise(target, len, libc::MADV_DONTNEED);
            let off = libc::off_t::try_from(start).unwrap_or(0);
            let advisory_len = libc::off_t::try_from(len).unwrap_or(0);
            if advisory_len > 0 {
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    off,
                    advisory_len,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            let _ = file;
            libc::posix_madvise(target, len, libc::POSIX_MADV_DONTNEED);
        }
    }
}

/// Page-aligned router-guided `MoE` expert byte span for `MADV_WILLNEED` prefetch hints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeExpertPrefetchSpan {
    /// Owning packed expert tensor name (e.g. `"blk.0.ffn_gate_exps.weight"`).
    pub tensor_name: String,
    /// Starting byte offset relative to the start of `tensor_name`.
    pub offset_in_tensor: usize,
    /// Exact byte length of the active expert slice.
    pub byte_len: usize,
}

impl MoeExpertPrefetchSpan {
    /// Constructs a new router-guided prefetch span descriptor.
    #[must_use]
    pub fn new(tensor_name: impl Into<String>, offset_in_tensor: usize, byte_len: usize) -> Self {
        Self {
            tensor_name: tensor_name.into(),
            offset_in_tensor,
            byte_len,
        }
    }

    /// Converts a zero-copy [`jero_arch_qwen::ActiveExpertByteSpan`] for `tensor_name`.
    #[cfg(feature = "jero-arch-qwen")]
    #[must_use]
    pub fn from_active_expert_span(
        tensor_name: impl Into<String>,
        span: &jero_arch_qwen::ActiveExpertByteSpan,
    ) -> Self {
        Self {
            tensor_name: tensor_name.into(),
            offset_in_tensor: span.byte_offset,
            byte_len: span.byte_len,
        }
    }
}

/// Locked in-memory resident model weights backed by a read-only `mmap` mapping
/// with an active shared file lock (`flock(LOCK_SH)`).
#[derive(Debug)]
pub struct LockedModelWeights {
    file: File,
    ptr: *mut u8,
    len: usize,
    is_locked: bool,
    is_shared_mmap: bool,
    paging_plan: MmapPagingPlan,
    sweep_counter: AtomicUsize,
    tail_reclaim_count: AtomicUsize,
    moe_prefetch_calls: AtomicUsize,
    moe_prefetched_bytes: AtomicUsize,
    format: ModelContainerFormat,
    metadata: ModelMetadata,
    tensor_index: BTreeMap<String, usize>,
    repack_store: RepackedTensorStore,
    sidecar_config_json: Option<String>,
}

// SAFETY: LockedModelWeights holds a read-only mapped buffer (PROT_READ) locked in physical memory.
// Reading from the buffer is entirely thread-safe and immutable.
unsafe impl Send for LockedModelWeights {}
// SAFETY: Concurrent immutable access across threads to read-only mmap memory is safe.
unsafe impl Sync for LockedModelWeights {}

type OpenedWeights = (
    LockedModelWeights,
    Option<Box<dyn ArchRecipe>>,
    Option<MemoryFootprint>,
);

fn load_adjacent_sidecar_config(label: &str) -> Option<String> {
    if label.is_empty() || label == "<fd>" {
        return None;
    }
    let path = Path::new(label);
    let stem_sidecar = path
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|stem| path.parent().map(|p| p.join(format!("{stem}.config.json"))));
    if let Some(cand) = stem_sidecar
        && cand.is_file()
        && let Ok(text) = std::fs::read_to_string(&cand)
    {
        return Some(text);
    }
    if let Some(dir) = path.parent() {
        let cand = dir.join("config.json");
        if cand.is_file()
            && let Ok(text) = std::fs::read_to_string(&cand)
        {
            return Some(text);
        }
    }
    None
}

type ParsedWeights = (
    ModelContainerFormat,
    ModelMetadata,
    Option<Box<dyn ArchRecipe>>,
    Option<MemoryFootprint>,
    Option<String>,
);

#[allow(clippy::too_many_lines)]
fn open_from_file_inner<I: MemoryInspector>(
    file: File,
    label: &str,
    admission: Option<(Option<usize>, &I)>,
    allow_unprivileged_mlock_eperm: bool,
    residency_mode: MemoryResidencyMode,
    memlock_ceiling_override: Option<u64>,
) -> Result<OpenedWeights, K3Error> {
    let fd = file.as_raw_fd();
    let effective_memlock_ceiling = memlock_ceiling_override
        .map_or(DEFAULT_LIMIT_MEMLOCK_BYTES, |c| {
            c.min(DEFAULT_LIMIT_MEMLOCK_BYTES)
        });

    // 1. Acquire shared advisory lock flock(LOCK_SH | LOCK_NB) per ADR-040
    // SAFETY: flock on a valid open file descriptor with LOCK_SH | LOCK_NB is non-blocking.
    let flock_res = unsafe { libc::flock(fd, libc::LOCK_SH | libc::LOCK_NB) };
    if flock_res != 0 {
        let last_err = std::io::Error::last_os_error();
        let raw_code = last_err.raw_os_error().unwrap_or(0);
        return Err(K3Error::CapabilityMismatch {
            architecture: "unknown".to_owned(),
            reason: format!(
                "model file '{label}' is locked exclusively by another process (flock error: {last_err} [errno: {raw_code}])"
            ),
        });
    }

    // 2. Query file length
    let metadata_fs = file.metadata().map_err(|err| {
        // SAFETY: Releasing the shared lock acquired above.
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        K3Error::TensorBoundsError {
            tensor_name: "header".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!("failed to read file metadata: {err}"),
        }
    })?;

    let file_len = usize::try_from(metadata_fs.len()).map_err(|_| {
        // SAFETY: Releasing the shared lock.
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        K3Error::TensorBoundsError {
            tensor_name: "header".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "file length exceeds usize capacity".to_owned(),
        }
    })?;

    if file_len == 0 {
        // SAFETY: Releasing the shared lock.
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        return Err(K3Error::TensorBoundsError {
            tensor_name: "header".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: "model file is empty (0 bytes)".to_owned(),
        });
    }

    let file_len_u64 = u64::try_from(file_len).unwrap_or(u64::MAX);
    if residency_mode == MemoryResidencyMode::StrictMlock
        && file_len_u64 > effective_memlock_ceiling
    {
        // SAFETY: Releasing the shared lock before returning LimitMEMLOCK refusal.
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes: file_len_u64,
            weight_bytes: file_len_u64,
            kv_bytes: 0,
            available_bytes: effective_memlock_ceiling,
            rlimit_memlock_bytes: effective_memlock_ceiling,
        });
    }
    let must_demand_page = residency_mode == MemoryResidencyMode::ForceMmap
        || file_len_u64 > effective_memlock_ceiling;

    // 3. Map read-only (preferring zero-copy MAP_SHARED with MAP_PRIVATE fallback) without mlock
    //    first so pre-flight capability and admission checks fail before locking RAM.
    let mut is_shared_mmap = true;
    // SAFETY: mmap is called with valid length > 0, valid fd, PROT_READ, MAP_SHARED.
    let mut raw_void_ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            file_len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    if raw_void_ptr == libc::MAP_FAILED {
        is_shared_mmap = false;
        // SAFETY: Fallback retry with valid length > 0, valid fd, PROT_READ, MAP_PRIVATE.
        raw_void_ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            )
        };
    }
    if raw_void_ptr == libc::MAP_FAILED {
        // SAFETY: Releasing flock upon mapping failure.
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes: file_len_u64,
            weight_bytes: file_len_u64,
            kv_bytes: 0,
            available_bytes: 0,
            rlimit_memlock_bytes: 0,
        });
    }
    let raw_ptr = raw_void_ptr.cast::<u8>();

    // 4. Detect GGUF vs SafeTensors header, parse container & verify capabilities/admission before mlock
    // SAFETY: raw_ptr is valid for reads up to file_len.
    let slice = unsafe { std::slice::from_raw_parts(raw_ptr, file_len) };
    let parsed = (|| -> Result<(ParsedWeights, bool), K3Error> {
        let container = ParsedModelContainer::parse(slice)?;
        let format = container.format();
        let metadata = container.metadata().clone();
        let sidecar_config_json = match &container {
            ParsedModelContainer::SafeTensors(_) => load_adjacent_sidecar_config(label),
            ParsedModelContainer::Gguf(_) => None,
        };
        let mut should_try_mlock = !must_demand_page;
        if let Some((opt_n_ctx, inspector)) = admission {
            let recipe = match &container {
                ParsedModelContainer::Gguf(gguf) => verify_model_capabilities(gguf)?,
                ParsedModelContainer::SafeTensors(st) => {
                    verify_safetensors_capabilities_with_sidecar(
                        st,
                        sidecar_config_json.as_deref(),
                    )?
                }
            };
            let sidecar_ctx = sidecar_config_json
                .as_deref()
                .and_then(|cfg| extract_sidecar_usize(cfg, "context_length"));
            let effective_n_ctx = if let Some(n) = opt_n_ctx {
                n
            } else {
                let meta_ctx = metadata.context_length().max(sidecar_ctx.unwrap_or(0));
                if meta_ctx > 0 { meta_ctx.min(64) } else { 64 }
            };
            let footprint = if !recipe.requires_kv_cache() && metadata.context_length() == 0 {
                if residency_mode == MemoryResidencyMode::AutoMmap {
                    let avail = inspector.available_memory_bytes().unwrap_or(0);
                    let rlim = inspector.rlimit_memlock_bytes().unwrap_or(0);
                    should_try_mlock = file_len_u64 <= effective_memlock_ceiling
                        && (avail == 0 || file_len_u64 <= avail)
                        && (rlim == 0 || file_len_u64 <= rlim);
                }
                MemoryFootprint {
                    weight_bytes: file_len_u64,
                    kv_bytes: 0,
                    repack_arena_bytes: 0,
                    eager_repack_enabled: false,
                    kv_allocated_tokens: 0,
                    kv_block_count: 0,
                    prefill_scratch_bytes: 0,
                    total_required_bytes: file_len_u64,
                }
            } else if must_demand_page {
                check_demand_paged_admission_with(&metadata, effective_n_ctx, inspector)?
            } else if residency_mode == MemoryResidencyMode::StrictMlock {
                let fp = check_memory_admission_with(&metadata, effective_n_ctx, inspector)?;
                if fp.total_required_bytes > effective_memlock_ceiling {
                    return Err(K3Error::InsufficientLockableMemory {
                        required_bytes: fp.total_required_bytes,
                        weight_bytes: fp.weight_bytes,
                        kv_bytes: fp.kv_bytes,
                        available_bytes: inspector.available_memory_bytes().unwrap_or(0),
                        rlimit_memlock_bytes: effective_memlock_ceiling,
                    });
                }
                fp
            } else {
                // AutoMmap: try locked admission first; fall back to demand-paged zero-copy mmap
                // when the full model exceeds available RAM, RLIMIT_MEMLOCK, or operator ceiling.
                match check_memory_admission_with(&metadata, effective_n_ctx, inspector) {
                    Ok(fp) if fp.total_required_bytes <= effective_memlock_ceiling => {
                        should_try_mlock = true;
                        fp
                    }
                    Ok(_) | Err(K3Error::InsufficientLockableMemory { .. }) => {
                        should_try_mlock = false;
                        check_demand_paged_admission_with(&metadata, effective_n_ctx, inspector)?
                    }
                    Err(err) => return Err(err),
                }
            };
            Ok((
                (
                    format,
                    metadata,
                    Some(recipe),
                    Some(footprint),
                    sidecar_config_json,
                ),
                should_try_mlock,
            ))
        } else {
            Ok((
                (format, metadata, None, None, sidecar_config_json),
                should_try_mlock,
            ))
        }
    })();

    let ((format, metadata, recipe_opt, footprint_opt, sidecar_config_json), should_try_mlock) =
        match parsed {
            Ok(res) => res,
            Err(err) => {
                // SAFETY: Unmapping and releasing flock on pre-flight rejection before any mlock.
                unsafe {
                    libc::munmap(raw_void_ptr, file_len);
                    libc::flock(fd, libc::LOCK_UN);
                }
                return Err(err);
            }
        };

    // 5. Best-effort huge page hint and mlock() (ADR-037).
    //    When `ForceMmap` is requested or `AutoMmap` exceeds lockable/available memory, skip mlock
    //    so the kernel may freely demand-page mmap'd weights and swap anonymous memory without
    //    raising RLIMIT_MEMLOCK.
    let is_locked = if should_try_mlock {
        // SAFETY: raw_void_ptr is a valid mapped memory region of length file_len.
        #[cfg(all(target_os = "linux", not(miri)))]
        unsafe {
            libc::madvise(raw_void_ptr, file_len, libc::MADV_HUGEPAGE);
        }
        // SAFETY: mlock is called on the valid mapped range [raw_void_ptr .. raw_void_ptr + file_len].
        #[cfg(not(miri))]
        let mlock_res = unsafe { libc::mlock(raw_void_ptr, file_len) };
        #[cfg(miri)]
        let mlock_res = 0;

        if mlock_res == 0 {
            true
        } else {
            let last_err = std::io::Error::last_os_error();
            if residency_mode == MemoryResidencyMode::AutoMmap
                || (allow_unprivileged_mlock_eperm && last_err.raw_os_error() == Some(libc::EPERM))
            {
                false
            } else {
                let (avail, rlim) = admission.map_or((0, 0), |(_, insp)| {
                    (
                        insp.available_memory_bytes().unwrap_or(0),
                        insp.rlimit_memlock_bytes().unwrap_or(0),
                    )
                });
                // SAFETY: Unmapping and releasing flock on mlock failure.
                unsafe {
                    libc::munmap(raw_void_ptr, file_len);
                    libc::flock(fd, libc::LOCK_UN);
                }
                return Err(K3Error::InsufficientLockableMemory {
                    required_bytes: footprint_opt
                        .as_ref()
                        .map_or(file_len_u64, |fp| fp.total_required_bytes),
                    weight_bytes: footprint_opt
                        .as_ref()
                        .map_or(file_len_u64, |fp| fp.weight_bytes),
                    kv_bytes: footprint_opt.as_ref().map_or(0, |fp| fp.kv_bytes),
                    available_bytes: avail,
                    rlimit_memlock_bytes: rlim,
                });
            }
        }
    } else {
        false
    };

    let available_bytes = if let Some((_, insp)) = admission {
        insp.available_memory_bytes().unwrap_or(0)
    } else if !is_locked {
        SystemMemoryInspector::new()
            .available_memory_bytes()
            .unwrap_or(0)
    } else {
        0
    };
    let anon_reserve_bytes = footprint_opt.as_ref().map_or(0, |fp| {
        fp.kv_bytes.saturating_add(fp.prefill_scratch_bytes as u64)
    });
    let paging_plan = MmapPagingPlan::compute(
        &metadata,
        file_len,
        system_page_size(),
        available_bytes,
        anon_reserve_bytes,
        is_locked,
    );
    #[cfg(not(miri))]
    if !is_locked {
        apply_initial_paging_hints(raw_ptr, file_len, &paging_plan);
    }

    let mut tensor_index = BTreeMap::new();
    for (i, desc) in metadata.tensors().iter().enumerate() {
        tensor_index.insert(desc.name().to_owned(), i);
    }

    let eager_admitted = !paging_plan.is_oversized
        && footprint_opt
            .as_ref()
            .is_none_or(|fp| fp.eager_repack_enabled);
    let repack_arena_budget = if paging_plan.is_oversized {
        Some(0)
    } else {
        footprint_opt.as_ref().map(|fp| fp.repack_arena_bytes)
    };
    let repack_store = RepackedTensorStore::new(
        metadata.tensors().len(),
        eager_admitted,
        repack_arena_budget,
    );
    ACTIVE_LOCKED_MODEL_COUNT.fetch_add(1, Ordering::Relaxed);

    Ok((
        LockedModelWeights {
            file,
            ptr: raw_ptr,
            len: file_len,
            is_locked,
            is_shared_mmap,
            paging_plan,
            sweep_counter: AtomicUsize::new(0),
            tail_reclaim_count: AtomicUsize::new(0),
            moe_prefetch_calls: AtomicUsize::new(0),
            moe_prefetched_bytes: AtomicUsize::new(0),
            format,
            metadata,
            tensor_index,
            repack_store,
            sidecar_config_json,
        },
        recipe_opt,
        footprint_opt,
    ))
}

impl LockedModelWeights {
    /// Opens the GGUF model file at `path`, acquires an advisory shared lock (`LOCK_SH`),
    /// maps the file read-only, parses GGUF v3 metadata/tensor descriptors, and locks
    /// pages into physical memory via `mlock` (ADR-037, ADR-040).
    ///
    /// # Errors
    ///
    /// - Returns [`K3Error::CapabilityMismatch`] if the file cannot be opened or if another process
    ///   holds an exclusive lock (`LOCK_EX`).
    /// - Returns [`K3Error::InsufficientLockableMemory`] if `mlock` fails or size exceeds `DEFAULT_LIMIT_MEMLOCK_BYTES`.
    /// - Returns [`K3Error::TensorBoundsError`] if GGUF v3 parsing fails or the file is truncated.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, K3Error> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|err| K3Error::CapabilityMismatch {
            architecture: "unknown".to_owned(),
            reason: format!("failed to open model file '{}': {err}", path_ref.display()),
        })?;
        let label = path_ref.display().to_string();
        let (weights, _, _) = open_from_file_inner::<SystemMemoryInspector>(
            file,
            &label,
            None,
            false,
            MemoryResidencyMode::StrictMlock,
            None,
        )?;
        Ok(weights)
    }

    /// Wraps an already-opened [`File`] (e.g., from `memfd_create` / `SCM_RIGHTS`), acquires `LOCK_SH`,
    /// maps read-only, parses GGUF v3 metadata/tensor bounds, and locks pages via `mlock`.
    ///
    /// # Errors
    /// Same as [`Self::open`].
    pub fn from_file(file: File) -> Result<Self, K3Error> {
        let (weights, _, _) = open_from_file_inner::<SystemMemoryInspector>(
            file,
            "<fd>",
            None,
            false,
            MemoryResidencyMode::StrictMlock,
            None,
        )?;
        Ok(weights)
    }

    /// Wraps an [`OwnedFd`] (such as an `SCM_RIGHTS` or `memfd_create` descriptor) via [`Self::from_file`].
    ///
    /// # Errors
    /// Same as [`Self::open`].
    pub fn from_fd(fd: OwnedFd) -> Result<Self, K3Error> {
        Self::from_file(File::from(fd))
    }

    /// Opens the model file at `path` in unlocked, zero-copy demand-paged `mmap` mode.
    ///
    /// Skips the 28 GiB file-size cap and `mlock()`, allowing checkpoints larger than available
    /// free RAM to stream directly from the kernel page cache.
    ///
    /// # Errors
    /// Same as [`Self::open`], except memory-locking limits are bypassed.
    pub fn open_mmap<P: AsRef<Path>>(path: P) -> Result<Self, K3Error> {
        Self::open_with_residency(path, MemoryResidencyMode::ForceMmap)
    }

    /// Opens the model file at `path` with the requested [`MemoryResidencyMode`].
    ///
    /// # Errors
    /// Same as [`Self::open`], except `AutoMmap` and `ForceMmap` allow unlocked zero-copy `mmap`
    /// fallback when memory locking cannot cover the model.
    pub fn open_with_residency<P: AsRef<Path>>(
        path: P,
        mode: MemoryResidencyMode,
    ) -> Result<Self, K3Error> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|err| K3Error::CapabilityMismatch {
            architecture: "unknown".to_owned(),
            reason: format!("failed to open model file '{}': {err}", path_ref.display()),
        })?;
        let label = path_ref.display().to_string();
        let (weights, _, _) =
            open_from_file_inner::<SystemMemoryInspector>(file, &label, None, false, mode, None)?;
        Ok(weights)
    }

    /// Wraps an already-opened [`File`] in unlocked, zero-copy demand-paged `mmap` mode.
    ///
    /// # Errors
    /// Same as [`Self::open_mmap`].
    pub fn from_file_mmap(file: File) -> Result<Self, K3Error> {
        let (weights, _, _) = open_from_file_inner::<SystemMemoryInspector>(
            file,
            "<fd>",
            None,
            false,
            MemoryResidencyMode::ForceMmap,
            None,
        )?;
        Ok(weights)
    }

    /// Wraps an [`OwnedFd`] in unlocked, zero-copy demand-paged `mmap` mode.
    ///
    /// # Errors
    /// Same as [`Self::open_mmap`].
    pub fn from_fd_mmap(fd: OwnedFd) -> Result<Self, K3Error> {
        Self::from_file_mmap(File::from(fd))
    }

    /// Opens the GGUF model file at `path`, acquires `flock(LOCK_SH | LOCK_NB)`, parses the
    /// GGUF v3 header, verifies architecture and quantization capabilities, performs pre-flight
    /// physical memory admission against `inspector`, and only then locks pages into physical RAM
    /// via `mlock` (US-01.2, US-01.3, US-01.7.2, ADR-023, ADR-037, ADR-040).
    ///
    /// # Errors
    ///
    /// - Returns [`K3Error::CapabilityMismatch`] if the file cannot be opened, is locked
    ///   exclusively, or uses an unsupported architecture or quantization format.
    /// - Returns [`K3Error::InsufficientLockableMemory`] if pre-flight RAM admission or `mlock` fails.
    /// - Returns [`K3Error::ContextLengthExceeded`] if `n_ctx` exceeds the model's context window.
    /// - Returns [`K3Error::TensorBoundsError`] if the GGUF v3 binary header or tensor bounds are invalid.
    pub fn open_with_admission<P: AsRef<Path>, I: MemoryInspector>(
        path: P,
        n_ctx: usize,
        inspector: &I,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        Self::open_with_options(path, n_ctx, inspector, false)
    }

    /// Opens the model file at `path` with capability verification and optional `--no-mlock`
    /// demand-paged mode. When `no_mlock` is `false`, behavior is strictly fail-closed per ADR-037.
    /// When `no_mlock` is `true`, the 28 GiB file-size cap, pre-flight `MemAvailable`/`RLIMIT_MEMLOCK`
    /// refusal, and `mlock()` syscall are skipped so the kernel may demand-page and swap freely.
    ///
    /// # Errors
    /// Same as [`Self::open_with_admission`], except memory-locking limits are bypassed when `no_mlock` is `true`.
    pub fn open_with_options<P: AsRef<Path>, I: MemoryInspector>(
        path: P,
        n_ctx: usize,
        inspector: &I,
        no_mlock: bool,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|err| K3Error::CapabilityMismatch {
            architecture: "unknown".to_owned(),
            reason: format!("failed to open model file '{}': {err}", path_ref.display()),
        })?;
        let label = path_ref.display().to_string();
        Self::from_file_with_admission_labeled_mode(
            file,
            &label,
            Some(n_ctx),
            inspector,
            false,
            no_mlock,
        )
    }

    /// Wraps an already-opened [`File`] with full GGUF capability verification and bounded memory
    /// admission against `inspector`. When `n_ctx` is `None`, uses `min(metadata.context_length(), 64)`.
    ///
    /// # Errors
    /// Same as [`Self::open_with_admission`].
    pub fn from_file_with_admission<I: MemoryInspector>(
        file: File,
        n_ctx: Option<usize>,
        inspector: &I,
        allow_unprivileged_mlock_eperm: bool,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        Self::from_file_with_admission_labeled(
            file,
            "<fd>",
            n_ctx,
            inspector,
            allow_unprivileged_mlock_eperm,
        )
    }

    /// Wraps an [`OwnedFd`] (`SCM_RIGHTS` / `memfd_create`) with full GGUF capability verification
    /// and memory admission against `inspector`.
    ///
    /// # Errors
    /// Same as [`Self::open_with_admission`].
    pub fn from_fd_with_admission<I: MemoryInspector>(
        fd: OwnedFd,
        n_ctx: Option<usize>,
        inspector: &I,
        allow_unprivileged_mlock_eperm: bool,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        Self::from_file_with_admission(
            File::from(fd),
            n_ctx,
            inspector,
            allow_unprivileged_mlock_eperm,
        )
    }

    /// Wraps an already-opened [`File`] with full capability verification, admission checks, and
    /// explicit `no_mlock` demand-paged mode control.
    ///
    /// # Errors
    /// Same as [`Self::open_with_options`].
    pub fn from_file_with_options<I: MemoryInspector>(
        file: File,
        n_ctx: Option<usize>,
        inspector: &I,
        allow_unprivileged_mlock_eperm: bool,
        no_mlock: bool,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        Self::from_file_with_admission_labeled_options(
            file,
            "<fd>",
            n_ctx,
            inspector,
            allow_unprivileged_mlock_eperm,
            no_mlock,
        )
    }

    /// Wraps an [`OwnedFd`] (`SCM_RIGHTS` / `memfd_create`) with full capability verification,
    /// admission checks, and explicit `no_mlock` demand-paged mode control.
    ///
    /// # Errors
    /// Same as [`Self::open_with_options`].
    pub fn from_fd_with_options<I: MemoryInspector>(
        fd: OwnedFd,
        n_ctx: Option<usize>,
        inspector: &I,
        allow_unprivileged_mlock_eperm: bool,
        no_mlock: bool,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        Self::from_file_with_options(
            File::from(fd),
            n_ctx,
            inspector,
            allow_unprivileged_mlock_eperm,
            no_mlock,
        )
    }

    /// Labeled internal constructor shared by path-based and FD-based admission paths.
    #[doc(hidden)]
    pub fn from_file_with_admission_labeled<I: MemoryInspector>(
        file: File,
        label: &str,
        n_ctx: Option<usize>,
        inspector: &I,
        allow_unprivileged_mlock_eperm: bool,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        Self::from_file_with_admission_labeled_options(
            file,
            label,
            n_ctx,
            inspector,
            allow_unprivileged_mlock_eperm,
            false,
        )
    }

    /// Wraps an already-opened [`File`] with full capability verification, admission checks, and
    /// explicit [`MemoryResidencyMode`] + optional operator `memlock_ceiling_override`.
    ///
    /// # Errors
    /// Same as [`Self::open_with_options`].
    pub fn from_file_with_residency<I: MemoryInspector>(
        file: File,
        n_ctx: Option<usize>,
        inspector: &I,
        allow_unprivileged_mlock_eperm: bool,
        residency_mode: MemoryResidencyMode,
        memlock_ceiling_override: Option<u64>,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        Self::from_file_with_admission_labeled_residency(
            file,
            "<fd>",
            n_ctx,
            inspector,
            allow_unprivileged_mlock_eperm,
            residency_mode,
            memlock_ceiling_override,
        )
    }

    /// Labeled internal constructor with explicit `no_mlock` demand-paged mode control.
    #[doc(hidden)]
    pub fn from_file_with_admission_labeled_options<I: MemoryInspector>(
        file: File,
        label: &str,
        n_ctx: Option<usize>,
        inspector: &I,
        allow_unprivileged_mlock_eperm: bool,
        no_mlock: bool,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        Self::from_file_with_admission_labeled_mode(
            file,
            label,
            n_ctx,
            inspector,
            allow_unprivileged_mlock_eperm,
            no_mlock,
        )
    }

    /// Labeled internal constructor with explicit [`MemoryResidencyMode`] and optional memlock ceiling override.
    #[doc(hidden)]
    pub fn from_file_with_admission_labeled_residency<I: MemoryInspector>(
        file: File,
        label: &str,
        n_ctx: Option<usize>,
        inspector: &I,
        allow_unprivileged_mlock_eperm: bool,
        residency_mode: MemoryResidencyMode,
        memlock_ceiling_override: Option<u64>,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        let (weights, recipe_opt, footprint_opt) = open_from_file_inner(
            file,
            label,
            Some((n_ctx, inspector)),
            allow_unprivileged_mlock_eperm,
            residency_mode,
            memlock_ceiling_override,
        )?;
        let recipe = recipe_opt.ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: weights.metadata.architecture().to_owned(),
            reason: "internal admission error: missing ArchRecipe".to_owned(),
        })?;
        let footprint = footprint_opt.ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: weights.metadata.architecture().to_owned(),
            reason: "internal admission error: missing MemoryFootprint".to_owned(),
        })?;
        Ok((weights, recipe, footprint))
    }

    fn from_file_with_admission_labeled_mode<I: MemoryInspector>(
        file: File,
        label: &str,
        n_ctx: Option<usize>,
        inspector: &I,
        allow_unprivileged_mlock_eperm: bool,
        no_mlock: bool,
    ) -> Result<(Self, Box<dyn ArchRecipe>, MemoryFootprint), K3Error> {
        let residency_mode = if no_mlock {
            MemoryResidencyMode::ForceMmap
        } else {
            MemoryResidencyMode::StrictMlock
        };
        Self::from_file_with_admission_labeled_residency(
            file,
            label,
            n_ctx,
            inspector,
            allow_unprivileged_mlock_eperm,
            residency_mode,
            None,
        )
    }

    /// Dynamically unlocks an `mlock`-pinned weight mapping into zero-copy demand-paged `mmap`
    /// mode and recomputes its [`MmapPagingPlan`] for the updated `available_bytes` and
    /// `anon_reserve_bytes` budget.
    pub fn unlock_to_demand_paged_mmap(
        &mut self,
        available_bytes: u64,
        anon_reserve_bytes: u64,
    ) -> bool {
        if self.is_locked {
            // SAFETY: self.ptr was mapped with length self.len and remains valid while self is alive.
            #[cfg(not(miri))]
            unsafe {
                libc::munlock(self.ptr.cast::<libc::c_void>(), self.len);
            }
            self.is_locked = false;
        }
        self.paging_plan = MmapPagingPlan::compute(
            &self.metadata,
            self.len,
            system_page_size(),
            available_bytes,
            anon_reserve_bytes,
            false,
        );
        #[cfg(not(miri))]
        apply_initial_paging_hints(self.ptr, self.len, &self.paging_plan);
        if self.paging_plan.is_oversized {
            self.repack_store.downgrade_and_evict();
            let _ = self.reclaim_streaming_tail_pages();
        }
        true
    }

    /// Returns `true` if pages are locked into physical RAM via `mlock`.
    #[must_use]
    pub const fn is_locked(&self) -> bool {
        self.is_locked
    }

    /// Returns `true` if the backing file was mapped with zero-copy `MAP_SHARED`.
    #[must_use]
    pub const fn is_shared_mmap(&self) -> bool {
        self.is_shared_mmap
    }

    /// Returns `true` when the mapped file exceeded available RAM at load time (unlocked mode).
    #[must_use]
    pub const fn is_oversized_mmap(&self) -> bool {
        self.paging_plan.is_oversized
    }

    /// Returns the hot page-cache working-set budget in bytes for oversized `mmap` mode.
    #[must_use]
    pub const fn hot_cache_budget_bytes(&self) -> u64 {
        self.paging_plan.hot_cache_budget_bytes
    }

    /// Returns the total byte length of page-aligned streaming tail spans eligible for eviction.
    #[must_use]
    pub const fn evictable_tail_bytes(&self) -> usize {
        self.paging_plan.evictable_tail_bytes
    }

    /// Returns the number of streaming tail page reclamation passes executed on this mapping.
    #[must_use]
    pub fn tail_reclaim_count(&self) -> usize {
        self.tail_reclaim_count.load(Ordering::Acquire)
    }

    /// Returns the number of router-guided `MoE` expert prefetch calls issued on this mapping.
    #[must_use]
    pub fn moe_prefetch_calls(&self) -> usize {
        self.moe_prefetch_calls.load(Ordering::Acquire)
    }

    /// Returns cumulative page-aligned bytes hinted via `MADV_WILLNEED` for `MoE` experts.
    #[must_use]
    pub fn moe_prefetched_bytes(&self) -> usize {
        self.moe_prefetched_bytes.load(Ordering::Acquire)
    }

    /// Looks up the parsed [`TensorDescriptor`] for `name`, if present.
    #[must_use]
    pub fn tensor_metadata(&self, name: &str) -> Option<&TensorDescriptor> {
        let idx = self.tensor_index.get(name).copied()?;
        self.metadata.tensors().get(idx)
    }

    /// Issues page-aligned `MADV_WILLNEED` hints for router-selected `MoE` expert byte spans
    /// inside this mapping, returning total page-aligned bytes hinted.
    ///
    /// Out-of-bounds or zero-length spans are safely skipped. Under `Miri`, updates prefetch
    /// telemetry counters without executing raw OS `madvise` syscalls.
    #[must_use]
    pub fn prefetch_moe_expert_spans(&self, spans: &[MoeExpertPrefetchSpan]) -> usize {
        let page_size = system_page_size();
        if spans.is_empty() || self.len == 0 || page_size == 0 {
            return 0;
        }
        let mut raw_ranges: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
        for span in spans {
            if span.byte_len == 0 {
                continue;
            }
            let Some(desc) = self.tensor_metadata(&span.tensor_name) else {
                continue;
            };
            let Some(rel_end) = span.offset_in_tensor.checked_add(span.byte_len) else {
                continue;
            };
            if rel_end > desc.byte_len() {
                continue;
            }
            let Some(abs_start) = desc.absolute_offset().checked_add(span.offset_in_tensor) else {
                continue;
            };
            let abs_end = abs_start.saturating_add(span.byte_len).min(self.len);
            if abs_start >= abs_end {
                continue;
            }
            let aligned_start = align_down_page(abs_start, page_size);
            let aligned_end = align_up_page(abs_end, page_size).min(self.len);
            if aligned_end > aligned_start {
                raw_ranges.push((aligned_start, aligned_end - aligned_start));
            }
        }
        if raw_ranges.is_empty() {
            return 0;
        }
        let merged = coalesce_ranges(raw_ranges);
        let mut total_hinted = 0_usize;
        for (start, len) in merged {
            #[cfg(not(miri))]
            advise_willneed(self.ptr, start, len);
            total_hinted = total_hinted.saturating_add(len);
        }
        self.moe_prefetch_calls.fetch_add(1, Ordering::AcqRel);
        self.moe_prefetched_bytes
            .fetch_add(total_hinted, Ordering::AcqRel);
        total_hinted
    }

    /// Advises the OS kernel to drop clean streaming tail pages beyond the hot working-set budget.
    ///
    /// Returns the total byte length of page-aligned spans advised for reclamation (`0` when locked,
    /// in-memory, or when no evictable tail spans exist). Performs zero heap allocations.
    #[must_use]
    pub fn reclaim_streaming_tail_pages(&self) -> usize {
        if self.is_locked
            || !self.paging_plan.is_oversized
            || self.paging_plan.evictable_tail_ranges.is_empty()
        {
            return 0;
        }
        #[cfg(not(miri))]
        for &(start, len) in &self.paging_plan.evictable_tail_ranges {
            drop_clean_pages(&self.file, self.ptr, start, len);
        }
        if self.paging_plan.dense_overflow {
            #[cfg(feature = "jero-arch-llama")]
            if jero_arch_llama::cached_matrix_count() > 0 {
                jero_arch_llama::clear_repack_cache();
            }
            #[cfg(feature = "jero-arch-mistral")]
            jero_arch_mistral::clear_global_layer_cache();
        }
        self.tail_reclaim_count.fetch_add(1, Ordering::AcqRel);
        self.paging_plan.evictable_tail_bytes
    }

    /// Returns the raw contents of an adjacent `HuggingFace` sidecar `config.json`, if loaded.
    #[must_use]
    pub fn sidecar_config_json(&self) -> Option<&str> {
        self.sidecar_config_json.as_deref()
    }

    /// Returns the detected binary container format (`GGUF` or `SafeTensors`).
    #[must_use]
    pub const fn container_format(&self) -> ModelContainerFormat {
        self.format
    }

    /// Parses a zero-copy [`ParsedModelContainer`] view over the locked memory-mapped bytes.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] or [`K3Error::CapabilityMismatch`] if header parsing fails.
    pub fn parse_container(&self) -> Result<ParsedModelContainer<'_>, K3Error> {
        ParsedModelContainer::parse(self.as_bytes())
    }

    /// Returns the parsed [`ModelMetadata`] for the locked model.
    #[must_use]
    pub const fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Returns the mapped file length in bytes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the mapped file length is zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the raw contiguous byte slice of the locked model file.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: self.ptr is valid for reads up to self.len while this struct is live.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Returns the underlying file reference.
    #[must_use]
    pub const fn file(&self) -> &File {
        &self.file
    }

    /// Returns a reference to the model-scoped [`RepackedTensorStore`].
    #[must_use]
    pub const fn repack_store(&self) -> &RepackedTensorStore {
        &self.repack_store
    }

    /// Returns a lifetime-bound [`ModelView`] pairing these weights with their repacked store.
    #[must_use]
    pub const fn model_view(&self) -> ModelView<'_> {
        ModelView { weights: self }
    }

    /// Returns the current [`RepackSummary`] residency and reuse snapshot.
    #[must_use]
    pub fn repack_summary(&self) -> RepackSummary {
        self.repack_store.summary()
    }

    /// Looks up a repacked tensor by canonical tensor name, incrementing hit/miss telemetry.
    #[must_use]
    pub fn repacked_tensor(&self, name: &str) -> Option<Arc<RepackedTensorEntry>> {
        let idx = self.tensor_index.get(name).copied()?;
        self.repack_store.get_by_index(idx)
    }

    /// Eagerly repacks eligible 2D quantized weight matrices in parallel across `pool` once per
    /// model instance, respecting `#163` memory admission (`eager_repack_enabled`).
    ///
    /// Subsequent calls reuse already-resident tensors and increment `hit_count` with zero
    /// redundant rebuilds (`build_count == 1`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if any eligible weight tensor fails bounds validation or repacking.
    #[allow(clippy::too_many_lines)]
    pub fn prepare_repacked_weights(
        &self,
        pool: Option<&WorkerPool>,
    ) -> Result<RepackSummary, K3Error> {
        if !self.repack_store.eager_admitted
            || self.repack_store.budget_downgraded.load(Ordering::Acquire)
        {
            return Ok(self.repack_store.summary());
        }
        if self.repack_store.populated.load(Ordering::Acquire) {
            self.repack_store.hit_count.fetch_add(1, Ordering::Relaxed);
            return Ok(self.repack_store.summary());
        }

        let _build_guard = self
            .repack_store
            .build_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.repack_store.budget_downgraded.load(Ordering::Acquire) {
            return Ok(self.repack_store.summary());
        }
        if self.repack_store.populated.load(Ordering::Acquire) {
            self.repack_store.hit_count.fetch_add(1, Ordering::Relaxed);
            return Ok(self.repack_store.summary());
        }

        self.repack_store.miss_count.fetch_add(1, Ordering::Relaxed);

        #[cfg(feature = "jero-kernels-rvv")]
        {
            let budget = self.repack_store.repack_arena_budget;
            let mut built: Vec<(usize, Arc<RepackedTensorEntry>)> = Vec::new();
            let mut total_bytes = 0_usize;
            let mut budget_exceeded = false;

            for (idx, desc) in self.metadata.tensors().iter().enumerate() {
                if !is_repackable_matrix_descriptor(desc) {
                    continue;
                }
                if budget == Some(0) {
                    budget_exceeded = true;
                    break;
                }
                let view = self.tensor(desc.name())?;
                let entry = Arc::new(repack_tensor_parallel(&view, pool)?);
                total_bytes = total_bytes.saturating_add(entry.resident_bytes());
                if budget.is_some_and(|cap| total_bytes > cap) {
                    budget_exceeded = true;
                    break;
                }
                built.push((idx, entry));
            }

            if budget_exceeded {
                drop(built);
                self.repack_store.clear();
                self.repack_store
                    .budget_downgraded
                    .store(true, Ordering::Release);
                self.repack_store.populated.store(true, Ordering::Release);
                return Ok(self.repack_store.summary());
            }

            let count = built.len();
            let mut slots = self
                .repack_store
                .slots
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (idx, entry) in built {
                if let Some(slot) = slots.get_mut(idx) {
                    *slot = Some(entry);
                }
            }
            self.repack_store
                .tensors_repacked
                .store(count, Ordering::Release);
            self.repack_store
                .resident_bytes
                .store(total_bytes, Ordering::Release);
        }

        #[cfg(not(feature = "jero-kernels-rvv"))]
        let _ = pool;

        self.repack_store
            .build_count
            .fetch_add(1, Ordering::Relaxed);
        self.repack_store.populated.store(true, Ordering::Release);
        Ok(self.repack_store.summary())
    }
}

#[cfg(feature = "jero-kernels-rvv")]
fn infer_matrix_rows_cols(view: &TensorView<'_>) -> Result<(usize, usize), K3Error> {
    matrix_dims_for_repack(view.shape(), view.quant()).ok_or_else(|| K3Error::TensorBoundsError {
        tensor_name: view.name().to_owned(),
        offset: view.offset(),
        byte_len: view.byte_len(),
        buffer_len: view.as_bytes().len(),
        reason: format!(
            "expected 2D tensor for parallel repack, got {}D",
            view.shape().len()
        ),
    })
}

#[cfg(feature = "jero-kernels-rvv")]
fn is_repackable_matrix_descriptor(desc: &TensorDescriptor) -> bool {
    is_repackable_tensor_spec(desc.name(), desc.shape(), desc.quant())
}

#[cfg(feature = "jero-kernels-rvv")]
fn try_for_each_work<W, F>(pool: Option<&WorkerPool>, work: &mut [W], f: F) -> Result<(), K3Error>
where
    W: Send,
    F: Fn(&mut W) -> Result<(), K3Error> + Sync,
{
    let target_pool = pool.map(|p| p.a100_pool().unwrap_or(p));
    match target_pool {
        Some(p) if p.thread_count() > 1 && work.len() > 1 => {
            p.try_par_chunks_mut(work, 1, |_, chunk| f(&mut chunk[0]))
        }
        Some(p) => p.install(|| work.iter_mut().try_for_each(&f)),
        None => work.iter_mut().try_for_each(&f),
    }
}

/// Repacks an eligible 2D quantized tensor into a compact nibble or block-scaled `i8` entry using
/// disjoint tile-range slices across `pool` worker threads.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if the tensor is not 2D or fails bounds validation, or
/// [`K3Error::CapabilityMismatch`] if the quantization format does not support tile repacking.
#[cfg(feature = "jero-kernels-rvv")]
pub fn repack_tensor_parallel(
    view: &TensorView<'_>,
    pool: Option<&WorkerPool>,
) -> Result<RepackedTensorEntry, K3Error> {
    let (rows, cols) = infer_matrix_rows_cols(view)?;
    let worker_threads = pool
        .map_or(1, |p| {
            p.a100_pool()
                .map_or_else(|| p.thread_count(), WorkerPool::thread_count)
        })
        .max(1);

    match view.quant() {
        QuantType::Q4_0 | QuantType::IQ4_NL => {
            repack_nibble_scale_f16_parallel(view, rows, cols, worker_threads, pool)
        }
        QuantType::Q4_K_M => repack_nibble_q4_k_m_parallel(view, rows, cols, worker_threads, pool),
        QuantType::Q4_1 => {
            PackedNibbleMatrix::from_tensor(view, rows, cols).map(RepackedTensorEntry::Nibble)
        }
        QuantType::Q8_0
        | QuantType::Q5_0
        | QuantType::Q5_1
        | QuantType::Q2_K
        | QuantType::Q3_K
        | QuantType::Q5_K
        | QuantType::Q6_K
        | QuantType::TQ1_0
        | QuantType::TQ2_0
        | QuantType::I2_S => repack_block_scaled_parallel(view, rows, cols, worker_threads, pool),
        QuantType::F32
        | QuantType::F16
        | QuantType::BF16
        | QuantType::Q8_1
        | QuantType::MXFP4
        | QuantType::NVFP4
        | QuantType::MXFP8
        | QuantType::IQ2_XXS
        | QuantType::IQ2_XS
        | QuantType::IQ2_S
        | QuantType::IQ1_S
        | QuantType::IQ1_M
        | QuantType::IQ3_XXS
        | QuantType::IQ3_S
        | QuantType::IQ4_XS => Err(K3Error::CapabilityMismatch {
            architecture: view.quant().as_str().to_owned(),
            reason: format!(
                "tensor '{}' quant {:?} does not support tiled repacking",
                view.name(),
                view.quant()
            ),
        }),
    }
}

#[cfg(feature = "jero-kernels-rvv")]
fn repack_nibble_scale_f16_parallel(
    view: &TensorView<'_>,
    rows: usize,
    cols: usize,
    worker_threads: usize,
    pool: Option<&WorkerPool>,
) -> Result<RepackedTensorEntry, K3Error> {
    const TILE_N: usize = 8;
    const GROUP_ELEMS: usize = 32;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(view.quant().block_elements()) {
        return PackedNibbleMatrix::from_tensor(view, rows, cols).map(RepackedTensorEntry::Nibble);
    }
    let n_tiles = rows.div_ceil(TILE_N);
    let k_blocks32 = cols / GROUP_ELEMS;
    let chunk_tiles = n_tiles.div_ceil(worker_threads).max(1);
    let mut nibble_tiles = vec![Aligned128::zeroed(); n_tiles * k_blocks32];
    let mut scales_f16 = vec![0_u16; n_tiles * k_blocks32 * TILE_N];

    let mut work: Vec<(usize, usize, &mut [Aligned128], &mut [u16])> = nibble_tiles
        .chunks_mut(chunk_tiles * k_blocks32)
        .zip(scales_f16.chunks_mut(chunk_tiles * k_blocks32 * TILE_N))
        .enumerate()
        .map(|(idx, (tile_sub, scale_sub))| {
            let t0 = idx * chunk_tiles;
            let t1 = (t0 + chunk_tiles).min(n_tiles);
            (t0, t1, tile_sub, scale_sub)
        })
        .collect();

    try_for_each_work(pool, &mut work, |(t0, t1, tile_sub, scale_sub)| {
        repack_nibble_into_tile_range(view, rows, cols, *t0..*t1, tile_sub, scale_sub, None, None)
    })?;

    PackedNibbleMatrix::from_scale_f16_buffers(view.quant(), rows, cols, nibble_tiles, scales_f16)
        .map(RepackedTensorEntry::Nibble)
}

#[cfg(feature = "jero-kernels-rvv")]
fn repack_nibble_q4_k_m_parallel(
    view: &TensorView<'_>,
    rows: usize,
    cols: usize,
    worker_threads: usize,
    pool: Option<&WorkerPool>,
) -> Result<RepackedTensorEntry, K3Error> {
    type NibbleChunkWork<'a> = (usize, usize, &'a mut [Aligned128], &'a mut [[u8; 16]]);
    const TILE_N: usize = 8;
    const GROUP_ELEMS: usize = 32;
    const Q4_K_ELEMS: usize = 256;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(Q4_K_ELEMS) {
        return PackedNibbleMatrix::from_tensor(view, rows, cols).map(RepackedTensorEntry::Nibble);
    }
    let n_tiles = rows.div_ceil(TILE_N);
    let k_blocks32 = cols / GROUP_ELEMS;
    let n_sblks = cols / Q4_K_ELEMS;
    let chunk_tiles = n_tiles.div_ceil(worker_threads).max(1);
    let mut nibble_tiles = vec![Aligned128::zeroed(); n_tiles * k_blocks32];
    let mut headers = vec![[0_u8; 16]; n_tiles * n_sblks * TILE_N];

    let mut work: Vec<NibbleChunkWork<'_>> = nibble_tiles
        .chunks_mut(chunk_tiles * k_blocks32)
        .zip(headers.chunks_mut(chunk_tiles * n_sblks * TILE_N))
        .enumerate()
        .map(|(idx, (tile_sub, hdr_sub))| {
            let t0 = idx * chunk_tiles;
            let t1 = (t0 + chunk_tiles).min(n_tiles);
            (t0, t1, tile_sub, hdr_sub)
        })
        .collect();

    try_for_each_work(pool, &mut work, |(t0, t1, tile_sub, hdr_sub)| {
        repack_nibble_into_tile_range(
            view,
            rows,
            cols,
            *t0..*t1,
            tile_sub,
            &mut [],
            None,
            Some(hdr_sub),
        )
    })?;

    PackedNibbleMatrix::from_q4_k_buffers(rows, cols, nibble_tiles, headers)
        .map(RepackedTensorEntry::Nibble)
}

#[cfg(feature = "jero-kernels-rvv")]
fn repack_block_scaled_parallel(
    view: &TensorView<'_>,
    rows: usize,
    cols: usize,
    worker_threads: usize,
    pool: Option<&WorkerPool>,
) -> Result<RepackedTensorEntry, K3Error> {
    const TILE_N: usize = 8;
    let layout = BlockScaledTileLayout::for_tensor(view, rows, cols)?;
    let n_tiles = layout.n_tiles();
    let chunk_tiles = n_tiles.div_ceil(worker_threads).max(1);
    let mut tiles = vec![Aligned128::zeroed(); layout.total_tiles()];
    let mut scales = vec![0.0_f32; layout.total_scales()];
    let mut mins = if layout.has_mins() {
        Some(vec![0.0_f32; layout.total_mins()])
    } else {
        None
    };

    let mut tile_chunks = tiles.chunks_mut(chunk_tiles * layout.k_chunks());
    let mut scale_chunks = scales.chunks_mut(chunk_tiles * layout.scale_groups() * TILE_N);
    let mut min_chunks = mins
        .as_deref_mut()
        .map(|m| m.chunks_mut(chunk_tiles * layout.scale_groups() * TILE_N));

    let mut work = Vec::new();
    let mut idx = 0_usize;
    while let (Some(tile_sub), Some(scale_sub)) = (tile_chunks.next(), scale_chunks.next()) {
        let min_sub = min_chunks.as_mut().and_then(Iterator::next);
        let t0 = idx * chunk_tiles;
        let t1 = (t0 + chunk_tiles).min(n_tiles);
        work.push((t0, t1, tile_sub, scale_sub, min_sub));
        idx += 1;
    }

    try_for_each_work(pool, &mut work, |(t0, t1, tile_sub, scale_sub, min_sub)| {
        repack_into_tile_range(
            view,
            rows,
            cols,
            *t0..*t1,
            tile_sub,
            scale_sub,
            min_sub.as_deref_mut(),
        )
    })?;

    RepackedWeight::from_tile_buffers(layout, tiles, scales, mins)
        .map(RepackedTensorEntry::BlockScaled)
}

impl ModelWeights for LockedModelWeights {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        if self.paging_plan.is_oversized
            && !self.paging_plan.evictable_tail_ranges.is_empty()
            && matches!(
                name,
                "output_norm.weight" | "model.norm.weight" | "output_hc_norm.weight"
            )
        {
            if self.paging_plan.dense_overflow {
                let _ = self.reclaim_streaming_tail_pages();
            } else {
                let sweep = self.sweep_counter.fetch_add(1, Ordering::Relaxed) + 1;
                if sweep.is_multiple_of(SPARSE_MOE_RECLAIM_INTERVAL_SWEEPS) {
                    let _ = self.reclaim_streaming_tail_pages();
                }
            }
        }

        if let Some(&idx) = self.tensor_index.get(name) {
            let desc: &TensorDescriptor = &self.metadata.tensors()[idx];
            return TensorView::from_bytes(
                desc.name(),
                desc.quant(),
                desc.shape(),
                desc.absolute_offset(),
                self.as_bytes(),
            );
        }

        // Tied-embedding fallback (ADR-023 / Qwen2 / Qwen3 / Qwen3.5): when `output.weight`
        // is absent from an autoregressive (non-BitNet) GGUF, alias `token_embd.weight`
        // zero-copy over the already-locked byte range without doubling mlock residency.
        if name == "output.weight"
            && crate::memory::architecture_requires_kv_cache(self.metadata.architecture())
            && !self.metadata.architecture().starts_with("bitnet")
            && let Some(&emb_idx) = self.tensor_index.get("token_embd.weight")
        {
            let desc: &TensorDescriptor = &self.metadata.tensors()[emb_idx];
            return TensorView::from_bytes(
                "output.weight",
                desc.quant(),
                desc.shape(),
                desc.absolute_offset(),
                self.as_bytes(),
            );
        }

        Err(K3Error::TensorBoundsError {
            tensor_name: name.to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: self.len,
            reason: format!("tensor '{name}' not found in locked model weights"),
        })
    }

    fn tensor_count(&self) -> usize {
        self.metadata.tensor_count()
    }

    fn total_weight_bytes(&self) -> usize {
        self.metadata.total_weight_bytes()
    }
}

impl Drop for LockedModelWeights {
    fn drop(&mut self) {
        self.repack_store.clear();
        if ACTIVE_LOCKED_MODEL_COUNT.fetch_sub(1, Ordering::AcqRel) == 1 {
            #[cfg(feature = "jero-arch-llama")]
            jero_arch_llama::clear_repack_cache();
            #[cfg(feature = "jero-arch-mistral")]
            jero_arch_mistral::clear_global_layer_cache();
        }

        let fd = self.file.as_raw_fd();
        let ptr = self.ptr.cast::<libc::c_void>();
        let len = self.len;

        // SAFETY: self.ptr and self.len were mapped by mmap and conditionally locked with mlock.
        // We munlock (when locked), munmap, and release the flock advisory lock.
        unsafe {
            #[cfg(not(miri))]
            if self.is_locked {
                libc::munlock(ptr, len);
            }
            libc::munmap(ptr, len);
            libc::flock(fd, libc::LOCK_UN);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::QuantType;
    use jero_core::test_helpers::create_synthetic_gguf_v3;
    use std::io::Write;

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_locked_model_flock_shared_blocks_exclusive() {
        let tensor_specs = [
            ("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 2][..]),
            ("output_norm.weight", QuantType::F32, &[16][..]),
        ];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);

        let temp_dir = std::env::temp_dir();
        let file_path = temp_dir.join(format!("test_model_{}.gguf", std::process::id()));
        {
            let mut f = File::create(&file_path).expect("create temp model");
            f.write_all(&bytes).expect("write bytes");
            f.sync_all().expect("sync temp model");
        }

        // Open locked model
        let locked_model = LockedModelWeights::open(&file_path).expect("open locked model");
        assert_eq!(locked_model.metadata().architecture(), "synthetic");
        assert_eq!(locked_model.tensor_count(), 2);
        assert!(locked_model.contains_tensor("blk.0.attn_q.weight"));
        assert!(locked_model.contains_tensor("output_norm.weight"));

        let q_tensor = locked_model
            .tensor("blk.0.attn_q.weight")
            .expect("find tensor");
        assert_eq!(q_tensor.quant(), QuantType::Q4_K_M);
        assert_eq!(q_tensor.byte_len(), 288);

        // Verify that another process/fd attempting flock(LOCK_EX | LOCK_NB) is blocked with EWOULDBLOCK
        let second_file = File::open(&file_path).expect("open second handle");
        // SAFETY: Attempting non-blocking exclusive lock on file already held with LOCK_SH.
        let ex_lock =
            unsafe { libc::flock(second_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_ne!(ex_lock, 0, "LOCK_EX must fail when LOCK_SH is held");
        let last_err = std::io::Error::last_os_error();
        assert_eq!(
            last_err.raw_os_error(),
            Some(libc::EWOULDBLOCK),
            "error must be EWOULDBLOCK (EAGAIN)"
        );

        // Clean up
        drop(locked_model);
        drop(second_file);
        let _ = std::fs::remove_file(&file_path);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_locked_model_vmlck_reflected() {
        let tensor_specs = [("weight", QuantType::F32, &[16][..])];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);

        let temp_dir = std::env::temp_dir();
        let file_path = temp_dir.join(format!("test_vmlck_{}.gguf", std::process::id()));
        {
            let mut f = File::create(&file_path).expect("create temp model");
            f.write_all(&bytes).expect("write bytes");
            f.sync_all().expect("sync temp model");
        }

        let locked = LockedModelWeights::open(&file_path).expect("open locked model");
        assert!(!locked.is_empty());

        // Read /proc/self/status to check VmLck
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            let vmlck_line = status.lines().find(|l| l.starts_with("VmLck:"));
            assert!(
                vmlck_line.is_some(),
                "/proc/self/status should contain VmLck"
            );
        }

        drop(locked);
        let _ = std::fs::remove_file(&file_path);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_weights_tied_embedding_lookup() {
        let tensor_specs = [("token_embd.weight", QuantType::F32, &[4, 8][..])];
        let qwen2_bytes = create_synthetic_gguf_v3("qwen2", 32, &tensor_specs);
        let bitnet_bytes = create_synthetic_gguf_v3("bitnet", 32, &tensor_specs);

        let temp_dir = std::env::temp_dir();
        let qwen2_path = temp_dir.join(format!("test_tied_qwen2_{}.gguf", std::process::id()));
        let bitnet_path = temp_dir.join(format!("test_tied_bitnet_{}.gguf", std::process::id()));
        std::fs::write(&qwen2_path, &qwen2_bytes).expect("write qwen2 temp model");
        std::fs::write(&bitnet_path, &bitnet_bytes).expect("write bitnet temp model");

        let locked_qwen2 = LockedModelWeights::open(&qwen2_path).expect("open tied qwen2 model");
        let emb = locked_qwen2
            .tensor("token_embd.weight")
            .expect("token_embd.weight");
        let out = locked_qwen2
            .tensor("output.weight")
            .expect("tied output.weight should alias token_embd.weight");
        assert!(locked_qwen2.contains_tensor("output.weight"));
        assert_eq!(out.name(), "output.weight");
        assert_eq!(out.quant(), emb.quant());
        assert_eq!(out.shape(), emb.shape());
        assert_eq!(out.offset(), emb.offset());
        assert_eq!(out.byte_len(), emb.byte_len());
        assert_eq!(locked_qwen2.total_weight_bytes(), emb.byte_len());

        let locked_bitnet = LockedModelWeights::open(&bitnet_path).expect("open bitnet model");
        assert!(
            locked_bitnet.tensor("output.weight").is_err(),
            "bitnet must not alias output.weight to token_embd.weight"
        );

        drop(locked_qwen2);
        drop(locked_bitnet);
        let _ = std::fs::remove_file(&qwen2_path);
        let _ = std::fs::remove_file(&bitnet_path);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_tied_output_weight_zero_copy_alias() {
        let tied_specs = [("token_embd.weight", QuantType::F32, &[16, 4][..])];
        let tied_bytes = create_synthetic_gguf_v3("qwen3", 32, &tied_specs);

        let untied_specs = [
            ("token_embd.weight", QuantType::F32, &[16, 4][..]),
            ("output.weight", QuantType::F32, &[16, 4][..]),
        ];
        let untied_bytes = create_synthetic_gguf_v3("qwen3", 32, &untied_specs);

        let temp_dir = std::env::temp_dir();
        let tied_path = temp_dir.join(format!("test_tied_alias_{}.gguf", std::process::id()));
        let untied_path = temp_dir.join(format!("test_untied_alias_{}.gguf", std::process::id()));
        std::fs::write(&tied_path, &tied_bytes).expect("write tied model");
        std::fs::write(&untied_path, &untied_bytes).expect("write untied model");

        let tied = LockedModelWeights::open(&tied_path).expect("open tied model");
        let tied_emb = tied.tensor("token_embd.weight").expect("token_embd.weight");
        let tied_out = tied.tensor("output.weight").expect("aliased output.weight");
        assert_eq!(tied_out.as_bytes().as_ptr(), tied_emb.as_bytes().as_ptr());
        assert_eq!(tied_out.as_bytes(), tied_emb.as_bytes());
        assert!(tied.metadata().has_tied_embeddings());

        let untied = LockedModelWeights::open(&untied_path).expect("open untied model");
        let untied_emb = untied
            .tensor("token_embd.weight")
            .expect("token_embd.weight");
        let untied_out = untied
            .tensor("output.weight")
            .expect("explicit output.weight");
        assert_ne!(
            untied_out.as_bytes().as_ptr(),
            untied_emb.as_bytes().as_ptr()
        );
        assert_ne!(untied_out.offset(), untied_emb.offset());
        assert!(!untied.metadata().has_tied_embeddings());

        drop(tied);
        drop(untied);
        let _ = std::fs::remove_file(&tied_path);
        let _ = std::fs::remove_file(&untied_path);
    }

    #[test]
    fn test_repacked_tensor_store_lifecycle_and_clear() {
        let store = RepackedTensorStore::new(4, true, Some(4096));
        assert!(store.eager_admitted());
        assert_eq!(store.repack_arena_budget(), Some(4096));
        assert!(store.get_by_index(0).is_none());
        let snap = store.summary();
        assert_eq!(snap.tensors_repacked, 0);
        assert_eq!(snap.resident_bytes, 0);
        assert_eq!(snap.miss_count, 1);
        assert!(!snap.downgraded);

        store.clear();
        let after_clear = store.summary();
        assert_eq!(after_clear.tensors_repacked, 0);
        assert_eq!(after_clear.resident_bytes, 0);
    }

    #[test]
    #[cfg(all(feature = "jero-kernels-rvv", not(miri)))]
    fn test_parallel_slice_repack_equivalence_across_worker_pool() {
        use crate::affinity::resolve_affinity;
        use jero_core::{CoordinationProfile, GgufFile};

        let tensor_specs = [
            ("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 16][..]),
            ("blk.0.attn_k.weight", QuantType::Q4_0, &[32, 16][..]),
            ("blk.0.attn_v.weight", QuantType::Q8_0, &[32, 16][..]),
        ];
        let mut bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        // Deterministic non-zero block pattern in payload tail to exercise every tile/scale path.
        let tail = bytes.len();
        for (i, byte) in bytes[tail.saturating_sub(2048)..].iter_mut().enumerate() {
            *byte ^= u8::try_from((i * 17 + 3) % 251).unwrap_or(0);
        }
        let gguf = GgufFile::parse(&bytes).expect("parse synthetic gguf");

        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(2));
        let affinity = resolve_affinity(None, None, Some(threads)).expect("host affinity");
        let pool = WorkerPool::with_coordination(affinity, CoordinationProfile::Rayon)
            .expect("spawn worker pool");

        // 1. Q4_K_M compact nibble parallel vs sequential reference + i8 parallel slices check
        let q4k = gguf.tensor("blk.0.attn_q.weight").expect("q4_k tensor");
        let par_q4k = repack_tensor_parallel(&q4k, Some(&pool)).expect("parallel q4_k nibble");
        let seq_q4k = PackedNibbleMatrix::repack(&q4k).expect("seq q4_k nibble");
        let par_nibble = par_q4k.as_nibble().expect("nibble variant");
        assert_eq!(par_nibble.rows(), seq_q4k.rows());
        assert_eq!(par_nibble.cols(), seq_q4k.cols());
        assert_eq!(par_nibble.packed_bytes(), seq_q4k.packed_bytes());

        let mut i8_tiles = vec![0_i8; 2 * 16 * 128];
        let mut i8_scales = vec![0.0_f32; 2 * 8 * 8];
        let mut i8_mins = vec![0.0_f32; 2 * 8 * 8];
        jero_kernels_rvv::repack::repack_q4_k_m_parallel_slices(
            &q4k,
            16,
            256,
            0..2,
            &mut i8_tiles,
            &mut i8_scales,
            &mut i8_mins,
        )
        .expect("repack_q4_k_m_parallel_slices succeeds");
        assert!(i8_scales.iter().any(|&v| v != 0.0));

        // 2. Q4_0 compact nibble parallel vs sequential reference via QuantizedActQ8::quantize
        let q4_0 = gguf.tensor("blk.0.attn_k.weight").expect("q4_0 tensor");
        let par_q4_0 = repack_tensor_parallel(&q4_0, Some(&pool)).expect("parallel q4_0 nibble");
        let seq_q4_0 = PackedNibbleMatrix::repack(&q4_0).expect("seq q4_0 nibble");
        let par_q4_0_nib = par_q4_0.as_nibble().expect("q4_0 nibble");
        let acts = vec![0.25_f32; 2 * seq_q4_0.cols()];
        let q_act = jero_kernels_rvv::repack::QuantizedActQ8::quantize(&acts, 2, seq_q4_0.cols())
            .expect("quantize acts");
        let mut out_par = vec![0.0_f32; 2 * par_q4_0_nib.rows()];
        let mut out_seq = vec![0.0_f32; 2 * seq_q4_0.rows()];
        par_q4_0_nib
            .gemm(&mut out_par, &q_act)
            .expect("par nibble gemm");
        seq_q4_0
            .gemm(&mut out_seq, &q_act)
            .expect("seq nibble gemm");
        assert_eq!(out_par, out_seq);

        // 3. Q8_0 block-scaled i8 parallel vs sequential row dequantization
        let q8_0 = gguf.tensor("blk.0.attn_v.weight").expect("q8_0 tensor");
        let par_q8 = repack_tensor_parallel(&q8_0, Some(&pool)).expect("parallel q8_0");
        let seq_q8 = RepackedWeight::repack(&q8_0).expect("seq q8_0");
        let par_bs = par_q8.as_block_scaled().expect("block scaled variant");
        assert_eq!(par_bs.rows(), seq_q8.rows());
        assert_eq!(par_bs.cols(), seq_q8.cols());
        for row in 0..seq_q8.rows() {
            let mut r_par = vec![0.0_f32; seq_q8.cols()];
            let mut r_seq = vec![0.0_f32; seq_q8.cols()];
            par_bs.dequantize_row(row, &mut r_par).expect("dequant par");
            seq_q8.dequantize_row(row, &mut r_seq).expect("dequant seq");
            assert_eq!(r_par, r_seq, "row {row} mismatch");
        }
    }

    #[test]
    #[cfg(feature = "jero-arch-synthetic")]
    #[cfg_attr(miri, ignore)]
    fn test_locked_weights_repeat_repack_reuse_and_drop_cleanup() {
        use crate::affinity::resolve_affinity;
        use crate::memory::MockMemoryInspector;
        use jero_core::CoordinationProfile;

        let tensor_specs = [
            ("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 16][..]),
            ("blk.0.attn_v.weight", QuantType::Q4_K_M, &[256, 16][..]),
            ("output_norm.weight", QuantType::F32, &[16][..]),
        ];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let temp_path =
            std::env::temp_dir().join(format!("test_repack_reuse_{}.gguf", std::process::id()));
        std::fs::write(&temp_path, &bytes).expect("write model");

        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(2));
        let affinity = resolve_affinity(None, None, Some(threads)).expect("host affinity");
        let pool = WorkerPool::with_coordination(affinity, CoordinationProfile::Rayon)
            .expect("worker pool");

        let inspector = MockMemoryInspector::new(256 * 1024 * 1024, 256 * 1024 * 1024);
        let (locked, _recipe, footprint) =
            LockedModelWeights::open_with_admission(&temp_path, 64, &inspector)
                .expect("open with generous admission");
        assert!(footprint.eager_repack_enabled);

        let before = ACTIVE_LOCKED_MODEL_COUNT.load(Ordering::Acquire);
        assert!(before >= 1);

        // Repeat 3 prompt passes reuse the same load-time repacked matrices without rebuilds
        let first = locked
            .prepare_repacked_weights(Some(&pool))
            .expect("initial repack");
        let second = locked
            .prepare_repacked_weights(Some(&pool))
            .expect("second pass reuse");
        let third = locked
            .prepare_repacked_weights(Some(&pool))
            .expect("third pass reuse");

        assert_eq!(first.build_count, 1);
        assert_eq!(second.build_count, 1);
        assert_eq!(third.build_count, 1);
        assert_eq!(third.miss_count, 1);
        assert_eq!(third.hit_count, 2);
        #[cfg(feature = "jero-kernels-rvv")]
        {
            assert_eq!(first.tensors_repacked, 2);
            assert!(first.resident_bytes > 0);
            let view = locked.model_view();
            assert!(view.repacked_tensor("blk.0.attn_q.weight").is_some());
            assert!(view.repacked_tensor("blk.0.attn_v.weight").is_some());
            assert_eq!(view.repack_summary().hit_count, 4);
        }

        // Verify automatic Drop frees 100% of repacked store allocations without calling clear()
        #[cfg(feature = "jero-kernels-rvv")]
        let weak_entry = {
            let entry = locked
                .repacked_tensor("blk.0.attn_q.weight")
                .expect("repacked entry exists before drop");
            let weak = Arc::downgrade(&entry);
            assert!(weak.upgrade().is_some());
            weak
        };
        drop(locked);
        #[cfg(feature = "jero-kernels-rvv")]
        assert!(
            weak_entry.upgrade().is_none(),
            "dropping LockedModelWeights must automatically free all repacked entries"
        );

        // Tight budget that fits base but downgrades optional repack arena keeps eager_admitted = false
        let exact_base = footprint.base_required_bytes();
        let tight = MockMemoryInspector::new(exact_base, exact_base);
        let (downgraded_weights, _, downgraded_fp) =
            LockedModelWeights::open_with_admission(&temp_path, 64, &tight)
                .expect("admit downgraded footprint");
        assert!(!downgraded_fp.eager_repack_enabled);
        let downgraded_summary = downgraded_weights
            .prepare_repacked_weights(Some(&pool))
            .expect("downgraded prepare succeeds as no-op");
        assert!(downgraded_summary.downgraded);
        assert_eq!(downgraded_summary.tensors_repacked, 0);
        assert_eq!(downgraded_summary.resident_bytes, 0);
        drop(downgraded_weights);

        let _ = std::fs::remove_file(&temp_path);
    }

    #[cfg(all(feature = "jero-kernels-rvv", not(miri)))]
    fn build_synthetic_llama_repack_gguf_bytes() -> Vec<u8> {
        use jero_core::GgufValue;
        use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

        let extra_kvs = [
            ("llama.block_count", GgufValue::Uint32(1)),
            ("llama.embedding_length", GgufValue::Uint32(256)),
            ("llama.feed_forward_length", GgufValue::Uint32(512)),
            ("llama.attention.head_count", GgufValue::Uint32(4)),
            ("llama.attention.head_count_kv", GgufValue::Uint32(4)),
        ];
        let tensor_specs = [
            ("token_embd.weight", QuantType::F32, &[256usize, 16][..]),
            ("blk.0.attn_norm.weight", QuantType::F32, &[256][..]),
            ("blk.0.attn_q.weight", QuantType::Q5_K, &[256, 256][..]),
            ("blk.0.attn_k.weight", QuantType::Q4_K_M, &[256, 256][..]),
            ("blk.0.attn_v.weight", QuantType::Q8_0, &[256, 256][..]),
            ("blk.0.attn_output.weight", QuantType::F32, &[256, 256][..]),
            ("blk.0.ffn_norm.weight", QuantType::F32, &[256][..]),
            ("blk.0.ffn_gate.weight", QuantType::F32, &[256, 512][..]),
            ("blk.0.ffn_up.weight", QuantType::F32, &[256, 512][..]),
            ("blk.0.ffn_down.weight", QuantType::F32, &[512, 256][..]),
            ("output_norm.weight", QuantType::F32, &[256][..]),
            ("output.weight", QuantType::F32, &[256, 16][..]),
        ];
        create_synthetic_gguf_v3_with_kvs("llama", 32, &extra_kvs, &tensor_specs)
    }

    #[test]
    #[cfg(all(feature = "jero-kernels-rvv", not(miri)))]
    fn test_repack_arena_budget_enforced_and_block_scaled_mins_accounted() {
        use crate::memory::{SystemMemoryInspector, calculate_footprint_with_slots};
        use std::io::Write;

        let bytes = build_synthetic_llama_repack_gguf_bytes();

        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = dir.join(format!("jero_repack_budget_test_{pid}_{ts}.gguf"));
        {
            let mut file = File::create(&path).expect("create temp gguf");
            file.write_all(&bytes).expect("write temp gguf");
            file.sync_all().expect("sync temp gguf");
        }

        let file = File::open(&path).expect("open temp gguf");
        let (mut locked, _recipe, footprint) = LockedModelWeights::from_file_with_admission(
            file,
            Some(64),
            &SystemMemoryInspector,
            true,
        )
        .expect("admit synthetic gguf");

        let q5k_view = locked.tensor("blk.0.attn_q.weight").expect("q5_k view");
        let q5k_entry = repack_tensor_parallel(&q5k_view, None).expect("repack q5_k");
        let q5k_bs = q5k_entry.as_block_scaled().expect("q5_k is block scaled");
        let expected_meta =
            q5k_bs.n_tiles() * (q5k_bs.k_padded() / q5k_bs.group_size()) * 8 * size_of::<f32>();
        assert_eq!(
            q5k_entry.resident_bytes(),
            q5k_bs.aligned_bytes() + expected_meta * 2,
            "Q5_K BlockScaled resident_bytes must include both scales and mins"
        );

        let full_summary = locked.prepare_repacked_weights(None).expect("prepare full");
        assert!(!full_summary.downgraded);
        assert_eq!(full_summary.tensors_repacked, 3);
        assert!(
            full_summary.resident_bytes <= footprint.repack_arena_bytes,
            "actual resident bytes ({}) must not exceed admitted repack arena ({})",
            full_summary.resident_bytes,
            footprint.repack_arena_bytes
        );

        // Verify unpadded TILE_N=8 + Q4_1 scales_f16/mins_f16 estimate bounds exact PackedNibbleMatrix residency
        let q4_1_specs = [("blk.0.attn_k.weight", QuantType::Q4_1, &[32, 5][..])];
        let q4_1_bytes = create_synthetic_gguf_v3("qwen2", 32, &q4_1_specs);
        let q4_1_path = dir.join(format!("jero_repack_q4_1_test_{pid}_{ts}.gguf"));
        {
            let mut file = File::create(&q4_1_path).expect("create q4_1 temp gguf");
            file.write_all(&q4_1_bytes).expect("write q4_1 temp gguf");
            file.sync_all().expect("sync q4_1 temp gguf");
        }
        let q4_1_locked = LockedModelWeights::open(&q4_1_path).expect("open q4_1 gguf");
        let q4_1_view = q4_1_locked
            .tensor("blk.0.attn_k.weight")
            .expect("q4_1 view");
        let q4_1_entry = repack_tensor_parallel(&q4_1_view, None).expect("repack q4_1");
        assert_eq!(q4_1_entry.resident_bytes(), 160);
        let q4_1_fp =
            calculate_footprint_with_slots(q4_1_locked.metadata(), 64, 1).expect("q4_1 footprint");
        assert!(
            q4_1_fp.repack_arena_bytes >= q4_1_entry.resident_bytes(),
            "Q4_1 unpadded TILE_N=8 estimate ({}) must cover exact residency ({})",
            q4_1_fp.repack_arena_bytes,
            q4_1_entry.resident_bytes()
        );
        drop(q4_1_locked);
        let _ = std::fs::remove_file(&q4_1_path);

        // Enforce tight budget cap smaller than total_bytes -> reject & downgrade without over-budget retention
        locked.repack_store().clear();
        locked.repack_store = RepackedTensorStore::new(
            locked.metadata().tensors().len(),
            true,
            Some(full_summary.resident_bytes.saturating_sub(1)),
        );
        let rejected = locked
            .prepare_repacked_weights(None)
            .expect("over-budget repack downgrades cleanly without error");
        assert!(rejected.downgraded);
        assert_eq!(rejected.tensors_repacked, 0);
        assert_eq!(rejected.resident_bytes, 0);
        assert!(locked.repacked_tensor("blk.0.attn_q.weight").is_none());
        assert!(locked.repacked_tensor("blk.0.attn_k.weight").is_none());
        let repeat_rejected = locked
            .prepare_repacked_weights(None)
            .expect("repeat over-budget stays downgraded");
        assert!(repeat_rejected.downgraded);
        assert_eq!(repeat_rejected.resident_bytes, 0);

        drop(locked);
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(all(feature = "jero-arch-qwen", not(miri)))]
    #[allow(clippy::too_many_lines)]
    fn build_qwen3_test_safetensors_bytes_dims(
        vocab: usize,
        hidden: usize,
        ffn: usize,
        head_dim: usize,
        kv_dim: usize,
    ) -> Vec<u8> {
        use jero_core::safetensors::test_helpers::create_synthetic_safetensors;

        type Qwen3Row<'a> = (&'a str, &'a [usize], Option<(usize, f32)>);

        let table: [Qwen3Row<'_>; 14] = [
            (
                "model.embed_tokens.weight",
                &[vocab, hidden],
                Some((1, 0.05)),
            ),
            ("model.layers.0.input_layernorm.weight", &[hidden], None),
            (
                "model.layers.0.self_attn.q_proj.weight",
                &[hidden, hidden],
                Some((2, 0.04)),
            ),
            ("model.layers.0.self_attn.q_norm.weight", &[head_dim], None),
            (
                "model.layers.0.self_attn.k_proj.weight",
                &[kv_dim, hidden],
                Some((3, 0.04)),
            ),
            ("model.layers.0.self_attn.k_norm.weight", &[head_dim], None),
            (
                "model.layers.0.self_attn.v_proj.weight",
                &[kv_dim, hidden],
                Some((4, 0.04)),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                &[hidden, hidden],
                Some((5, 0.04)),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                &[hidden],
                None,
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                &[ffn, hidden],
                Some((6, 0.03)),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                &[ffn, hidden],
                Some((7, 0.03)),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                &[hidden, ffn],
                Some((8, 0.03)),
            ),
            ("model.norm.weight", &[hidden], None),
            ("lm_head.weight", &[vocab, hidden], Some((9, 0.05))),
        ];
        let owned: Vec<(&str, &[usize], Vec<u8>)> = table
            .iter()
            .map(|&(name, shape, spec)| {
                let len: usize = shape.iter().product();
                let bytes = (0..len)
                    .flat_map(|i| {
                        let val = match spec {
                            None => 1.0_f32,
                            Some((seed, scale)) => {
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "bounded test index fits f32"
                                )]
                                let d = ((((i * 11 + seed * 5 + 3) % 19) as f32) - 9.0) * scale;
                                d
                            }
                        };
                        val.to_le_bytes()
                    })
                    .collect();
                (name, shape, bytes)
            })
            .collect();
        let specs: Vec<(&str, QuantType, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, s, b)| (*n, QuantType::F32, *s, b.as_slice()))
            .collect();
        let hidden_s = hidden.to_string();
        let ffn_s = ffn.to_string();
        let heads_q_s = (hidden / head_dim).to_string();
        let heads_kv_s = (kv_dim / head_dim).to_string();
        let head_dim_s = head_dim.to_string();
        let vocab_s = vocab.to_string();
        create_synthetic_safetensors(
            &[
                ("general.architecture", "qwen3"),
                ("num_hidden_layers", "1"),
                ("hidden_size", &hidden_s),
                ("intermediate_size", &ffn_s),
                ("num_attention_heads", &heads_q_s),
                ("num_key_value_heads", &heads_kv_s),
                ("head_dim", &head_dim_s),
                ("vocab_size", &vocab_s),
                ("rms_norm_eps", "1e-6"),
                ("rope_theta", "1000000"),
            ],
            &specs,
        )
    }

    #[cfg(all(feature = "jero-arch-qwen", not(miri)))]
    fn build_qwen3_test_safetensors_bytes(vocab: usize) -> Vec<u8> {
        build_qwen3_test_safetensors_bytes_dims(vocab, 16, 32, 8, 8)
    }

    #[test]
    #[cfg(all(feature = "jero-arch-qwen", not(miri)))]
    fn test_locked_model_weights_safetensors_admission_and_forward() {
        use crate::engine::SinglePromptEngine;
        use crate::kv::SingleSlotKvArena;
        use crate::memory::SystemMemoryInspector;
        use std::io::Write;

        let vocab = 12_usize;
        let st_bytes = build_qwen3_test_safetensors_bytes(vocab);
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "jero_st_admission_{}_{ts}.safetensors",
            std::process::id()
        ));
        {
            let mut f = File::create(&path).expect("create temp safetensors");
            f.write_all(&st_bytes).expect("write temp safetensors");
            f.sync_all().expect("sync temp safetensors");
        }

        let (locked, recipe, footprint) =
            LockedModelWeights::open_with_admission(&path, 16, &SystemMemoryInspector)
                .expect("admit safetensors qwen3");
        assert_eq!(locked.container_format(), ModelContainerFormat::SafeTensors);
        assert!(matches!(
            locked.parse_container().expect("parse container"),
            ParsedModelContainer::SafeTensors(_)
        ));
        assert_eq!(recipe.architecture_id(), "qwen3");
        assert!(footprint.weight_bytes > 0);
        assert!(footprint.kv_bytes > 0);

        let mut arena = SingleSlotKvArena::new(locked.metadata(), 16).expect("kv arena");
        let mut engine = SinglePromptEngine::new();
        let summary = engine
            .evaluate_prompt(
                recipe.as_ref(),
                &locked,
                &mut arena,
                &[1, 3, 5],
                vocab,
                2,
                |_| Ok(crate::engine::StreamAction::Continue),
            )
            .expect("qwen3 safetensors forward");
        assert_eq!(summary.generated_tokens.len(), 2);

        drop(locked);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    #[cfg(not(miri))]
    fn test_open_with_options_no_mlock_skips_admission_and_locking() {
        struct ZeroMemoryInspector;
        impl MemoryInspector for ZeroMemoryInspector {
            fn available_memory_bytes(&self) -> Result<u64, K3Error> {
                Ok(0)
            }
            fn rlimit_memlock_bytes(&self) -> Result<u64, K3Error> {
                Ok(0)
            }
        }

        let vocab = 16_usize;
        let st_bytes = build_qwen3_test_safetensors_bytes(vocab);
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "jero_no_mlock_{}_{ts}.safetensors",
            std::process::id()
        ));
        {
            let mut f = File::create(&path).expect("create temp safetensors");
            f.write_all(&st_bytes).expect("write temp safetensors");
            f.sync_all().expect("sync temp safetensors");
        }

        let err = LockedModelWeights::open_with_admission(&path, 16, &ZeroMemoryInspector)
            .expect_err("default mode must fail closed on zero memlock headroom");
        assert!(matches!(err, K3Error::InsufficientLockableMemory { .. }));

        let (locked, recipe, footprint) =
            LockedModelWeights::open_with_options(&path, 16, &ZeroMemoryInspector, true)
                .expect("--no-mlock must bypass admission refusal and mlock");
        assert!(!locked.is_locked());
        assert!(locked.is_shared_mmap());
        assert_eq!(recipe.architecture_id(), "qwen3");
        assert!(footprint.weight_bytes > 0);

        drop(locked);
        let _ = std::fs::remove_file(&path);
    }

    fn assert_spans_exclude(
        ranges: &[(usize, usize)],
        desc: &TensorDescriptor,
        page: usize,
        label: &str,
    ) {
        let desc_end = desc.absolute_offset() + desc.byte_len();
        for &(start, len) in ranges {
            let end = start + len;
            assert!(
                desc_end <= start || desc.absolute_offset() >= end,
                "{label} [{}, {desc_end}) must stay outside evictable span [{start}, {end})",
                desc.absolute_offset()
            );
            assert_eq!(start % page, 0);
            assert_eq!(len % page, 0);
        }
    }

    #[test]
    fn test_mmap_paging_plan_in_memory_sparse_moe_and_dense_overflow() {
        let page = 4096_usize;
        // 1. In-memory model (file_len <= available_bytes): not oversized, no evictable tail.
        let in_mem_bytes = create_synthetic_gguf_v3(
            "llama",
            32,
            &[
                ("blk.0.attn_q.weight", QuantType::F32, &[32, 32][..]),
                ("output_norm.weight", QuantType::F32, &[32][..]),
            ],
        );
        let in_mem_gguf = GgufFile::parse(&in_mem_bytes).expect("parse in-mem gguf");
        let in_mem_plan = MmapPagingPlan::compute(
            in_mem_gguf.metadata(),
            in_mem_bytes.len(),
            page,
            u64::try_from(in_mem_bytes.len() * 4).unwrap(),
            0,
            false,
        );
        assert!(!in_mem_plan.is_oversized);
        assert!(!in_mem_plan.dense_overflow);
        assert_eq!(in_mem_plan.evictable_tail_ranges, []);
        assert_eq!(in_mem_plan.evictable_tail_bytes, 0);

        // 2. Sparse MoE oversized model: critical + dense fit in hot budget, 3D experts overflow.
        let moe_bytes = create_synthetic_gguf_v3(
            "llama4",
            32,
            &[
                ("output_norm.weight", QuantType::F32, &[64][..]),
                ("output.weight", QuantType::F32, &[64, 16][..]),
                ("blk.0.attn_q.weight", QuantType::F32, &[32, 32][..]),
                (
                    "blk.0.ffn_gate_exps.weight",
                    QuantType::F32,
                    &[64, 64, 8][..],
                ),
            ],
        );
        let moe_gguf = GgufFile::parse(&moe_bytes).expect("parse moe gguf");
        let moe_avail = 64 * 1024_u64;
        assert!(u64::try_from(moe_bytes.len()).unwrap() > moe_avail);
        let moe_plan = MmapPagingPlan::compute(
            moe_gguf.metadata(),
            moe_bytes.len(),
            page,
            moe_avail,
            0,
            false,
        );
        assert!(moe_plan.is_oversized);
        assert!(!moe_plan.dense_overflow);
        assert_ne!(moe_plan.random_ranges, []);
        assert!(moe_plan.evictable_tail_bytes > 0);
        let out_desc = moe_gguf
            .metadata()
            .find_tensor("output.weight")
            .expect("output.weight desc");
        assert_spans_exclude(
            &moe_plan.evictable_tail_ranges,
            out_desc,
            page,
            "output.weight",
        );

        // 3. Dense oversized model: critical + dense exceed hot budget -> dense_overflow = true.
        let dense_bytes = create_synthetic_gguf_v3(
            "llama",
            32,
            &[
                ("output_norm.weight", QuantType::F32, &[64][..]),
                ("output.weight", QuantType::F32, &[64, 16][..]),
                ("blk.0.attn_q.weight", QuantType::F32, &[128, 128][..]),
                ("blk.1.attn_q.weight", QuantType::F32, &[128, 128][..]),
            ],
        );
        let dense_gguf = GgufFile::parse(&dense_bytes).expect("parse dense gguf");
        let dense_avail = 48 * 1024_u64;
        assert!(u64::try_from(dense_bytes.len()).unwrap() > dense_avail);
        let dense_plan = MmapPagingPlan::compute(
            dense_gguf.metadata(),
            dense_bytes.len(),
            page,
            dense_avail,
            0,
            false,
        );
        assert!(dense_plan.is_oversized);
        assert!(dense_plan.dense_overflow);
        assert!(dense_plan.evictable_tail_bytes > 0);
        let norm_desc = dense_gguf
            .metadata()
            .find_tensor("output_norm.weight")
            .expect("output_norm.weight desc");
        assert_spans_exclude(
            &dense_plan.evictable_tail_ranges,
            norm_desc,
            page,
            "output_norm.weight",
        );
    }

    #[test]
    #[cfg(all(feature = "jero-arch-qwen", not(miri)))]
    fn test_oversized_zero_copy_mmap_parity_and_tail_reclaim() {
        use crate::engine::SinglePromptEngine;
        use crate::kv::SingleSlotKvArena;
        use crate::memory::{MockMemoryInspector, calculate_footprint};
        use std::io::Write;

        let vocab = 128_usize;
        // Real multi-page tensors (~290 KiB) so interior page-aligned spans exist on both
        // 4 KiB Linux and 16 KiB macOS kernels.
        let padded = build_qwen3_test_safetensors_bytes_dims(vocab, 64, 256, 32, 32);

        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "jero_oversized_mmap_parity_{}_{ts}.safetensors",
            std::process::id()
        ));
        {
            let mut f = File::create(&path).expect("create temp safetensors");
            f.write_all(&padded).expect("write padded safetensors");
            f.sync_all().expect("sync padded safetensors");
        }

        // Baseline: locked in-memory execution with generous RAM.
        let generous = MockMemoryInspector::new(256 * 1024 * 1024, 256 * 1024 * 1024);
        let (locked_ref, recipe_ref, _fp_ref) =
            LockedModelWeights::open_with_admission(&path, 16, &generous)
                .expect("open locked baseline");
        let mut kv_ref = SingleSlotKvArena::new(locked_ref.metadata(), 16).expect("locked kv");
        let mut engine_ref = SinglePromptEngine::new();
        let ref_summary = engine_ref
            .evaluate_prompt(
                recipe_ref.as_ref(),
                &locked_ref,
                &mut kv_ref,
                &[1, 3, 5],
                vocab,
                3,
                |_| Ok(crate::engine::StreamAction::Continue),
            )
            .expect("baseline forward");

        // Oversized zero-copy mmap: available RAM fits anonymous KV + scratch but is strictly less than file_len.
        let fp = calculate_footprint(locked_ref.metadata(), 16).expect("footprint");
        let tight_avail = fp
            .kv_bytes
            .saturating_add(fp.prefill_scratch_bytes as u64)
            .saturating_add(8192);
        assert!(tight_avail < u64::try_from(padded.len()).unwrap());
        let tight_insp = MockMemoryInspector::new(tight_avail, 4096);

        let (mmap_weights, recipe_mmap, fp_mmap) =
            LockedModelWeights::open_with_options(&path, 16, &tight_insp, true)
                .expect("oversized demand-paged mmap must open cleanly");
        assert!(mmap_weights.is_shared_mmap());
        assert!(!mmap_weights.is_locked());
        assert!(mmap_weights.is_oversized_mmap());
        assert!(!fp_mmap.eager_repack_enabled);
        assert_eq!(fp_mmap.repack_arena_bytes, 0);
        assert!(mmap_weights.evictable_tail_bytes() > 0);

        let mut kv_mmap = SingleSlotKvArena::new_with_mlock(mmap_weights.metadata(), 16, false)
            .expect("unlocked lazy kv");
        assert!(!kv_mmap.is_locked());
        let mut engine_mmap = SinglePromptEngine::new();
        let mmap_summary = engine_mmap
            .evaluate_prompt(
                recipe_mmap.as_ref(),
                &mmap_weights.model_view(),
                &mut kv_mmap,
                &[1, 3, 5],
                vocab,
                3,
                |_| Ok(crate::engine::StreamAction::Continue),
            )
            .expect("oversized mmap forward");

        assert_eq!(mmap_summary.generated_tokens, ref_summary.generated_tokens);
        assert!(
            mmap_weights.tail_reclaim_count() > 0
                || mmap_weights.reclaim_streaming_tail_pages() > 0,
            "oversized mmap streaming must reclaim tail pages"
        );
        assert!(mmap_weights.tail_reclaim_count() > 0);

        drop(mmap_weights);
        drop(locked_ref);
        let _ = std::fs::remove_file(&path);
    }
}

/// Multi-shard `SafeTensors` weight pool backed by [`jero_core::ShardedSafeTensorsIndex`] and
/// individual `MAP_SHARED` [`LockedModelWeights`] shard mappings holding `flock(LOCK_SH)` and
/// consistent container-wide `RLIMIT_MEMLOCK` / arena-only admission (`#302`, `#381`).
#[derive(Debug)]
pub struct ShardedLockedModelWeights {
    index: jero_core::ShardedSafeTensorsIndex,
    shards: BTreeMap<String, LockedModelWeights>,
    total_weight_bytes: usize,
    architecture: String,
    moe_prefetch_calls: AtomicUsize,
    moe_prefetched_bytes: AtomicUsize,
}

fn open_shard_raw_mmap(
    path: &Path,
    label: &str,
) -> Result<
    (
        File,
        *mut u8,
        usize,
        bool,
        ModelContainerFormat,
        ModelMetadata,
    ),
    K3Error,
> {
    let file = File::open(path).map_err(|err| K3Error::CapabilityMismatch {
        architecture: "unknown".to_owned(),
        reason: format!("failed to open shard file '{label}': {err}"),
    })?;
    let fd = file.as_raw_fd();
    // SAFETY: Non-blocking shared advisory lock on valid open shard descriptor (ADR-040).
    let flock_res = unsafe { libc::flock(fd, libc::LOCK_SH | libc::LOCK_NB) };
    if flock_res != 0 {
        let last_err = std::io::Error::last_os_error();
        let raw_code = last_err.raw_os_error().unwrap_or(0);
        return Err(K3Error::CapabilityMismatch {
            architecture: "unknown".to_owned(),
            reason: format!(
                "shard file '{label}' is locked exclusively by another process (flock error: {last_err} [errno: {raw_code}])"
            ),
        });
    }
    let meta_fs = file.metadata().map_err(|err| {
        // SAFETY: Releasing shared lock acquired above.
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        K3Error::TensorBoundsError {
            tensor_name: "header".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!("failed to read shard metadata '{label}': {err}"),
        }
    })?;
    let file_len = usize::try_from(meta_fs.len()).map_err(|_| {
        // SAFETY: Releasing shared lock acquired above.
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        K3Error::TensorBoundsError {
            tensor_name: "header".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: format!("shard file '{label}' length exceeds usize"),
        }
    })?;
    if file_len == 0 {
        // SAFETY: Releasing shared lock acquired above.
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        return Err(K3Error::TensorBoundsError {
            tensor_name: "header".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!("shard file '{label}' is empty (0 bytes)"),
        });
    }
    let mut is_shared_mmap = true;
    // SAFETY: Mapping non-empty valid fd read-only with MAP_SHARED.
    let mut raw_void = unsafe {
        libc::mmap(
            ptr::null_mut(),
            file_len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    if raw_void == libc::MAP_FAILED {
        is_shared_mmap = false;
        // SAFETY: Fallback read-only MAP_PRIVATE mapping on non-empty valid fd.
        raw_void = unsafe {
            libc::mmap(
                ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            )
        };
    }
    if raw_void == libc::MAP_FAILED {
        // SAFETY: Releasing shared lock after mmap failure.
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        let len_u64 = u64::try_from(file_len).unwrap_or(u64::MAX);
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes: len_u64,
            weight_bytes: len_u64,
            kv_bytes: 0,
            available_bytes: 0,
            rlimit_memlock_bytes: 0,
        });
    }
    let raw_ptr = raw_void.cast::<u8>();
    // SAFETY: raw_ptr is valid for reads up to file_len.
    let slice = unsafe { std::slice::from_raw_parts(raw_ptr, file_len) };
    let container = match ParsedModelContainer::parse(slice) {
        Ok(c) => c,
        Err(err) => {
            // SAFETY: Unmapping and releasing flock on container parse error.
            unsafe {
                libc::munmap(raw_void, file_len);
                libc::flock(fd, libc::LOCK_UN);
            }
            return Err(err);
        }
    };
    let format = container.format();
    let metadata = container.metadata().clone();
    Ok((file, raw_ptr, file_len, is_shared_mmap, format, metadata))
}

struct PendingShard {
    name: String,
    file: File,
    ptr: *mut u8,
    len: usize,
    is_shared_mmap: bool,
    format: ModelContainerFormat,
    metadata: ModelMetadata,
}

impl Drop for PendingShard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let fd = self.file.as_raw_fd();
            // SAFETY: Cleaning up un-promoted shard mapping and flock.
            unsafe {
                libc::munmap(self.ptr.cast::<libc::c_void>(), self.len);
                libc::flock(fd, libc::LOCK_UN);
            }
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "evaluates container-wide admission once and promotes all mmap shards atomically"
)]
fn finalize_shards<I: MemoryInspector>(
    pending: Vec<PendingShard>,
    merged_metadata: &ModelMetadata,
    n_ctx: usize,
    inspector: &I,
    residency_mode: MemoryResidencyMode,
    memlock_ceiling_override: Option<u64>,
) -> Result<(Vec<(String, LockedModelWeights)>, bool), K3Error> {
    let effective_ceiling = memlock_ceiling_override.map_or(DEFAULT_LIMIT_MEMLOCK_BYTES, |c| {
        c.min(DEFAULT_LIMIT_MEMLOCK_BYTES)
    });
    let total_file_bytes: u64 = pending.iter().fold(0_u64, |acc, s| {
        acc.saturating_add(u64::try_from(s.len).unwrap_or(u64::MAX))
    });
    let (should_lock, footprint) = match residency_mode {
        MemoryResidencyMode::StrictMlock => {
            let fp = crate::memory::check_memory_admission_for_weight_bytes(
                merged_metadata,
                usize::try_from(total_file_bytes).unwrap_or(usize::MAX),
                n_ctx,
                inspector,
            )?;
            if fp.total_required_bytes > effective_ceiling || total_file_bytes > effective_ceiling {
                return Err(K3Error::InsufficientLockableMemory {
                    required_bytes: fp.total_required_bytes.max(total_file_bytes),
                    weight_bytes: fp.weight_bytes,
                    kv_bytes: fp.kv_bytes,
                    available_bytes: inspector.available_memory_bytes().unwrap_or(0),
                    rlimit_memlock_bytes: effective_ceiling,
                });
            }
            (true, fp)
        }
        MemoryResidencyMode::ForceMmap => {
            let fp = crate::memory::check_demand_paged_admission_for_weight_bytes(
                merged_metadata,
                usize::try_from(total_file_bytes).unwrap_or(usize::MAX),
                n_ctx,
                inspector,
            )?;
            (false, fp)
        }
        MemoryResidencyMode::AutoMmap => {
            match crate::memory::check_memory_admission_for_weight_bytes(
                merged_metadata,
                usize::try_from(total_file_bytes).unwrap_or(usize::MAX),
                n_ctx,
                inspector,
            ) {
                Ok(fp)
                    if fp.total_required_bytes <= effective_ceiling
                        && total_file_bytes <= effective_ceiling =>
                {
                    (true, fp)
                }
                Ok(_) | Err(K3Error::InsufficientLockableMemory { .. }) => {
                    let fp = crate::memory::check_demand_paged_admission_for_weight_bytes(
                        merged_metadata,
                        usize::try_from(total_file_bytes).unwrap_or(usize::MAX),
                        n_ctx,
                        inspector,
                    )?;
                    (false, fp)
                }
                Err(err) => return Err(err),
            }
        }
    };

    let available_bytes = inspector.available_memory_bytes().unwrap_or(0);
    let anon_reserve_bytes = footprint
        .kv_bytes
        .saturating_add(footprint.prefill_scratch_bytes as u64);
    let mut out = Vec::with_capacity(pending.len());
    for mut shard in pending {
        let is_locked = if should_lock {
            #[cfg(all(target_os = "linux", not(miri)))]
            // SAFETY: Valid mapped shard range.
            unsafe {
                libc::madvise(
                    shard.ptr.cast::<libc::c_void>(),
                    shard.len,
                    libc::MADV_HUGEPAGE,
                );
            }
            #[cfg(not(miri))]
            // SAFETY: Valid mapped shard range.
            let mlock_res = unsafe { libc::mlock(shard.ptr.cast::<libc::c_void>(), shard.len) };
            #[cfg(miri)]
            let mlock_res = 0;
            if mlock_res != 0 {
                if residency_mode == MemoryResidencyMode::AutoMmap {
                    false
                } else {
                    return Err(K3Error::InsufficientLockableMemory {
                        required_bytes: footprint.total_required_bytes,
                        weight_bytes: footprint.weight_bytes,
                        kv_bytes: footprint.kv_bytes,
                        available_bytes,
                        rlimit_memlock_bytes: inspector.rlimit_memlock_bytes().unwrap_or(0),
                    });
                }
            } else {
                true
            }
        } else {
            false
        };

        let paging_plan = MmapPagingPlan::compute(
            &shard.metadata,
            shard.len,
            system_page_size(),
            available_bytes,
            anon_reserve_bytes,
            is_locked,
        );
        #[cfg(not(miri))]
        if !is_locked {
            apply_initial_paging_hints(shard.ptr, shard.len, &paging_plan);
        }
        let mut tensor_index = BTreeMap::new();
        for (i, desc) in shard.metadata.tensors().iter().enumerate() {
            tensor_index.insert(desc.name().to_owned(), i);
        }
        let repack_store = RepackedTensorStore::new(shard.metadata.tensors().len(), false, Some(0));
        // Transfer ownership out of PendingShard safely by cloning File via dup (or ptr::read).
        let ptr = shard.ptr;
        let len = shard.len;
        shard.ptr = ptr::null_mut();
        let file = shard.file.try_clone().map_err(|err| {
            // SAFETY: Releasing mapping and flock since promotion failed.
            unsafe {
                if is_locked {
                    #[cfg(not(miri))]
                    libc::munlock(ptr.cast::<libc::c_void>(), len);
                }
                libc::munmap(ptr.cast::<libc::c_void>(), len);
                libc::flock(shard.file.as_raw_fd(), libc::LOCK_UN);
            }
            K3Error::CapabilityMismatch {
                architecture: shard.metadata.architecture().to_owned(),
                reason: format!("failed to clone shard fd '{}': {err}", shard.name),
            }
        })?;
        // Note: original shard.file drops with PendingShard, flock stays held by duplicated fd until last fd closes.
        ACTIVE_LOCKED_MODEL_COUNT.fetch_add(1, Ordering::Relaxed);
        out.push((
            shard.name.clone(),
            LockedModelWeights {
                file,
                ptr,
                len,
                is_locked,
                is_shared_mmap: shard.is_shared_mmap,
                paging_plan,
                sweep_counter: AtomicUsize::new(0),
                tail_reclaim_count: AtomicUsize::new(0),
                moe_prefetch_calls: AtomicUsize::new(0),
                moe_prefetched_bytes: AtomicUsize::new(0),
                format: shard.format,
                metadata: shard.metadata.clone(),
                tensor_index,
                repack_store,
                sidecar_config_json: None,
            },
        ));
    }
    Ok((out, should_lock))
}

impl ShardedLockedModelWeights {
    /// Opens and validates all `SafeTensors` shards referenced by `index_path` under `inspector`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if the index JSON is invalid, any shard escapes the base directory, or
    /// memory admission refuses the model.
    pub fn open_index_with_options<P: AsRef<Path>, I: MemoryInspector>(
        index_path: P,
        n_ctx: usize,
        inspector: &I,
        no_mlock: bool,
    ) -> Result<Self, K3Error> {
        let mode = if no_mlock {
            MemoryResidencyMode::ForceMmap
        } else {
            MemoryResidencyMode::StrictMlock
        };
        Self::open_index_with_residency(index_path, n_ctx, inspector, mode, None)
    }

    /// Opens a sharded Hugging Face `model.safetensors.index.json` checkpoint backed by per-shard
    /// `MAP_SHARED` [`LockedModelWeights`] holding `flock(LOCK_SH)` and consistent arena-only
    /// `RLIMIT_MEMLOCK` admission under [`MemoryResidencyMode::AutoMmap`] /
    /// [`MemoryResidencyMode::ForceMmap`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid index JSON, path traversal, shard mismatch, or failed
    /// admission.
    pub fn open_index_with_residency<P: AsRef<Path>, I: MemoryInspector>(
        index_path: P,
        n_ctx: usize,
        inspector: &I,
        residency_mode: MemoryResidencyMode,
        memlock_ceiling_override: Option<u64>,
    ) -> Result<Self, K3Error> {
        let idx_path = index_path.as_ref();
        let bytes = std::fs::read(idx_path).map_err(|err| K3Error::CapabilityMismatch {
            architecture: "safetensors_sharded".to_owned(),
            reason: format!(
                "failed to read sharded SafeTensors index '{}': {err}",
                idx_path.display()
            ),
        })?;
        let index = jero_core::ShardedSafeTensorsIndex::from_json_bytes(&bytes)?;
        let base_dir = idx_path.parent().unwrap_or_else(|| Path::new("."));
        index.validate_shard_dir(base_dir)?;

        let mut pending = Vec::with_capacity(index.shards().len());
        let mut merged_descs = Vec::new();
        let mut total_weight_bytes = 0_usize;
        for shard_name in index.shards() {
            let shard_path = base_dir.join(shard_name);
            let label = shard_path.display().to_string();
            let (file, ptr, len, is_shared_mmap, format, metadata) =
                open_shard_raw_mmap(&shard_path, &label)?;
            merged_descs.extend(metadata.tensors().iter().cloned());
            total_weight_bytes = total_weight_bytes
                .checked_add(metadata.total_weight_bytes())
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: shard_name.clone(),
                    offset: 0,
                    byte_len: usize::MAX,
                    buffer_len: 0,
                    reason: "sharded SafeTensors total_weight_bytes overflowed usize".to_owned(),
                })?;
            pending.push(PendingShard {
                name: shard_name.clone(),
                file,
                ptr,
                len,
                is_shared_mmap,
                format,
                metadata,
            });
        }

        let Some(first) = pending.first() else {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "safetensors_sharded".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "sharded SafeTensors index contains zero shards".to_owned(),
            });
        };
        let architecture = first.metadata.architecture().to_owned();
        let merged_meta = first.metadata.clone();
        let (locked_vec, _) = finalize_shards(
            pending,
            &merged_meta,
            n_ctx,
            inspector,
            residency_mode,
            memlock_ceiling_override,
        )?;
        let mut shards = BTreeMap::new();
        for (name, locked) in locked_vec {
            shards.insert(name, locked);
        }
        Ok(Self {
            index,
            shards,
            total_weight_bytes,
            architecture,
            moe_prefetch_calls: AtomicUsize::new(0),
            moe_prefetched_bytes: AtomicUsize::new(0),
        })
    }

    /// Returns the parsed [`jero_core::ShardedSafeTensorsIndex`].
    #[must_use]
    pub const fn index(&self) -> &jero_core::ShardedSafeTensorsIndex {
        &self.index
    }

    /// Returns the model architecture identifier resolved from shard 0.
    #[must_use]
    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    /// Returns the count of locked shard files backing this weight pool.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Returns the backing [`LockedModelWeights`] shard owning `tensor_name`, if present.
    #[must_use]
    pub fn shard_for_tensor(&self, tensor_name: &str) -> Option<&LockedModelWeights> {
        let shard_name = self.index.shard_for_tensor(tensor_name)?;
        self.shards.get(shard_name)
    }

    /// Returns `true` when every shard mapping is pinned via `mlock()`.
    #[must_use]
    pub fn all_shards_locked(&self) -> bool {
        self.shards.values().all(LockedModelWeights::is_locked)
    }

    /// Advises the OS kernel to drop clean streaming tail pages across all backing shards.
    #[must_use]
    pub fn reclaim_streaming_tail_pages(&self) -> usize {
        self.shards.values().fold(0_usize, |acc, shard| {
            acc.saturating_add(shard.reclaim_streaming_tail_pages())
        })
    }

    /// Issues router-guided `MADV_WILLNEED` hints routed to the exact owning shard for each span.
    #[must_use]
    pub fn prefetch_moe_expert_spans(&self, spans: &[MoeExpertPrefetchSpan]) -> usize {
        if spans.is_empty() {
            return 0;
        }
        let mut by_shard: BTreeMap<&str, Vec<MoeExpertPrefetchSpan>> = BTreeMap::new();
        for span in spans {
            if let Some(shard_name) = self.index.shard_for_tensor(&span.tensor_name) {
                by_shard.entry(shard_name).or_default().push(span.clone());
            }
        }
        let mut hinted = 0_usize;
        for (shard_name, shard_spans) in by_shard {
            if let Some(shard) = self.shards.get(shard_name) {
                hinted = hinted.saturating_add(shard.prefetch_moe_expert_spans(&shard_spans));
            }
        }
        if hinted > 0 {
            self.moe_prefetch_calls.fetch_add(1, Ordering::AcqRel);
            self.moe_prefetched_bytes
                .fetch_add(hinted, Ordering::AcqRel);
        }
        hinted
    }

    /// Returns total router-guided `MoE` prefetch hint batches dispatched on this sharded pool.
    #[must_use]
    pub fn moe_prefetch_calls(&self) -> usize {
        self.moe_prefetch_calls.load(Ordering::Acquire)
    }

    /// Returns cumulative page-aligned bytes hinted across all shards.
    #[must_use]
    pub fn moe_prefetched_bytes(&self) -> usize {
        self.moe_prefetched_bytes.load(Ordering::Acquire)
    }
}

impl ModelWeights for ShardedLockedModelWeights {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        let shard_name =
            self.index
                .shard_for_tensor(name)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: 0,
                    reason: format!("tensor '{name}' not found in sharded SafeTensors index"),
                })?;
        let shard = self
            .shards
            .get(shard_name)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!("shard '{shard_name}' not loaded"),
            })?;
        shard.tensor(name)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.index.shard_for_tensor(name).is_some()
    }

    fn tensor_count(&self) -> usize {
        self.index.tensor_count()
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }
}

/// Multi-shard split `GGUF` (`<stem>-NNNNN-of-MMMMM.gguf`) weight pool backed by per-shard
/// `MAP_SHARED` [`LockedModelWeights`] holding `flock(LOCK_SH)` and consistent container-wide
/// arena-only `RLIMIT_MEMLOCK` admission (`#381`).
#[derive(Debug)]
pub struct SplitGgufLockedModelWeights {
    shards: Vec<(String, LockedModelWeights)>,
    tensor_locations: BTreeMap<String, jero_core::ShardTensorLocation>,
    metadata: ModelMetadata,
    total_weight_bytes: usize,
    moe_prefetch_calls: AtomicUsize,
    moe_prefetched_bytes: AtomicUsize,
}

impl SplitGgufLockedModelWeights {
    /// Opens and validates an explicit slice of split `GGUF` shard file paths with the given
    /// [`MemoryResidencyMode`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid filenames, missing/duplicate shards, mismatched
    /// architectures, duplicate tensors, or failed memory admission.
    #[expect(
        clippy::too_many_lines,
        reason = "validates split GGUF naming, shard completeness, merged metadata, and atomic mmap admission"
    )]
    pub fn open_split_gguf_with_residency<P: AsRef<Path>, I: MemoryInspector>(
        shard_paths: &[P],
        n_ctx: usize,
        inspector: &I,
        residency_mode: MemoryResidencyMode,
        memlock_ceiling_override: Option<u64>,
    ) -> Result<Self, K3Error> {
        if shard_paths.is_empty() || shard_paths.len() > jero_core::MAX_MODEL_SHARDS {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "split_gguf".to_owned(),
                offset: 0,
                byte_len: shard_paths.len(),
                buffer_len: jero_core::MAX_MODEL_SHARDS,
                reason: format!(
                    "split GGUF shard count {} must be in 1..={}",
                    shard_paths.len(),
                    jero_core::MAX_MODEL_SHARDS
                ),
            });
        }

        let mut indexed: Vec<(usize, String, PendingShard)> = Vec::with_capacity(shard_paths.len());
        let mut expected_stem: Option<String> = None;
        let mut expected_count: Option<usize> = None;
        let mut seen_indices = std::collections::BTreeSet::new();

        for path_ref in shard_paths {
            let path = path_ref.as_ref();
            let file_name = path.file_name().and_then(|s| s.to_str()).ok_or_else(|| {
                K3Error::TensorBoundsError {
                    tensor_name: "split_gguf".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: 0,
                    reason: format!("invalid UTF-8 split GGUF path '{}'", path.display()),
                }
            })?;
            let split_info = jero_core::parse_split_gguf_filename(file_name)?;
            let sort_key = if let Some((stem, shard_no, shard_count)) = split_info {
                if let Some(prev_stem) = &expected_stem
                    && prev_stem != &stem
                {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: file_name.to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: 0,
                        reason: format!(
                            "inconsistent split GGUF stem '{stem}' (expected '{prev_stem}')"
                        ),
                    });
                } else if expected_stem.is_none() {
                    expected_stem = Some(stem);
                }
                if let Some(prev_count) = expected_count
                    && prev_count != shard_count
                {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: file_name.to_owned(),
                        offset: 0,
                        byte_len: shard_count,
                        buffer_len: prev_count,
                        reason: format!(
                            "inconsistent split GGUF shard count {shard_count} (expected {prev_count})"
                        ),
                    });
                }
                expected_count = Some(shard_count);
                if !seen_indices.insert(shard_no) {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: file_name.to_owned(),
                        offset: 0,
                        byte_len: shard_no,
                        buffer_len: shard_count,
                        reason: format!("duplicate split GGUF shard index {shard_no}"),
                    });
                }
                shard_no
            } else {
                indexed.len() + 1
            };

            let label = path.display().to_string();
            let (file, ptr, len, is_shared_mmap, format, metadata) =
                open_shard_raw_mmap(path, &label)?;
            if format != ModelContainerFormat::Gguf {
                // SAFETY: Dropping temporary PendingShard unmaps and releases flock cleanly.
                let _guard = PendingShard {
                    name: file_name.to_owned(),
                    file,
                    ptr,
                    len,
                    is_shared_mmap,
                    format,
                    metadata,
                };
                return Err(K3Error::CapabilityMismatch {
                    architecture: "split_gguf".to_owned(),
                    reason: format!("split GGUF shard '{file_name}' is not a valid GGUF container"),
                });
            }
            indexed.push((
                sort_key,
                file_name.to_owned(),
                PendingShard {
                    name: file_name.to_owned(),
                    file,
                    ptr,
                    len,
                    is_shared_mmap,
                    format,
                    metadata,
                },
            ));
        }

        if let Some(expected) = expected_count {
            if indexed.len() != expected {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "split_gguf".to_owned(),
                    offset: 0,
                    byte_len: indexed.len(),
                    buffer_len: expected,
                    reason: format!(
                        "incomplete split GGUF set: got {} shards, expected {expected}",
                        indexed.len()
                    ),
                });
            }
            for no in 1..=expected {
                if !seen_indices.contains(&no) {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: "split_gguf".to_owned(),
                        offset: 0,
                        byte_len: no,
                        buffer_len: expected,
                        reason: format!("missing split GGUF shard index {no} of {expected}"),
                    });
                }
            }
        }

        indexed.sort_by_key(|(key, _, _)| *key);
        let primary_arch = indexed[0].2.metadata.architecture().to_owned();
        let mut tensor_locations = BTreeMap::new();
        let mut merged_descs = Vec::new();
        let mut total_weight_bytes = 0_usize;
        let mut pending = Vec::with_capacity(indexed.len());

        for (shard_index, (_, shard_name, shard)) in indexed.into_iter().enumerate() {
            if shard.metadata.architecture() != primary_arch {
                return Err(K3Error::CapabilityMismatch {
                    architecture: shard.metadata.architecture().to_owned(),
                    reason: format!(
                        "split GGUF shard '{shard_name}' declares '{}' (expected '{primary_arch}')",
                        shard.metadata.architecture()
                    ),
                });
            }
            for desc in shard.metadata.tensors() {
                if tensor_locations.contains_key(desc.name()) {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: desc.name().to_owned(),
                        offset: desc.absolute_offset(),
                        byte_len: desc.byte_len(),
                        buffer_len: shard.len,
                        reason: format!(
                            "duplicate tensor '{}' across split GGUF shards",
                            desc.name()
                        ),
                    });
                }
                tensor_locations.insert(
                    desc.name().to_owned(),
                    jero_core::ShardTensorLocation {
                        shard_index,
                        shard_name: shard_name.clone(),
                        absolute_offset: desc.absolute_offset(),
                        byte_len: desc.byte_len(),
                        quant: desc.quant(),
                    },
                );
                merged_descs.push(desc.clone());
            }
            total_weight_bytes = total_weight_bytes
                .checked_add(shard.metadata.total_weight_bytes())
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: shard_name,
                    offset: 0,
                    byte_len: usize::MAX,
                    buffer_len: 0,
                    reason: "split GGUF total_weight_bytes overflowed usize".to_owned(),
                })?;
            pending.push(shard);
        }

        let merged_meta = pending[0].metadata.clone();
        let (shards, _) = finalize_shards(
            pending,
            &merged_meta,
            n_ctx,
            inspector,
            residency_mode,
            memlock_ceiling_override,
        )?;
        Ok(Self {
            shards,
            tensor_locations,
            metadata: merged_meta,
            total_weight_bytes,
            moe_prefetch_calls: AtomicUsize::new(0),
            moe_prefetched_bytes: AtomicUsize::new(0),
        })
    }

    /// Discovers all sibling shards from any split `GGUF` path (`<stem>-NNNNN-of-MMMMM.gguf`)
    /// and opens the container with the requested [`MemoryResidencyMode`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::open_split_gguf_with_residency`].
    pub fn open_from_any_shard<P: AsRef<Path>, I: MemoryInspector>(
        shard_path: P,
        n_ctx: usize,
        inspector: &I,
        residency_mode: MemoryResidencyMode,
        memlock_ceiling_override: Option<u64>,
    ) -> Result<Self, K3Error> {
        let path = shard_path.as_ref();
        let file_name = path.file_name().and_then(|s| s.to_str()).ok_or_else(|| {
            K3Error::TensorBoundsError {
                tensor_name: "split_gguf".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!("invalid UTF-8 split GGUF path '{}'", path.display()),
            }
        })?;
        let Some((stem, _no, shard_count)) = jero_core::parse_split_gguf_filename(file_name)?
        else {
            return Self::open_split_gguf_with_residency(
                &[path],
                n_ctx,
                inspector,
                residency_mode,
                memlock_ceiling_override,
            );
        };
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let mut all_paths = Vec::with_capacity(shard_count);
        for no in 1..=shard_count {
            all_paths.push(parent.join(format!("{stem}-{no:05}-of-{shard_count:05}.gguf")));
        }
        Self::open_split_gguf_with_residency(
            &all_paths,
            n_ctx,
            inspector,
            residency_mode,
            memlock_ceiling_override,
        )
    }

    /// Returns the merged [`ModelMetadata`] spanning all shards.
    #[must_use]
    pub const fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Returns the model architecture identifier from shard 0.
    #[must_use]
    pub fn architecture(&self) -> &str {
        self.metadata.architecture()
    }

    /// Returns the number of loaded `GGUF` shards.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Returns physical shard ownership metadata for `name`, if present.
    #[must_use]
    pub fn tensor_location(&self, name: &str) -> Option<&jero_core::ShardTensorLocation> {
        self.tensor_locations.get(name)
    }

    /// Returns `true` when every shard mapping is pinned via `mlock()`.
    #[must_use]
    pub fn all_shards_locked(&self) -> bool {
        self.shards.iter().all(|(_, s)| s.is_locked())
    }

    /// Advises the OS kernel to drop clean streaming tail pages across all backing shards.
    #[must_use]
    pub fn reclaim_streaming_tail_pages(&self) -> usize {
        self.shards.iter().fold(0_usize, |acc, (_, shard)| {
            acc.saturating_add(shard.reclaim_streaming_tail_pages())
        })
    }

    /// Issues router-guided `MADV_WILLNEED` hints routed to the exact owning `GGUF` shard.
    #[must_use]
    pub fn prefetch_moe_expert_spans(&self, spans: &[MoeExpertPrefetchSpan]) -> usize {
        if spans.is_empty() {
            return 0;
        }
        let mut by_shard: BTreeMap<usize, Vec<MoeExpertPrefetchSpan>> = BTreeMap::new();
        for span in spans {
            if let Some(loc) = self.tensor_locations.get(&span.tensor_name) {
                by_shard
                    .entry(loc.shard_index)
                    .or_default()
                    .push(span.clone());
            }
        }
        let mut hinted = 0_usize;
        for (idx, shard_spans) in by_shard {
            if let Some((_, shard)) = self.shards.get(idx) {
                hinted = hinted.saturating_add(shard.prefetch_moe_expert_spans(&shard_spans));
            }
        }
        if hinted > 0 {
            self.moe_prefetch_calls.fetch_add(1, Ordering::AcqRel);
            self.moe_prefetched_bytes
                .fetch_add(hinted, Ordering::AcqRel);
        }
        hinted
    }

    /// Returns total router-guided `MoE` prefetch hint batches dispatched on this split `GGUF` pool.
    #[must_use]
    pub fn moe_prefetch_calls(&self) -> usize {
        self.moe_prefetch_calls.load(Ordering::Acquire)
    }

    /// Returns cumulative page-aligned bytes hinted across all split `GGUF` shards.
    #[must_use]
    pub fn moe_prefetched_bytes(&self) -> usize {
        self.moe_prefetched_bytes.load(Ordering::Acquire)
    }
}

impl ModelWeights for SplitGgufLockedModelWeights {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        let loc = self
            .tensor_locations
            .get(name)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!("tensor '{name}' not found in split GGUF shard table"),
            })?;
        self.shards[loc.shard_index].1.tensor(name)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.tensor_locations.contains_key(name)
    }

    fn tensor_count(&self) -> usize {
        self.tensor_locations.len()
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }
}

/// Unified multi-shard weight container spanning both Hugging Face `model.safetensors.index.json`
/// and split `GGUF` (`*-00001-of-000NN.gguf`) checkpoints with router-guided `MADV_WILLNEED`
/// prefetch and inter-sweep tail reclamation (`#381`).
#[derive(Debug)]
pub enum ShardedContainerWeights {
    /// Multi-shard `SafeTensors` container backed by `ShardedLockedModelWeights`.
    SafeTensors(ShardedLockedModelWeights),
    /// Split `GGUF` container backed by `SplitGgufLockedModelWeights`.
    SplitGguf(Box<SplitGgufLockedModelWeights>),
}

impl ShardedContainerWeights {
    /// Opens a sharded `SafeTensors` index JSON (or directory containing
    /// `model.safetensors.index.json`) or a split `GGUF` shard path automatically.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid layout, missing shards, or failed memory admission.
    pub fn open_auto<P: AsRef<Path>, I: MemoryInspector>(
        path: P,
        n_ctx: usize,
        inspector: &I,
        residency_mode: MemoryResidencyMode,
        memlock_ceiling_override: Option<u64>,
    ) -> Result<Self, K3Error> {
        let p = path.as_ref();
        if p.is_dir() {
            let idx = p.join("model.safetensors.index.json");
            return ShardedLockedModelWeights::open_index_with_residency(
                idx,
                n_ctx,
                inspector,
                residency_mode,
                memlock_ceiling_override,
            )
            .map(Self::SafeTensors);
        }
        if p.extension().and_then(|s| s.to_str()) == Some("json") {
            return ShardedLockedModelWeights::open_index_with_residency(
                p,
                n_ctx,
                inspector,
                residency_mode,
                memlock_ceiling_override,
            )
            .map(Self::SafeTensors);
        }
        SplitGgufLockedModelWeights::open_from_any_shard(
            p,
            n_ctx,
            inspector,
            residency_mode,
            memlock_ceiling_override,
        )
        .map(|g| Self::SplitGguf(Box::new(g)))
    }

    /// Returns the number of loaded shard mappings.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        match self {
            Self::SafeTensors(st) => st.shard_count(),
            Self::SplitGguf(g) => g.shard_count(),
        }
    }

    /// Returns the resolved model architecture identifier.
    #[must_use]
    pub fn architecture(&self) -> &str {
        match self {
            Self::SafeTensors(st) => st.architecture(),
            Self::SplitGguf(g) => g.architecture(),
        }
    }

    /// Returns `true` when every shard mapping is pinned via `mlock()`.
    #[must_use]
    pub fn all_shards_locked(&self) -> bool {
        match self {
            Self::SafeTensors(st) => st.all_shards_locked(),
            Self::SplitGguf(g) => g.all_shards_locked(),
        }
    }

    /// Advises the OS kernel to drop clean streaming tail pages across all shards.
    #[must_use]
    pub fn reclaim_streaming_tail_pages(&self) -> usize {
        match self {
            Self::SafeTensors(st) => st.reclaim_streaming_tail_pages(),
            Self::SplitGguf(g) => g.reclaim_streaming_tail_pages(),
        }
    }

    /// Issues router-guided `MADV_WILLNEED` hints for active `MoE` expert byte spans.
    #[must_use]
    pub fn prefetch_moe_expert_spans(&self, spans: &[MoeExpertPrefetchSpan]) -> usize {
        match self {
            Self::SafeTensors(st) => st.prefetch_moe_expert_spans(spans),
            Self::SplitGguf(g) => g.prefetch_moe_expert_spans(spans),
        }
    }

    /// Returns total `MoE` prefetch hint batches dispatched.
    #[must_use]
    pub fn moe_prefetch_calls(&self) -> usize {
        match self {
            Self::SafeTensors(st) => st.moe_prefetch_calls(),
            Self::SplitGguf(g) => g.moe_prefetch_calls(),
        }
    }

    /// Returns cumulative page-aligned bytes hinted via `MADV_WILLNEED`.
    #[must_use]
    pub fn moe_prefetched_bytes(&self) -> usize {
        match self {
            Self::SafeTensors(st) => st.moe_prefetched_bytes(),
            Self::SplitGguf(g) => g.moe_prefetched_bytes(),
        }
    }
}

impl ModelWeights for ShardedContainerWeights {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        match self {
            Self::SafeTensors(st) => st.tensor(name),
            Self::SplitGguf(g) => g.tensor(name),
        }
    }

    fn contains_tensor(&self, name: &str) -> bool {
        match self {
            Self::SafeTensors(st) => st.contains_tensor(name),
            Self::SplitGguf(g) => g.contains_tensor(name),
        }
    }

    fn tensor_count(&self) -> usize {
        match self {
            Self::SafeTensors(st) => st.tensor_count(),
            Self::SplitGguf(g) => g.tensor_count(),
        }
    }

    fn total_weight_bytes(&self) -> usize {
        match self {
            Self::SafeTensors(st) => st.total_weight_bytes(),
            Self::SplitGguf(g) => g.total_weight_bytes(),
        }
    }
}

#[cfg(test)]
mod m13_tests {
    use super::*;
    use crate::memory::MockMemoryInspector;
    use jero_core::QuantType;
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

    #[test]
    fn test_m13_nvfp4_mxfp8_skip_repack_and_gemma3n_ple_sparse_random() {
        #[cfg(feature = "jero-kernels-rvv")]
        {
            assert!(!is_repackable_tensor_spec(
                "blk.0.attn_q.weight",
                &[256, 256],
                QuantType::NVFP4
            ));
            assert!(!is_repackable_tensor_spec(
                "blk.0.attn_q.weight",
                &[256, 256],
                QuantType::MXFP8
            ));
            let nv_bytes = [0x40_u8; 9];
            let nv_view = TensorView::from_bytes("w.nvfp4", QuantType::NVFP4, &[16], 0, &nv_bytes)
                .expect("nvfp4 view");
            assert!(matches!(
                repack_tensor_parallel(
                    &TensorView::from_bytes("w2", QuantType::NVFP4, &[16, 1], 0, &nv_bytes)
                        .unwrap(),
                    None
                ),
                Err(K3Error::CapabilityMismatch { .. })
            ));
            assert_eq!(nv_view.quant(), QuantType::NVFP4);
            let mx_bytes = [127_u8; 33];
            assert!(matches!(
                repack_tensor_parallel(
                    &TensorView::from_bytes("m2", QuantType::MXFP8, &[32, 1], 0, &mx_bytes)
                        .unwrap(),
                    None
                ),
                Err(K3Error::CapabilityMismatch { .. })
            ));
        }

        // Verify Gemma 3n PLE tensors classify as SparseRandom and appear in MmapPagingPlan::random_ranges.
        let bytes = create_synthetic_gguf_v3_with_kvs(
            "gemma3n",
            32,
            &[
                ("gemma3n.block_count", jero_core::GgufValue::Uint32(1)),
                ("gemma3n.embedding_length", jero_core::GgufValue::Uint32(32)),
                ("gemma3n.context_length", jero_core::GgufValue::Uint32(64)),
            ],
            &[(
                "model.embed_tokens_per_layer.weight",
                QuantType::F32,
                &[32_usize, 1024][..],
            )],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse gemma3n");
        let desc = gguf
            .metadata()
            .find_tensor("model.embed_tokens_per_layer.weight")
            .unwrap();
        assert_eq!(classify_tensor_access(desc), TensorAccessKind::SparseRandom);
        let plan = MmapPagingPlan::compute(gguf.metadata(), bytes.len(), 4096, 1024, 0, false);
        assert!(plan.is_oversized);
        assert_ne!(plan.random_ranges, [] as [(usize, usize); 0]);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_m13_sharded_safetensors_auto_mmap_and_moe_prefetch() {
        let dir = std::env::temp_dir().join(format!("jero-engine-m13-st-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let w_payload = vec![0_u8; 8192];
        let st1 = create_synthetic_safetensors(
            &[("model_type", "qwen3moe")],
            &[(
                "blk.0.ffn_gate_exps.weight",
                QuantType::F32,
                &[32, 64],
                &w_payload,
            )],
        );
        let st2 = create_synthetic_safetensors(
            &[("model_type", "qwen3moe")],
            &[(
                "blk.1.ffn_down_exps.weight",
                QuantType::F32,
                &[32, 64],
                &w_payload,
            )],
        );
        std::fs::write(dir.join("model-00001-of-00002.safetensors"), &st1).unwrap();
        std::fs::write(dir.join("model-00002-of-00002.safetensors"), &st2).unwrap();
        let idx_json = r#"{"metadata":{"total_size":16384},"weight_map":{"blk.0.ffn_gate_exps.weight":"model-00001-of-00002.safetensors","blk.1.ffn_down_exps.weight":"model-00002-of-00002.safetensors"}}"#;
        let idx_path = dir.join("model.safetensors.index.json");
        std::fs::write(&idx_path, idx_json).unwrap();

        let insp = MockMemoryInspector::new(64 * 1024 * 1024, 4096);
        let st_container = ShardedContainerWeights::open_auto(
            &idx_path,
            16,
            &insp,
            MemoryResidencyMode::AutoMmap,
            None,
        )
        .expect("sharded safetensors AutoMmap");
        assert_eq!(st_container.shard_count(), 2);
        assert!(!st_container.all_shards_locked());
        assert_eq!(st_container.tensor_count(), 2);

        let spans = [
            MoeExpertPrefetchSpan::new("blk.0.ffn_gate_exps.weight", 0, 4096),
            MoeExpertPrefetchSpan::new("blk.1.ffn_down_exps.weight", 0, 4096),
            MoeExpertPrefetchSpan::new("blk.0.ffn_gate_exps.weight", 999_999, 4096),
        ];
        let hinted = st_container.prefetch_moe_expert_spans(&spans);
        assert!(hinted >= 8192);
        assert_eq!(st_container.moe_prefetch_calls(), 1);
        assert_eq!(st_container.moe_prefetched_bytes(), hinted);
        let _ = st_container.reclaim_streaming_tail_pages();
        drop(st_container);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_m13_split_gguf_force_mmap_and_moe_prefetch() {
        let dir = std::env::temp_dir().join(format!("jero-engine-m13-gguf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let g1 = create_synthetic_gguf_v3_with_kvs(
            "llama",
            32,
            &[
                ("split.no", jero_core::GgufValue::Uint16(0)),
                ("split.count", jero_core::GgufValue::Uint16(2)),
                ("llama.block_count", jero_core::GgufValue::Uint32(2)),
                ("llama.embedding_length", jero_core::GgufValue::Uint32(32)),
                (
                    "llama.attention.head_count",
                    jero_core::GgufValue::Uint32(2),
                ),
                (
                    "llama.attention.head_count_kv",
                    jero_core::GgufValue::Uint32(2),
                ),
                ("llama.context_length", jero_core::GgufValue::Uint32(64)),
            ],
            &[("blk.0.ffn_gate_exps.weight", QuantType::F32, &[32, 64])],
        );
        let g2 = create_synthetic_gguf_v3_with_kvs(
            "llama",
            32,
            &[
                ("split.no", jero_core::GgufValue::Uint16(1)),
                ("split.count", jero_core::GgufValue::Uint16(2)),
                ("llama.block_count", jero_core::GgufValue::Uint32(2)),
                ("llama.embedding_length", jero_core::GgufValue::Uint32(32)),
                (
                    "llama.attention.head_count",
                    jero_core::GgufValue::Uint32(2),
                ),
                (
                    "llama.attention.head_count_kv",
                    jero_core::GgufValue::Uint32(2),
                ),
                ("llama.context_length", jero_core::GgufValue::Uint32(64)),
            ],
            &[("blk.1.ffn_down_exps.weight", QuantType::F32, &[32, 64])],
        );
        let g1_path = dir.join("test-model-00001-of-00002.gguf");
        let g2_path = dir.join("test-model-00002-of-00002.gguf");
        std::fs::write(&g1_path, &g1).unwrap();
        std::fs::write(&g2_path, &g2).unwrap();

        let insp = MockMemoryInspector::new(64 * 1024 * 1024, 4096);
        let gguf_container = ShardedContainerWeights::open_auto(
            &g1_path,
            16,
            &insp,
            MemoryResidencyMode::ForceMmap,
            None,
        )
        .expect("split gguf ForceMmap");
        assert_eq!(gguf_container.shard_count(), 2);
        assert_eq!(gguf_container.architecture(), "llama");
        assert!(gguf_container.contains_tensor("blk.0.ffn_gate_exps.weight"));
        assert!(gguf_container.contains_tensor("blk.1.ffn_down_exps.weight"));
        let spans = [
            MoeExpertPrefetchSpan::new("blk.0.ffn_gate_exps.weight", 0, 4096),
            MoeExpertPrefetchSpan::new("blk.1.ffn_down_exps.weight", 0, 4096),
            MoeExpertPrefetchSpan::new("blk.0.ffn_gate_exps.weight", 999_999, 4096),
        ];
        let g_hinted = gguf_container.prefetch_moe_expert_spans(&spans);
        assert!(g_hinted >= 8192);
        assert_eq!(gguf_container.moe_prefetch_calls(), 1);
        assert_eq!(gguf_container.moe_prefetched_bytes(), g_hinted);
        drop(gguf_container);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
