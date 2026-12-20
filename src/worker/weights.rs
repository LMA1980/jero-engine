//! Read-only memory-mapped, GGUF-validated, and `mlock`-backed model weights management
//! for `jero-engine`.
//!
//! Unifies worker weight admission with [`LockedModelWeights`], `CapabilityVerifier`
//! (`verify_model_capabilities`), bounded `RLIMIT_MEMLOCK` admission checks
//! (`check_memory_admission_with`), and `ArchRecipe` + `SingleSlotKvArena` instantiation
//! across both filesystem paths and `SCM_RIGHTS` / `memfd_create` file descriptors.

use std::fs::File;
use std::os::fd::OwnedFd;
use std::path::Path;

use jero_core::ipc::shm::DEFAULT_LIMIT_MEMLOCK_BYTES;
use jero_core::{ArchRecipe, K3Error, ModelMetadata, ModelWeights, TensorView};

use crate::affinity::WorkerPool;
use crate::kv::SingleSlotKvArena;
use crate::memory::{
    MemoryFootprint, MemoryInspector, MemoryResidencyMode, SystemMemoryInspector,
    check_demand_paged_admission_with, check_memory_admission_with,
};
use crate::weights::{LockedModelWeights, ModelView, RepackSummary};

use super::error::WorkerError;

/// Admitted, read-only memory-mapped, and locked (or demand-paged `--no-mlock`/`--mmap`/`--auto-mmap`) model weights for `jero-engine`.
#[derive(Debug)]
pub struct LockedWeights {
    inner: LockedModelWeights,
    recipe: Box<dyn ArchRecipe>,
    footprint: MemoryFootprint,
    residency_mode: MemoryResidencyMode,
    memlock_limit: Option<u64>,
    no_mlock: bool,
}

impl LockedWeights {
    /// Opens a GGUF model file at `path`, acquires `flock(LOCK_SH | LOCK_NB)`,
    /// validates GGUF headers/tensors and `CapabilityVerifier`, checks bounded memory
    /// admission, and locks pages in RAM via `mlock`.
    ///
    /// # Errors
    /// - Returns [`WorkerError::ResourceExhausted`] (exit 12) if file does not exist or has 0 bytes.
    /// - Returns [`WorkerError::CapabilityMismatch`] (exit 10) if locked exclusively or unsupported arch/quant.
    /// - Returns [`WorkerError::InsufficientLockableMemory`] (exit 11) if file exceeds 28 GiB ceiling,
    ///   admitted footprint exceeds RAM/RLIMIT_MEMLOCK headroom, or `mlock` fails with `ENOMEM`.
    /// - Returns [`WorkerError::TensorBoundsError`] (exit 14) if GGUF header/tensor descriptors are malformed.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, WorkerError> {
        Self::open_with_options(path, false)
    }

    /// Opens a model file at `path` with optional zero-copy demand-paged `mmap` mode (`no_mlock`).
    ///
    /// When `no_mlock` is `false`, behavior is strictly fail-closed per ADR-037.
    /// When `no_mlock` is `true`, skips the 28 GiB file-size cap and `mlock()` so models larger
    /// than available free memory stream directly from the kernel page cache.
    ///
    /// # Errors
    /// Same as [`Self::open`], except memory-locking limits are bypassed when `no_mlock` is `true`.
    pub fn open_with_options<P: AsRef<Path>>(path: P, no_mlock: bool) -> Result<Self, WorkerError> {
        Self::open_with_admission_and_options(path, None, &SystemMemoryInspector::new(), no_mlock)
    }

    /// Opens a model file at `path` with explicit [`MemoryResidencyMode`] and optional
    /// operator `memlock_limit` byte ceiling override.
    ///
    /// # Errors
    /// Same as [`Self::open`], except `AutoMmap` and `ForceMmap` allow unlocked zero-copy `mmap`
    /// when memory locking cannot cover the model.
    pub fn open_with_residency<P: AsRef<Path>>(
        path: P,
        residency_mode: MemoryResidencyMode,
        memlock_limit: Option<u64>,
    ) -> Result<Self, WorkerError> {
        Self::open_with_admission_and_residency(
            path,
            None,
            &SystemMemoryInspector::new(),
            residency_mode,
            memlock_limit,
        )
    }

    /// Opens a GGUF model file at `path` with explicit context window `n_ctx` and memory `inspector`.
    ///
    /// # Errors
    /// Same as [`Self::open`].
    pub fn open_with_admission<P: AsRef<Path>, I: MemoryInspector>(
        path: P,
        n_ctx: Option<usize>,
        inspector: &I,
    ) -> Result<Self, WorkerError> {
        Self::open_with_admission_and_options(path, n_ctx, inspector, false)
    }

    /// Opens a model file at `path` with explicit context window `n_ctx`, memory `inspector`,
    /// and optional zero-copy demand-paged `mmap` mode (`no_mlock`).
    ///
    /// # Errors
    /// Same as [`Self::open_with_options`].
    pub fn open_with_admission_and_options<P: AsRef<Path>, I: MemoryInspector>(
        path: P,
        n_ctx: Option<usize>,
        inspector: &I,
        no_mlock: bool,
    ) -> Result<Self, WorkerError> {
        let mode = if no_mlock {
            MemoryResidencyMode::ForceMmap
        } else {
            MemoryResidencyMode::StrictMlock
        };
        Self::open_with_admission_and_residency(path, n_ctx, inspector, mode, None)
    }

    /// Opens a model file at `path` with explicit context window `n_ctx`, memory `inspector`,
    /// [`MemoryResidencyMode`], and optional operator `memlock_limit` override.
    ///
    /// # Errors
    /// Same as [`Self::open_with_residency`].
    pub fn open_with_admission_and_residency<P: AsRef<Path>, I: MemoryInspector>(
        path: P,
        n_ctx: Option<usize>,
        inspector: &I,
        residency_mode: MemoryResidencyMode,
        memlock_limit: Option<u64>,
    ) -> Result<Self, WorkerError> {
        let p = path.as_ref();
        if !p.exists() {
            return Err(WorkerError::ResourceExhausted(format!(
                "model file does not exist: {}",
                p.display()
            )));
        }

        let file = File::open(p).map_err(|err| {
            WorkerError::ResourceExhausted(format!(
                "failed to open model file '{}': {err}",
                p.display()
            ))
        })?;

        Self::from_file_with_label_residency(
            file,
            &p.display().to_string(),
            n_ctx,
            inspector,
            residency_mode,
            memlock_limit,
        )
    }

    /// Admits an `SCM_RIGHTS` / `memfd_create` [`OwnedFd`] through GGUF header/tensor validation,
    /// `CapabilityVerifier`, bounded memory admission, and `mlock`.
    ///
    /// # Errors
    /// Returns structured admission errors (`CapabilityMismatch`, `InsufficientLockableMemory`,
    /// `TensorBoundsError`, or `ResourceExhausted`).
    pub fn from_fd(fd: OwnedFd) -> Result<Self, WorkerError> {
        Self::from_fd_with_admission(fd, None, &SystemMemoryInspector::new())
    }

    /// Admits an `SCM_RIGHTS` / `memfd_create` [`OwnedFd`] using explicit `n_ctx` and `inspector`.
    ///
    /// # Errors
    /// Same as [`Self::from_fd`].
    pub fn from_fd_with_admission<I: MemoryInspector>(
        fd: OwnedFd,
        n_ctx: Option<usize>,
        inspector: &I,
    ) -> Result<Self, WorkerError> {
        Self::from_fd_with_options(fd, n_ctx, inspector, false)
    }

    /// Admits an `SCM_RIGHTS` / `memfd_create` [`OwnedFd`] using explicit `n_ctx`, `inspector`,
    /// and optional zero-copy demand-paged `mmap` mode (`no_mlock`).
    ///
    /// # Errors
    /// Same as [`Self::open_with_options`].
    pub fn from_fd_with_options<I: MemoryInspector>(
        fd: OwnedFd,
        n_ctx: Option<usize>,
        inspector: &I,
        no_mlock: bool,
    ) -> Result<Self, WorkerError> {
        let mode = if no_mlock {
            MemoryResidencyMode::ForceMmap
        } else {
            MemoryResidencyMode::StrictMlock
        };
        Self::from_fd_with_residency(fd, n_ctx, inspector, mode, None)
    }

    /// Admits an `SCM_RIGHTS` / `memfd_create` [`OwnedFd`] using explicit `n_ctx`, `inspector`,
    /// [`MemoryResidencyMode`], and optional operator `memlock_limit` override.
    ///
    /// # Errors
    /// Same as [`Self::open_with_residency`].
    pub fn from_fd_with_residency<I: MemoryInspector>(
        fd: OwnedFd,
        n_ctx: Option<usize>,
        inspector: &I,
        residency_mode: MemoryResidencyMode,
        memlock_limit: Option<u64>,
    ) -> Result<Self, WorkerError> {
        Self::from_file_with_label_residency(
            File::from(fd),
            "<scm_rights_fd>",
            n_ctx,
            inspector,
            residency_mode,
            memlock_limit,
        )
    }

    /// Admits an `SCM_RIGHTS` / `memfd_create` [`OwnedFd`] and instantiates the corresponding
    /// [`SingleSlotKvArena`] sized for `n_ctx` in one unified step.
    ///
    /// # Errors
    /// Same as [`Self::from_fd`] plus [`SingleSlotKvArena`] bounds errors.
    pub fn from_fd_and_instantiate<I: MemoryInspector>(
        fd: OwnedFd,
        n_ctx: usize,
        inspector: &I,
    ) -> Result<(Self, SingleSlotKvArena), WorkerError> {
        Self::from_fd_and_instantiate_with_options(fd, n_ctx, inspector, false)
    }

    /// Admits an `SCM_RIGHTS` / `memfd_create` [`OwnedFd`] with optional `no_mlock` demand-paged
    /// mode and instantiates the corresponding [`SingleSlotKvArena`] sized for `n_ctx`.
    ///
    /// # Errors
    /// Same as [`Self::from_fd_with_options`] plus [`SingleSlotKvArena`] bounds errors.
    pub fn from_fd_and_instantiate_with_options<I: MemoryInspector>(
        fd: OwnedFd,
        n_ctx: usize,
        inspector: &I,
        no_mlock: bool,
    ) -> Result<(Self, SingleSlotKvArena), WorkerError> {
        let weights = Self::from_fd_with_options(fd, Some(n_ctx), inspector, no_mlock)?;
        let kv_arena = weights.instantiate_kv_arena_with(n_ctx, inspector)?;
        Ok((weights, kv_arena))
    }

    fn from_file_with_label_residency<I: MemoryInspector>(
        file: File,
        label: &str,
        n_ctx: Option<usize>,
        inspector: &I,
        residency_mode: MemoryResidencyMode,
        memlock_limit: Option<u64>,
    ) -> Result<Self, WorkerError> {
        let metadata = file.metadata().map_err(|e| {
            WorkerError::ResourceExhausted(format!(
                "failed to stat model descriptor '{label}': {e}"
            ))
        })?;

        let file_len = metadata.len();
        if file_len == 0 {
            return Err(WorkerError::ResourceExhausted(format!(
                "model file '{label}' is empty (0 bytes)"
            )));
        }

        let effective_ceiling = memlock_limit.map_or(DEFAULT_LIMIT_MEMLOCK_BYTES, |c| {
            c.min(DEFAULT_LIMIT_MEMLOCK_BYTES)
        });
        if residency_mode == MemoryResidencyMode::StrictMlock && file_len > effective_ceiling {
            return Err(WorkerError::InsufficientLockableMemory(format!(
                "model weight size ({file_len} bytes) exceeds operator LimitMEMLOCK bound ({effective_ceiling} bytes)"
            )));
        }

        let (inner, recipe, footprint) =
            LockedModelWeights::from_file_with_admission_labeled_residency(
                file,
                label,
                n_ctx,
                inspector,
                true,
                residency_mode,
                memlock_limit,
            )?;

        Ok(Self {
            inner,
            recipe,
            footprint,
            residency_mode,
            memlock_limit,
            no_mlock: residency_mode == MemoryResidencyMode::ForceMmap,
        })
    }

    /// Returns the configured [`MemoryResidencyMode`] for this model instance.
    #[must_use]
    pub const fn residency_mode(&self) -> MemoryResidencyMode {
        self.residency_mode
    }

    /// Validates memory admission for `n_ctx` against [`SystemMemoryInspector`] and instantiates
    /// a [`SingleSlotKvArena`] matching this model's GGUF metadata.
    ///
    /// # Errors
    /// Returns [`WorkerError::InsufficientLockableMemory`], [`WorkerError::TensorBoundsError`], or
    /// [`WorkerError::CapabilityMismatch`] if `n_ctx` or KV footprint fails admission.
    pub fn instantiate_kv_arena(&self, n_ctx: usize) -> Result<SingleSlotKvArena, WorkerError> {
        self.instantiate_kv_arena_with(n_ctx, &SystemMemoryInspector::new())
    }

    /// Validates memory admission for `n_ctx` against `inspector` and instantiates
    /// a [`SingleSlotKvArena`] matching this model's GGUF metadata.
    ///
    /// # Errors
    /// Same as [`Self::instantiate_kv_arena`].
    pub fn instantiate_kv_arena_with<I: MemoryInspector>(
        &self,
        n_ctx: usize,
        inspector: &I,
    ) -> Result<SingleSlotKvArena, WorkerError> {
        if self.no_mlock
            || !self.inner.is_locked()
            || self.residency_mode == MemoryResidencyMode::ForceMmap
        {
            let _ = check_demand_paged_admission_with(self.inner.metadata(), n_ctx, inspector)?;
            Ok(SingleSlotKvArena::new_with_mlock(
                self.inner.metadata(),
                n_ctx,
                false,
            )?)
        } else {
            let _ = check_memory_admission_with(self.inner.metadata(), n_ctx, inspector)?;
            Ok(SingleSlotKvArena::new(self.inner.metadata(), n_ctx)?)
        }
    }

    /// Instantiates a [`SingleSlotKvArena`] using [`SystemMemoryInspector`], dynamically
    /// unlocking `mlock`-pinned weights into zero-copy demand-paged `mmap` when `AutoMmap` is
    /// active and the enlarged context window exceeds locked memory headroom.
    ///
    /// # Errors
    /// Same as [`Self::instantiate_kv_arena_adaptive_with`].
    pub fn instantiate_kv_arena_adaptive(
        &mut self,
        n_ctx: usize,
    ) -> Result<SingleSlotKvArena, WorkerError> {
        self.instantiate_kv_arena_adaptive_with(n_ctx, &SystemMemoryInspector::new())
    }

    /// Instantiates a [`SingleSlotKvArena`] against `inspector`, dynamically unlocking
    /// `mlock`-pinned weights into zero-copy demand-paged `mmap` when `AutoMmap` is active and
    /// locked admission or `mlock` fails for the requested `n_ctx`.
    ///
    /// # Errors
    /// Returns [`WorkerError::InsufficientLockableMemory`] if strict locking refuses admission or
    /// if anonymous KV + scratch alone exceeds available RAM.
    pub fn instantiate_kv_arena_adaptive_with<I: MemoryInspector>(
        &mut self,
        n_ctx: usize,
        inspector: &I,
    ) -> Result<SingleSlotKvArena, WorkerError> {
        let effective_ceiling = self.memlock_limit.map_or(DEFAULT_LIMIT_MEMLOCK_BYTES, |c| {
            c.min(DEFAULT_LIMIT_MEMLOCK_BYTES)
        });

        if self.no_mlock
            || !self.inner.is_locked()
            || self.residency_mode == MemoryResidencyMode::ForceMmap
        {
            let _ = check_demand_paged_admission_with(self.inner.metadata(), n_ctx, inspector)?;
            return Ok(SingleSlotKvArena::new_with_mlock(
                self.inner.metadata(),
                n_ctx,
                false,
            )?);
        }

        if self.residency_mode == MemoryResidencyMode::StrictMlock {
            let fp = check_memory_admission_with(self.inner.metadata(), n_ctx, inspector)?;
            if fp.total_required_bytes > effective_ceiling {
                return Err(WorkerError::InsufficientLockableMemory(format!(
                    "total memory footprint ({} bytes) exceeds operator LimitMEMLOCK bound ({effective_ceiling} bytes)",
                    fp.total_required_bytes
                )));
            }
            return Ok(SingleSlotKvArena::new(self.inner.metadata(), n_ctx)?);
        }

        // AutoMmap while weights are currently mlocked: keep locked when the enlarged KV fits.
        let locked_fits = check_memory_admission_with(self.inner.metadata(), n_ctx, inspector)
            .ok()
            .is_some_and(|fp| fp.total_required_bytes <= effective_ceiling);
        if locked_fits {
            match SingleSlotKvArena::new(self.inner.metadata(), n_ctx) {
                Ok(arena) => return Ok(arena),
                Err(K3Error::InsufficientLockableMemory { .. }) => {}
                Err(err) => return Err(err.into()),
            }
        }

        // Enlarged context exceeds locked headroom: validate anonymous KV+scratch, unlock weights,
        // recompute the page-cache plan, and allocate a lazy demand-zeroed unlocked KV arena.
        let fp = check_demand_paged_admission_with(self.inner.metadata(), n_ctx, inspector)?;
        let avail = inspector.available_memory_bytes().unwrap_or(0);
        let anon_reserve = fp.kv_bytes.saturating_add(fp.prefill_scratch_bytes as u64);
        let _ = self.inner.unlock_to_demand_paged_mmap(avail, anon_reserve);
        Ok(SingleSlotKvArena::new_with_mlock(
            self.inner.metadata(),
            n_ctx,
            false,
        )?)
    }

    /// Returns mapped length of model weights in bytes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if weights file length is 0.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns `true` if physical pages are locked in RAM via `mlock`.
    #[must_use]
    pub const fn is_locked(&self) -> bool {
        self.inner.is_locked()
    }

    /// Returns `true` if the backing file was mapped with zero-copy `MAP_SHARED`.
    #[must_use]
    pub const fn is_shared_mmap(&self) -> bool {
        self.inner.is_shared_mmap()
    }

    /// Returns `true` when the mapped file exceeded available RAM at load time (unlocked mode).
    #[must_use]
    pub const fn is_oversized_mmap(&self) -> bool {
        self.inner.is_oversized_mmap()
    }

    /// Returns the hot page-cache working-set budget in bytes for oversized `mmap` mode.
    #[must_use]
    pub const fn hot_cache_budget_bytes(&self) -> u64 {
        self.inner.hot_cache_budget_bytes()
    }

    /// Returns the total byte length of page-aligned streaming tail spans eligible for eviction.
    #[must_use]
    pub const fn evictable_tail_bytes(&self) -> usize {
        self.inner.evictable_tail_bytes()
    }

    /// Returns the number of streaming tail page reclamation passes executed on this mapping.
    #[must_use]
    pub fn tail_reclaim_count(&self) -> usize {
        self.inner.tail_reclaim_count()
    }

    /// Advises the OS kernel to drop clean streaming tail pages beyond the hot working-set budget.
    #[must_use]
    pub fn reclaim_streaming_tail_pages(&self) -> usize {
        self.inner.reclaim_streaming_tail_pages()
    }

    /// Returns byte slice view of mapped weights.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    /// Returns the underlying [`LockedModelWeights`].
    #[must_use]
    pub const fn inner(&self) -> &LockedModelWeights {
        &self.inner
    }

    /// Returns parsed GGUF [`ModelMetadata`].
    #[must_use]
    pub const fn metadata(&self) -> &ModelMetadata {
        self.inner.metadata()
    }

    /// Returns the hydrated [`ArchRecipe`] admitted for this model.
    #[must_use]
    pub fn recipe(&self) -> &dyn ArchRecipe {
        &*self.recipe
    }

    /// Returns the admitted [`MemoryFootprint`] computed at load time.
    #[must_use]
    pub const fn footprint(&self) -> &MemoryFootprint {
        &self.footprint
    }

    /// Returns a lifetime-bound [`ModelView`] pairing these locked weights with their repacked store.
    #[must_use]
    pub const fn model_view(&self) -> ModelView<'_> {
        self.inner.model_view()
    }

    /// Eagerly builds and caches repacked 2D weight tensors in parallel across `pool` once per model.
    ///
    /// # Errors
    /// Returns [`K3Error`] converted into [`WorkerError`] if repacking fails bounds verification.
    pub fn prepare_repacked_weights(
        &self,
        pool: Option<&WorkerPool>,
    ) -> Result<RepackSummary, WorkerError> {
        Ok(self.inner.prepare_repacked_weights(pool)?)
    }

    /// Returns the current [`RepackSummary`] residency and reuse telemetry.
    #[must_use]
    pub fn repack_summary(&self) -> RepackSummary {
        self.inner.repack_summary()
    }
}

impl ModelWeights for LockedWeights {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        self.inner.tensor(name)
    }

    fn tensor_count(&self) -> usize {
        self.inner.tensor_count()
    }

    fn total_weight_bytes(&self) -> usize {
        self.inner.total_weight_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "jero-arch-synthetic")]
    use crate::memory::MockMemoryInspector;
    use jero_core::ipc::protocol::StatusCode;
    use jero_core::test_helpers::create_synthetic_gguf_v3;
    use std::io::Write;
    #[cfg(feature = "jero-arch-synthetic")]
    use std::os::fd::AsRawFd;

    fn create_anonymous_fd_with_bytes(name: &str, bytes: &[u8]) -> OwnedFd {
        #[cfg(target_os = "linux")]
        {
            let cname = std::ffi::CString::new(name).expect("valid CString");
            // SAFETY: memfd_create allocates an in-memory anonymous file descriptor with MFD_CLOEXEC.
            let raw_fd = unsafe { libc::syscall(libc::SYS_memfd_create, cname.as_ptr(), 1) as i32 };
            if raw_fd >= 0 {
                // SAFETY: raw_fd is newly returned by memfd_create.
                let mut file = unsafe { <File as std::os::fd::FromRawFd>::from_raw_fd(raw_fd) };
                file.write_all(bytes).expect("write memfd bytes");
                return file.into();
            }
        }

        let unique = format!("k3_worker_memfd_{name}_{}.gguf", std::process::id());
        let temp = std::env::temp_dir().join(unique);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temp)
            .expect("create backing file");
        let _ = std::fs::remove_file(&temp);
        (&file).write_all(bytes).expect("write fd bytes");
        file.into()
    }

    #[test]
    fn test_nonexistent_model() {
        let res = LockedWeights::open("/nonexistent/path/to/model.gguf");
        assert!(matches!(res, Err(WorkerError::ResourceExhausted(_))));
        if let Err(e) = res {
            assert_eq!(e.exit_code(), 12);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_empty_model() {
        let temp =
            std::env::temp_dir().join(format!("k3_worker_empty_model_{}.gguf", std::process::id()));
        File::create(&temp).unwrap();
        let res = LockedWeights::open(&temp);
        let _ = std::fs::remove_file(&temp);
        assert!(matches!(res, Err(WorkerError::ResourceExhausted(_))));
        if let Err(e) = res {
            assert_eq!(e.exit_code(), 12);
        }
    }

    #[test]
    #[cfg(feature = "jero-arch-synthetic")]
    #[cfg_attr(miri, ignore)]
    fn test_valid_model_mapping() {
        let gguf_bytes = create_synthetic_gguf_v3("synthetic", 32, &[]);
        let temp =
            std::env::temp_dir().join(format!("k3_worker_valid_model_{}.gguf", std::process::id()));
        {
            let mut f = File::create(&temp).unwrap();
            f.write_all(&gguf_bytes).unwrap();
        }
        let weights = LockedWeights::open(&temp).expect("open valid miniature GGUF");
        assert_eq!(weights.len(), gguf_bytes.len());
        assert_eq!(weights.as_slice(), gguf_bytes.as_slice());
        assert_eq!(weights.recipe().architecture_id(), "synthetic");
        assert_eq!(weights.metadata().architecture(), "synthetic");
        drop(weights);
        let _ = std::fs::remove_file(&temp);
    }

    #[test]
    #[cfg(feature = "jero-arch-synthetic")]
    #[cfg_attr(miri, ignore)]
    fn test_exclusive_lock_conflict() {
        let gguf_bytes = create_synthetic_gguf_v3("synthetic", 32, &[]);
        let temp = std::env::temp_dir().join(format!(
            "k3_worker_locked_model_{}.gguf",
            std::process::id()
        ));
        {
            let mut f = File::create(&temp).unwrap();
            f.write_all(&gguf_bytes).unwrap();
        }
        let f_ex = File::open(&temp).unwrap();
        // SAFETY: Test acquires exclusive flock to test worker error handling.
        let flock_res = unsafe { libc::flock(f_ex.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_eq!(flock_res, 0);

        let res = LockedWeights::open(&temp);
        assert!(matches!(res, Err(WorkerError::CapabilityMismatch(_))));
        if let Err(e) = res {
            assert_eq!(e.exit_code(), 10);
        }

        // SAFETY: Test unlocks flock after verification.
        unsafe { libc::flock(f_ex.as_raw_fd(), libc::LOCK_UN) };
        drop(f_ex);
        let _ = std::fs::remove_file(&temp);
    }

    #[test]
    #[cfg(feature = "jero-arch-synthetic")]
    #[cfg_attr(miri, ignore)]
    fn test_memfd_admission_valid_miniature_gguf() {
        let gguf_bytes = create_synthetic_gguf_v3("synthetic", 32, &[]);
        let fd = create_anonymous_fd_with_bytes("valid_synthetic", &gguf_bytes);

        let (weights, kv_arena) =
            LockedWeights::from_fd_and_instantiate(fd, 32, &SystemMemoryInspector::new())
                .expect("memfd miniature GGUF must be admitted cleanly");
        assert_eq!(weights.recipe().architecture_id(), "synthetic");
        assert_eq!(kv_arena.n_ctx(), 32);
        assert_eq!(weights.len(), gguf_bytes.len());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_memfd_admission_rejects_truncated_gguf_with_tensor_bounds_error() {
        let mut gguf_bytes = create_synthetic_gguf_v3("synthetic", 32, &[]);
        gguf_bytes.truncate(20);
        let fd = create_anonymous_fd_with_bytes("truncated_gguf", &gguf_bytes);

        let err = LockedWeights::from_fd(fd).expect_err("truncated GGUF must fail closed");
        assert!(
            matches!(err, WorkerError::TensorBoundsError(_)),
            "expected TensorBoundsError, got {err:?}"
        );
        assert_eq!(err.status_code(), StatusCode::TensorBoundsError);
        assert_eq!(err.exit_code(), 14);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_memfd_admission_rejects_unsupported_arch_with_capability_mismatch() {
        let gguf_bytes = create_synthetic_gguf_v3("unsupported_arch_v99", 32, &[]);
        let fd = create_anonymous_fd_with_bytes("unsupported_arch", &gguf_bytes);

        let err = LockedWeights::from_fd(fd).expect_err("unsupported arch must fail closed");
        assert!(
            matches!(err, WorkerError::CapabilityMismatch(_)),
            "expected CapabilityMismatch, got {err:?}"
        );
        assert_eq!(err.status_code(), StatusCode::CapabilityMismatch);
        assert_eq!(err.exit_code(), 10);
    }

    #[test]
    #[cfg(feature = "jero-arch-synthetic")]
    #[cfg_attr(miri, ignore)]
    fn test_memfd_admission_rejects_insufficient_memlock_headroom() {
        let gguf_bytes = create_synthetic_gguf_v3("synthetic", 32, &[]);
        let fd = create_anonymous_fd_with_bytes("low_memlock", &gguf_bytes);
        let constrained = MockMemoryInspector::new(128, 128);

        let err = LockedWeights::from_fd_with_admission(fd, Some(32), &constrained)
            .expect_err("constrained RLIMIT_MEMLOCK must fail closed");
        assert!(
            matches!(err, WorkerError::InsufficientLockableMemory(_)),
            "expected InsufficientLockableMemory, got {err:?}"
        );
        assert_eq!(err.status_code(), StatusCode::InsufficientLockableMemory);
        assert_eq!(err.exit_code(), 11);
    }

    #[test]
    #[cfg(feature = "jero-arch-synthetic")]
    #[cfg_attr(miri, ignore)]
    fn test_locked_weights_open_with_options_oversized_and_default_fails_closed() {
        let mut gguf_bytes = create_synthetic_gguf_v3("synthetic", 32, &[]);
        // Compute tight RAM budget sufficient for anonymous KV + scratch, then pad file past it.
        let fp = crate::memory::calculate_footprint(
            jero_core::GgufFile::parse(&gguf_bytes)
                .expect("parse temp gguf")
                .metadata(),
            64,
        )
        .expect("footprint");
        let tight_avail = fp
            .kv_bytes
            .saturating_add(fp.prefill_scratch_bytes as u64)
            .saturating_add(4096);
        let pad_len = usize::try_from(tight_avail).unwrap().saturating_add(65_536);
        gguf_bytes.resize(gguf_bytes.len().max(pad_len), 0);
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "k3_worker_oversized_mmap_{}_{ts}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &gguf_bytes).expect("write temp gguf");

        let tight = MockMemoryInspector::new(tight_avail, 128);
        assert!(tight_avail < u64::try_from(gguf_bytes.len()).unwrap());

        // Default locked mode must still fail closed with exit code 11 (ADR-037).
        let err = LockedWeights::open_with_admission(&path, Some(64), &tight)
            .expect_err("default locked mode must reject oversized weights");
        assert!(matches!(err, WorkerError::InsufficientLockableMemory(_)));
        assert_eq!(err.exit_code(), 11);

        // Zero-copy mmap mode (--no-mlock / --mmap) succeeds and instantiates an unlocked KV arena.
        let weights = LockedWeights::open_with_admission_and_options(&path, Some(64), &tight, true)
            .expect("demand-paged mode must admit oversized model");
        assert!(!weights.is_locked());
        assert!(weights.is_shared_mmap());
        assert!(weights.is_oversized_mmap());
        let kv = weights
            .instantiate_kv_arena_with(64, &tight)
            .expect("unlocked KV arena must succeed when anonymous KV fits");
        assert!(!kv.is_locked());

        drop(kv);
        drop(weights);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    #[cfg(feature = "jero-arch-synthetic")]
    #[cfg_attr(miri, ignore)]
    fn test_auto_mmap_oversized_and_dynamic_unlock_on_attach() {
        let mut gguf_bytes = create_synthetic_gguf_v3("synthetic", 32, &[]);
        let parsed = jero_core::GgufFile::parse(&gguf_bytes).expect("parse temp gguf");
        let fp_small = crate::memory::calculate_footprint(parsed.metadata(), 32).expect("fp 32");
        let fp_large = crate::memory::calculate_footprint(parsed.metadata(), 256).expect("fp 256");
        let anon_small = fp_small
            .kv_bytes
            .saturating_add(fp_small.prefill_scratch_bytes as u64);
        let anon_large = fp_large
            .kv_bytes
            .saturating_add(fp_large.prefill_scratch_bytes as u64);

        // Size the file larger than both `tight_avail` and `squeeze_avail` (while still
        // allowing anonymous KV + scratch to fit in available RAM).
        let tight_avail = anon_small.saturating_add(4096);
        let squeeze_avail = anon_large.saturating_add(4096);
        let pad_len = usize::try_from(tight_avail.max(squeeze_avail))
            .unwrap()
            .saturating_add(65_536);
        gguf_bytes.resize(gguf_bytes.len().max(pad_len), 0);
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "k3_worker_auto_mmap_{}_{ts}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &gguf_bytes).expect("write temp gguf");
        let file_bytes = u64::try_from(gguf_bytes.len()).unwrap();
        let tight = MockMemoryInspector::new(tight_avail, 128);

        // 1. StrictMlock still fails closed with exit code 11.
        let strict_err = LockedWeights::open_with_admission_and_residency(
            &path,
            Some(32),
            &tight,
            MemoryResidencyMode::StrictMlock,
            None,
        )
        .expect_err("StrictMlock must reject oversized model");
        assert_eq!(strict_err.exit_code(), 11);

        // 2. AutoMmap automatically falls back to unlocked MAP_SHARED mmap when oversized.
        let auto_weights = LockedWeights::open_with_admission_and_residency(
            &path,
            Some(32),
            &tight,
            MemoryResidencyMode::AutoMmap,
            None,
        )
        .expect("AutoMmap must admit oversized model");
        assert_eq!(auto_weights.residency_mode(), MemoryResidencyMode::AutoMmap);
        assert!(!auto_weights.is_locked());
        assert!(auto_weights.is_shared_mmap());
        assert!(auto_weights.is_oversized_mmap());
        drop(auto_weights);

        // 3. AutoMmap still fails closed when anonymous KV + scratch alone exceeds available RAM.
        let impossible = MockMemoryInspector::new(anon_small.saturating_sub(1), 128);
        let err_anon = LockedWeights::open_with_admission_and_residency(
            &path,
            Some(32),
            &impossible,
            MemoryResidencyMode::AutoMmap,
            None,
        )
        .expect_err("AutoMmap must refuse when anonymous KV + scratch exceeds RAM");
        assert_eq!(err_anon.exit_code(), 11);

        // 4. Dynamic unlock-on-attach: open with generous headroom, then upgrade context under
        //    a tighter inspector where weights + KV(256) exceed available RAM.
        let generous = MockMemoryInspector::new(
            file_bytes
                .saturating_add(anon_large)
                .saturating_add(1_048_576),
            file_bytes
                .saturating_add(anon_large)
                .saturating_add(1_048_576),
        );
        let mut upgrade_weights = LockedWeights::open_with_admission_and_residency(
            &path,
            Some(32),
            &generous,
            MemoryResidencyMode::AutoMmap,
            None,
        )
        .expect("AutoMmap with generous headroom opens cleanly");
        let squeeze = MockMemoryInspector::new(anon_large.saturating_add(4096), 128);
        let kv = upgrade_weights
            .instantiate_kv_arena_adaptive_with(256, &squeeze)
            .expect("dynamic unlock-on-attach must succeed when anonymous KV(256) fits");
        assert!(!upgrade_weights.is_locked());
        assert!(upgrade_weights.is_oversized_mmap());
        assert!(!kv.is_locked());

        drop(kv);
        drop(upgrade_weights);
        let _ = std::fs::remove_file(&path);
    }
}
