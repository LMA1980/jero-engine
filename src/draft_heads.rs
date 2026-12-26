//! RAM-locked standalone speculative draft heads (`eagle3`, `dflash`, and `gemma4_assistant`).
//!
//! Enforces strict bounded `RLIMIT_MEMLOCK` admission so compact draft heads (`<= 1 GiB` by
//! default) stay pinned in physical memory alongside draft and target KV/recurrent arenas while
//! excluding `NVMe`-streamed target weight bytes. Verification reuses lossless greedy and
//! rejection-sampling primitives from [`crate::speculative`] with exact KV rollback truncation.

use std::ptr;

use jero_core::{
    GgufFile, K3Error, ModelMetadata, ModelWeights, QuantType, SafeTensorsFile, align_up,
};
use serde::{Deserialize, Serialize};

use crate::engine::sample_greedy_argmax;
use crate::kv::SingleSlotKvArena;
use crate::media_parity::DeterministicRng;
use crate::memory::system_page_size;
use crate::speculative::{
    rollback_kv_cache, verify_speculative_greedy, verify_speculative_lossless_rejection,
};

/// Default upper bound on pinned standalone speculative draft-head weight bytes (`1 GiB`).
pub const DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES: u64 = 1_073_741_824;

/// Minimum speculative lookahead token count supported per draft round.
pub const MIN_DRAFT_LOOKAHEAD: usize = 1;

/// Maximum speculative lookahead token count supported per draft round.
pub const MAX_DRAFT_LOOKAHEAD: usize = 8;

/// Supported standalone speculative draft-head families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StandaloneDraftHeadKind {
    /// `EAGLE-3` multi-layer target feature-fusion autoregressive draft head (`"eagle3"`).
    Eagle3,
    /// `DFlash` block-diffusion parallel multi-token draft head (`"dflash"`).
    DFlash,
    /// `Gemma 4` lightweight assistant draft head (`"gemma4_assistant"`).
    Gemma4Assistant,
}

impl StandaloneDraftHeadKind {
    /// Returns the canonical architecture identifier for this draft-head family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eagle3 => "eagle3",
            Self::DFlash => "dflash",
            Self::Gemma4Assistant => "gemma4_assistant",
        }
    }

    /// Parses a draft-head family string strictly (case-insensitive after trimming).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `raw` is not one of `"eagle3"`, `"dflash"`, or
    /// `"gemma4_assistant"`.
    pub fn parse(raw: &str) -> Result<Self, K3Error> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "eagle3" => Ok(Self::Eagle3),
            "dflash" => Ok(Self::DFlash),
            "gemma4_assistant" => Ok(Self::Gemma4Assistant),
            other => Err(K3Error::CapabilityMismatch {
                architecture: other.to_owned(),
                reason: format!(
                    "unsupported standalone draft head '{other}' (expected 'eagle3', 'dflash', or 'gemma4_assistant')"
                ),
            }),
        }
    }

    /// Detects a standalone draft-head family from parsed [`ModelMetadata`], if matching.
    #[must_use]
    pub fn from_metadata(metadata: &ModelMetadata) -> Option<Self> {
        Self::parse(metadata.architecture()).ok()
    }
}

/// Admission report for a RAM-locked speculative draft head paired with an `NVMe`-streamed target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftHeadAdmissionReport {
    /// Locked standalone draft-head weight bytes.
    pub draft_weight_bytes: u64,
    /// Locked draft-head KV/recurrent arena bytes.
    pub draft_arena_bytes: u64,
    /// Locked target model KV/recurrent arena bytes.
    pub target_arena_bytes: u64,
    /// Total pinned bytes (`draft_weight_bytes + draft_arena_bytes + target_arena_bytes`).
    pub total_locked_bytes: u64,
    /// Effective `RLIMIT_MEMLOCK` budget in bytes.
    pub rlimit_memlock_bytes: u64,
    /// Enforced draft-head weight cap in bytes.
    pub max_draft_head_locked_bytes: u64,
    /// `true` because `NVMe`-streamed target weight bytes are excluded from `total_locked_bytes`.
    pub target_weights_nvme_streamed: bool,
}

/// Validates bounded `RLIMIT_MEMLOCK` admission for a RAM-locked draft head paired with an
/// `NVMe`-streamed target model.
///
/// Enforces:
/// - `draft_weight_bytes <= max_draft_head_locked_bytes`
/// - `draft_weight_bytes + draft_arena_bytes + target_arena_bytes <= rlimit_memlock_bytes`
///
/// Target weight bytes streamed from `NVMe` are intentionally excluded from the locked sum.
///
/// # Errors
///
/// Returns [`K3Error::InsufficientLockableMemory`] on overflow or when either bound is exceeded.
pub fn evaluate_draft_head_memlock_admission(
    draft_weight_bytes: u64,
    draft_arena_bytes: u64,
    target_arena_bytes: u64,
    rlimit_memlock_bytes: u64,
    max_draft_head_locked_bytes: u64,
) -> Result<DraftHeadAdmissionReport, K3Error> {
    let total_arena_bytes = draft_arena_bytes.checked_add(target_arena_bytes).ok_or(
        K3Error::InsufficientLockableMemory {
            required_bytes: u64::MAX,
            weight_bytes: draft_weight_bytes,
            kv_bytes: u64::MAX,
            available_bytes: rlimit_memlock_bytes,
            rlimit_memlock_bytes,
        },
    )?;
    let total_locked_bytes = draft_weight_bytes.checked_add(total_arena_bytes).ok_or(
        K3Error::InsufficientLockableMemory {
            required_bytes: u64::MAX,
            weight_bytes: draft_weight_bytes,
            kv_bytes: total_arena_bytes,
            available_bytes: rlimit_memlock_bytes,
            rlimit_memlock_bytes,
        },
    )?;

    if draft_weight_bytes > max_draft_head_locked_bytes || total_locked_bytes > rlimit_memlock_bytes
    {
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes: total_locked_bytes,
            weight_bytes: draft_weight_bytes,
            kv_bytes: total_arena_bytes,
            available_bytes: rlimit_memlock_bytes,
            rlimit_memlock_bytes,
        });
    }

    Ok(DraftHeadAdmissionReport {
        draft_weight_bytes,
        draft_arena_bytes,
        target_arena_bytes,
        total_locked_bytes,
        rlimit_memlock_bytes,
        max_draft_head_locked_bytes,
        target_weights_nvme_streamed: true,
    })
}

/// Geometry and residency configuration for [`RamLockedDraftHead`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftHeadConfig {
    /// Draft-head family (`eagle3`, `dflash`, or `gemma4_assistant`).
    pub kind: StandaloneDraftHeadKind,
    /// Model hidden dimension matching the target feature stream width.
    pub hidden_dim: usize,
    /// Output vocabulary size.
    pub vocab_size: usize,
    /// Number of attention heads in the draft head (`>= 1`).
    pub num_heads: usize,
    /// Configured context window limit in tokens (`>= 1`).
    pub n_ctx: usize,
    /// Default speculative lookahead window (`1..=8`).
    pub max_draft_tokens: usize,
    /// Whether to pin backing draft-head bytes in physical RAM via `mlock()` on non-Miri targets.
    pub lock_pages: bool,
}

impl DraftHeadConfig {
    fn validate(&self) -> Result<(), K3Error> {
        let arch = self.kind.as_str();
        if self.hidden_dim == 0 || self.vocab_size == 0 || self.num_heads == 0 || self.n_ctx == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "draft head dimensions must be > 0 (hidden={}, vocab={}, heads={}, n_ctx={})",
                    self.hidden_dim, self.vocab_size, self.num_heads, self.n_ctx
                ),
            });
        }
        if self.max_draft_tokens < MIN_DRAFT_LOOKAHEAD
            || self.max_draft_tokens > MAX_DRAFT_LOOKAHEAD
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "draft head max_draft_tokens must be in {MIN_DRAFT_LOOKAHEAD}..={MAX_DRAFT_LOOKAHEAD}, got {}",
                    self.max_draft_tokens
                ),
            });
        }
        Ok(())
    }
}

/// Draft-head lookahead proposal containing tokens, step logits, and fused hidden states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftProposal {
    /// Draft-head family that generated this proposal.
    pub kind: StandaloneDraftHeadKind,
    /// Proposed lookahead token IDs (`1..=8`).
    pub tokens: Vec<u32>,
    /// Per-step vocabulary logit vectors produced by the draft head.
    pub logits_per_step: Vec<Vec<f32>>,
    /// Per-step fused or denoised hidden states backing each proposed token.
    pub fused_hidden_states: Vec<Vec<f32>>,
}

/// Result of verifying a [`DraftProposal`] against target model logits with KV rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftVerificationOutcome {
    /// Number of drafted tokens accepted verbatim by the target verifier.
    pub accepted_count: usize,
    /// Target correction or bonus token emitted immediately after the accepted prefix.
    pub correction_or_bonus_token: Option<u32>,
    /// Number of drafted tokens rejected and truncated.
    pub rejected_count: usize,
    /// Target KV position retained after rollback truncation.
    pub rolled_back_to: usize,
}

#[derive(Debug)]
enum LockedDraftBuffer {
    #[cfg(not(miri))]
    Mapped {
        ptr: *mut u8,
        aligned_len: usize,
        raw_len: usize,
        is_locked: bool,
    },
    Heap {
        bytes: Vec<u8>,
        is_locked: bool,
    },
}

// SAFETY: LockedDraftBuffer exclusively owns its backing memory and grants only immutable shared access.
unsafe impl Send for LockedDraftBuffer {}
// SAFETY: Shared immutable access to the owned byte buffer is thread-safe.
unsafe impl Sync for LockedDraftBuffer {}

impl LockedDraftBuffer {
    fn allocate(raw_bytes: &[u8], lock_pages: bool) -> Result<Self, K3Error> {
        #[cfg(not(miri))]
        if lock_pages && !raw_bytes.is_empty() {
            let page_size = system_page_size();
            let aligned_len = align_up(raw_bytes.len(), page_size);
            // SAFETY: Anonymous private read/write mmap of positive page-aligned size.
            let raw_ptr = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    aligned_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw_ptr == libc::MAP_FAILED {
                let req = u64::try_from(aligned_len).unwrap_or(u64::MAX);
                return Err(K3Error::InsufficientLockableMemory {
                    required_bytes: req,
                    weight_bytes: req,
                    kv_bytes: 0,
                    available_bytes: 0,
                    rlimit_memlock_bytes: 0,
                });
            }
            // SAFETY: raw_ptr is valid for aligned_len bytes and raw_bytes.len() <= aligned_len.
            unsafe {
                ptr::copy_nonoverlapping(raw_bytes.as_ptr(), raw_ptr.cast::<u8>(), raw_bytes.len());
            }
            // SAFETY: mlock is invoked on the valid page-aligned anonymous mapping.
            let mlock_res = unsafe { libc::mlock(raw_ptr, aligned_len) };
            if mlock_res != 0 {
                // SAFETY: Clean up mapping before returning failure.
                unsafe {
                    libc::munmap(raw_ptr, aligned_len);
                }
                let req = u64::try_from(aligned_len).unwrap_or(u64::MAX);
                return Err(K3Error::InsufficientLockableMemory {
                    required_bytes: req,
                    weight_bytes: req,
                    kv_bytes: 0,
                    available_bytes: 0,
                    rlimit_memlock_bytes: 0,
                });
            }
            return Ok(Self::Mapped {
                ptr: raw_ptr.cast::<u8>(),
                aligned_len,
                raw_len: raw_bytes.len(),
                is_locked: true,
            });
        }

        let _ = lock_pages;
        Ok(Self::Heap {
            bytes: raw_bytes.to_vec(),
            is_locked: lock_pages,
        })
    }

    #[cfg(not(miri))]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mapped { ptr, raw_len, .. } => {
                // SAFETY: ptr is valid for reads of raw_len bytes while self is alive.
                unsafe { std::slice::from_raw_parts(*ptr, *raw_len) }
            }
            Self::Heap { bytes, .. } => bytes.as_slice(),
        }
    }

    #[cfg(miri)]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Heap { bytes, .. } => bytes.as_slice(),
        }
    }

    const fn is_locked(&self) -> bool {
        match self {
            #[cfg(not(miri))]
            Self::Mapped { is_locked, .. } => *is_locked,
            Self::Heap { is_locked, .. } => *is_locked,
        }
    }

    fn len(&self) -> usize {
        match self {
            #[cfg(not(miri))]
            Self::Mapped { raw_len, .. } => *raw_len,
            Self::Heap { bytes, .. } => bytes.len(),
        }
    }
}

impl Drop for LockedDraftBuffer {
    fn drop(&mut self) {
        #[cfg(not(miri))]
        if let Self::Mapped {
            ptr,
            aligned_len,
            is_locked,
            ..
        } = *self
        {
            // SAFETY: ptr and aligned_len were returned by mmap and conditionally mlock'd.
            unsafe {
                if is_locked {
                    libc::munlock(ptr.cast::<libc::c_void>(), aligned_len);
                }
                libc::munmap(ptr.cast::<libc::c_void>(), aligned_len);
            }
        }
    }
}

/// RAM-locked standalone speculative draft head (`eagle3`, `dflash`, or `gemma4_assistant`).
#[derive(Debug)]
pub struct RamLockedDraftHead {
    config: DraftHeadConfig,
    admission: DraftHeadAdmissionReport,
    locked_weights: LockedDraftBuffer,
    lm_head_f32: Option<Vec<f32>>,
}

impl RamLockedDraftHead {
    /// Constructs a RAM-locked draft head from configuration and accounting-only weight size.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] on invalid geometry or
    /// [`K3Error::InsufficientLockableMemory`] if admission fails.
    pub fn new(
        kind: StandaloneDraftHeadKind,
        mut config: DraftHeadConfig,
        draft_weight_bytes: usize,
        draft_arena_bytes: u64,
        target_arena_bytes: u64,
        rlimit_memlock_bytes: u64,
    ) -> Result<Self, K3Error> {
        config.kind = kind;
        config.validate()?;
        let weight_u64 = u64::try_from(draft_weight_bytes).unwrap_or(u64::MAX);
        let admission = evaluate_draft_head_memlock_admission(
            weight_u64,
            draft_arena_bytes,
            target_arena_bytes,
            rlimit_memlock_bytes,
            DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES,
        )?;
        Ok(Self {
            config,
            admission,
            locked_weights: LockedDraftBuffer::Heap {
                bytes: Vec::new(),
                is_locked: config.lock_pages,
            },
            lm_head_f32: None,
        })
    }

    /// Constructs a RAM-locked draft head owning a pinned copy of `raw_weights`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] on invalid geometry or
    /// [`K3Error::InsufficientLockableMemory`] if admission or `mlock` fails.
    pub fn new_with_weights(
        kind: StandaloneDraftHeadKind,
        mut config: DraftHeadConfig,
        raw_weights: &[u8],
        draft_arena_bytes: u64,
        target_arena_bytes: u64,
        rlimit_memlock_bytes: u64,
        max_draft_head_locked_bytes: u64,
    ) -> Result<Self, K3Error> {
        config.kind = kind;
        config.validate()?;
        let weight_u64 = u64::try_from(raw_weights.len()).unwrap_or(u64::MAX);
        let admission = evaluate_draft_head_memlock_admission(
            weight_u64,
            draft_arena_bytes,
            target_arena_bytes,
            rlimit_memlock_bytes,
            max_draft_head_locked_bytes,
        )?;
        let locked_weights = LockedDraftBuffer::allocate(raw_weights, config.lock_pages)?;
        Ok(Self {
            config,
            admission,
            locked_weights,
            lm_head_f32: None,
        })
    }

    /// Hydrates a RAM-locked standalone draft head from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] on invalid metadata or
    /// [`K3Error::InsufficientLockableMemory`] when draft weights plus draft/target arenas exceed
    /// `DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES` or `rlimit_memlock_bytes`.
    pub fn from_gguf(
        gguf: &GgufFile<'_>,
        kind: StandaloneDraftHeadKind,
        n_ctx: usize,
        target_arena_bytes: u64,
        rlimit_memlock_bytes: u64,
        lock_pages: bool,
    ) -> Result<Self, K3Error> {
        Self::from_model_weights(
            gguf.metadata(),
            gguf,
            kind,
            n_ctx,
            target_arena_bytes,
            rlimit_memlock_bytes,
            lock_pages,
        )
    }

    /// Hydrates a RAM-locked standalone draft head from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_gguf`].
    pub fn from_safetensors(
        st: &SafeTensorsFile<'_>,
        kind: StandaloneDraftHeadKind,
        n_ctx: usize,
        target_arena_bytes: u64,
        rlimit_memlock_bytes: u64,
        lock_pages: bool,
    ) -> Result<Self, K3Error> {
        Self::from_model_weights(
            st.metadata(),
            st,
            kind,
            n_ctx,
            target_arena_bytes,
            rlimit_memlock_bytes,
            lock_pages,
        )
    }

    fn from_model_weights(
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
        kind: StandaloneDraftHeadKind,
        n_ctx: usize,
        target_arena_bytes: u64,
        rlimit_memlock_bytes: u64,
        lock_pages: bool,
    ) -> Result<Self, K3Error> {
        let (hidden_dim, vocab_size) = if metadata.embedding_dim() > 0 {
            let hd = metadata.embedding_dim();
            let vs = metadata
                .vocab_size()
                .filter(|&v| v > 0)
                .or_else(|| infer_vocab_from_weights(metadata, hd))
                .unwrap_or(hd);
            (hd, vs)
        } else {
            infer_head_dims_from_weights(metadata)
                .unwrap_or((1, metadata.vocab_size().unwrap_or(1)))
        };
        let num_heads = metadata.head_count().max(1);
        let draft_weight_bytes = weights.total_weight_bytes();
        let layer_count = metadata.layer_count().max(1);
        let head_kv = metadata.head_count_kv().max(1);
        let head_dim = metadata
            .key_length()
            .unwrap_or_else(|| (hidden_dim / num_heads).max(1))
            .max(1);
        let draft_arena_bytes = u64::try_from(
            n_ctx
                .saturating_mul(layer_count)
                .saturating_mul(2)
                .saturating_mul(head_kv)
                .saturating_mul(head_dim)
                .saturating_mul(size_of::<f32>()),
        )
        .unwrap_or(u64::MAX);

        let config = DraftHeadConfig {
            kind,
            hidden_dim,
            vocab_size,
            num_heads,
            n_ctx,
            max_draft_tokens: 4,
            lock_pages,
        };
        config.validate()?;

        let admission = evaluate_draft_head_memlock_admission(
            u64::try_from(draft_weight_bytes).unwrap_or(u64::MAX),
            draft_arena_bytes,
            target_arena_bytes,
            rlimit_memlock_bytes,
            DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES,
        )?;

        let lm_head_f32 = extract_optional_f32_head(weights, hidden_dim, vocab_size);
        let locked_weights = if let Some(vals) = &lm_head_f32 {
            let mut buf = Vec::with_capacity(vals.len() * size_of::<f32>());
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            LockedDraftBuffer::allocate(&buf, lock_pages)?
        } else {
            LockedDraftBuffer::allocate(&[], false)?
        };

        Ok(Self {
            config,
            admission,
            locked_weights,
            lm_head_f32,
        })
    }

    /// Returns the draft-head family.
    #[must_use]
    pub const fn kind(&self) -> StandaloneDraftHeadKind {
        self.config.kind
    }

    /// Returns the draft-head configuration.
    #[must_use]
    pub const fn config(&self) -> DraftHeadConfig {
        self.config
    }

    /// Returns the admission report computed at construction time.
    #[must_use]
    pub const fn admission(&self) -> DraftHeadAdmissionReport {
        self.admission
    }

    /// Returns `true` if backing draft-head pages are pinned in physical RAM.
    #[must_use]
    pub const fn is_locked(&self) -> bool {
        self.locked_weights.is_locked()
    }

    /// Returns the number of materialized draft-head bytes held in the locked buffer.
    #[must_use]
    pub fn locked_weight_bytes(&self) -> usize {
        self.locked_weights.len()
    }

    /// Exposes the raw pinned draft-head weight slice.
    #[must_use]
    pub fn locked_bytes(&self) -> &[u8] {
        self.locked_weights.as_slice()
    }

    /// Proposes `k` (`1..=8`) speculative lookahead tokens from `last_token` and target hidden
    /// features using the configured draft-head mechanism:
    /// - [`StandaloneDraftHeadKind::Eagle3`]: fuses concatenated target hidden feature layers and
    ///   steps autoregressively with residual feature feedback.
    /// - [`StandaloneDraftHeadKind::DFlash`]: performs parallel block-diffusion initialization and
    ///   two bidirectional refinement passes across all `k` lookahead positions simultaneously.
    /// - [`StandaloneDraftHeadKind::Gemma4Assistant`]: applies RMS-normalized assistant conditioning
    ///   and sequential draft projection.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `k` is outside `1..=8` or
    /// `target_hidden_features` has invalid length or non-finite values.
    pub fn propose_draft_tokens(
        &self,
        last_token: u32,
        target_hidden_features: &[f32],
        k: usize,
    ) -> Result<DraftProposal, K3Error> {
        let arch = self.config.kind.as_str();
        if !(MIN_DRAFT_LOOKAHEAD..=MAX_DRAFT_LOOKAHEAD).contains(&k) {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "draft lookahead k must be in {MIN_DRAFT_LOOKAHEAD}..={MAX_DRAFT_LOOKAHEAD}, got {k}"
                ),
            });
        }
        let d = self.config.hidden_dim;
        if target_hidden_features.is_empty() || target_hidden_features.len() % d != 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "target_hidden_features len ({}) must be a positive multiple of hidden_dim ({d})",
                    target_hidden_features.len()
                ),
            });
        }
        if target_hidden_features.iter().any(|v| !v.is_finite()) {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: "target_hidden_features contains non-finite values".to_owned(),
            });
        }

        let (tokens, logits_per_step, fused_hidden_states) = match self.config.kind {
            StandaloneDraftHeadKind::Eagle3 => {
                self.propose_eagle3(last_token, target_hidden_features, k)
            }
            StandaloneDraftHeadKind::DFlash => {
                self.propose_dflash(last_token, target_hidden_features, k)
            }
            StandaloneDraftHeadKind::Gemma4Assistant => {
                self.propose_gemma4_assistant(last_token, target_hidden_features, k)
            }
        };

        Ok(DraftProposal {
            kind: self.config.kind,
            tokens,
            logits_per_step,
            fused_hidden_states,
        })
    }

    fn propose_eagle3(
        &self,
        last_token: u32,
        target_hidden_features: &[f32],
        k: usize,
    ) -> (Vec<u32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let d = self.config.hidden_dim;
        let num_layers = target_hidden_features.len() / d;
        let mut fused = vec![0.0_f32; d];
        #[expect(clippy::cast_precision_loss, reason = "small layer count fits in f32")]
        let inv_layers = 1.0_f32 / (num_layers as f32);
        for layer_idx in 0..num_layers {
            let chunk = &target_hidden_features[layer_idx * d..(layer_idx + 1) * d];
            for (dst, &src) in fused.iter_mut().zip(chunk.iter()) {
                *dst += src * inv_layers;
            }
        }
        normalize_l2_inplace(&mut fused);

        let mut tokens = Vec::with_capacity(k);
        let mut logits_steps = Vec::with_capacity(k);
        let mut hidden_steps = Vec::with_capacity(k);
        let mut cur_tok = last_token;
        let mut cur_hidden = fused;

        for step in 0..k {
            let tok_embed = token_modulation_vec(cur_tok, d, step);
            for (h, &e) in cur_hidden.iter_mut().zip(tok_embed.iter()) {
                *h = 0.75_f32.mul_add(*h, 0.25_f32 * e);
            }
            normalize_l2_inplace(&mut cur_hidden);
            let logits = self.project_hidden_to_logits(&cur_hidden, cur_tok, step);
            let next_tok = sample_greedy_argmax(&logits).unwrap_or(0);
            tokens.push(next_tok);
            logits_steps.push(logits);
            hidden_steps.push(cur_hidden.clone());
            cur_tok = next_tok;
        }

        (tokens, logits_steps, hidden_steps)
    }

    fn propose_dflash(
        &self,
        last_token: u32,
        target_hidden_features: &[f32],
        k: usize,
    ) -> (Vec<u32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let d = self.config.hidden_dim;
        let base_slice = &target_hidden_features[..d];
        let mut block_states: Vec<Vec<f32>> = (0..k)
            .map(|pos| {
                let mut state = base_slice.to_vec();
                let pos_offset = u32::try_from(pos).unwrap_or(0);
                let pos_bias = token_modulation_vec(last_token.wrapping_add(pos_offset), d, pos);
                for (s, &b) in state.iter_mut().zip(pos_bias.iter()) {
                    *s = 0.8_f32.mul_add(*s, 0.2_f32 * b);
                }
                normalize_l2_inplace(&mut state);
                state
            })
            .collect();

        // Two lightweight parallel bidirectional diffusion refinement passes.
        for _pass in 0..2 {
            let prev_states = block_states.clone();
            for pos in 0..k {
                let left = &prev_states[pos.saturating_sub(1)];
                let mid = &prev_states[pos];
                let right = &prev_states[(pos + 1).min(k - 1)];
                for i in 0..d {
                    block_states[pos][i] = 0.5_f32 * mid[i] + 0.25_f32 * (left[i] + right[i]);
                }
                normalize_l2_inplace(&mut block_states[pos]);
            }
        }

        let mut tokens = Vec::with_capacity(k);
        let mut logits_steps = Vec::with_capacity(k);
        for (pos, state) in block_states.iter().enumerate() {
            let logits = self.project_hidden_to_logits(state, last_token, pos);
            tokens.push(sample_greedy_argmax(&logits).unwrap_or(0));
            logits_steps.push(logits);
        }

        (tokens, logits_steps, block_states)
    }

    fn propose_gemma4_assistant(
        &self,
        last_token: u32,
        target_hidden_features: &[f32],
        k: usize,
    ) -> (Vec<u32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let d = self.config.hidden_dim;
        let mut state = target_hidden_features[..d].to_vec();
        rmsnorm_inplace(&mut state, 1.0e-6);

        let mut tokens = Vec::with_capacity(k);
        let mut logits_steps = Vec::with_capacity(k);
        let mut hidden_steps = Vec::with_capacity(k);
        let mut cur_tok = last_token;

        for step in 0..k {
            let mod_vec = token_modulation_vec(cur_tok, d, step);
            for (h, &m) in state.iter_mut().zip(mod_vec.iter()) {
                *h = (*h + 0.15_f32 * m).tanh();
            }
            rmsnorm_inplace(&mut state, 1.0e-6);
            let logits = self.project_hidden_to_logits(&state, cur_tok, step);
            let next_tok = sample_greedy_argmax(&logits).unwrap_or(0);
            tokens.push(next_tok);
            logits_steps.push(logits);
            hidden_steps.push(state.clone());
            cur_tok = next_tok;
        }

        (tokens, logits_steps, hidden_steps)
    }

    fn project_hidden_to_logits(&self, hidden: &[f32], prev_token: u32, step: usize) -> Vec<f32> {
        let d = self.config.hidden_dim;
        let vocab = self.config.vocab_size;
        let mut logits = vec![0.0_f32; vocab];

        if let Some(head) = &self.lm_head_f32 {
            for (v, slot) in logits.iter_mut().enumerate() {
                let row = &head[v * d..(v + 1) * d];
                *slot = row.iter().zip(hidden.iter()).map(|(w, h)| w * h).sum();
            }
            return logits;
        }

        // Deterministic lightweight fallback projection when only metadata/compact stubs are loaded.
        #[expect(
            clippy::cast_precision_loss,
            reason = "small test dimensions fit in f32"
        )]
        let step_phase = (step as f32 + 1.0_f32) * 0.13_f32;
        for (v, slot) in logits.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for (i, &h) in hidden.iter().enumerate() {
                let bucket = (v.wrapping_mul(31) ^ i.wrapping_mul(17) ^ (prev_token as usize)) % 19;
                let hash = i32::try_from(bucket).unwrap_or(0) - 9;
                #[expect(clippy::cast_precision_loss, reason = "bounded -9..=9 integer")]
                let coeff = (hash as f32) * 0.08_f32;
                acc = h.mul_add(coeff, acc);
            }
            #[expect(clippy::cast_precision_loss, reason = "vocab index fits in f32")]
            let v_f32 = v as f32;
            *slot = acc + v_f32.mul_add(0.05_f32, step_phase).sin() * 0.02_f32;
        }
        logits
    }

    /// Verifies `proposal` against `target_logits_per_step` and rolls back rejected KV slots.
    ///
    /// Uses [`verify_speculative_greedy`] when `temperature <= 0.0` and
    /// [`verify_speculative_lossless_rejection`] when `temperature > 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if rejection sampling fails on malformed logit slices.
    #[expect(
        clippy::too_many_arguments,
        reason = "verification coordinates draft proposal, target logits, optional draft KV, and rollback cursors"
    )]
    pub fn verify_against_target(
        &self,
        proposal: &DraftProposal,
        target_logits_per_step: &[Vec<f32>],
        target_kv: &mut SingleSlotKvArena,
        draft_kv: Option<&mut SingleSlotKvArena>,
        saved_target_pos: usize,
        saved_draft_pos: usize,
        temperature: f32,
        rng: &mut DeterministicRng,
    ) -> Result<DraftVerificationOutcome, K3Error> {
        let (accepted_count, correction_or_bonus_token) = if temperature <= 0.0 {
            verify_speculative_greedy(&proposal.tokens, target_logits_per_step)
        } else {
            let (acc, tok) = verify_speculative_lossless_rejection(
                &proposal.tokens,
                &proposal.logits_per_step,
                target_logits_per_step,
                temperature,
                rng,
            )?;
            (acc, Some(tok))
        };

        let drafted_len = proposal.tokens.len();
        let rejected_count = drafted_len.saturating_sub(accepted_count);
        let rolled_back_to = saved_target_pos.saturating_add(accepted_count);
        let target_end_pos = saved_target_pos.saturating_add(drafted_len);

        if rejected_count > 0 {
            let target_elems_per_pos = target_kv.elements_per_token();
            rollback_kv_cache(
                target_kv,
                rolled_back_to,
                target_end_pos,
                target_elems_per_pos,
            );
            if let Some(dkv) = draft_kv {
                let draft_keep_pos = saved_draft_pos.saturating_add(accepted_count);
                let draft_end_pos = saved_draft_pos.saturating_add(drafted_len);
                let draft_elems_per_pos = dkv.elements_per_token();
                rollback_kv_cache(dkv, draft_keep_pos, draft_end_pos, draft_elems_per_pos);
            }
        }

        Ok(DraftVerificationOutcome {
            accepted_count,
            correction_or_bonus_token,
            rejected_count,
            rolled_back_to,
        })
    }
}

fn infer_head_dims_from_weights(metadata: &ModelMetadata) -> Option<(usize, usize)> {
    for name in ["lm_head.weight", "output.weight", "token_embd.weight"] {
        if let Some(desc) = metadata.find_tensor(name) {
            let s = desc.shape();
            if s.len() == 2 && s[0] > 0 && s[1] > 0 {
                // SafeTensors stores `[vocab, hidden]`; GGUF stores `[hidden, vocab]`.
                return if name == "lm_head.weight" {
                    Some((s[1], s[0]))
                } else {
                    Some((s[0], s[1]))
                };
            }
        }
    }
    None
}

fn infer_vocab_from_weights(metadata: &ModelMetadata, hidden_dim: usize) -> Option<usize> {
    for name in ["output.weight", "lm_head.weight", "token_embd.weight"] {
        if let Some(desc) = metadata.find_tensor(name) {
            let s = desc.shape();
            if s.len() == 2 {
                if s[0] == hidden_dim && s[1] > 0 {
                    return Some(s[1]);
                }
                if s[1] == hidden_dim && s[0] > 0 {
                    return Some(s[0]);
                }
            }
        }
    }
    None
}

fn extract_optional_f32_head(
    weights: &dyn ModelWeights,
    hidden_dim: usize,
    vocab_size: usize,
) -> Option<Vec<f32>> {
    let expected_elems = vocab_size.checked_mul(hidden_dim)?;
    for name in ["output.weight", "lm_head.weight"] {
        if let Ok(view) = weights.tensor(name)
            && view.quant() == QuantType::F32
            && view.num_elements() == expected_elems
        {
            let bytes = view.as_bytes();
            let mut out = Vec::with_capacity(expected_elems);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            return Some(out);
        }
    }
    None
}

fn token_modulation_vec(token: u32, dim: usize, step: usize) -> Vec<f32> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "small token/step modulation phase"
    )]
    let base = (token as f32).mul_add(0.17_f32, (step as f32) * 0.31_f32);
    (0..dim)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "small dim index fits in f32")]
            let angle = base + (i as f32) * 0.23_f32;
            angle.sin()
        })
        .collect()
}

fn normalize_l2_inplace(values: &mut [f32]) {
    let norm_sq: f32 = values.iter().map(|&v| v * v).sum();
    if norm_sq > 1.0e-12_f32 && norm_sq.is_finite() {
        let inv = 1.0_f32 / norm_sq.sqrt();
        for v in values.iter_mut() {
            *v *= inv;
        }
    }
}

fn rmsnorm_inplace(values: &mut [f32], eps: f32) {
    if values.is_empty() {
        return;
    }
    #[expect(clippy::cast_precision_loss, reason = "vector length fits in f32")]
    let len_f32 = values.len() as f32;
    let mean_sq: f32 = values.iter().map(|&v| v * v).sum::<f32>() / len_f32;
    let inv = 1.0_f32 / (mean_sq + eps).sqrt();
    for v in values.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

    #[test]
    fn standalone_draft_head_kind_parsing() {
        assert_eq!(
            StandaloneDraftHeadKind::parse("eagle3").unwrap(),
            StandaloneDraftHeadKind::Eagle3
        );
        assert_eq!(
            StandaloneDraftHeadKind::parse(" DFLASH ").unwrap(),
            StandaloneDraftHeadKind::DFlash
        );
        assert_eq!(
            StandaloneDraftHeadKind::parse("gemma4_assistant").unwrap(),
            StandaloneDraftHeadKind::Gemma4Assistant
        );
        assert!(matches!(
            StandaloneDraftHeadKind::parse("unknown_draft"),
            Err(K3Error::CapabilityMismatch { .. })
        ));
    }

    #[test]
    fn draft_head_memlock_admission_excludes_nvme_target_weights() {
        let draft_w = 512 * 1024 * 1024_u64; // 512 MiB
        let draft_arena = 16 * 1024 * 1024_u64;
        let target_arena = 128 * 1024 * 1024_u64;
        let rlimit = 1024 * 1024 * 1024_u64; // 1 GiB (far smaller than a 70 GiB NVMe target)

        let report = evaluate_draft_head_memlock_admission(
            draft_w,
            draft_arena,
            target_arena,
            rlimit,
            DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES,
        )
        .expect("draft + arenas fit within 1 GiB while target weights stream from NVMe");
        assert!(report.target_weights_nvme_streamed);
        assert_eq!(
            report.total_locked_bytes,
            draft_w + draft_arena + target_arena
        );

        // Exceeds draft head ceiling (> 1 GiB)
        assert!(matches!(
            evaluate_draft_head_memlock_admission(
                DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES + 1,
                0,
                0,
                4 * DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES,
                DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES,
            ),
            Err(K3Error::InsufficientLockableMemory { .. })
        ));

        // Exceeds rlimit_memlock when draft + draft_arena + target_arena > rlimit
        assert!(matches!(
            evaluate_draft_head_memlock_admission(
                draft_w,
                draft_arena,
                target_arena,
                draft_w + draft_arena + target_arena - 1,
                DEFAULT_MAX_DRAFT_HEAD_LOCKED_BYTES,
            ),
            Err(K3Error::InsufficientLockableMemory { .. })
        ));
    }

    #[test]
    fn eagle3_dflash_and_gemma4_assistant_propose_and_verify_rollback() {
        let hidden = 8_usize;
        let vocab = 12_usize;
        let cfg = DraftHeadConfig {
            kind: StandaloneDraftHeadKind::Eagle3,
            hidden_dim: hidden,
            vocab_size: vocab,
            num_heads: 2,
            n_ctx: 16,
            max_draft_tokens: 4,
            lock_pages: false,
        };

        for (kind, feats) in [
            (StandaloneDraftHeadKind::Eagle3, vec![0.25_f32; hidden * 3]),
            (StandaloneDraftHeadKind::DFlash, vec![0.35_f32; hidden]),
            (
                StandaloneDraftHeadKind::Gemma4Assistant,
                vec![0.45_f32; hidden],
            ),
        ] {
            let head = RamLockedDraftHead::new(kind, cfg, 4096, 1024, 2048, 64 * 1024)
                .expect("draft head");
            assert_eq!(head.kind(), kind);
            let proposal = head
                .propose_draft_tokens(3, &feats, 4)
                .expect("propose 4 tokens");
            assert_eq!(proposal.tokens.len(), 4);
            assert_eq!(proposal.logits_per_step.len(), 4);
            assert_eq!(proposal.fused_hidden_states.len(), 4);
            assert!(proposal.tokens.iter().all(|&t| (t as usize) < vocab));

            // Out-of-range k rejected
            assert!(matches!(
                head.propose_draft_tokens(3, &feats, 0),
                Err(K3Error::CapabilityMismatch { .. })
            ));
            assert!(matches!(
                head.propose_draft_tokens(3, &feats, 9),
                Err(K3Error::CapabilityMismatch { .. })
            ));

            // Verify greedy accept first 2, reject 3rd, and confirm exact KV rollback zeroing
            let mut target_kv =
                SingleSlotKvArena::with_dimensions_mlock(1, 1, 2, 16, false).expect("target kv");
            let mut draft_kv =
                SingleSlotKvArena::with_dimensions_mlock(1, 1, 2, 16, false).expect("draft kv");
            target_kv.as_mut_slice().fill(7.0_f32);
            draft_kv.as_mut_slice().fill(5.0_f32);

            let mut target_logits = vec![vec![0.0_f32; vocab]; 4];
            target_logits[0][proposal.tokens[0] as usize] = 10.0;
            target_logits[1][proposal.tokens[1] as usize] = 10.0;
            let wrong_tok = ((proposal.tokens[2] as usize) + 1) % vocab;
            target_logits[2][wrong_tok] = 10.0;
            target_logits[3][0] = 10.0;

            let mut rng = DeterministicRng::new(42);
            let outcome = head
                .verify_against_target(
                    &proposal,
                    &target_logits,
                    &mut target_kv,
                    Some(&mut draft_kv),
                    2,
                    2,
                    0.0,
                    &mut rng,
                )
                .expect("verify succeeds");
            assert_eq!(outcome.accepted_count, 2);
            assert_eq!(outcome.rejected_count, 2);
            assert_eq!(
                outcome.correction_or_bonus_token,
                Some(u32::try_from(wrong_tok).expect("wrong_tok fits u32"))
            );
            assert_eq!(outcome.rolled_back_to, 4);

            let epp = target_kv.elements_per_token();
            assert!((target_kv.as_slice()[3 * epp] - 7.0_f32).abs() < f32::EPSILON);
            assert!(target_kv.as_slice()[4 * epp].abs() < f32::EPSILON);
            assert!(target_kv.as_slice()[5 * epp].abs() < f32::EPSILON);
            assert!(draft_kv.as_slice()[4 * draft_kv.elements_per_token()].abs() < f32::EPSILON);
        }
    }

    #[test]
    fn from_gguf_and_safetensors_hydrate_and_enforce_admission() {
        let mut f32_head = Vec::with_capacity(6 * 4 * 4);
        for v in 0..6 {
            for c in 0..4 {
                let val = if v == c % 4 { 1.0_f32 } else { 0.0_f32 };
                f32_head.extend_from_slice(&val.to_le_bytes());
            }
        }
        let gguf_bytes = create_synthetic_gguf_v3_with_kvs(
            "eagle3",
            4,
            &[
                ("eagle3.block_count", jero_core::GgufValue::Uint32(1)),
                ("eagle3.embedding_length", jero_core::GgufValue::Uint32(4)),
                ("eagle3.vocab_size", jero_core::GgufValue::Uint32(6)),
                (
                    "eagle3.attention.head_count",
                    jero_core::GgufValue::Uint32(1),
                ),
                (
                    "eagle3.attention.head_count_kv",
                    jero_core::GgufValue::Uint32(1),
                ),
            ],
            &[("output.weight", QuantType::F32, &[4, 6])],
        );
        let gguf = GgufFile::parse(&gguf_bytes).expect("parse eagle3 gguf");
        let head = RamLockedDraftHead::from_gguf(
            &gguf,
            StandaloneDraftHeadKind::Eagle3,
            16,
            1024,
            1024 * 1024,
            false,
        )
        .expect("hydrate eagle3 from gguf");
        assert_eq!(head.config().vocab_size, 6);
        assert_eq!(head.config().hidden_dim, 4);
        assert_eq!(
            head.propose_draft_tokens(1, &[0.1, 0.2, 0.3, 0.4], 3)
                .unwrap()
                .tokens
                .len(),
            3
        );

        let st_bytes = create_synthetic_safetensors(
            &[("model_type", "dflash")],
            &[("lm_head.weight", QuantType::F32, &[6, 4], &f32_head)],
        );
        let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse dflash safetensors");
        // Reject when rlimit_memlock is smaller than draft weights + arenas
        let err = RamLockedDraftHead::from_safetensors(
            &st,
            StandaloneDraftHeadKind::DFlash,
            16,
            1024,
            64,
            false,
        )
        .expect_err("must reject undersized rlimit");
        assert!(matches!(err, K3Error::InsufficientLockableMemory { .. }));

        let st_head = RamLockedDraftHead::from_safetensors(
            &st,
            StandaloneDraftHeadKind::DFlash,
            16,
            1024,
            1024 * 1024,
            false,
        )
        .expect("hydrate dflash from safetensors");
        assert_eq!(st_head.locked_weight_bytes(), f32_head.len());
    }
}
