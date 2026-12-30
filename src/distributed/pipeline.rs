//! Layer-sharded pipeline stage executor backed by a shard-sized [`SingleSlotKvArena`].
//!
//! Executes either:
//! - Full-model stages (`0..total_layers`), delegating directly to [`SinglePromptEngine`] and the
//!   architecture's [`ArchRecipe`] for every recipe compiled into `jero-engine`.
//! - Partial pipeline shards (`start..end` with `start > 0 || end < total_layers`) for `synthetic`
//!   and decoder transformer architectures (`llama`, `llama4`, `qwen2`, `qwen3`, `mistral`,
//!   `mistral3`, `phi3`, `phi4`, `gemma2`, `gemma3`), sizing the local KV cache strictly for
//!   `end - start` layers while preserving global layer indexing for `RoPE` and offsets.

use std::str::FromStr;
use std::sync::Arc;

use jero_core::{ArchRecipe, K3Error, ModelMetadata, ModelWeights, QuantType, TensorView};
#[cfg(feature = "jero-kernels-rvv")]
use jero_kernels_rvv::{
    AttentionMaskConfig, BaselineKernel, PreQuantizedInput, RopeType, VectorKernel,
    apply_rope_with_cos_sin, compute_rope_cos_sin, dequantize_token_row, gelu_f32,
    gqa_causal_attention_prefill_f32, matmul_prequant_q8_parallel, precompute_rope_inv_freq,
    rmsnorm_unit_offset, swiglu_f32,
};

use crate::affinity::WorkerPool;
use crate::engine::{GenerationConfig, SinglePromptEngine, StopReason};
use crate::kv::SingleSlotKvArena;
use crate::weights::LockedModelWeights;

/// Half-open layer index range `[start, end)` assigned to a pipeline stage node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerRange {
    /// Inclusive starting layer index.
    pub start: usize,
    /// Exclusive ending layer index.
    pub end: usize,
}

impl LayerRange {
    /// Constructs a validated non-empty range (`start < end`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `start >= end`.
    pub fn new(start: usize, end: usize) -> Result<Self, K3Error> {
        if start >= end {
            return Err(K3Error::CapabilityMismatch {
                architecture: "pipeline".to_owned(),
                reason: format!("invalid layer range {start}..{end}: start must be < end"),
            });
        }
        Ok(Self { start, end })
    }

    /// Number of layers hosted by this stage.
    #[must_use]
    pub const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` when the range is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    /// Validates that `self` fits strictly within `0..total_layers`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `start >= end` or `end > total_layers`.
    pub fn validate_within(self, total_layers: usize) -> Result<(), K3Error> {
        if self.start >= self.end || self.end > total_layers {
            return Err(K3Error::CapabilityMismatch {
                architecture: "pipeline".to_owned(),
                reason: format!(
                    "layer range {}..{} is out of bounds for model with {total_layers} layers",
                    self.start, self.end
                ),
            });
        }
        Ok(())
    }

    /// Formats this range as `"start..end"`.
    #[must_use]
    pub fn format_spec(self) -> String {
        format!("{}..{}", self.start, self.end)
    }
}

impl FromStr for LayerRange {
    type Err = K3Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        let (s_str, e_str) =
            trimmed
                .split_once("..")
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "pipeline".to_owned(),
                    reason: format!("invalid layer range '{raw}'; expected '<start>..<end>'"),
                })?;
        let start = s_str
            .trim()
            .parse::<usize>()
            .map_err(|e| K3Error::CapabilityMismatch {
                architecture: "pipeline".to_owned(),
                reason: format!("invalid layer range start '{s_str}': {e}"),
            })?;
        let end = e_str
            .trim()
            .parse::<usize>()
            .map_err(|e| K3Error::CapabilityMismatch {
                architecture: "pipeline".to_owned(),
                reason: format!("invalid layer range end '{e_str}': {e}"),
            })?;
        Self::new(start, end)
    }
}

/// Validates that a sequence of stage ranges partitions `0..total_layers` with zero gaps or overlaps.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if any gap, overlap, or out-of-bounds range is found.
pub fn validate_contiguous_stages(
    ranges: &[LayerRange],
    total_layers: usize,
) -> Result<(), K3Error> {
    if ranges.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "pipeline".to_owned(),
            reason: "distributed pipeline requires at least one stage".to_owned(),
        });
    }
    let mut expected_start = 0_usize;
    for &r in ranges {
        r.validate_within(total_layers)?;
        if r.start != expected_start {
            return Err(K3Error::CapabilityMismatch {
                architecture: "pipeline".to_owned(),
                reason: format!(
                    "non-contiguous layer split: expected stage starting at {expected_start}, got {}..{}",
                    r.start, r.end
                ),
            });
        }
        expected_start = r.end;
    }
    if expected_start != total_layers {
        return Err(K3Error::CapabilityMismatch {
            architecture: "pipeline".to_owned(),
            reason: format!(
                "incomplete layer coverage: stages cover 0..{expected_start}, model has {total_layers} layers"
            ),
        });
    }
    Ok(())
}

/// Output produced by executing a pipeline stage shard.
#[derive(Debug, Clone)]
pub enum StageOutput {
    /// Intermediate hidden activations `[seq_len * hidden_dim]` forwarded to the next stage.
    Hidden(Vec<f32>),
    /// Final vocabulary logits `[vocab_size]` produced by the terminal stage (`end == total_layers`).
    Logits(Vec<f32>),
}

/// Result of a full-model remote generation request.
#[derive(Debug, Clone)]
pub struct RemoteGenerationOutcome {
    /// Generated token IDs.
    pub tokens: Vec<u32>,
    /// Stop reason reported by generation loop.
    pub stop_reason: StopReason,
    /// Measured prefill latency in microseconds.
    pub prefill_micros: u64,
    /// Measured decode latency in microseconds.
    pub decode_micros: u64,
}

#[derive(Debug, Clone, Copy)]
struct TransformerGeom {
    hidden_dim: usize,
    ffn_dim: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    total_q: usize,
    total_kv: usize,
    vocab_size: usize,
    rms_eps: f32,
    rope_theta: f32,
    is_gemma: bool,
    use_neox_rope: bool,
    embed_scale_sqrt: bool,
}

fn infer_total_layers(meta: &ModelMetadata, weights: &dyn ModelWeights) -> usize {
    if meta.layer_count() > 0 {
        return meta.layer_count();
    }
    let mut max_layer = 0_usize;
    let mut found = false;
    for desc in meta.tensors() {
        if let Some(rest) = desc.name().strip_prefix("blk.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            found = true;
            max_layer = max_layer.max(idx);
        }
    }
    if found {
        return max_layer + 1;
    }
    for idx in 0..512 {
        let probe = format!("blk.{idx}.attn_norm.weight");
        if weights.contains_tensor(&probe) {
            max_layer = idx;
            found = true;
        }
    }
    if found { max_layer + 1 } else { 1 }
}

fn infer_rows_for_hidden(desc_shape: &[usize], hidden_dim: usize) -> Option<usize> {
    if desc_shape.len() != 2 {
        return None;
    }
    if desc_shape[0] == hidden_dim {
        Some(desc_shape[1])
    } else if desc_shape[1] == hidden_dim {
        Some(desc_shape[0])
    } else {
        None
    }
}

#[allow(clippy::too_many_lines)]
fn resolve_transformer_geom(
    meta: &ModelMetadata,
    weights: &dyn ModelWeights,
) -> Result<TransformerGeom, K3Error> {
    let arch = meta.architecture();
    let hidden_dim = if meta.embedding_dim() > 0 {
        meta.embedding_dim()
    } else if weights.contains_tensor("blk.0.attn_norm.weight") {
        weights.tensor("blk.0.attn_norm.weight")?.num_elements()
    } else if weights.contains_tensor("output_norm.weight") {
        weights.tensor("output_norm.weight")?.num_elements()
    } else {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: "unable to infer hidden_dim for distributed pipeline stage".to_owned(),
        });
    };

    let q_rows = if weights.contains_tensor("blk.0.attn_q.weight") {
        let t = weights.tensor("blk.0.attn_q.weight")?;
        infer_rows_for_hidden(t.shape(), hidden_dim).unwrap_or(hidden_dim)
    } else {
        hidden_dim
    };
    let k_rows = if weights.contains_tensor("blk.0.attn_k.weight") {
        let t = weights.tensor("blk.0.attn_k.weight")?;
        infer_rows_for_hidden(t.shape(), hidden_dim).unwrap_or(hidden_dim)
    } else {
        hidden_dim
    };

    let n_heads_q = if meta.head_count() > 0 {
        meta.head_count()
    } else {
        1
    };
    let head_dim = meta.key_length().unwrap_or_else(|| {
        if n_heads_q > 0 && q_rows >= n_heads_q && q_rows % n_heads_q == 0 {
            q_rows / n_heads_q
        } else {
            hidden_dim
        }
    });
    let head_dim = head_dim.max(2);
    let head_dim_even = if head_dim.is_multiple_of(2) {
        head_dim
    } else {
        head_dim - 1
    };
    let n_heads_q = if q_rows % head_dim_even == 0 {
        q_rows / head_dim_even
    } else {
        n_heads_q
    };
    let n_heads_kv = if meta.head_count_kv() > 0 && k_rows == meta.head_count_kv() * head_dim_even {
        meta.head_count_kv()
    } else if k_rows % head_dim_even == 0 {
        (k_rows / head_dim_even).max(1)
    } else {
        1
    };

    let ffn_dim = if let Some(f) = meta.feed_forward_length().filter(|&v| v > 0) {
        f
    } else if weights.contains_tensor("blk.0.ffn_gate.weight") {
        let t = weights.tensor("blk.0.ffn_gate.weight")?;
        infer_rows_for_hidden(t.shape(), hidden_dim).unwrap_or(hidden_dim)
    } else if weights.contains_tensor("blk.0.ffn_up.weight") {
        let t = weights.tensor("blk.0.ffn_up.weight")?;
        infer_rows_for_hidden(t.shape(), hidden_dim).unwrap_or(hidden_dim)
    } else {
        hidden_dim
    };

    let vocab_size = if let Some(desc) = meta
        .find_tensor("output.weight")
        .or_else(|| meta.find_tensor("token_embd.weight"))
    {
        infer_rows_for_hidden(desc.shape(), hidden_dim)
            .or_else(|| meta.vocab_size())
            .unwrap_or(16)
    } else {
        meta.vocab_size().unwrap_or(16)
    };

    let is_gemma = matches!(arch, "gemma" | "gemma2" | "gemma3" | "gemma4");
    let use_neox_rope = matches!(
        arch,
        "qwen2" | "qwen3" | "gemma" | "gemma2" | "gemma3" | "phi3" | "phi4"
    );
    let rms_eps = meta
        .rms_norm_eps()
        .filter(|e| e.is_finite() && *e > 0.0)
        .unwrap_or(if arch.starts_with("qwen") { 1e-6 } else { 1e-5 });
    let rope_theta = meta
        .rope_freq_base()
        .filter(|t| t.is_finite() && *t > 0.0)
        .unwrap_or(if arch.starts_with("qwen") {
            1_000_000.0
        } else {
            10_000.0
        });

    Ok(TransformerGeom {
        hidden_dim,
        ffn_dim,
        n_heads_q,
        n_heads_kv,
        head_dim: head_dim_even,
        total_q: n_heads_q * head_dim_even,
        total_kv: n_heads_kv * head_dim_even,
        vocab_size,
        rms_eps,
        rope_theta,
        is_gemma,
        use_neox_rope,
        embed_scale_sqrt: is_gemma,
    })
}

/// Resolves the total layer count of a loaded model across `synthetic` and transformer recipes.
#[must_use]
pub fn model_total_layers(weights: &LockedModelWeights) -> usize {
    infer_total_layers(weights.metadata(), weights)
}

/// Resolves the hidden activation dimension exchanged between pipeline stages.
#[must_use]
pub fn model_hidden_dim(weights: &LockedModelWeights) -> usize {
    let meta = weights.metadata();
    if meta.architecture() == "synthetic" {
        return 16;
    }
    resolve_transformer_geom(meta, weights)
        .map_or_else(|_| meta.embedding_dim().max(16), |g| g.hidden_dim)
}

/// Resolves the vocabulary size for final stage logits.
#[must_use]
pub fn model_vocab_size(weights: &LockedModelWeights) -> usize {
    let meta = weights.metadata();
    if meta.architecture() == "synthetic" {
        return meta.vocab_size().unwrap_or(16).max(16);
    }
    resolve_transformer_geom(meta, weights).map_or_else(
        |_| meta.vocab_size().unwrap_or(16).max(16),
        |g| g.vocab_size,
    )
}

#[cfg(feature = "jero-kernels-rvv")]
#[derive(Debug, Default)]
struct ShardScratch {
    prequant: PreQuantizedInput,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    norm_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out: Vec<f32>,
    proj_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    act_buf: Vec<f32>,
    scores: Vec<f32>,
    qkv_tmp: Vec<f32>,
    fused_tmp: Vec<f32>,
    norm_tmp: Vec<f32>,
    final_norm: Vec<f32>,
}

/// Stateful executor for one pipeline stage (`layer_start..layer_end`) with shard-sized KV cache.
#[derive(Debug)]
pub struct PipelineStageExecutor {
    weights: Arc<LockedModelWeights>,
    recipe: Arc<dyn ArchRecipe>,
    range: LayerRange,
    total_layers: usize,
    n_ctx: usize,
    arch: String,
    hidden_dim: usize,
    vocab_size: usize,
    transformer_geom: Option<TransformerGeom>,
    kv_arena: SingleSlotKvArena,
    dirty_tokens: usize,
    engine: SinglePromptEngine,
    #[cfg(feature = "jero-kernels-rvv")]
    scratch: ShardScratch,
}

impl PipelineStageExecutor {
    /// Creates a new [`PipelineStageExecutor`] allocating a KV cache strictly for `range.len()` layers.
    ///
    /// # Errors
    /// Returns [`K3Error`] if `range` is invalid for the model or KV allocation fails.
    pub fn try_new(
        weights: Arc<LockedModelWeights>,
        recipe: Arc<dyn ArchRecipe>,
        range: LayerRange,
        n_ctx: usize,
    ) -> Result<Self, K3Error> {
        let meta = weights.metadata();
        let arch = meta.architecture().to_owned();
        let total_layers = infer_total_layers(meta, weights.as_ref());
        range.validate_within(total_layers)?;

        let (hidden_dim, vocab_size, transformer_geom, kv_arena) = if arch == "synthetic" {
            let vocab = meta.vocab_size().unwrap_or(16).max(16);
            let kv = SingleSlotKvArena::with_dimensions_mlock(range.len(), 1, 8, n_ctx, false)?;
            (16, vocab, None, kv)
        } else {
            let geom = resolve_transformer_geom(meta, weights.as_ref())?;
            let kv = SingleSlotKvArena::with_dimensions_mlock(
                range.len(),
                geom.n_heads_kv,
                geom.head_dim,
                n_ctx,
                false,
            )?;
            (geom.hidden_dim, geom.vocab_size, Some(geom), kv)
        };

        Ok(Self {
            weights,
            recipe,
            range,
            total_layers,
            n_ctx,
            arch,
            hidden_dim,
            vocab_size,
            transformer_geom,
            kv_arena,
            dirty_tokens: n_ctx,
            engine: SinglePromptEngine::new(),
            #[cfg(feature = "jero-kernels-rvv")]
            scratch: ShardScratch::default(),
        })
    }

    /// Returns the layer range assigned to this executor.
    #[must_use]
    pub const fn range(&self) -> LayerRange {
        self.range
    }

    /// Returns the total model layer count.
    #[must_use]
    pub const fn total_layers(&self) -> usize {
        self.total_layers
    }

    /// Returns the loaded model architecture identifier.
    #[must_use]
    pub fn architecture(&self) -> &str {
        &self.arch
    }

    /// Returns the hidden activation width exchanged across pipeline boundaries.
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Returns the vocabulary size for output logits.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns the configured context window capacity.
    #[must_use]
    pub const fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// Returns bytes allocated for the shard-local [`SingleSlotKvArena`].
    #[must_use]
    pub fn kv_arena_bytes(&self) -> usize {
        size_of_val(self.kv_arena.as_slice())
    }

    /// Zeroes cached KV state written since the prior reset (bounded by `dirty_tokens`).
    pub fn reset_kv(&mut self) {
        let dirty = self.dirty_tokens.min(self.n_ctx);
        if dirty == 0 {
            return;
        }
        if dirty >= self.n_ctx {
            self.kv_arena.as_mut_slice().fill(0.0);
            self.dirty_tokens = 0;
            return;
        }
        if let Some(geom) = self.transformer_geom {
            let local_layers = self.range.len();
            let layer_kv_stride = 2 * self.n_ctx * geom.total_kv;
            let k_clear = dirty * geom.total_kv;
            let kv_slice = self.kv_arena.as_mut_slice();
            for local_l in 0..local_layers {
                let l_base = local_l * layer_kv_stride;
                let k_end = (l_base + k_clear).min(kv_slice.len());
                if l_base < k_end {
                    kv_slice[l_base..k_end].fill(0.0);
                }
                let v_base = l_base + self.n_ctx * geom.total_kv;
                let v_end = (v_base + k_clear).min(kv_slice.len());
                if v_base < v_end {
                    kv_slice[v_base..v_end].fill(0.0);
                }
            }
        } else {
            self.kv_arena.as_mut_slice().fill(0.0);
        }
        self.dirty_tokens = 0;
    }

    /// Runs one stage forward pass (`prefill` or `decode`) over `self.range` inline.
    ///
    /// # Errors
    /// Returns [`K3Error`] on bounds mismatch, unsupported architecture/feature, or tensor error.
    pub fn execute_stage(
        &mut self,
        seq_pos: usize,
        seq_len: usize,
        is_prefill: bool,
        tokens: &[u32],
        input_hidden: &[f32],
    ) -> Result<StageOutput, K3Error> {
        self.execute_stage_with_pool(
            seq_pos,
            seq_len,
            is_prefill,
            tokens,
            input_hidden,
            None,
            None,
        )
    }

    /// Runs one stage forward pass over `active_range` (defaulting to `self.range`), optionally
    /// installed onto `pool` so Rayon kernels parallelize across all pinned cores.
    ///
    /// # Errors
    /// Returns [`K3Error`] on bounds mismatch, invalid sub-range, or tensor error.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_stage_with_pool(
        &mut self,
        seq_pos: usize,
        seq_len: usize,
        is_prefill: bool,
        tokens: &[u32],
        input_hidden: &[f32],
        active_range: Option<LayerRange>,
        pool: Option<&WorkerPool>,
    ) -> Result<StageOutput, K3Error> {
        if seq_len == 0 || seq_pos.saturating_add(seq_len) > self.n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: seq_pos.saturating_add(seq_len),
                max_context_tokens: self.n_ctx,
            });
        }
        let sub_range = active_range.unwrap_or(self.range);
        if sub_range.start < self.range.start
            || sub_range.end > self.range.end
            || sub_range.start >= sub_range.end
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.clone(),
                reason: format!(
                    "requested stage sub-range {}..{} is outside hosted range {}",
                    sub_range.start,
                    sub_range.end,
                    self.range.format_spec()
                ),
            });
        }
        self.dirty_tokens = self.dirty_tokens.max(seq_pos.saturating_add(seq_len));

        if self.arch == "synthetic" {
            return self.execute_synthetic_stage(
                seq_pos,
                seq_len,
                is_prefill,
                tokens,
                input_hidden,
                sub_range,
            );
        }
        if sub_range.start == 0 && sub_range.end == self.total_layers {
            return self.execute_full_recipe_stage(seq_pos, is_prefill, tokens, pool);
        }
        let geom = self
            .transformer_geom
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: self.arch.clone(),
                reason: "missing transformer geometry for partial layer shard".to_owned(),
            })?;
        self.execute_transformer_shard(
            geom,
            seq_pos,
            seq_len,
            tokens,
            input_hidden,
            sub_range,
            pool,
        )
    }

    /// Executes full end-to-end greedy generation on this node (`--remote-full`) reusing the
    /// persistent [`SinglePromptEngine`] and [`ModelView`] across requests.
    ///
    /// # Errors
    /// Returns [`K3Error`] if this executor does not host `0..total_layers` or execution fails.
    pub fn generate_full(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        stop_token_ids: &[u32],
        ignore_eos: bool,
        pool: &WorkerPool,
    ) -> Result<RemoteGenerationOutcome, K3Error> {
        self.generate_full_with_penalty(
            prompt_tokens,
            max_tokens,
            stop_token_ids,
            ignore_eos,
            1000,
            pool,
        )
    }

    /// Executes full end-to-end greedy generation with an optional repetition penalty in milli-units.
    ///
    /// # Errors
    /// Returns [`K3Error`] if this executor does not host `0..total_layers` or execution fails.
    pub fn generate_full_with_penalty(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        stop_token_ids: &[u32],
        ignore_eos: bool,
        repeat_penalty_millis: u32,
        pool: &WorkerPool,
    ) -> Result<RemoteGenerationOutcome, K3Error> {
        if self.range.start != 0 || self.range.end != self.total_layers {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.clone(),
                reason: format!(
                    "remote full generation requires full range 0..{}, node hosts {}",
                    self.total_layers,
                    self.range.format_spec()
                ),
            });
        }
        self.reset_kv();
        let mut gen_cfg = GenerationConfig::new()
            .with_ignore_eos(ignore_eos)
            .with_repeat_penalty_millis(repeat_penalty_millis, 64);
        if !ignore_eos {
            gen_cfg = gen_cfg.with_stop_token_ids(stop_token_ids.iter().copied());
        }
        self.engine.set_generation_config(gen_cfg);
        let model_view = self.weights.model_view();
        let summary = self.engine.evaluate_prompt_with_pool(
            self.recipe.as_ref(),
            &model_view,
            &mut self.kv_arena,
            Some(pool),
            prompt_tokens,
            self.vocab_size,
            max_tokens,
            |_tok| Ok(crate::engine::StreamAction::Continue),
        )?;
        self.dirty_tokens = self.dirty_tokens.max(summary.final_position);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative ms durations fit cleanly in u64 micros"
        )]
        let prefill_micros = (summary.timing.prefill_ms.max(0.0) * 1000.0).round() as u64;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative ms durations fit cleanly in u64 micros"
        )]
        let decode_micros = (summary.timing.decode_ms.max(0.0) * 1000.0).round() as u64;

        Ok(RemoteGenerationOutcome {
            tokens: summary.generated_tokens,
            stop_reason: summary.timing.stop_reason,
            prefill_micros,
            decode_micros,
        })
    }

    fn execute_full_recipe_stage(
        &mut self,
        seq_pos: usize,
        is_prefill: bool,
        tokens: &[u32],
        pool: Option<&WorkerPool>,
    ) -> Result<StageOutput, K3Error> {
        let logits = if is_prefill || seq_pos == 0 {
            self.reset_kv();
            let model_view = self.weights.model_view();
            let (l, _tok, end_pos) = self.engine.prefill_step_with_pool(
                self.recipe.as_ref(),
                &model_view,
                &mut self.kv_arena,
                pool,
                tokens,
                0,
                self.vocab_size,
            )?;
            self.dirty_tokens = self.dirty_tokens.max(end_pos);
            l
        } else {
            let model_view = self.weights.model_view();
            let tok = *tokens.last().ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: self.arch.clone(),
                reason: "decode stage requires a token".to_owned(),
            })?;
            let (l, _tok, end_pos) = self.engine.decode_step_with_pool(
                self.recipe.as_ref(),
                &model_view,
                &mut self.kv_arena,
                pool,
                tok,
                seq_pos,
                self.vocab_size,
            )?;
            self.dirty_tokens = self.dirty_tokens.max(end_pos);
            l
        };
        Ok(StageOutput::Logits(logits))
    }

    fn execute_synthetic_stage(
        &mut self,
        seq_pos: usize,
        seq_len: usize,
        is_prefill: bool,
        tokens: &[u32],
        input_hidden: &[f32],
        sub_range: LayerRange,
    ) -> Result<StageOutput, K3Error> {
        if tokens.len() < seq_len {
            return Err(K3Error::CapabilityMismatch {
                architecture: "synthetic".to_owned(),
                reason: format!("expected at least {seq_len} tokens, got {}", tokens.len()),
            });
        }
        let mut last_bias = 0.0_f32;
        let mut last_norm = [0.0_f32; 16];
        let local_layers = self.range.len();
        let stride_per_token = 2 * local_layers * 8;
        let kv_slice = self.kv_arena.as_mut_slice();

        for (offset, &tok) in tokens.iter().take(seq_len).enumerate() {
            let pos = seq_pos + offset;
            let norm_out = if sub_range.start == 0 {
                synthetic_token_features(tok, self.weights.as_ref())?
            } else {
                if input_hidden.len() < (offset + 1) * 16 {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: "synthetic".to_owned(),
                        reason: format!(
                            "synthetic stage {}..{} missing hidden input for token offset {offset}",
                            sub_range.start, sub_range.end
                        ),
                    });
                }
                let mut arr = [0.0_f32; 16];
                arr.copy_from_slice(&input_hidden[offset * 16..(offset + 1) * 16]);
                arr
            };

            // Update stage-local KV cache slots using global layer index offsets.
            for global_l in sub_range.start..sub_range.end {
                let local_l = global_l - self.range.start;
                #[expect(clippy::cast_precision_loss, reason = "small layer count fits in f32")]
                let layer_offset = (global_l as f32) * 0.01;
                let base = pos * stride_per_token + local_l * 16;
                if base + 16 <= kv_slice.len() {
                    for i in 0..8 {
                        let feat = norm_out[i % 16];
                        kv_slice[base + i] = feat + layer_offset;
                        kv_slice[base + 8 + i] = feat * 0.5 + layer_offset;
                    }
                }
            }

            if sub_range.start == 0 {
                let end_pos = pos + 1;
                let k_len = end_pos * 8;
                let mut k_valid = Vec::with_capacity(k_len);
                for p in 0..end_pos {
                    let base = p * stride_per_token;
                    if base + 8 <= kv_slice.len() {
                        k_valid.extend_from_slice(&kv_slice[base..base + 8]);
                    }
                }
                let win_len = k_valid.len().min(norm_out.len());
                let kv_attn = if win_len == 0 {
                    norm_out[0]
                } else {
                    dot_f32_helper(&k_valid[k_valid.len() - win_len..], &norm_out[..win_len])
                };
                last_bias = if kv_attn.is_finite() {
                    (kv_attn.abs() % 0.25) * 0.01
                } else {
                    0.0
                };
            } else {
                // Stage 0 packs bias in slot 0 when forwarding to downstream synthetic stages.
                last_bias = norm_out[0];
            }
            last_norm = norm_out;
        }

        if sub_range.end < self.total_layers {
            let mut out = vec![0.0_f32; seq_len * 16];
            for offset in 0..seq_len {
                out[offset * 16..(offset + 1) * 16].copy_from_slice(&last_norm);
                if sub_range.start == 0 {
                    out[offset * 16] = last_bias;
                }
            }
            return Ok(StageOutput::Hidden(out));
        }

        let mut logits = vec![0.0_f32; self.vocab_size];
        if is_prefill {
            let target_slot = if logits.len() > 9 { 9 } else { 0 };
            logits[target_slot] = 1.0 + last_bias;
        } else {
            let last_tok = usize::try_from(tokens[seq_len - 1]).unwrap_or(0);
            let next_slot = (last_tok + 1) % logits.len();
            logits[next_slot] = 2.0 + last_bias;
        }
        Ok(StageOutput::Logits(logits))
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn execute_transformer_shard(
        &mut self,
        geom: TransformerGeom,
        seq_pos: usize,
        seq_len: usize,
        tokens: &[u32],
        input_hidden: &[f32],
        sub_range: LayerRange,
        pool: Option<&WorkerPool>,
    ) -> Result<StageOutput, K3Error> {
        #[cfg(not(feature = "jero-kernels-rvv"))]
        {
            let _ = (
                geom,
                seq_pos,
                seq_len,
                tokens,
                input_hidden,
                sub_range,
                pool,
            );
            Err(K3Error::CapabilityMismatch {
                architecture: self.arch.clone(),
                reason: "partial transformer pipeline sharding requires feature 'jero-kernels-rvv'"
                    .to_owned(),
            })
        }
        #[cfg(feature = "jero-kernels-rvv")]
        {
            let weights = &self.weights;
            let hosted_start = self.range.start;
            let total_layers = self.total_layers;
            let n_ctx = self.n_ctx;
            let arch = &self.arch;
            let kv_all = self.kv_arena.as_mut_slice();
            let sc = &mut self.scratch;
            let mut run_inner = || -> Result<StageOutput, K3Error> {
                let h = geom.hidden_dim;
                let mut hidden = if sub_range.start == 0 {
                    if tokens.len() < seq_len {
                        return Err(K3Error::CapabilityMismatch {
                            architecture: arch.clone(),
                            reason: format!(
                                "expected {seq_len} input tokens, got {}",
                                tokens.len()
                            ),
                        });
                    }
                    let emb = weights.tensor("token_embd.weight")?;
                    let mut buf = vec![0.0_f32; seq_len * h];
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "hidden_dim fits cleanly in f32"
                    )]
                    let emb_scale = (h as f32).sqrt();
                    for (tok_idx, &tok_id) in tokens.iter().take(seq_len).enumerate() {
                        let row = usize::try_from(tok_id).unwrap_or(0);
                        let dst = &mut buf[tok_idx * h..(tok_idx + 1) * h];
                        dequantize_token_row(&emb, row, dst)?;
                        if geom.embed_scale_sqrt {
                            for v in dst.iter_mut() {
                                *v *= emb_scale;
                            }
                        }
                    }
                    buf
                } else {
                    let req = seq_len.saturating_mul(h);
                    if input_hidden.len() != req {
                        return Err(K3Error::CapabilityMismatch {
                            architecture: arch.clone(),
                            reason: format!(
                                "stage {}..{} expected {req} hidden floats, got {}",
                                sub_range.start,
                                sub_range.end,
                                input_hidden.len()
                            ),
                        });
                    }
                    input_hidden.to_vec()
                };

                let end_pos = seq_pos + seq_len;
                let inv_freq =
                    precompute_rope_inv_freq(geom.head_dim, geom.rope_theta, None, end_pos)?;
                let half_rot = geom.head_dim / 2;
                let rope_type = if geom.use_neox_rope {
                    RopeType::NeoX
                } else {
                    RopeType::Norm
                };
                sc.rope_cos.resize(half_rot, 0.0_f32);
                sc.rope_sin.resize(half_rot, 0.0_f32);
                sc.norm_buf.resize(seq_len * h, 0.0_f32);
                sc.q_buf.resize(seq_len * geom.total_q, 0.0_f32);
                sc.k_buf.resize(seq_len * geom.total_kv, 0.0_f32);
                sc.v_buf.resize(seq_len * geom.total_kv, 0.0_f32);
                sc.attn_out.resize(seq_len * geom.total_q, 0.0_f32);
                sc.proj_buf.resize(seq_len * h, 0.0_f32);
                sc.gate_buf.resize(seq_len * geom.ffn_dim, 0.0_f32);
                sc.up_buf.resize(seq_len * geom.ffn_dim, 0.0_f32);
                sc.act_buf.resize(seq_len * geom.ffn_dim, 0.0_f32);
                sc.scores.resize(end_pos, 0.0_f32);
                let prequant = &mut sc.prequant;
                let rope_cos = &mut sc.rope_cos[..half_rot];
                let rope_sin = &mut sc.rope_sin[..half_rot];
                let norm_buf = &mut sc.norm_buf[..seq_len * h];
                let q_buf = &mut sc.q_buf[..seq_len * geom.total_q];
                let k_buf = &mut sc.k_buf[..seq_len * geom.total_kv];
                let v_buf = &mut sc.v_buf[..seq_len * geom.total_kv];
                let attn_out = &mut sc.attn_out[..seq_len * geom.total_q];
                let proj_buf = &mut sc.proj_buf[..seq_len * h];
                let gate_buf = &mut sc.gate_buf[..seq_len * geom.ffn_dim];
                let up_buf = &mut sc.up_buf[..seq_len * geom.ffn_dim];
                let act_buf = &mut sc.act_buf[..seq_len * geom.ffn_dim];
                let scores = &mut sc.scores[..end_pos];
                let qkv_tmp = &mut sc.qkv_tmp;
                let fused_tmp = &mut sc.fused_tmp;
                let norm_tmp = &mut sc.norm_tmp;
                let final_norm = &mut sc.final_norm;

                #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
                let attn_scale = 1.0_f32 / (geom.head_dim as f32).sqrt();
                let layer_kv_stride = 2 * n_ctx * geom.total_kv;

                for global_l in sub_range.start..sub_range.end {
                    let local_l = global_l - hosted_start;
                    let w_attn_norm = load_1d_f32(
                        weights.as_ref(),
                        &format!("blk.{global_l}.attn_norm.weight"),
                        h,
                    )?;
                    apply_norm_rows(
                        norm_buf,
                        &hidden,
                        &w_attn_norm,
                        h,
                        seq_len,
                        geom.rms_eps,
                        geom.is_gemma,
                    )?;

                    prequant.begin_batch(seq_len, h);
                    let qkv_fused = format!("blk.{global_l}.attn_qkv.weight");
                    if weights.contains_tensor(&qkv_fused) {
                        let w_qkv = weights.tensor(&qkv_fused)?;
                        let qkv_len = seq_len * (geom.total_q + 2 * geom.total_kv);
                        qkv_tmp.resize(qkv_len, 0.0_f32);
                        let qkv = &mut qkv_tmp[..qkv_len];
                        matmul_prequant_q8_parallel(qkv, &w_qkv, norm_buf, prequant, seq_len)?;
                        let row_w = geom.total_q + 2 * geom.total_kv;
                        for t in 0..seq_len {
                            let row = &qkv[t * row_w..(t + 1) * row_w];
                            q_buf[t * geom.total_q..(t + 1) * geom.total_q]
                                .copy_from_slice(&row[..geom.total_q]);
                            k_buf[t * geom.total_kv..(t + 1) * geom.total_kv]
                                .copy_from_slice(&row[geom.total_q..geom.total_q + geom.total_kv]);
                            v_buf[t * geom.total_kv..(t + 1) * geom.total_kv]
                                .copy_from_slice(&row[geom.total_q + geom.total_kv..]);
                        }
                    } else {
                        let wq = weights.tensor(&format!("blk.{global_l}.attn_q.weight"))?;
                        let wk = weights.tensor(&format!("blk.{global_l}.attn_k.weight"))?;
                        let wv = weights.tensor(&format!("blk.{global_l}.attn_v.weight"))?;
                        matmul_prequant_q8_parallel(q_buf, &wq, norm_buf, prequant, seq_len)?;
                        matmul_prequant_q8_parallel(k_buf, &wk, norm_buf, prequant, seq_len)?;
                        matmul_prequant_q8_parallel(v_buf, &wv, norm_buf, prequant, seq_len)?;
                        add_bias_if_present(
                            q_buf,
                            weights.as_ref(),
                            &format!("blk.{global_l}.attn_q.bias"),
                            geom.total_q,
                            seq_len,
                        )?;
                        add_bias_if_present(
                            k_buf,
                            weights.as_ref(),
                            &format!("blk.{global_l}.attn_k.bias"),
                            geom.total_kv,
                            seq_len,
                        )?;
                        add_bias_if_present(
                            v_buf,
                            weights.as_ref(),
                            &format!("blk.{global_l}.attn_v.bias"),
                            geom.total_kv,
                            seq_len,
                        )?;
                    }

                    let qn_name = format!("blk.{global_l}.attn_q_norm.weight");
                    let kn_name = format!("blk.{global_l}.attn_k_norm.weight");
                    if weights.contains_tensor(&qn_name) {
                        let w_qn = load_1d_f32(weights.as_ref(), &qn_name, geom.head_dim)?;
                        norm_tmp.resize(geom.head_dim, 0.0_f32);
                        let tmp = &mut norm_tmp[..geom.head_dim];
                        for chunk in q_buf.chunks_exact_mut(geom.head_dim) {
                            tmp.copy_from_slice(chunk);
                            apply_norm_rows(
                                chunk,
                                tmp,
                                &w_qn,
                                geom.head_dim,
                                1,
                                geom.rms_eps,
                                geom.is_gemma,
                            )?;
                        }
                    }
                    if weights.contains_tensor(&kn_name) {
                        let w_kn = load_1d_f32(weights.as_ref(), &kn_name, geom.head_dim)?;
                        norm_tmp.resize(geom.head_dim, 0.0_f32);
                        let tmp = &mut norm_tmp[..geom.head_dim];
                        for chunk in k_buf.chunks_exact_mut(geom.head_dim) {
                            tmp.copy_from_slice(chunk);
                            apply_norm_rows(
                                chunk,
                                tmp,
                                &w_kn,
                                geom.head_dim,
                                1,
                                geom.rms_eps,
                                geom.is_gemma,
                            )?;
                        }
                    }

                    for t in 0..seq_len {
                        let pos = seq_pos + t;
                        if pos > 0 {
                            compute_rope_cos_sin(
                                pos,
                                geom.rope_theta,
                                1.0,
                                Some(&inv_freq),
                                rope_cos,
                                rope_sin,
                            )?;
                            apply_rope_with_cos_sin(
                                &mut q_buf[t * geom.total_q..(t + 1) * geom.total_q],
                                geom.n_heads_q,
                                geom.head_dim,
                                geom.head_dim,
                                rope_type,
                                rope_cos,
                                rope_sin,
                            )?;
                            apply_rope_with_cos_sin(
                                &mut k_buf[t * geom.total_kv..(t + 1) * geom.total_kv],
                                geom.n_heads_kv,
                                geom.head_dim,
                                geom.head_dim,
                                rope_type,
                                rope_cos,
                                rope_sin,
                            )?;
                        }
                    }

                    let l_base = local_l * layer_kv_stride;
                    let k_off = l_base;
                    let v_off = l_base + n_ctx * geom.total_kv;
                    for t in 0..seq_len {
                        let p = seq_pos + t;
                        kv_all[k_off + p * geom.total_kv..k_off + (p + 1) * geom.total_kv]
                            .copy_from_slice(&k_buf[t * geom.total_kv..(t + 1) * geom.total_kv]);
                        kv_all[v_off + p * geom.total_kv..v_off + (p + 1) * geom.total_kv]
                            .copy_from_slice(&v_buf[t * geom.total_kv..(t + 1) * geom.total_kv]);
                    }

                    let k_valid = &kv_all[k_off..k_off + end_pos * geom.total_kv];
                    let v_valid = &kv_all[v_off..v_off + end_pos * geom.total_kv];
                    let mask_cfg = AttentionMaskConfig::causal(seq_pos, attn_scale);
                    gqa_causal_attention_prefill_f32(
                        attn_out,
                        q_buf,
                        k_valid,
                        v_valid,
                        seq_len,
                        geom.n_heads_q,
                        geom.n_heads_kv,
                        geom.head_dim,
                        end_pos,
                        mask_cfg,
                        scores,
                    )?;

                    let wo = weights.tensor(&format!("blk.{global_l}.attn_output.weight"))?;
                    prequant.begin_batch(seq_len, geom.total_q);
                    matmul_prequant_q8_parallel(proj_buf, &wo, attn_out, prequant, seq_len)?;
                    add_bias_if_present(
                        proj_buf,
                        weights.as_ref(),
                        &format!("blk.{global_l}.attn_output.bias"),
                        h,
                        seq_len,
                    )?;
                    let post_attn = format!("blk.{global_l}.post_attention_norm.weight");
                    if weights.contains_tensor(&post_attn) {
                        let w_pa = load_1d_f32(weights.as_ref(), &post_attn, h)?;
                        norm_tmp.resize(proj_buf.len(), 0.0_f32);
                        let tmp = &mut norm_tmp[..proj_buf.len()];
                        tmp.copy_from_slice(proj_buf);
                        apply_norm_rows(
                            proj_buf,
                            tmp,
                            &w_pa,
                            h,
                            seq_len,
                            geom.rms_eps,
                            geom.is_gemma,
                        )?;
                    }
                    for (dst, &p) in hidden.iter_mut().zip(proj_buf.iter()) {
                        *dst += p;
                    }

                    let w_ffn_norm = load_1d_f32(
                        weights.as_ref(),
                        &format!("blk.{global_l}.ffn_norm.weight"),
                        h,
                    )?;
                    apply_norm_rows(
                        norm_buf,
                        &hidden,
                        &w_ffn_norm,
                        h,
                        seq_len,
                        geom.rms_eps,
                        geom.is_gemma,
                    )?;

                    prequant.begin_batch(seq_len, h);
                    let gate_name = format!("blk.{global_l}.ffn_gate.weight");
                    let up_name = format!("blk.{global_l}.ffn_up.weight");
                    if weights.contains_tensor(&gate_name) {
                        let wg = weights.tensor(&gate_name)?;
                        let wu = weights.tensor(&up_name)?;
                        matmul_prequant_q8_parallel(gate_buf, &wg, norm_buf, prequant, seq_len)?;
                        matmul_prequant_q8_parallel(up_buf, &wu, norm_buf, prequant, seq_len)?;
                    } else {
                        let wu = weights.tensor(&up_name)?;
                        let fused_len = seq_len * geom.ffn_dim * 2;
                        fused_tmp.resize(fused_len, 0.0_f32);
                        let fused = &mut fused_tmp[..fused_len];
                        matmul_prequant_q8_parallel(fused, &wu, norm_buf, prequant, seq_len)?;
                        for t in 0..seq_len {
                            let row = &fused[t * geom.ffn_dim * 2..(t + 1) * geom.ffn_dim * 2];
                            gate_buf[t * geom.ffn_dim..(t + 1) * geom.ffn_dim]
                                .copy_from_slice(&row[..geom.ffn_dim]);
                            up_buf[t * geom.ffn_dim..(t + 1) * geom.ffn_dim]
                                .copy_from_slice(&row[geom.ffn_dim..]);
                        }
                    }
                    if geom.is_gemma {
                        gelu_f32(act_buf, gate_buf)?;
                        for (a, &u) in act_buf.iter_mut().zip(up_buf.iter()) {
                            *a *= u;
                        }
                    } else {
                        swiglu_f32(act_buf, gate_buf, up_buf)?;
                    }
                    let wd = weights.tensor(&format!("blk.{global_l}.ffn_down.weight"))?;
                    prequant.begin_batch(seq_len, geom.ffn_dim);
                    matmul_prequant_q8_parallel(proj_buf, &wd, act_buf, prequant, seq_len)?;
                    let post_ffw = format!("blk.{global_l}.post_ffw_norm.weight");
                    if weights.contains_tensor(&post_ffw) {
                        let w_pf = load_1d_f32(weights.as_ref(), &post_ffw, h)?;
                        norm_tmp.resize(proj_buf.len(), 0.0_f32);
                        let tmp = &mut norm_tmp[..proj_buf.len()];
                        tmp.copy_from_slice(proj_buf);
                        apply_norm_rows(
                            proj_buf,
                            tmp,
                            &w_pf,
                            h,
                            seq_len,
                            geom.rms_eps,
                            geom.is_gemma,
                        )?;
                    }
                    for (dst, &p) in hidden.iter_mut().zip(proj_buf.iter()) {
                        *dst += p;
                    }
                }

                if sub_range.end < total_layers {
                    return Ok(StageOutput::Hidden(hidden));
                }

                let last_hidden = &hidden[(seq_len - 1) * h..seq_len * h];
                final_norm.resize(h, 0.0_f32);
                let fn_buf = &mut final_norm[..h];
                let w_out_norm = load_1d_f32(weights.as_ref(), "output_norm.weight", h)?;
                apply_norm_rows(
                    fn_buf,
                    last_hidden,
                    &w_out_norm,
                    h,
                    1,
                    geom.rms_eps,
                    geom.is_gemma,
                )?;

                let out_tensor: TensorView<'_> = if weights.contains_tensor("output.weight") {
                    weights.tensor("output.weight")?
                } else {
                    weights.tensor("token_embd.weight")?
                };
                let mut logits = vec![0.0_f32; geom.vocab_size];
                prequant.begin_batch(1, h);
                matmul_prequant_q8_parallel(&mut logits, &out_tensor, fn_buf, prequant, 1)?;
                Ok(StageOutput::Logits(logits))
            };
            if let Some(p) = pool {
                p.install(run_inner)
            } else {
                run_inner()
            }
        }
    }
}

fn dot_f32_helper(lhs: &[f32], rhs: &[f32]) -> f32 {
    #[cfg(feature = "jero-kernels-rvv")]
    {
        BaselineKernel::new().dot_product_f32(lhs, rhs)
    }
    #[cfg(not(feature = "jero-kernels-rvv"))]
    {
        lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum()
    }
}

fn synthetic_token_features(
    token_seed: u32,
    weights: &dyn ModelWeights,
) -> Result<[f32; 16], K3Error> {
    #[expect(clippy::cast_precision_loss, reason = "token_seed % 17 fits in f32")]
    let base_val = ((token_seed % 17) as f32) * 0.1 + 0.5;
    let hidden = [base_val; 256];
    let mut q_proj = [base_val; 2];
    if weights.contains_tensor("blk.0.attn_q.weight") {
        let q_tensor = weights.tensor("blk.0.attn_q.weight")?;
        if q_tensor.quant() == QuantType::Q4_K_M && q_tensor.num_elements() == 512 {
            #[cfg(feature = "jero-kernels-rvv")]
            {
                BaselineKernel::new().vec_dot_q4_k_m(&mut q_proj, &q_tensor, &hidden)?;
            }
            #[cfg(not(feature = "jero-kernels-rvv"))]
            {
                let _ = &hidden;
                q_proj[0] = base_val;
                q_proj[1] = base_val * 0.5;
            }
        }
    }

    let mut norm_out = [q_proj[0]; 16];
    if weights.contains_tensor("output_norm.weight") {
        let norm_tensor = weights.tensor("output_norm.weight")?;
        if norm_tensor.quant() == QuantType::F32 && norm_tensor.num_elements() == 16 {
            let raw = norm_tensor.as_bytes();
            let mut w_f32 = [1.0_f32; 16];
            for (i, slot) in w_f32.iter_mut().enumerate() {
                let b = &raw[i * 4..(i + 1) * 4];
                let val = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                *slot = if val.is_finite() && val.abs() < 1e4 {
                    val
                } else {
                    1.0
                };
            }
            let norm_in = [q_proj[0].clamp(-10.0, 10.0) + 1.0; 16];
            #[cfg(feature = "jero-kernels-rvv")]
            {
                BaselineKernel::new().rmsnorm(&mut norm_out, &norm_in, &w_f32, 1e-5)?;
            }
            #[cfg(not(feature = "jero-kernels-rvv"))]
            {
                let _ = &w_f32;
                norm_out = norm_in;
            }
        }
    }
    Ok(norm_out)
}

#[cfg(feature = "jero-kernels-rvv")]
fn load_1d_f32(
    weights: &dyn ModelWeights,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, K3Error> {
    let t = weights.tensor(name)?;
    let mut out = vec![0.0_f32; expected_len];
    if t.quant() == QuantType::F32 && t.num_elements() >= expected_len {
        let raw = t.as_bytes();
        for (i, slot) in out.iter_mut().enumerate() {
            let off = i * 4;
            *slot = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        }
        return Ok(out);
    }
    dequantize_token_row(&t, 0, &mut out)?;
    Ok(out)
}

#[cfg(feature = "jero-kernels-rvv")]
fn apply_norm_rows(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    dim: usize,
    rows: usize,
    eps: f32,
    unit_offset: bool,
) -> Result<(), K3Error> {
    for r in 0..rows {
        let src = &input[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        if unit_offset {
            rmsnorm_unit_offset(dst, src, weight, eps)?;
        } else {
            BaselineKernel::new().rmsnorm(dst, src, weight, eps)?;
        }
    }
    Ok(())
}

#[cfg(feature = "jero-kernels-rvv")]
fn add_bias_if_present(
    buf: &mut [f32],
    weights: &dyn ModelWeights,
    name: &str,
    dim: usize,
    rows: usize,
) -> Result<(), K3Error> {
    if !weights.contains_tensor(name) {
        return Ok(());
    }
    let bias = load_1d_f32(weights, name, dim)?;
    for r in 0..rows {
        let row = &mut buf[r * dim..(r + 1) * dim];
        for (dst, &b) in row.iter_mut().zip(&bias) {
            *dst += b;
        }
    }
    Ok(())
}
