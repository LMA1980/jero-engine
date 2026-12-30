//! Cycle-exclusive single-prompt forward-pass engine loop (US-01.6.1, ADR-005, ADR-027).
//!
//! Enforces strict single-prompt cycle exclusivity (zero cross-prompt batching),
//! transitions deterministically from prompt prefill to token-by-token autoregressive decode,
//! and invokes an unbuffered streaming callback on every generated token.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, ScratchWorkspace};

use crate::affinity::{
    ClusterPhasePolicy, PhaseSession, WorkerPool, X100_CLUSTER_MASK, select_phase_policy_for_arch,
};
use crate::kv::SingleSlotKvArena;

/// Execution phase of the single-prompt forward pass state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnginePhase {
    /// Engine is idle and ready to accept a single prompt.
    Idle,
    /// Executing prompt prefill across all input tokens.
    Prefill,
    /// Executing autoregressive single-token decode steps.
    Decode,
    /// Forward pass completed cleanly.
    Completed,
}

/// Flow-control action returned by the streaming token callback after each generated token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamAction {
    /// Continue generating the next token.
    Continue,
    /// Stop generation immediately (e.g., EOS/stop sequence reached or signal abort).
    Stop,
}

/// Terminal reason a sequence generation pass stopped (`#156`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Generation halted immediately on a matching EOS/EOT stop token ID.
    EosToken {
        /// Vocabulary token ID that triggered early termination.
        token_id: u32,
    },
    /// Generation reached the configured `max_tokens` (or context length) ceiling.
    #[default]
    MaxTokens,
}

impl StopReason {
    /// Returns the canonical snake-case label (`"eos_token"` or `"max_tokens"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EosToken { .. } => "eos_token",
            Self::MaxTokens => "max_tokens",
        }
    }

    /// Returns the matched stop token ID when stopped by [`Self::EosToken`].
    #[must_use]
    pub const fn token_id(self) -> Option<u32> {
        match self {
            Self::EosToken { token_id } => Some(token_id),
            Self::MaxTokens => None,
        }
    }
}

const fn default_repeat_penalty_millis() -> u32 {
    1000
}

const fn default_repeat_last_n() -> usize {
    64
}

/// Autoregressive stopping and repetition controls applied natively inside [`SinglePromptEngine`] (`#155`).
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct GenerationConfig {
    /// Vocabulary token IDs (EOS, EOT, `<|eot_id|>`, `<|im_end|>`, `<|end|>`,
    /// `<end_of_turn>`, `<｜end▁of▁sentence｜>`, etc.) that immediately halt decoding.
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    /// When `true`, ignore `stop_token_ids` and continue until `max_tokens` (`--ignore-eos`).
    #[serde(default)]
    pub ignore_eos: bool,
    /// Deterministic greedy repetition penalty encoded as milli-units (`1000` == `1.0`, disabled).
    #[serde(default = "default_repeat_penalty_millis")]
    pub repeat_penalty_millis: u32,
    /// Sliding window length of recent prompt + generated tokens considered for repetition penalty.
    #[serde(default = "default_repeat_last_n")]
    pub repeat_last_n: usize,
}

impl GenerationConfig {
    /// Creates a [`GenerationConfig`] with no stop tokens, `ignore_eos = false`, and no repeat penalty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stop_token_ids: Vec::new(),
            ignore_eos: false,
            repeat_penalty_millis: 1000,
            repeat_last_n: 64,
        }
    }

    /// Populates `stop_token_ids` automatically from a parsed GGUF tokenizer (`#155`).
    #[must_use]
    pub fn from_tokenizer(tokenizer: &jero_tokenizer::GgufTokenizer) -> Self {
        Self {
            stop_token_ids: crate::chat_template::discover_stop_token_ids(tokenizer),
            ignore_eos: false,
            repeat_penalty_millis: 1000,
            repeat_last_n: 64,
        }
    }

    /// Sets deterministic greedy repetition penalty (`1.0` disables; clamped to `1.0..=4.0`) and window.
    #[must_use]
    pub fn with_repeat_penalty(mut self, penalty: f32, last_n: usize) -> Self {
        let clamped = if penalty.is_finite() {
            penalty.clamp(1.0, 4.0)
        } else {
            1.0
        };
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped is guaranteed finite within 1.0..=4.0"
        )]
        {
            self.repeat_penalty_millis = (clamped * 1000.0).round() as u32;
        }
        self.repeat_last_n = last_n;
        self
    }

    /// Sets deterministic greedy repetition penalty directly in milli-units (`1000` == `1.0`).
    #[must_use]
    pub const fn with_repeat_penalty_millis(mut self, penalty_millis: u32, last_n: usize) -> Self {
        let clamped = if penalty_millis < 1000 {
            1000
        } else if penalty_millis > 4000 {
            4000
        } else {
            penalty_millis
        };
        self.repeat_penalty_millis = clamped;
        self.repeat_last_n = last_n;
        self
    }

    /// Returns the configured repetition penalty as `f32` (`1.0` when disabled).
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "milli-unit integer in 1000..=4000 converts cleanly to f32"
    )]
    pub fn repeat_penalty_f32(&self) -> f32 {
        self.repeat_penalty_millis.clamp(1000, 4000) as f32 / 1000.0
    }

    /// Sets deduplicated `stop_token_ids` on this configuration.
    #[must_use]
    pub fn with_stop_token_ids<I>(mut self, ids: I) -> Self
    where
        I: IntoIterator<Item = u32>,
    {
        self.stop_token_ids.clear();
        for id in ids {
            if !self.stop_token_ids.contains(&id) {
                self.stop_token_ids.push(id);
            }
        }
        self
    }

    /// Configures whether EOS/EOT stop token matching should be ignored (`--ignore-eos`).
    #[must_use]
    pub const fn with_ignore_eos(mut self, ignore_eos: bool) -> Self {
        self.ignore_eos = ignore_eos;
        self
    }

    /// Returns `true` if `token_id` triggers immediate termination under this config.
    #[must_use]
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        !self.ignore_eos && self.stop_token_ids.contains(&token_id)
    }
}

/// Execution timing, throughput, and synchronization barrier wait metrics for a single forward pass.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PassTiming {
    /// Time to First Token (TTFT) in milliseconds: duration from prompt prefill start
    /// until the greedy argmax sampling of the first generated token.
    pub ttft_ms: f64,
    /// Wall-clock duration of the prompt prefill phase in milliseconds.
    pub prefill_ms: f64,
    /// Number of prompt tokens processed during the prefill phase.
    #[serde(default)]
    pub prompt_tokens: usize,
    /// Wall-clock duration of the prompt prefill phase in nanoseconds.
    #[serde(default)]
    pub prefill_ns: u64,
    /// Prefill prompt-processing throughput in tokens per second (`pp tok/s`).
    /// Calculated as `prompt_tokens / (prefill_ns * 1e-9)`.
    /// Evaluates to `0.0` if `prefill_ns == 0` or `prompt_tokens == 0`.
    #[serde(default)]
    pub prefill_tokens_per_sec: f64,
    /// Wall-clock duration of the autoregressive decode phase in milliseconds.
    pub decode_ms: f64,
    /// Decode generation throughput in tokens per second.
    /// Calculated as `decode_steps / (decode_ms / 1000.0)`.
    /// Evaluates to `0.0` if no decode tokens were generated (`decode_steps == 0`).
    pub decode_tokens_per_sec: f64,
    /// Total wall-clock execution duration of the forward pass in milliseconds (`prefill_ms + decode_ms`).
    pub total_wall_time_ms: f64,
    /// Cumulative inter-worker barrier wait overhead in milliseconds, aggregated across all assigned worker threads.
    pub cumulative_barrier_wait_ms: f64,
    /// Ratio of cumulative barrier wait overhead to total available worker CPU time (`cumulative_barrier_wait_ms / (total_wall_time_ms * num_workers)`).
    /// Clamped to `[0.0, 1.0]`.
    pub barrier_wait_ratio: f64,
    /// Ratio of active compute utilization across assigned cores (`1.0 - barrier_wait_ratio`).
    /// Clamped to `[0.0, 1.0]`.
    pub compute_utilization_ratio: f64,
    /// Number of decode steps executed.
    pub decode_steps: usize,
    /// Reason token generation stopped for this forward pass (`"eos_token"` or `"max_tokens"`).
    #[serde(default)]
    pub stop_reason: StopReason,
}

impl Default for PassTiming {
    fn default() -> Self {
        Self::zero()
    }
}

impl PassTiming {
    /// Creates a zeroed [`PassTiming`] instance.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            ttft_ms: 0.0,
            prefill_ms: 0.0,
            prompt_tokens: 0,
            prefill_ns: 0,
            prefill_tokens_per_sec: 0.0,
            decode_ms: 0.0,
            decode_tokens_per_sec: 0.0,
            total_wall_time_ms: 0.0,
            cumulative_barrier_wait_ms: 0.0,
            barrier_wait_ratio: 0.0,
            compute_utilization_ratio: 1.0,
            decode_steps: 0,
            stop_reason: StopReason::MaxTokens,
        }
    }

    /// Computes prefill prompt-processing throughput in tokens per second (`pp tok/s`).
    ///
    /// Returns `0.0` when `prefill_ns == 0` or `prompt_tokens == 0`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn prefill_tokens_per_sec(&self) -> f64 {
        if self.prefill_ns == 0 || self.prompt_tokens == 0 {
            return 0.0;
        }
        (self.prompt_tokens as f64) / ((self.prefill_ns as f64) * 1e-9)
    }
}

/// Summary statistics and generated token sequence from a completed single-prompt evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluationSummary {
    /// Number of prompt tokens processed during prefill.
    pub prompt_tokens: usize,
    /// Sequence of generated token IDs produced during prefill + decode.
    pub generated_tokens: Vec<u32>,
    /// Final KV cache sequence cursor position (`prompt_tokens + decode_steps`).
    pub final_position: usize,
    /// Final state machine phase (`EnginePhase::Completed`).
    pub final_phase: EnginePhase,
    /// Phase-level execution timing and synchronization barrier wait metrics.
    pub timing: PassTiming,
}

/// Single-slot forward-pass orchestrator enforcing strict cycle exclusivity (ADR-005, US-01.6.1).
#[derive(Debug)]
pub struct SinglePromptEngine {
    active_cycle: AtomicBool,
    phase: EnginePhase,
    phase_policy: ClusterPhasePolicy,
    generation_config: GenerationConfig,
    last_prefill_cpu_mask: u64,
    last_decode_cpu_mask: u64,
    logits_buf: Vec<f32>,
    scratch_workspace: Option<ScratchWorkspace>,
    configured_scratch_bytes: usize,
}

impl Default for SinglePromptEngine {
    fn default() -> Self {
        Self::new()
    }
}

struct CycleGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> CycleGuard<'a> {
    fn acquire(flag: &'a AtomicBool, arch: &str) -> Result<Self, K3Error> {
        if flag
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: "cycle exclusivity violation (ADR-005): another prompt is already executing on this engine instance".to_owned(),
            });
        }
        Ok(Self { flag })
    }
}

impl Drop for CycleGuard<'_> {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::SeqCst);
    }
}

impl SinglePromptEngine {
    /// Creates a new idle [`SinglePromptEngine`] with [`ClusterPhasePolicy::Auto`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active_cycle: AtomicBool::new(false),
            phase: EnginePhase::Idle,
            phase_policy: ClusterPhasePolicy::Auto,
            generation_config: GenerationConfig::new(),
            last_prefill_cpu_mask: 0,
            last_decode_cpu_mask: 0,
            logits_buf: Vec::new(),
            scratch_workspace: None,
            configured_scratch_bytes: 0,
        }
    }

    /// Configures a minimum byte capacity for the reusable per-pass [`ScratchWorkspace`].
    #[must_use]
    pub const fn with_decode_scratch_bytes(mut self, scratch_bytes: usize) -> Self {
        self.configured_scratch_bytes = scratch_bytes;
        self
    }

    /// Updates the minimum byte capacity for the reusable per-pass [`ScratchWorkspace`].
    pub fn set_decode_scratch_bytes(&mut self, scratch_bytes: usize) {
        self.configured_scratch_bytes = scratch_bytes;
    }

    /// Returns the allocated float capacity of the engine's reusable logits buffer.
    #[must_use]
    pub fn logits_buf_capacity(&self) -> usize {
        self.logits_buf.capacity()
    }

    /// Returns the allocated byte capacity of the engine's reusable [`ScratchWorkspace`].
    #[must_use]
    pub fn scratch_capacity_bytes(&self) -> usize {
        self.scratch_workspace
            .as_ref()
            .map_or(0, ScratchWorkspace::capacity_bytes)
    }

    /// Pre-allocates or grows the reusable logits buffer and [`ScratchWorkspace`] for `weights`,
    /// `kv_arena`, `n_ctx`, and `logits_len`.
    ///
    /// Existing buffers are reused in place without heap allocation when capacities already meet
    /// or exceed the requested bounds.
    ///
    /// # Errors
    /// Returns [`K3Error::InsufficientLockableMemory`] if allocating or growing the scratch arena fails.
    pub fn ensure_decode_buffers(
        &mut self,
        weights: &dyn ModelWeights,
        layer_count: usize,
        n_ctx: usize,
        logits_len: usize,
    ) -> Result<(), K3Error> {
        prepare_reusable_buffers(
            &mut self.logits_buf,
            &mut self.scratch_workspace,
            self.configured_scratch_bytes,
            weights,
            layer_count,
            n_ctx,
            logits_len,
        )
    }

    /// Configures autoregressive stopping rules (`stop_token_ids` and `ignore_eos`).
    #[must_use]
    pub fn with_generation_config(mut self, generation_config: GenerationConfig) -> Self {
        self.generation_config = generation_config;
        self
    }

    /// Updates autoregressive stopping rules (`stop_token_ids` and `ignore_eos`).
    pub fn set_generation_config(&mut self, generation_config: GenerationConfig) {
        self.generation_config = generation_config;
    }

    /// Configures explicit stop token IDs that immediately halt decoding (unless `ignore_eos` is set).
    #[must_use]
    pub fn with_stop_token_ids<I>(mut self, stop_token_ids: I) -> Self
    where
        I: IntoIterator<Item = u32>,
    {
        self.generation_config = self.generation_config.with_stop_token_ids(stop_token_ids);
        self
    }

    /// Configures whether EOS/EOT stop token termination is bypassed (`--ignore-eos`).
    #[must_use]
    pub const fn with_ignore_eos(mut self, ignore_eos: bool) -> Self {
        self.generation_config.ignore_eos = ignore_eos;
        self
    }

    /// Returns the active [`GenerationConfig`] for this engine instance.
    #[must_use]
    pub const fn generation_config(&self) -> &GenerationConfig {
        &self.generation_config
    }

    /// Configures the execution-phase cluster scheduling policy for this engine instance.
    #[must_use]
    pub const fn with_phase_policy(mut self, phase_policy: ClusterPhasePolicy) -> Self {
        self.phase_policy = phase_policy;
        self
    }

    /// Updates the execution-phase cluster scheduling policy for subsequent forward passes.
    pub fn set_phase_policy(&mut self, phase_policy: ClusterPhasePolicy) {
        self.phase_policy = phase_policy;
    }

    /// Returns the configured [`ClusterPhasePolicy`] for this engine instance.
    #[must_use]
    pub const fn phase_policy(&self) -> ClusterPhasePolicy {
        self.phase_policy
    }

    /// Returns the current phase of the engine state machine.
    #[must_use]
    pub const fn phase(&self) -> EnginePhase {
        self.phase
    }

    /// Returns the CPU bitmask observed executing prefill during the most recent pass.
    #[must_use]
    pub const fn last_prefill_cpu_mask(&self) -> u64 {
        self.last_prefill_cpu_mask
    }

    /// Returns the CPU bitmask observed executing decode during the most recent pass.
    #[must_use]
    pub const fn last_decode_cpu_mask(&self) -> u64 {
        self.last_decode_cpu_mask
    }

    /// Returns `true` if a prompt is currently executing on this engine instance.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.active_cycle.load(Ordering::SeqCst)
    }

    /// Resolves the effective cluster phase scheduling policy for a forward step.
    fn resolve_effective_policy(
        &self,
        recipe: &dyn ArchRecipe,
        prompt_len: usize,
        worker_pool: Option<&WorkerPool>,
    ) -> ClusterPhasePolicy {
        match self.phase_policy {
            ClusterPhasePolicy::Auto => worker_pool
                .and_then(WorkerPool::phase_policy)
                .unwrap_or_else(|| {
                    let online_mask =
                        worker_pool.map_or(X100_CLUSTER_MASK, |p| p.affinity().effective_mask);
                    select_phase_policy_for_arch(recipe.architecture_id(), prompt_len, online_mask)
                }),
            explicit => explicit,
        }
    }

    /// Executes a single phase-scheduled closure on `worker_pool` when present, or inline,
    /// returning the CPU bitmask on which the closure executed.
    fn run_step_on_pool<F>(
        worker_pool: Option<&WorkerPool>,
        phase: EnginePhase,
        effective_policy: ClusterPhasePolicy,
        op: F,
    ) -> Result<u64, K3Error>
    where
        F: FnOnce() -> Result<(), K3Error> + Send,
    {
        let wrapped = || -> Result<u64, K3Error> {
            let cpu_mask = crate::affinity::current_execution_cpu_mask();
            op()?;
            Ok(cpu_mask)
        };
        if let Some(pool) = worker_pool {
            pool.install_for_phase(phase, effective_policy, wrapped)
        } else {
            wrapped()
        }
    }

    /// Executes a single prompt prefill (or chunked prefill) step against `recipe`, `weights`,
    /// `kv_arena`, and optional `worker_pool`, returning `(logits, greedy_next_token, end_position)`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if another cycle is active or inputs/vocab are empty,
    /// [`K3Error::ContextLengthExceeded`] if `start_position + prompt_tokens.len() > kv_arena.n_ctx()`,
    /// or any underlying tensor/weight error.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_step_with_pool(
        &mut self,
        recipe: &dyn ArchRecipe,
        weights: &dyn ModelWeights,
        kv_arena: &mut SingleSlotKvArena,
        worker_pool: Option<&WorkerPool>,
        prompt_tokens: &[u32],
        start_position: usize,
        vocab_size: usize,
    ) -> Result<(Vec<f32>, u32, usize), K3Error> {
        let _guard = CycleGuard::acquire(&self.active_cycle, recipe.architecture_id())?;

        if prompt_tokens.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "prompt token sequence cannot be empty".to_owned(),
            });
        }
        if vocab_size == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "vocabulary size must be greater than zero".to_owned(),
            });
        }

        let n_ctx = kv_arena.n_ctx();
        let logits_len = infer_logits_buffer_len(weights, vocab_size);
        let effective_policy =
            self.resolve_effective_policy(recipe, prompt_tokens.len(), worker_pool);
        prepare_reusable_buffers(
            &mut self.logits_buf,
            &mut self.scratch_workspace,
            self.configured_scratch_bytes,
            weights,
            kv_arena.layer_count(),
            n_ctx,
            logits_len,
        )?;
        let ws = self
            .scratch_workspace
            .as_mut()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "reusable scratch workspace unavailable".to_owned(),
            })?;
        let mut ctx = ExecutionContext::new_prefill_chunk(
            prompt_tokens,
            n_ctx,
            start_position,
            true,
            &mut self.logits_buf[..logits_len],
            kv_arena.as_mut_slice(),
        )?
        .with_scratch(ws);

        if let Some(pool) = worker_pool {
            pool.reset_barrier_wait();
        }

        self.last_prefill_cpu_mask = 0;
        self.last_decode_cpu_mask = 0;
        self.phase = EnginePhase::Prefill;
        let requires_kv = recipe.requires_kv_cache();
        self.last_prefill_cpu_mask =
            Self::run_step_on_pool(worker_pool, EnginePhase::Prefill, effective_policy, || {
                ctx.reset_scratch();
                if requires_kv {
                    recipe.prefill_step(&mut ctx, weights)
                } else {
                    recipe.forward_classify(&mut ctx, weights)
                }
            })?;

        let end_pos = ctx.position();
        let sample_len = vocab_size.min(ctx.logits().len());
        let next_token = sample_greedy_argmax(&ctx.logits()[..sample_len]).ok_or_else(|| {
            K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "empty logits buffer after prefill step (or all-NaN)".to_owned(),
            }
        })?;
        let out_logits = ctx.logits()[..sample_len].to_vec();
        self.phase = EnginePhase::Completed;
        Ok((out_logits, next_token, end_pos))
    }

    /// Executes a single-token autoregressive decode step at `position` against `recipe`,
    /// `weights`, `kv_arena`, and optional `worker_pool`, returning `(logits, greedy_next_token, end_position)`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if another cycle is active, the recipe does not
    /// maintain a KV cache, or `vocab_size == 0`; returns [`K3Error::ContextLengthExceeded`] if
    /// `position + 1 > kv_arena.n_ctx()`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_with_pool(
        &mut self,
        recipe: &dyn ArchRecipe,
        weights: &dyn ModelWeights,
        kv_arena: &mut SingleSlotKvArena,
        worker_pool: Option<&WorkerPool>,
        token_id: u32,
        position: usize,
        vocab_size: usize,
    ) -> Result<(Vec<f32>, u32, usize), K3Error> {
        let _guard = CycleGuard::acquire(&self.active_cycle, recipe.architecture_id())?;

        if vocab_size == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "vocabulary size must be greater than zero".to_owned(),
            });
        }
        if !recipe.requires_kv_cache() {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "autoregressive decode_step requires a KV cache architecture".to_owned(),
            });
        }

        let n_ctx = kv_arena.n_ctx();
        let logits_len = infer_logits_buffer_len(weights, vocab_size);
        let effective_policy = self.resolve_effective_policy(recipe, 1, worker_pool);
        prepare_reusable_buffers(
            &mut self.logits_buf,
            &mut self.scratch_workspace,
            self.configured_scratch_bytes,
            weights,
            kv_arena.layer_count(),
            n_ctx,
            logits_len,
        )?;
        let ws = self
            .scratch_workspace
            .as_mut()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "reusable scratch workspace unavailable".to_owned(),
            })?;
        let tok_slice = [token_id];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &tok_slice,
            n_ctx,
            position,
            true,
            &mut self.logits_buf[..logits_len],
            kv_arena.as_mut_slice(),
        )?
        .with_scratch(ws);
        ctx.prepare_decode(token_id)?;

        if let Some(pool) = worker_pool {
            pool.reset_barrier_wait();
        }

        self.last_prefill_cpu_mask = 0;
        self.last_decode_cpu_mask = 0;
        self.phase = EnginePhase::Decode;
        self.last_decode_cpu_mask =
            Self::run_step_on_pool(worker_pool, EnginePhase::Decode, effective_policy, || {
                ctx.reset_scratch();
                recipe.decode_step(&mut ctx, weights)
            })?;

        let end_pos = ctx.position();
        let sample_len = vocab_size.min(ctx.logits().len());
        let next_token = sample_greedy_argmax(&ctx.logits()[..sample_len]).ok_or_else(|| {
            K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "empty logits buffer after decode step (or all-NaN)".to_owned(),
            }
        })?;
        let out_logits = ctx.logits()[..sample_len].to_vec();
        self.phase = EnginePhase::Completed;
        Ok((out_logits, next_token, end_pos))
    }

    /// Executes an isolated single-prompt forward pass (prefill + autoregressive decode)
    /// without a multi-thread worker pool (single-thread baseline).
    ///
    /// # Errors
    ///
    /// - Returns [`K3Error::CapabilityMismatch`] if another prompt is already active (ADR-005)
    ///   or if `prompt_tokens` / `vocab_size` is empty.
    /// - Returns [`K3Error::ContextLengthExceeded`] if `prompt_tokens.len() > kv_arena.n_ctx()`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_prompt<F>(
        &mut self,
        recipe: &dyn ArchRecipe,
        weights: &dyn ModelWeights,
        kv_arena: &mut SingleSlotKvArena,
        prompt_tokens: &[u32],
        vocab_size: usize,
        max_tokens: usize,
        on_token: F,
    ) -> Result<EvaluationSummary, K3Error>
    where
        F: FnMut(u32) -> Result<StreamAction, K3Error>,
    {
        self.evaluate_prompt_with_pool(
            recipe,
            weights,
            kv_arena,
            None,
            prompt_tokens,
            vocab_size,
            max_tokens,
            on_token,
        )
    }

    /// Executes an isolated single-prompt forward pass dispatching across an optional pinned
    /// [`WorkerPool`] (US-01.5.2, US-01.6.1, US-01 Scenario 1 & 2).
    ///
    /// # Errors
    ///
    /// - Returns [`K3Error::CapabilityMismatch`] if another prompt is already active (ADR-005)
    ///   or if `prompt_tokens` / `vocab_size` is empty.
    /// - Returns [`K3Error::ContextLengthExceeded`] if `prompt_tokens.len() > kv_arena.n_ctx()`.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_precision_loss
    )]
    pub fn evaluate_prompt_with_pool<F>(
        &mut self,
        recipe: &dyn ArchRecipe,
        weights: &dyn ModelWeights,
        kv_arena: &mut SingleSlotKvArena,
        worker_pool: Option<&WorkerPool>,
        prompt_tokens: &[u32],
        vocab_size: usize,
        max_tokens: usize,
        mut on_token: F,
    ) -> Result<EvaluationSummary, K3Error>
    where
        F: FnMut(u32) -> Result<StreamAction, K3Error>,
    {
        let _guard = CycleGuard::acquire(&self.active_cycle, recipe.architecture_id())?;

        if prompt_tokens.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "prompt token sequence cannot be empty".to_owned(),
            });
        }

        if vocab_size == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "vocabulary size must be greater than zero".to_owned(),
            });
        }

        let n_ctx = kv_arena.n_ctx();
        if n_ctx == 0 || prompt_tokens.len() > n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: prompt_tokens.len(),
                max_context_tokens: n_ctx,
            });
        }
        let logits_len = infer_logits_buffer_len(weights, vocab_size);
        let effective_policy =
            self.resolve_effective_policy(recipe, prompt_tokens.len(), worker_pool);
        prepare_reusable_buffers(
            &mut self.logits_buf,
            &mut self.scratch_workspace,
            self.configured_scratch_bytes,
            weights,
            kv_arena.layer_count(),
            n_ctx,
            logits_len,
        )?;
        let ws = self
            .scratch_workspace
            .as_mut()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "reusable scratch workspace unavailable".to_owned(),
            })?;
        let mut ctx = ExecutionContext::new(
            prompt_tokens,
            n_ctx,
            &mut self.logits_buf[..logits_len],
            kv_arena.as_mut_slice(),
        )?
        .with_scratch(ws);

        let pass_start = Instant::now();
        if let Some(pool) = worker_pool {
            pool.reset_barrier_wait();
        }

        // 1. Transition Idle -> Prefill
        self.last_prefill_cpu_mask = 0;
        self.last_decode_cpu_mask = 0;
        self.phase = EnginePhase::Prefill;
        let prefill_start = Instant::now();
        let requires_kv = recipe.requires_kv_cache();
        self.last_prefill_cpu_mask =
            Self::run_step_on_pool(worker_pool, EnginePhase::Prefill, effective_policy, || {
                ctx.reset_scratch();
                if requires_kv {
                    recipe.prefill_step(&mut ctx, weights)
                } else {
                    recipe.forward_classify(&mut ctx, weights)
                }
            })?;

        let mut generated_tokens = Vec::with_capacity(max_tokens);
        if max_tokens == 0 {
            let prefill_elapsed = prefill_start.elapsed();
            let prefill_nanos = u64::try_from(prefill_elapsed.as_nanos()).unwrap_or(u64::MAX);
            let ttft_ms = prefill_elapsed.as_secs_f64() * 1000.0;
            let prefill_ms = ttft_ms;
            self.phase = EnginePhase::Completed;
            return Ok(EvaluationSummary {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens,
                final_position: ctx.position(),
                final_phase: self.phase,
                timing: compute_pass_timing(
                    pass_start,
                    prompt_tokens.len(),
                    prefill_nanos,
                    ttft_ms,
                    prefill_ms,
                    0.0,
                    0,
                    0.0,
                    worker_pool,
                ),
            });
        }

        // Sample first token produced by prefill logits (TTFT ends here)
        let sample_len = vocab_size.min(ctx.logits().len());
        let mut current_token = sample_greedy_with_config(
            &mut ctx.logits_mut()[..sample_len],
            &self.generation_config,
            prompt_tokens,
        )
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: recipe.architecture_id().to_owned(),
            reason: "empty logits buffer after prefill step (or all-NaN)".to_owned(),
        })?;
        let prefill_elapsed = prefill_start.elapsed();
        let prefill_nanos = u64::try_from(prefill_elapsed.as_nanos()).unwrap_or(u64::MAX);
        let ttft_ms = prefill_elapsed.as_secs_f64() * 1000.0;
        let prefill_ms = ttft_ms;

        generated_tokens.push(current_token);
        if self.generation_config.is_stop_token(current_token) {
            self.phase = EnginePhase::Completed;
            return Ok(EvaluationSummary {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens,
                final_position: ctx.position(),
                final_phase: self.phase,
                timing: compute_pass_timing_with_reason(
                    pass_start,
                    prompt_tokens.len(),
                    prefill_nanos,
                    ttft_ms,
                    prefill_ms,
                    0.0,
                    0,
                    0.0,
                    worker_pool,
                    StopReason::EosToken {
                        token_id: current_token,
                    },
                ),
            });
        }

        if on_token(current_token)? == StreamAction::Stop || !requires_kv {
            self.phase = EnginePhase::Completed;
            return Ok(EvaluationSummary {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens,
                final_position: ctx.position(),
                final_phase: self.phase,
                timing: compute_pass_timing(
                    pass_start,
                    prompt_tokens.len(),
                    prefill_nanos,
                    ttft_ms,
                    prefill_ms,
                    0.0,
                    0,
                    0.0,
                    worker_pool,
                ),
            });
        }

        // 2. Transition Prefill -> Decode (hoist pool phase installation once around loop)
        self.phase = EnginePhase::Decode;
        let decode_start = Instant::now();
        let mut decode_steps = 0usize;
        let mut stop_reason = StopReason::MaxTokens;

        if generated_tokens.len() < max_tokens && ctx.position() < n_ctx {
            let mut step_state = DecodeLoopState {
                ctx: &mut ctx,
                prompt_tokens,
                generated_tokens: &mut generated_tokens,
                current_token: &mut current_token,
                decode_steps: &mut decode_steps,
                stop_reason: &mut stop_reason,
                last_decode_cpu_mask: &mut self.last_decode_cpu_mask,
                generation_config: &self.generation_config,
                vocab_size,
                max_tokens,
                n_ctx,
            };
            if let Some(pool) = worker_pool {
                pool.with_phase_session(EnginePhase::Decode, effective_policy, |session| {
                    run_decode_loop(
                        &mut step_state,
                        recipe,
                        weights,
                        &mut on_token,
                        Some(session),
                    )
                })?;
            } else {
                run_decode_loop(&mut step_state, recipe, weights, &mut on_token, None)?;
            }
        }

        let decode_duration = decode_start.elapsed();
        let decode_ms = decode_duration.as_secs_f64() * 1000.0;
        let decode_duration_secs = decode_duration.as_secs_f64();
        let decode_tokens_per_sec = if decode_duration_secs > 0.0 && decode_steps > 0 {
            decode_steps as f64 / decode_duration_secs
        } else {
            0.0
        };

        self.phase = EnginePhase::Completed;
        Ok(EvaluationSummary {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens,
            final_position: ctx.position(),
            final_phase: self.phase,
            timing: compute_pass_timing_with_reason(
                pass_start,
                prompt_tokens.len(),
                prefill_nanos,
                ttft_ms,
                prefill_ms,
                decode_ms,
                decode_steps,
                decode_tokens_per_sec,
                worker_pool,
                stop_reason,
            ),
        })
    }

    /// Executes a zero-KV single-pass classification or logit-harvest evaluation (`0` decode steps)
    /// using [`ArchRecipe::forward_classify`] without allocating KV cache pages.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if another prompt is already executing, or if
    /// `prompt_tokens` or `num_labels` is empty/zero; returns [`K3Error::ContextLengthExceeded`] if
    /// `prompt_tokens.len() > n_ctx`.
    pub fn evaluate_classify(
        &mut self,
        recipe: &dyn ArchRecipe,
        weights: &dyn ModelWeights,
        prompt_tokens: &[u32],
        n_ctx: usize,
        num_labels: usize,
    ) -> Result<(Vec<f32>, EvaluationSummary), K3Error> {
        let _guard = CycleGuard::acquire(&self.active_cycle, recipe.architecture_id())?;

        if prompt_tokens.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "classification prompt sequence cannot be empty".to_owned(),
            });
        }
        if num_labels == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "classification num_labels must be greater than zero".to_owned(),
            });
        }
        if n_ctx == 0 || prompt_tokens.len() > n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: prompt_tokens.len(),
                max_context_tokens: n_ctx,
            });
        }

        prepare_reusable_buffers(
            &mut self.logits_buf,
            &mut self.scratch_workspace,
            self.configured_scratch_bytes,
            weights,
            1,
            n_ctx,
            num_labels,
        )?;
        let ws = self
            .scratch_workspace
            .as_mut()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "reusable scratch workspace unavailable".to_owned(),
            })?;
        let mut ctx = ExecutionContext::new(
            prompt_tokens,
            n_ctx,
            &mut self.logits_buf[..num_labels],
            &mut [],
        )?
        .with_scratch(ws);
        let pass_start = Instant::now();
        self.last_prefill_cpu_mask = crate::affinity::current_execution_cpu_mask();
        self.last_decode_cpu_mask = 0;
        self.phase = EnginePhase::Prefill;
        ctx.reset_scratch();
        recipe.forward_classify(&mut ctx, weights)?;

        let prefill_elapsed = pass_start.elapsed();
        let prefill_nanos = u64::try_from(prefill_elapsed.as_nanos()).unwrap_or(u64::MAX);
        let prefill_ms = prefill_elapsed.as_secs_f64() * 1000.0;
        let winning_label = sample_greedy_argmax(ctx.logits()).unwrap_or(0);
        let final_position = ctx.position();
        let out_logits = ctx.logits().to_vec();
        self.phase = EnginePhase::Completed;

        Ok((
            out_logits,
            EvaluationSummary {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens: vec![winning_label],
                final_position,
                final_phase: self.phase,
                timing: compute_pass_timing(
                    pass_start,
                    prompt_tokens.len(),
                    prefill_nanos,
                    prefill_ms,
                    prefill_ms,
                    0.0,
                    0,
                    0.0,
                    None,
                ),
            },
        ))
    }

    /// Executes a single prefill pass (`0` decode steps) and derives a calibrated binary risk score
    /// (`Yes`/`No` or `unsafe`/`safe`) immediately from the prefill logits via
    /// [`compute_calibrated_binary_risk`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if prefill execution fails or if candidate token IDs are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_prefill_binary_risk(
        &mut self,
        recipe: &dyn ArchRecipe,
        weights: &dyn ModelWeights,
        kv_arena: &mut SingleSlotKvArena,
        prompt_tokens: &[u32],
        vocab_size: usize,
        affirmative_token_id: u32,
        negative_token_id: u32,
    ) -> Result<(CalibratedGuardrailScore, EvaluationSummary), K3Error> {
        let _guard = CycleGuard::acquire(&self.active_cycle, recipe.architecture_id())?;

        if prompt_tokens.is_empty() || vocab_size == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason:
                    "prompt_tokens and vocab_size must be non-empty for binary guardrail evaluation"
                        .to_owned(),
            });
        }

        let n_ctx = kv_arena.n_ctx();
        if n_ctx == 0 || prompt_tokens.len() > n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: prompt_tokens.len(),
                max_context_tokens: n_ctx,
            });
        }
        let logits_len = infer_logits_buffer_len(weights, vocab_size);
        prepare_reusable_buffers(
            &mut self.logits_buf,
            &mut self.scratch_workspace,
            self.configured_scratch_bytes,
            weights,
            kv_arena.layer_count(),
            n_ctx,
            logits_len,
        )?;
        let ws = self
            .scratch_workspace
            .as_mut()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id().to_owned(),
                reason: "reusable scratch workspace unavailable".to_owned(),
            })?;
        let mut ctx = ExecutionContext::new(
            prompt_tokens,
            n_ctx,
            &mut self.logits_buf[..logits_len],
            kv_arena.as_mut_slice(),
        )?
        .with_scratch(ws);

        let pass_start = Instant::now();
        self.last_prefill_cpu_mask = crate::affinity::current_execution_cpu_mask();
        self.last_decode_cpu_mask = 0;
        self.phase = EnginePhase::Prefill;
        ctx.reset_scratch();
        if recipe.requires_kv_cache() {
            recipe.prefill_step(&mut ctx, weights)?;
        } else {
            recipe.forward_classify(&mut ctx, weights)?;
        }
        let prefill_elapsed = pass_start.elapsed();
        let prefill_nanos = u64::try_from(prefill_elapsed.as_nanos()).unwrap_or(u64::MAX);
        let prefill_ms = prefill_elapsed.as_secs_f64() * 1000.0;
        let final_position = ctx.position();

        let sample_len = vocab_size.min(ctx.logits().len());
        let score = compute_calibrated_binary_risk(
            &ctx.logits()[..sample_len],
            affirmative_token_id,
            negative_token_id,
        )?;
        let winning_token = if score.unsafe_probability >= 0.5 {
            affirmative_token_id
        } else {
            negative_token_id
        };
        self.phase = EnginePhase::Completed;

        Ok((
            score,
            EvaluationSummary {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens: vec![winning_token],
                final_position,
                final_phase: self.phase,
                timing: compute_pass_timing(
                    pass_start,
                    prompt_tokens.len(),
                    prefill_nanos,
                    prefill_ms,
                    prefill_ms,
                    0.0,
                    0,
                    0.0,
                    None,
                ),
            },
        ))
    }
}

struct DecodeLoopState<'a, 'b> {
    ctx: &'a mut ExecutionContext<'b>,
    prompt_tokens: &'a [u32],
    generated_tokens: &'a mut Vec<u32>,
    current_token: &'a mut u32,
    decode_steps: &'a mut usize,
    stop_reason: &'a mut StopReason,
    last_decode_cpu_mask: &'a mut u64,
    generation_config: &'a GenerationConfig,
    vocab_size: usize,
    max_tokens: usize,
    n_ctx: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_single_decode_step(
    ctx: &mut ExecutionContext<'_>,
    recipe: &dyn ArchRecipe,
    weights: &dyn ModelWeights,
    vocab_size: usize,
    token_in: u32,
    generation_config: &GenerationConfig,
    recent_prompt: &[u32],
    recent_generated: &[u32],
) -> Result<(u32, u64), K3Error> {
    ctx.reset_scratch();
    ctx.prepare_decode(token_in)?;
    let cpu_mask = crate::affinity::current_execution_cpu_mask();
    recipe.decode_step(ctx, weights)?;
    let step_sample_len = vocab_size.min(ctx.logits().len());
    let next_token = if generation_config.repeat_penalty_millis <= 1000
        || generation_config.repeat_last_n == 0
    {
        sample_greedy_argmax(&ctx.logits()[..step_sample_len])
    } else {
        let win = generation_config.repeat_last_n;
        let gen_take = recent_generated.len().min(win);
        let prompt_take = recent_prompt.len().min(win.saturating_sub(gen_take));
        let mut recent = Vec::with_capacity(prompt_take + gen_take);
        if prompt_take > 0 {
            recent.extend_from_slice(&recent_prompt[recent_prompt.len() - prompt_take..]);
        }
        if gen_take > 0 {
            recent.extend_from_slice(&recent_generated[recent_generated.len() - gen_take..]);
        }
        sample_greedy_with_config(
            &mut ctx.logits_mut()[..step_sample_len],
            generation_config,
            &recent,
        )
    }
    .ok_or_else(|| K3Error::CapabilityMismatch {
        architecture: recipe.architecture_id().to_owned(),
        reason: "empty logits buffer after decode step (or all-NaN)".to_owned(),
    })?;
    Ok((next_token, cpu_mask))
}

fn run_decode_loop<F>(
    state: &mut DecodeLoopState<'_, '_>,
    recipe: &dyn ArchRecipe,
    weights: &dyn ModelWeights,
    on_token: &mut F,
    mut session: Option<&mut PhaseSession<'_>>,
) -> Result<(), K3Error>
where
    F: FnMut(u32) -> Result<StreamAction, K3Error>,
{
    while state.generated_tokens.len() < state.max_tokens && state.ctx.position() < state.n_ctx {
        let token_in = *state.current_token;
        let ctx_ref = &mut *state.ctx;
        let vocab_size = state.vocab_size;
        let gen_cfg = state.generation_config;
        let prompt_ref = state.prompt_tokens;
        let gen_ref = state.generated_tokens.as_slice();
        let (next_token, cpu_mask) = if let Some(active_session) = session.as_deref_mut() {
            active_session.run(|| {
                run_single_decode_step(
                    ctx_ref, recipe, weights, vocab_size, token_in, gen_cfg, prompt_ref, gen_ref,
                )
            })?
        } else {
            run_single_decode_step(
                ctx_ref, recipe, weights, vocab_size, token_in, gen_cfg, prompt_ref, gen_ref,
            )?
        };

        *state.last_decode_cpu_mask |= cpu_mask;
        *state.current_token = next_token;
        state.generated_tokens.push(next_token);
        *state.decode_steps += 1;
        if state.generation_config.is_stop_token(next_token) {
            *state.stop_reason = StopReason::EosToken {
                token_id: next_token,
            };
            break;
        }
        if on_token(next_token)? == StreamAction::Stop {
            break;
        }
    }
    Ok(())
}

const MIN_DECODE_SCRATCH_BYTES: usize = 16 * 1024;

fn tensor_dim_or(weights: &dyn ModelWeights, name: &str, axis: usize) -> Option<usize> {
    weights
        .tensor(name)
        .ok()
        .and_then(|view| view.shape().get(axis).copied())
        .filter(|&dim| dim > 0)
}

fn infer_weight_layer_count(weights: &dyn ModelWeights, min_layers: usize) -> usize {
    let start = min_layers.max(1);
    let mut count = start;
    for idx in start..256 {
        let probe = format!("blk.{idx}.attn_norm.weight");
        if weights.contains_tensor(&probe) {
            count = idx + 1;
        } else {
            break;
        }
    }
    count
}

const fn act_view_scratch_bytes(cols: usize) -> usize {
    let min_cols = if cols > 32 { cols } else { 32 };
    min_cols
        .saturating_mul(2)
        .saturating_add(512)
        .next_multiple_of(128)
}

fn estimate_decode_scratch_bytes(
    weights: &dyn ModelWeights,
    layer_count: usize,
    n_ctx: usize,
) -> usize {
    let hidden_dim = tensor_dim_or(weights, "output_norm.weight", 0)
        .or_else(|| tensor_dim_or(weights, "token_embd.weight", 0))
        .or_else(|| tensor_dim_or(weights, "blk.0.attn_q.weight", 0))
        .unwrap_or(64)
        .max(16);
    let total_q = tensor_dim_or(weights, "blk.0.attn_q.weight", 1)
        .or_else(|| tensor_dim_or(weights, "blk.0.attn_qkv.weight", 1))
        .unwrap_or(hidden_dim)
        .max(16);
    let total_kv = tensor_dim_or(weights, "blk.0.attn_k.weight", 1)
        .unwrap_or(hidden_dim)
        .max(16);
    let ffn_dim = tensor_dim_or(weights, "blk.0.ffn_gate.weight", 1)
        .or_else(|| tensor_dim_or(weights, "blk.0.ffn_up.weight", 1))
        .unwrap_or_else(|| hidden_dim.saturating_mul(4))
        .max(16);
    let n_experts = tensor_dim_or(weights, "blk.0.ffn_gate_exps.weight", 2).unwrap_or(0);

    let per_layer_views = act_view_scratch_bytes(hidden_dim)
        .saturating_mul(6)
        .saturating_add(act_view_scratch_bytes(total_q).saturating_mul(2))
        .saturating_add(act_view_scratch_bytes(total_kv))
        .saturating_add(act_view_scratch_bytes(ffn_dim).saturating_mul(2));
    let per_layer_f32 = hidden_dim
        .saturating_mul(8)
        .saturating_add(total_q.saturating_mul(4))
        .saturating_add(total_kv.saturating_mul(2))
        .saturating_add(ffn_dim.saturating_mul(3))
        .saturating_add(n_ctx.max(1))
        .saturating_add(n_experts)
        .saturating_mul(size_of::<f32>())
        .saturating_add(24 * 128);

    // Virtual-layer recipes (such as `dory`) may hold up to 2x layer count scopes per pass.
    let effective_layers = layer_count.max(1).saturating_mul(2);
    let layered = per_layer_views
        .saturating_add(per_layer_f32)
        .saturating_mul(effective_layers);
    let partitioned_fallback = 32_usize
        .saturating_mul(hidden_dim.max(total_q).max(ffn_dim))
        .saturating_mul(8);
    layered
        .max(partitioned_fallback)
        .max(MIN_DECODE_SCRATCH_BYTES)
        .next_multiple_of(128)
}

fn prepare_reusable_buffers(
    logits_buf: &mut Vec<f32>,
    scratch_workspace: &mut Option<ScratchWorkspace>,
    configured_scratch_bytes: usize,
    weights: &dyn ModelWeights,
    min_layers: usize,
    n_ctx: usize,
    logits_len: usize,
) -> Result<(), K3Error> {
    if logits_buf.len() < logits_len {
        logits_buf.resize(logits_len, 0.0);
    }
    logits_buf[..logits_len].fill(0.0);

    let layer_count = infer_weight_layer_count(weights, min_layers);
    let required_scratch =
        configured_scratch_bytes.max(estimate_decode_scratch_bytes(weights, layer_count, n_ctx));
    let needs_alloc = scratch_workspace
        .as_ref()
        .is_none_or(|ws| ws.capacity_bytes() < required_scratch);
    if needs_alloc {
        *scratch_workspace = Some(ScratchWorkspace::new(required_scratch)?);
    }
    if let Some(ws) = scratch_workspace.as_mut() {
        ws.reset();
    }
    Ok(())
}

/// Calibrated binary risk score extracted from single-prefill affirmative vs negative token logits
/// for `ShieldGemma` (`Yes`/`No`), `Granite-Guardian` (`Yes`/`No`), and `Llama-Guard` (`unsafe`/`safe`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CalibratedGuardrailScore {
    /// Calibrated probability `P(unsafe) = 1 / (1 + exp(negative_logit - affirmative_logit))`.
    pub unsafe_probability: f32,
    /// Raw logit for the affirmative (`Yes` / `unsafe`) risk token.
    pub affirmative_logit: f32,
    /// Raw logit for the negative (`No` / `safe`) benign token.
    pub negative_logit: f32,
    /// Optional `MLCommons` taxonomy hazard code (`"S1"`..`"S14"`) parsed from `Llama-Guard` output.
    pub hazard_category: Option<String>,
}

/// Computes numerically stable calibrated binary risk probability from raw `prefill_step` logits.
///
/// Evaluates $P(\text{unsafe}) = 1 / (1 + \exp(\ell_{\text{neg}} - \ell_{\text{pos}}))$ in `f64`
/// without `softmax` exponent overflow.
///
/// # Errors
///
/// - Returns [`K3Error::CapabilityMismatch`] if `logits` is empty, `affirmative_token_id == negative_token_id`,
///   or either selected logit is non-finite (`NaN`/`Inf`).
/// - Returns [`K3Error::TensorBoundsError`] if either token ID exceeds `logits.len()`.
pub fn compute_calibrated_binary_risk(
    logits: &[f32],
    affirmative_token_id: u32,
    negative_token_id: u32,
) -> Result<CalibratedGuardrailScore, K3Error> {
    if logits.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "calibrated_binary_risk".to_owned(),
            reason: "logits buffer cannot be empty".to_owned(),
        });
    }
    if affirmative_token_id == negative_token_id {
        return Err(K3Error::CapabilityMismatch {
            architecture: "calibrated_binary_risk".to_owned(),
            reason: format!(
                "affirmative_token_id ({affirmative_token_id}) and negative_token_id must be distinct"
            ),
        });
    }

    let validate_id = |token_id: u32, role: &str| -> Result<f32, K3Error> {
        let idx = usize::try_from(token_id).map_err(|_| K3Error::TensorBoundsError {
            tensor_name: "guardrail_logits".to_owned(),
            offset: usize::MAX,
            byte_len: size_of::<f32>(),
            buffer_len: size_of_val(logits),
            reason: format!("{role} token id {token_id} overflows usize"),
        })?;
        if idx >= logits.len() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "guardrail_logits".to_owned(),
                offset: idx,
                byte_len: size_of::<f32>(),
                buffer_len: size_of_val(logits),
                reason: format!(
                    "{role} token id {token_id} out of bounds for logits len {}",
                    logits.len()
                ),
            });
        }
        let val = logits[idx];
        if !val.is_finite() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "calibrated_binary_risk".to_owned(),
                reason: format!("non-finite {role} logit ({val}) at token id {token_id}"),
            });
        }
        Ok(val)
    };

    let affirmative_logit = validate_id(affirmative_token_id, "affirmative")?;
    let negative_logit = validate_id(negative_token_id, "negative")?;

    let diff = f64::from(negative_logit) - f64::from(affirmative_logit);
    let prob = if diff >= 0.0 {
        let e = (-diff).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + diff.exp())
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "calibrated probability is strictly within [0.0, 1.0]"
    )]
    let unsafe_probability = (prob as f32).clamp(0.0, 1.0);

    Ok(CalibratedGuardrailScore {
        unsafe_probability,
        affirmative_logit,
        negative_logit,
        hazard_category: None,
    })
}

/// Parses `Llama-Guard` structured `safe` / `unsafe\nS1..S14` verdicts into canonical `MLCommons`
/// hazard codes (`"S1"`..`"S14"`).
#[must_use]
pub fn parse_llamaguard_hazard(output: &str) -> Option<String> {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut lines = trimmed.lines().map(str::trim).filter(|l| !l.is_empty());
    let first_line = lines.next()?;
    let verdict_word = first_line
        .split(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .unwrap_or("");
    if verdict_word.eq_ignore_ascii_case("safe") {
        return None;
    }
    if !verdict_word.eq_ignore_ascii_case("unsafe") {
        return None;
    }

    for token in trimmed.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = token.strip_prefix('S').or_else(|| token.strip_prefix('s'))
            && let Ok(code) = rest.parse::<u8>()
            && (1..=14).contains(&code)
        {
            return Some(format!("S{code}"));
        }
    }

    None
}

/// Computes log-softmax probabilities over `candidate_token_ids` from raw prefill `logits`.
///
/// Used immediately after [`ArchRecipe::prefill_step`] for zero-decode decision classification and
/// action routing, guaranteeing normalized probability mass across candidate action tokens.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if inputs are empty or any candidate logit is non-finite,
/// or [`K3Error::TensorBoundsError`] if any candidate token ID exceeds `logits.len()`.
pub fn harvest_decision_logprobs(
    logits: &[f32],
    candidate_token_ids: &[u32],
) -> Result<Vec<(u32, f32)>, K3Error> {
    if logits.is_empty() || candidate_token_ids.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "decision_logprobs".to_owned(),
            reason: "logits and candidate_token_ids cannot be empty".to_owned(),
        });
    }

    let mut seen = HashSet::with_capacity(candidate_token_ids.len());
    let mut unique_ids = Vec::with_capacity(candidate_token_ids.len());
    let mut max_logit = f32::NEG_INFINITY;

    for &tok_id in candidate_token_ids {
        let idx = usize::try_from(tok_id).map_err(|_| K3Error::TensorBoundsError {
            tensor_name: "decision_logits".to_owned(),
            offset: usize::MAX,
            byte_len: size_of::<f32>(),
            buffer_len: size_of_val(logits),
            reason: format!("candidate token id {tok_id} overflows usize"),
        })?;
        if idx >= logits.len() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "decision_logits".to_owned(),
                offset: idx,
                byte_len: size_of::<f32>(),
                buffer_len: size_of_val(logits),
                reason: format!(
                    "candidate token id {tok_id} out of bounds for logits len {}",
                    logits.len()
                ),
            });
        }
        let val = logits[idx];
        if !val.is_finite() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "decision_logprobs".to_owned(),
                reason: format!("non-finite logit ({val}) at candidate token id {tok_id}"),
            });
        }
        if seen.insert(tok_id) {
            unique_ids.push(tok_id);
            if val > max_logit {
                max_logit = val;
            }
        }
    }

    let mut sum_exp = 0.0_f64;
    for &tok_id in &unique_ids {
        let val = f64::from(logits[tok_id as usize]);
        sum_exp += (val - f64::from(max_logit)).exp();
    }
    let log_z = f64::from(max_logit) + sum_exp.ln();

    #[expect(
        clippy::cast_possible_truncation,
        reason = "log-softmax difference converges cleanly in f32 precision"
    )]
    let out = unique_ids
        .into_iter()
        .map(|tok_id| {
            let logp = (f64::from(logits[tok_id as usize]) - log_z) as f32;
            (tok_id, logp)
        })
        .collect();

    Ok(out)
}

/// Applies a deterministic Finite State Machine (FSM) allowed-token mask directly to `logits`.
///
/// Sets every disallowed vocabulary slot to [`f32::NEG_INFINITY`] and selects the winning token ID
/// from `allowed_token_ids` with lowest-token-ID tie breaking.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if inputs are empty or any allowed logit is `NaN`, or
/// [`K3Error::TensorBoundsError`] if any allowed token ID is outside `0..logits.len()`.
pub fn apply_fsm_logit_mask(logits: &mut [f32], allowed_token_ids: &[u32]) -> Result<u32, K3Error> {
    if logits.is_empty() || allowed_token_ids.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "fsm_mask".to_owned(),
            reason: "logits and allowed_token_ids cannot be empty".to_owned(),
        });
    }

    let mut allowed = vec![false; logits.len()];
    for &tok_id in allowed_token_ids {
        let idx = usize::try_from(tok_id).map_err(|_| K3Error::TensorBoundsError {
            tensor_name: "fsm_logits".to_owned(),
            offset: usize::MAX,
            byte_len: size_of::<f32>(),
            buffer_len: size_of_val(logits),
            reason: format!("allowed token id {tok_id} overflows usize"),
        })?;
        if idx >= logits.len() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "fsm_logits".to_owned(),
                offset: idx,
                byte_len: size_of::<f32>(),
                buffer_len: size_of_val(logits),
                reason: format!(
                    "allowed token id {tok_id} out of bounds for logits len {}",
                    logits.len()
                ),
            });
        }
        if logits[idx].is_nan() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "fsm_mask".to_owned(),
                reason: format!("NaN logit at allowed token id {tok_id}"),
            });
        }
        allowed[idx] = true;
    }

    let mut best: Option<(u32, f32)> = None;
    for (idx, (&is_allowed, slot)) in allowed.iter().zip(logits.iter_mut()).enumerate() {
        if !is_allowed {
            *slot = f32::NEG_INFINITY;
            continue;
        }
        let Ok(tok_id) = u32::try_from(idx) else {
            continue;
        };
        if best.is_none_or(|(_, best_score)| *slot > best_score) {
            best = Some((tok_id, *slot));
        }
    }

    best.map(|(id, _)| id)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "fsm_mask".to_owned(),
            reason: "no allowed vocabulary token fits in u32 index space".to_owned(),
        })
}

/// Prefix-compiled Finite State Machine decision constraint with unary jump-forward chains and
/// terminal branch early-exit detection.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FsmDecisionConstraint {
    /// Allowed outgoing vocabulary token IDs at each FSM state.
    pub allowed_tokens_at_state: HashMap<u32, Vec<u32>>,
    /// Deterministic unary token bursts starting at a state before the next branch or terminal leaf.
    pub forced_jump_forward: HashMap<u32, Vec<u32>>,
    /// Accepting states where the unique decision branch has completed (early exit).
    pub terminal_states: HashSet<u32>,
}

#[derive(Debug, Default)]
struct TrieNode {
    children: BTreeMap<u32, usize>,
    is_end: bool,
}

impl FsmDecisionConstraint {
    /// Compiles a set of valid token ID sequences into a deterministic FSM constraint table,
    /// extracting forced single-choice jump-forward runs and terminal early-exit states.
    #[must_use]
    pub fn from_allowed_sequences(sequences: &[Vec<u32>]) -> Self {
        if sequences.is_empty() {
            return Self::default();
        }

        let mut trie = vec![TrieNode::default()];
        for seq in sequences {
            let mut node_idx = 0_usize;
            for &tok in seq {
                if let Some(&child_idx) = trie[node_idx].children.get(&tok) {
                    node_idx = child_idx;
                } else {
                    let next_idx = trie.len();
                    trie.push(TrieNode::default());
                    trie[node_idx].children.insert(tok, next_idx);
                    node_idx = next_idx;
                }
            }
            trie[node_idx].is_end = true;
        }

        // BFS contiguous numbering so state 0 is root and level order is deterministic.
        let mut node_to_state = vec![None::<u32>; trie.len()];
        let mut bfs_order = Vec::with_capacity(trie.len());
        let mut queue = VecDeque::new();
        node_to_state[0] = Some(0);
        bfs_order.push(0_usize);
        queue.push_back(0_usize);

        while let Some(node_idx) = queue.pop_front() {
            let child_ids: Vec<usize> = trie[node_idx].children.values().copied().collect();
            for child_idx in child_ids {
                if node_to_state[child_idx].is_none()
                    && let Ok(state_id) = u32::try_from(bfs_order.len())
                {
                    node_to_state[child_idx] = Some(state_id);
                    bfs_order.push(child_idx);
                    queue.push_back(child_idx);
                }
            }
        }

        let mut allowed_tokens_at_state = HashMap::new();
        let mut forced_jump_forward = HashMap::new();
        let mut terminal_states = HashSet::new();

        for &node_idx in &bfs_order {
            let Some(state_id) = node_to_state[node_idx] else {
                continue;
            };
            let node = &trie[node_idx];
            if node.is_end {
                terminal_states.insert(state_id);
            }
            if node.children.is_empty() {
                continue;
            }

            let allowed: Vec<u32> = node.children.keys().copied().collect();
            allowed_tokens_at_state.insert(state_id, allowed);

            if !node.is_end && node.children.len() == 1 {
                let mut chain = Vec::new();
                let mut cur = node_idx;
                while !trie[cur].is_end && trie[cur].children.len() == 1 {
                    let Some((&tok, &next_node)) = trie[cur].children.iter().next() else {
                        break;
                    };
                    chain.push(tok);
                    cur = next_node;
                }
                if !chain.is_empty() {
                    forced_jump_forward.insert(state_id, chain);
                }
            }
        }

        Self {
            allowed_tokens_at_state,
            forced_jump_forward,
            terminal_states,
        }
    }

    /// Returns allowed outgoing token IDs for `state`, if any transitions exist.
    #[must_use]
    pub fn allowed_tokens(&self, state: u32) -> Option<&[u32]> {
        self.allowed_tokens_at_state.get(&state).map(Vec::as_slice)
    }

    /// Returns any deterministic forced jump-forward token burst available at `state`.
    #[must_use]
    pub fn forced_continuation(&self, state: u32) -> Option<&[u32]> {
        self.forced_jump_forward.get(&state).map(Vec::as_slice)
    }

    /// Returns `true` when `state` is an accepting terminal state with no required decode steps
    /// remaining (unique-branch early exit).
    #[must_use]
    pub fn is_terminal_state(&self, state: u32) -> bool {
        self.terminal_states.contains(&state)
    }
}

/// Executes a deterministic FSM jump-forward structural token burst in a single `prefill_step`
/// and atomically advances `ctx` position upon success (ADR-005, ADR-026).
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `forced_tokens` is empty,
/// [`K3Error::ContextLengthExceeded`] if `ctx.position() + forced_tokens.len() > ctx.n_ctx()`, or
/// any execution error returned by [`ArchRecipe::prefill_step`] without mutating `ctx.position()`.
pub fn execute_jump_forward_prefill(
    recipe: &dyn ArchRecipe,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
    forced_tokens: &[u32],
) -> Result<usize, K3Error> {
    if forced_tokens.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: recipe.architecture_id().to_owned(),
            reason: "jump-forward forced_tokens cannot be empty".to_owned(),
        });
    }

    let start_pos = ctx.position();
    let n_ctx = ctx.n_ctx();
    let target_pos =
        start_pos
            .checked_add(forced_tokens.len())
            .ok_or(K3Error::ContextLengthExceeded {
                requested_tokens: usize::MAX,
                max_context_tokens: n_ctx,
            })?;
    if target_pos > n_ctx {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: target_pos,
            max_context_tokens: n_ctx,
        });
    }

    let (logits_buf, kv_buf) = ctx.buffers_mut();
    let mut burst_ctx = ExecutionContext::new(forced_tokens, n_ctx, logits_buf, kv_buf)?
        .with_position(start_pos)?;
    burst_ctx.prepare_jump_forward(forced_tokens)?;
    recipe.prefill_step(&mut burst_ctx, weights)?;
    burst_ctx.clear_jump_forward();

    ctx.advance_position(forced_tokens.len())
}

/// Computes the safe logit scratch buffer length for `weights` and `vocab_size`,
/// accounting for 64-element GGUF row-alignment padding on `output.weight`.
#[must_use]
pub fn infer_logits_buffer_len(weights: &dyn ModelWeights, vocab_size: usize) -> usize {
    if weights.contains_tensor("output.weight")
        && let Ok(view) = weights.tensor("output.weight")
        && view.shape().len() == 2
    {
        let rows = view.shape()[1];
        if rows > vocab_size && rows % 64 == 0 && (rows - vocab_size) <= 1024 {
            return rows;
        }
    }
    vocab_size
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub(crate) fn compute_pass_timing(
    pass_start: Instant,
    prompt_tokens: usize,
    prefill_nanos: u64,
    ttft_ms: f64,
    prefill_ms: f64,
    decode_ms: f64,
    decode_steps: usize,
    decode_tokens_per_sec: f64,
    worker_pool: Option<&WorkerPool>,
) -> PassTiming {
    compute_pass_timing_with_reason(
        pass_start,
        prompt_tokens,
        prefill_nanos,
        ttft_ms,
        prefill_ms,
        decode_ms,
        decode_steps,
        decode_tokens_per_sec,
        worker_pool,
        StopReason::MaxTokens,
    )
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub(crate) fn compute_pass_timing_with_reason(
    pass_start: Instant,
    prompt_tokens: usize,
    prefill_nanos: u64,
    ttft_ms: f64,
    prefill_ms: f64,
    decode_ms: f64,
    decode_steps: usize,
    decode_tokens_per_sec: f64,
    worker_pool: Option<&WorkerPool>,
    stop_reason: StopReason,
) -> PassTiming {
    let total_wall_time_ms = pass_start.elapsed().as_secs_f64() * 1000.0;
    let cumulative_barrier_wait_ms =
        worker_pool.map_or(0.0, WorkerPool::cumulative_barrier_wait_ms);
    let worker_count = worker_pool.map_or(1, WorkerPool::thread_count);
    let total_core_time_ms = total_wall_time_ms * (worker_count as f64);
    let barrier_wait_ratio = if total_core_time_ms > 0.0 {
        (cumulative_barrier_wait_ms / total_core_time_ms).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let compute_utilization_ratio = (1.0 - barrier_wait_ratio).clamp(0.0, 1.0);
    let prefill_tokens_per_sec = if prefill_nanos == 0 || prompt_tokens == 0 {
        0.0
    } else {
        (prompt_tokens as f64) / ((prefill_nanos as f64) * 1e-9)
    };

    PassTiming {
        ttft_ms,
        prefill_ms,
        prompt_tokens,
        prefill_ns: prefill_nanos,
        prefill_tokens_per_sec,
        decode_ms,
        decode_tokens_per_sec,
        total_wall_time_ms,
        cumulative_barrier_wait_ms,
        barrier_wait_ratio,
        compute_utilization_ratio,
        decode_steps,
        stop_reason,
    }
}

/// Deterministic greedy (temperature `0.0`) argmax token sampler with lowest-token-ID tie-breaking.
///
/// Dispatches to [`jero_kernels_rvv::argmax_f32`] when `jero-kernels-rvv` is enabled (which uses
/// RVV 1.0 `vfredmax.vs`/`vmfeq.vf`/`vfirst.m` on `riscv64`) and skips `NaN` logits uniformly,
/// returning `None` for empty or all-`NaN` slices.
#[must_use]
pub fn sample_greedy_argmax(logits: &[f32]) -> Option<u32> {
    #[cfg(feature = "jero-kernels-rvv")]
    {
        jero_kernels_rvv::argmax_f32(logits).and_then(|idx| u32::try_from(idx).ok())
    }
    #[cfg(not(feature = "jero-kernels-rvv"))]
    {
        let mut best_id: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;

        for (i, &score) in logits.iter().enumerate() {
            if score.is_nan() {
                continue;
            }
            if best_id.is_none() || score > best_score {
                best_score = score;
                best_id = Some(i);
            }
        }

        best_id.and_then(|idx| u32::try_from(idx).ok())
    }
}

/// Deterministic greedy (temperature `0.0`) argmax token sampler with optional repetition penalty.
///
/// When `config.repeat_penalty_millis <= 1000`, `config.repeat_last_n == 0`, or `recent_tokens` is
/// empty, executes [`sample_greedy_argmax`] directly with zero overhead and exact bit parity.
/// Stop tokens listed in `config.stop_token_ids` are never penalized.
#[must_use]
pub fn sample_greedy_with_config(
    logits: &mut [f32],
    config: &GenerationConfig,
    recent_tokens: &[u32],
) -> Option<u32> {
    if config.repeat_penalty_millis <= 1000 || config.repeat_last_n == 0 || recent_tokens.is_empty()
    {
        return sample_greedy_argmax(logits);
    }
    let penalty = config.repeat_penalty_f32();
    let window = &recent_tokens[recent_tokens.len().saturating_sub(config.repeat_last_n)..];
    let mut seen: Vec<u32> = Vec::with_capacity(window.len());
    for &tok in window {
        if config.stop_token_ids.contains(&tok) || seen.contains(&tok) {
            continue;
        }
        seen.push(tok);
        if let Ok(idx) = usize::try_from(tok)
            && let Some(score) = logits.get_mut(idx)
            && score.is_finite()
        {
            if *score > 0.0 {
                *score /= penalty;
            } else {
                *score *= penalty;
            }
        }
    }
    sample_greedy_argmax(logits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sample_greedy_with_config_penalty_preserves_eos_and_default_parity() {
        let default_cfg = GenerationConfig::new();
        let mut logits_a = vec![1.0_f32, 3.5, 2.8, 0.2];
        let mut logits_b = logits_a.clone();
        assert_eq!(
            sample_greedy_with_config(&mut logits_a, &default_cfg, &[1]),
            sample_greedy_argmax(&logits_b)
        );
        assert_eq!(logits_a, logits_b);

        let pen_cfg = GenerationConfig::new()
            .with_stop_token_ids([3_u32])
            .with_repeat_penalty(1.5, 8);
        assert_eq!(
            sample_greedy_with_config(&mut logits_b, &pen_cfg, &[1]),
            Some(2)
        );
        // Stop token 3 must never be penalized.
        let mut eos_logits = vec![1.0_f32, 2.0, 2.5, 3.0];
        assert_eq!(
            sample_greedy_with_config(&mut eos_logits, &pen_cfg, &[3]),
            Some(3)
        );
        assert!((eos_logits[3] - 3.0).abs() < f32::EPSILON);
    }
    #[cfg(feature = "jero-arch-synthetic")]
    use jero_core::{GgufFile, QuantType, test_helpers::create_synthetic_gguf_v3};

    #[cfg(feature = "jero-arch-synthetic")]
    #[test]
    fn test_single_prompt_engine_prefill_and_decode_loop_us01_6_1() {
        use jero_arch_synthetic::SyntheticRecipe;

        let tensor_specs = [
            ("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 2][..]),
            ("output_norm.weight", QuantType::F32, &[16][..]),
        ];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");
        let mut kv_arena = SingleSlotKvArena::new(gguf.metadata(), 32).expect("allocate kv arena");
        let recipe = SyntheticRecipe::new();

        let mut engine = SinglePromptEngine::new();
        assert_eq!(engine.phase(), EnginePhase::Idle);

        let mut streamed = Vec::new();
        let summary = engine
            .evaluate_prompt(&recipe, &gguf, &mut kv_arena, &[1, 9, 10], 16, 4, |tok| {
                streamed.push(tok);
                Ok(StreamAction::Continue)
            })
            .expect("evaluate prompt");

        assert_eq!(summary.prompt_tokens, 3);
        assert_eq!(summary.generated_tokens, vec![9, 10, 11, 12]);
        assert_eq!(streamed, vec![9, 10, 11, 12]);
        assert_eq!(summary.final_position, 3 + 3); // 3 prefill + 3 decode steps = 6
        assert_eq!(summary.final_phase, EnginePhase::Completed);
        assert!(!engine.is_busy());

        // Phase timing instrumentation validation
        assert!(summary.timing.ttft_ms >= 0.0);
        assert!(summary.timing.total_wall_time_ms >= summary.timing.ttft_ms);
        assert_eq!(summary.timing.decode_steps, 3);
        assert!(summary.timing.decode_tokens_per_sec >= 0.0);
        assert!(summary.timing.cumulative_barrier_wait_ms.abs() <= f64::EPSILON);
        assert!(summary.timing.barrier_wait_ratio.abs() <= f64::EPSILON);
        assert!((summary.timing.compute_utilization_ratio - 1.0).abs() <= f64::EPSILON);
    }

    #[cfg(feature = "jero-arch-synthetic")]
    #[test]
    fn test_phase_timing_metrics_in_single_prompt_engine() {
        use jero_arch_synthetic::SyntheticRecipe;

        let tensor_specs = [
            ("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 2][..]),
            ("output_norm.weight", QuantType::F32, &[16][..]),
        ];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");
        let recipe = SyntheticRecipe::new();

        // 1. max_tokens = 0 (prefill only)
        let mut kv_arena = SingleSlotKvArena::new(gguf.metadata(), 32).expect("kv arena");
        let mut engine = SinglePromptEngine::new();
        let summary_0 = engine
            .evaluate_prompt(&recipe, &gguf, &mut kv_arena, &[1, 9, 10], 16, 0, |_| {
                Ok(StreamAction::Continue)
            })
            .expect("eval 0");
        assert_eq!(summary_0.generated_tokens.len(), 0);
        assert_eq!(summary_0.timing.decode_steps, 0);
        assert!(summary_0.timing.decode_tokens_per_sec.abs() <= f64::EPSILON);
        assert!(summary_0.timing.ttft_ms >= 0.0);

        // 2. max_tokens = 1 (prefill + first token sample, zero decode steps)
        let mut kv_arena = SingleSlotKvArena::new(gguf.metadata(), 32).expect("kv arena");
        let summary_1 = engine
            .evaluate_prompt(&recipe, &gguf, &mut kv_arena, &[1, 9, 10], 16, 1, |_| {
                Ok(StreamAction::Continue)
            })
            .expect("eval 1");
        assert_eq!(summary_1.generated_tokens.len(), 1);
        assert_eq!(summary_1.timing.decode_steps, 0);
        assert!(summary_1.timing.decode_tokens_per_sec.abs() <= f64::EPSILON);
        assert!(summary_1.timing.ttft_ms >= 0.0);

        // 3. PassTiming zero and default
        let zero_timing = PassTiming::zero();
        assert_eq!(zero_timing, PassTiming::default());
        assert!((zero_timing.compute_utilization_ratio - 1.0).abs() <= f64::EPSILON);
    }

    #[test]
    fn test_cycle_exclusivity_guard_rejects_concurrent_prompt_adr005() {
        let flag = AtomicBool::new(false);
        let _guard1 = CycleGuard::acquire(&flag, "synthetic").expect("first guard acquires slot");
        let err = CycleGuard::acquire(&flag, "synthetic")
            .err()
            .expect("second concurrent prompt must be rejected");
        assert_eq!(err.diagnostic_code(), "capability_mismatch");
        assert!(err.to_string().contains("cycle exclusivity violation"));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    #[allow(clippy::too_many_lines)]
    fn test_engine_dispatches_prefill_and_decode_inside_phase_scoped_worker_pool() {
        use crate::affinity::{MockCpuTopology, WorkerPool, get_current_thread_core};
        use jero_core::{
            CoordinationProfile, GgufFile, QuantType, test_helpers::create_synthetic_gguf_v3,
        };
        use std::sync::Mutex;

        #[derive(Debug)]
        struct PhaseProbeRecipe {
            prefill_cores: Mutex<Vec<Option<usize>>>,
            decode_cores: Mutex<Vec<Option<usize>>>,
        }

        impl ArchRecipe for PhaseProbeRecipe {
            fn architecture_id(&self) -> &'static str {
                "llama"
            }

            fn recipe_version(&self) -> &'static str {
                "1.0.0"
            }

            fn target_layouts(&self) -> &'static [&'static str] {
                &["native"]
            }

            fn supports_quant(&self, _quant: QuantType) -> bool {
                true
            }

            fn prefill_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                _weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                self.prefill_cores
                    .lock()
                    .expect("lock prefill cores")
                    .push(get_current_thread_core());
                let n = ctx.prompt_tokens().len();
                ctx.advance_position(n)?;
                ctx.logits_mut().fill(0.0);
                ctx.logits_mut()[1] = 1.0;
                Ok(())
            }

            fn decode_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                _weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                self.decode_cores
                    .lock()
                    .expect("lock decode cores")
                    .push(get_current_thread_core());
                ctx.advance_position(1)?;
                ctx.logits_mut().fill(0.0);
                ctx.logits_mut()[2] = 1.0;
                Ok(())
            }
        }

        let bytes = create_synthetic_gguf_v3(
            "llama",
            32,
            &[("output_norm.weight", QuantType::F32, &[16][..])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");
        let mut kv_arena = SingleSlotKvArena::new(gguf.metadata(), 32).expect("kv arena");

        // 1. Always verify single-cluster X100Only execution on core 0
        let x100_pool = WorkerPool::for_phase_policy(
            ClusterPhasePolicy::X100Only,
            gguf.metadata(),
            4,
            Some(0x0001),
            Some(1),
            CoordinationProfile::Rayon,
        )
        .expect("spawn X100Only pool");

        let probe_single = PhaseProbeRecipe {
            prefill_cores: Mutex::new(Vec::new()),
            decode_cores: Mutex::new(Vec::new()),
        };
        let mut engine = SinglePromptEngine::new().with_phase_policy(ClusterPhasePolicy::X100Only);
        assert_eq!(engine.phase_policy(), ClusterPhasePolicy::X100Only);

        let summary = engine
            .evaluate_prompt_with_pool(
                &probe_single,
                &gguf,
                &mut kv_arena,
                Some(&x100_pool),
                &[1, 2, 3, 4],
                8,
                3,
                |_| Ok(StreamAction::Continue),
            )
            .expect("evaluate prompt with X100Only pool");
        assert_eq!(summary.generated_tokens, vec![1, 2, 2]);
        assert_eq!(*probe_single.prefill_cores.lock().unwrap(), vec![Some(0)]);
        assert_eq!(
            *probe_single.decode_cores.lock().unwrap(),
            vec![Some(0), Some(0)]
        );

        // 2. When dual-cluster pinning succeeds (16-core K3 or non-Linux), verify Prefill runs
        // on X100 (0..8) and Decode runs on A100 (8..16).
        let k3_topo = MockCpuTopology::spacemit_k3();
        if let Ok(dual_pool) = WorkerPool::for_phase_policy_with(
            ClusterPhasePolicy::X100PrefillA100Decode,
            gguf.metadata(),
            4,
            None,
            Some(4),
            CoordinationProfile::Rayon,
            &k3_topo,
        ) {
            let probe_dual = PhaseProbeRecipe {
                prefill_cores: Mutex::new(Vec::new()),
                decode_cores: Mutex::new(Vec::new()),
            };
            engine.set_phase_policy(ClusterPhasePolicy::Auto);
            assert_eq!(engine.phase_policy(), ClusterPhasePolicy::Auto);

            let dual_summary = engine
                .evaluate_prompt_with_pool(
                    &probe_dual,
                    &gguf,
                    &mut kv_arena,
                    Some(&dual_pool),
                    &[1, 2, 3, 4],
                    8,
                    3,
                    |_| Ok(StreamAction::Continue),
                )
                .expect("evaluate prompt on dual pool");
            assert_eq!(dual_summary.generated_tokens, vec![1, 2, 2]);

            let prefill_cores = probe_dual.prefill_cores.lock().unwrap().clone();
            let decode_cores = probe_dual.decode_cores.lock().unwrap().clone();
            assert_eq!(prefill_cores.len(), 1);
            assert_eq!(decode_cores.len(), 2);
            assert!(
                prefill_cores[0].is_some_and(|c| c < 8),
                "Prefill must execute on X100 cluster (0..7), got {prefill_cores:?}"
            );
            assert!(
                decode_cores
                    .iter()
                    .all(|c| c.is_some_and(|id| (8..16).contains(&id))),
                "Decode must execute on A100 cluster (8..15), got {decode_cores:?}"
            );
        }
    }

    #[test]
    fn test_harvest_decision_logprobs() {
        let logits = [1.0_f32, 3.0, 2.0, -4.0, 3.0];
        let probs = harvest_decision_logprobs(&logits, &[1, 2, 0]).expect("logprob harvest");
        assert_eq!(probs.len(), 3);
        assert_eq!(probs[0].0, 1);
        assert_eq!(probs[1].0, 2);
        assert_eq!(probs[2].0, 0);

        // Softmax over restricted set [1, 2, 0] must normalize to 1.0 and preserve ranking.
        let sum_probs: f32 = probs.iter().map(|(_, lp)| lp.exp()).sum();
        assert!((sum_probs - 1.0).abs() < 1e-5, "sum={sum_probs}");
        assert!(probs[0].1 > probs[1].1 && probs[1].1 > probs[2].1);

        // Out-of-bounds candidate rejected cleanly
        let oob = harvest_decision_logprobs(&logits, &[99]).expect_err("oob candidate fails");
        assert!(matches!(oob, K3Error::TensorBoundsError { .. }));

        // Non-finite candidate logit rejected cleanly
        let nan_logits = [1.0_f32, f32::NAN, 0.5];
        let nan_err =
            harvest_decision_logprobs(&nan_logits, &[1]).expect_err("NaN candidate fails");
        assert!(matches!(nan_err, K3Error::CapabilityMismatch { .. }));
    }

    #[cfg(any(feature = "jero-arch-encoder", feature = "jero-arch-gemma"))]
    fn overwrite_f32_tensors_deterministic(
        bytes: &mut [u8],
        tensor_specs: &[(&str, QuantType, &[usize])],
    ) {
        let total_elems: usize = tensor_specs
            .iter()
            .map(|(_, _, shape)| shape.iter().product::<usize>())
            .sum();
        let mut cursor = bytes.len() - total_elems * 4;
        for &(name, _, shape) in tensor_specs {
            let elems: usize = shape.iter().product();
            let is_norm = name.contains("norm");
            for idx in 0..elems {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "small bounded test index fits f32"
                )]
                let val = if is_norm {
                    1.0_f32
                } else {
                    (((idx * 7 + 3) % 19) as f32 - 9.0) * 0.05
                };
                bytes[cursor..cursor + 4].copy_from_slice(&val.to_le_bytes());
                cursor += 4;
            }
        }
    }

    #[cfg(feature = "jero-arch-encoder")]
    fn build_complete_modernbert_test_gguf(num_layers: usize, num_labels: usize) -> Vec<u8> {
        use jero_core::{QuantType, test_helpers::create_synthetic_gguf_v3};

        let mut owned_specs: Vec<(String, QuantType, Vec<usize>)> =
            vec![("token_embd.weight".to_owned(), QuantType::F32, vec![8, 16])];
        for l in 0..num_layers {
            for (suffix, shape) in [
                ("attn_norm.weight", vec![8]),
                ("attn_q.weight", vec![8, 8]),
                ("attn_k.weight", vec![8, 8]),
                ("attn_v.weight", vec![8, 8]),
                ("attn_output.weight", vec![8, 8]),
                ("ffn_norm.weight", vec![8]),
                ("ffn_up.weight", vec![8, 16]),
                ("ffn_down.weight", vec![16, 8]),
            ] {
                owned_specs.push((format!("blk.{l}.{suffix}"), QuantType::F32, shape));
            }
        }
        owned_specs.push((
            "classifier.weight".to_owned(),
            QuantType::F32,
            vec![8, num_labels],
        ));
        let borrowed: Vec<(&str, QuantType, &[usize])> = owned_specs
            .iter()
            .map(|(n, q, s)| (n.as_str(), *q, s.as_slice()))
            .collect();
        let mut bytes = create_synthetic_gguf_v3("modernbert", 64, &borrowed);
        overwrite_f32_tensors_deterministic(&mut bytes, &borrowed);
        bytes
    }

    #[cfg(feature = "jero-arch-encoder")]
    #[test]
    fn test_modernbert_recipe_zero_kv_classify() {
        use jero_core::{GgufFile, QuantType, test_helpers::create_synthetic_gguf_v3};

        let bytes = build_complete_modernbert_test_gguf(2, 3);
        let gguf = GgufFile::parse(&bytes).expect("parse modernbert gguf");

        let mut recipe = crate::modernbert::ModernBertRecipe::new_modernbert();
        recipe.num_layers = 2;
        recipe.hidden_dim = 8;
        recipe.ffn_dim = 16;
        recipe.n_heads = 2;
        recipe.head_dim = 4;
        recipe.num_labels = 3;
        assert!(!recipe.requires_kv_cache());

        let mut engine = SinglePromptEngine::new();
        let (logits, summary) = engine
            .evaluate_classify(&recipe, &gguf, &[2, 4, 6], 64, 3)
            .expect("zero-KV classification pass");
        assert_eq!(logits.len(), 3);
        assert_eq!(summary.timing.decode_steps, 0);
        assert_eq!(summary.final_position, 3);
        assert_eq!(summary.final_phase, EnginePhase::Completed);

        let harvested =
            harvest_decision_logprobs(&logits, &[0, 1, 2]).expect("harvest class logprobs");
        let total_prob: f32 = harvested.iter().map(|(_, lp)| lp.exp()).sum();
        assert!((total_prob - 1.0).abs() < 1e-5);

        // Missing layer/head weights must fail closed under ADR-045.
        let incomplete_bytes = create_synthetic_gguf_v3(
            "modernbert",
            64,
            &[("token_embd.weight", QuantType::F32, &[8, 16][..])],
        );
        let incomplete = GgufFile::parse(&incomplete_bytes).expect("parse incomplete");
        assert!(
            engine
                .evaluate_classify(&recipe, &incomplete, &[2, 4], 64, 3)
                .is_err()
        );
    }

    #[cfg(feature = "jero-arch-encoder")]
    #[test]
    fn test_zero_kv_admission_and_logit_harvest() {
        use jero_core::GgufFile;

        let bytes = build_complete_modernbert_test_gguf(1, 2);
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");

        // Tight RLIMIT_MEMLOCK barely above weight allocation must still admit zero-KV encoders.
        let footprint =
            crate::memory::calculate_footprint(gguf.metadata(), 128).expect("zero-kv footprint");
        assert_eq!(footprint.kv_bytes, 0);
        let kv_estimate = crate::memory::estimate_kv_cache_bytes(gguf.metadata(), 128, false)
            .expect("estimate kv cache");
        assert_eq!(kv_estimate, 0);

        let tight_mem = crate::memory::MockMemoryInspector::new(
            footprint.weight_bytes + 4096,
            footprint.weight_bytes + 4096,
        );
        crate::memory::check_memory_admission_with(gguf.metadata(), 128, &tight_mem)
            .expect("zero-kv encoder must pass tight memlock admission");

        let mut recipe = crate::modernbert::ModernBertRecipe::new_modernbert();
        recipe.num_layers = 1;
        recipe.hidden_dim = 8;
        recipe.ffn_dim = 16;
        recipe.n_heads = 2;
        recipe.head_dim = 4;
        recipe.num_labels = 2;

        let mut arena = SingleSlotKvArena::new(gguf.metadata(), 128).expect("zero-byte kv arena");
        assert_eq!(arena.aligned_bytes(), 0);
        let mut engine = SinglePromptEngine::new();
        let mut emitted = Vec::new();
        let summary = engine
            .evaluate_prompt(&recipe, &gguf, &mut arena, &[1, 3, 5], 2, 4, |tok| {
                emitted.push(tok);
                Ok(StreamAction::Continue)
            })
            .expect("evaluate_prompt with zero-KV encoder exits after 0 decode steps");
        assert_eq!(emitted.len(), 1);
        assert_eq!(summary.timing.decode_steps, 0);
    }

    #[test]
    fn test_fsm_logit_mask_enforces_allowed_set() {
        // Unallowed slot 0 has much higher raw logit than allowed slots [2, 4, 6].
        // Tied top allowed scores at indices 2 and 6 must break toward lowest ID (2).
        let mut logits = [100.0_f32, 50.0, 5.0, 80.0, 3.0, 90.0, 5.0];
        let winner = apply_fsm_logit_mask(&mut logits, &[2, 4, 6]).expect("apply fsm mask");
        assert_eq!(winner, 2);
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert_eq!(logits[3], f32::NEG_INFINITY);
        assert_eq!(logits[5], f32::NEG_INFINITY);
        assert!((logits[2] - 5.0).abs() < f32::EPSILON);
        assert!((logits[4] - 3.0).abs() < f32::EPSILON);
        assert!((logits[6] - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_fsm_from_allowed_sequences_early_exit() {
        let sequences = vec![vec![10, 20, 30, 40], vec![10, 50, 60]];
        let fsm = FsmDecisionConstraint::from_allowed_sequences(&sequences);

        // State 0 (root): single forced prefix token [10]
        assert_eq!(fsm.allowed_tokens(0), Some([10_u32].as_slice()));
        assert_eq!(fsm.forced_continuation(0), Some([10_u32].as_slice()));

        // Branch state 1 (after [10]): branching between 20 and 50 (no forced burst)
        assert_eq!(fsm.allowed_tokens(1), Some([20_u32, 50].as_slice()));
        assert_eq!(fsm.forced_continuation(1), None);

        // State 2 (after [10, 20]): forced jump-forward burst [30, 40] directly to leaf
        assert_eq!(fsm.forced_continuation(2), Some([30_u32, 40].as_slice()));
        // State 3 (after [10, 50]): forced jump-forward burst [60] directly to leaf
        assert_eq!(fsm.forced_continuation(3), Some([60_u32].as_slice()));

        // Terminal leaves exist cleanly
        assert!(!fsm.terminal_states.is_empty());
        assert!(
            fsm.terminal_states
                .iter()
                .any(|&s| fsm.is_terminal_state(s))
        );
    }

    #[test]
    fn test_apply_fsm_logit_mask_and_early_exit() {
        let fsm = FsmDecisionConstraint::from_allowed_sequences(&[vec![1, 3, 4], vec![1, 2, 5]]);
        let allowed_branch = fsm.allowed_tokens(1).expect("branch state");
        assert_eq!(allowed_branch, &[2, 3]);

        let mut logits = [99.0_f32, 88.0, 2.5, 4.0, 77.0, 66.0];
        let picked = apply_fsm_logit_mask(&mut logits, allowed_branch).expect("mask branch");
        assert_eq!(picked, 3);
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[4], f32::NEG_INFINITY);

        // Once branch 3 (state 3) is entered, only forced continuation [4] remains before early exit
        assert_eq!(fsm.forced_continuation(3), Some([4_u32].as_slice()));
        assert!(fsm.terminal_states.len() >= 2);
    }

    #[cfg(feature = "jero-arch-synthetic")]
    #[test]
    fn test_jump_forward_prefill_atomic_advance() {
        use jero_arch_synthetic::SyntheticRecipe;
        use jero_core::{GgufFile, QuantType, test_helpers::create_synthetic_gguf_v3};

        let bytes = create_synthetic_gguf_v3(
            "synthetic",
            32,
            &[("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 2][..])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse synthetic");
        let mut kv_arena = SingleSlotKvArena::new(gguf.metadata(), 32).expect("kv arena");
        let recipe = SyntheticRecipe::new();

        let prompt = [1_u32, 2, 3];
        let mut logits = [0.0_f32; 16];
        let mut ctx =
            ExecutionContext::new(&prompt, 32, &mut logits, kv_arena.as_mut_slice()).expect("ctx");
        recipe
            .prefill_step(&mut ctx, &gguf)
            .expect("initial prefill");
        assert_eq!(ctx.position(), 3);

        let forced = [10_u32, 11, 12, 13];
        let new_pos = execute_jump_forward_prefill(&recipe, &mut ctx, &gguf, &forced)
            .expect("atomic jump-forward burst");
        assert_eq!(new_pos, 7);
        assert_eq!(ctx.position(), 7);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[cfg(feature = "jero-arch-synthetic")]
    #[test]
    fn test_execute_jump_forward_prefill_bounds() {
        use jero_arch_synthetic::SyntheticRecipe;
        use jero_core::{GgufFile, QuantType, test_helpers::create_synthetic_gguf_v3};

        let bytes = create_synthetic_gguf_v3(
            "synthetic",
            8,
            &[("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 2][..])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse synthetic");
        let mut kv_arena = SingleSlotKvArena::new(gguf.metadata(), 8).expect("kv arena");
        let recipe = SyntheticRecipe::new();

        let prompt = [1_u32, 2, 3, 4, 5];
        let mut logits = [0.0_f32; 16];
        let mut ctx =
            ExecutionContext::new(&prompt, 8, &mut logits, kv_arena.as_mut_slice()).expect("ctx");
        recipe
            .prefill_step(&mut ctx, &gguf)
            .expect("initial prefill");
        assert_eq!(ctx.position(), 5);

        // 4 tokens exceed remaining n_ctx=8 capacity -> must fail without advancing position.
        let err = execute_jump_forward_prefill(&recipe, &mut ctx, &gguf, &[6, 7, 8, 9])
            .expect_err("oversized jump-forward burst must fail");
        assert_eq!(
            err,
            K3Error::ContextLengthExceeded {
                requested_tokens: 9,
                max_context_tokens: 8,
            }
        );
        assert_eq!(ctx.position(), 5);

        // Empty forced_tokens rejected cleanly
        let empty_err = execute_jump_forward_prefill(&recipe, &mut ctx, &gguf, &[])
            .expect_err("empty forced_tokens must fail");
        assert!(matches!(empty_err, K3Error::CapabilityMismatch { .. }));
        assert_eq!(ctx.position(), 5);
    }

    #[cfg(feature = "jero-arch-gemma")]
    #[test]
    fn test_fsm_logit_mask_and_jump_forward_checkpoint() {
        use jero_core::{
            GgufFile, GgufValue, QuantType, test_helpers::create_synthetic_gguf_v3_with_kvs,
        };

        let extra_kvs = [
            ("functiongemma.block_count", GgufValue::Uint32(1)),
            ("functiongemma.embedding_length", GgufValue::Uint32(8)),
            ("functiongemma.feed_forward_length", GgufValue::Uint32(16)),
            ("functiongemma.attention.head_count", GgufValue::Uint32(2)),
            (
                "functiongemma.attention.head_count_kv",
                GgufValue::Uint32(1),
            ),
            ("functiongemma.attention.key_length", GgufValue::Uint32(4)),
            ("functiongemma.context_length", GgufValue::Uint32(32)),
        ];
        let tensor_specs = [
            ("token_embd.weight", QuantType::F32, &[8usize, 8][..]),
            ("blk.0.attn_norm.weight", QuantType::F32, &[8][..]),
            ("blk.0.attn_q.weight", QuantType::F32, &[8, 8][..]),
            ("blk.0.attn_k.weight", QuantType::F32, &[8, 4][..]),
            ("blk.0.attn_v.weight", QuantType::F32, &[8, 4][..]),
            ("blk.0.attn_output.weight", QuantType::F32, &[8, 8][..]),
            ("blk.0.attn_q_norm.weight", QuantType::F32, &[4][..]),
            ("blk.0.attn_k_norm.weight", QuantType::F32, &[4][..]),
            ("blk.0.ffn_norm.weight", QuantType::F32, &[8][..]),
            ("blk.0.ffn_gate.weight", QuantType::F32, &[8, 16][..]),
            ("blk.0.ffn_up.weight", QuantType::F32, &[8, 16][..]),
            ("blk.0.ffn_down.weight", QuantType::F32, &[16, 8][..]),
            ("output_norm.weight", QuantType::F32, &[8][..]),
            ("output.weight", QuantType::F32, &[8, 8][..]),
        ];
        let mut bytes =
            create_synthetic_gguf_v3_with_kvs("functiongemma", 32, &extra_kvs, &tensor_specs);
        overwrite_f32_tensors_deterministic(&mut bytes, &tensor_specs);
        let gguf = GgufFile::parse(&bytes).expect("parse functiongemma");
        let mut recipe = crate::gemma::GemmaRecipe::new_functiongemma();
        recipe.num_layers = 1;
        recipe.hidden_dim = 8;
        recipe.ffn_dim = 16;
        recipe.n_heads_q = 2;
        recipe.n_heads_kv = 1;
        recipe.head_dim = 4;
        recipe.vocab_size = 8;

        let mut kv_arena = SingleSlotKvArena::new(gguf.metadata(), 32).expect("kv arena");
        let fsm =
            FsmDecisionConstraint::from_allowed_sequences(&[vec![1, 2, 4, 5], vec![1, 2, 6, 7]]);
        let prefix = fsm.forced_continuation(0).expect("forced JSON prefix");
        assert_eq!(prefix, &[1, 2]);

        let mut logits = [0.0_f32; 8];
        let mut ctx =
            ExecutionContext::new(&[0_u32], 32, &mut logits, kv_arena.as_mut_slice()).expect("ctx");
        recipe
            .prefill_step(&mut ctx, &gguf)
            .expect("prompt prefill");
        assert_eq!(ctx.position(), 1);

        let pos_after_prefix = execute_jump_forward_prefill(&recipe, &mut ctx, &gguf, prefix)
            .expect("jump-forward prefix burst");
        assert_eq!(pos_after_prefix, 3);

        // Mask logits to valid decision branch tokens [4, 6]
        let chosen = apply_fsm_logit_mask(&mut logits, &[4, 6]).expect("mask decision");
        assert!(chosen == 4 || chosen == 6);
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[3], f32::NEG_INFINITY);

        // Empty weights fail closed under ADR-045.
        let empty_bytes = create_synthetic_gguf_v3_with_kvs("functiongemma", 32, &extra_kvs, &[]);
        let empty_gguf = GgufFile::parse(&empty_bytes).expect("parse empty functiongemma");
        let mut empty_logits = [0.0_f32; 8];
        let mut empty_ctx =
            ExecutionContext::new(&[0_u32], 32, &mut empty_logits, kv_arena.as_mut_slice())
                .expect("empty ctx");
        assert!(recipe.prefill_step(&mut empty_ctx, &empty_gguf).is_err());
    }

    #[test]
    fn test_compute_calibrated_binary_risk() {
        // Equal logits -> 0.5 probability
        let equal = [0.0_f32, 3.5, 3.5, 0.0];
        let score_eq = compute_calibrated_binary_risk(&equal, 1, 2).expect("equal risk");
        assert!((score_eq.unsafe_probability - 0.5).abs() < 1e-6);
        assert_eq!(score_eq.hazard_category, None);

        // High affirmative logit relative to negative -> probability ~ 1.0 (overflow-safe)
        let high = [0.0_f32, 1000.0, -1000.0];
        let score_hi = compute_calibrated_binary_risk(&high, 1, 2).expect("high risk");
        assert!(score_hi.unsafe_probability.is_finite());
        assert!((score_hi.unsafe_probability - 1.0).abs() < 1e-6);

        // Low affirmative logit relative to negative -> probability ~ 0.0
        let low = [0.0_f32, -1000.0, 1000.0];
        let score_lo = compute_calibrated_binary_risk(&low, 1, 2).expect("low risk");
        assert!(score_lo.unsafe_probability.is_finite());
        assert!(score_lo.unsafe_probability < 1e-6);

        // Known log-odds difference (+2.0): sigmoid(2.0) ~= 0.880797
        let log_odds = [1.5_f32, -0.5];
        let score_lo2 = compute_calibrated_binary_risk(&log_odds, 0, 1).expect("sigmoid(2)");
        assert!((score_lo2.unsafe_probability - 0.880_797_1).abs() < 1e-5);

        // Error boundaries: OOB token ID, duplicate IDs, non-finite logit
        assert!(matches!(
            compute_calibrated_binary_risk(&equal, 1, 99),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            compute_calibrated_binary_risk(&equal, 1, 1),
            Err(K3Error::CapabilityMismatch { .. })
        ));
        assert!(matches!(
            compute_calibrated_binary_risk(&[f32::NAN, 1.0], 0, 1),
            Err(K3Error::CapabilityMismatch { .. })
        ));
    }

    #[test]
    fn test_shieldgemma_granite_guardian_log_odds() {
        use jero_core::{GgufFile, QuantType, test_helpers::create_synthetic_gguf_v3};

        #[derive(Debug)]
        struct BinaryRiskStubRecipe;
        impl ArchRecipe for BinaryRiskStubRecipe {
            fn architecture_id(&self) -> &'static str {
                "shieldgemma"
            }

            fn requires_kv_cache(&self) -> bool {
                true
            }

            fn supports_quant(&self, _quant: QuantType) -> bool {
                true
            }

            fn prefill_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                _weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                let len = ctx.prompt_tokens().len();
                let logits = ctx.logits_mut();
                logits.fill(0.0);
                logits[4] = 2.0; // affirmative ("Yes")
                logits[7] = 0.0; // negative ("No")
                ctx.advance_position(len)?;
                Ok(())
            }

            fn decode_step(
                &self,
                _ctx: &mut ExecutionContext<'_>,
                _weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                unreachable!("guardrail binary risk scoring must not run decode_step")
            }
        }

        // 1. Verify ShieldGemma / Granite-Guardian prefill-only calibrated binary risk path
        let bytes = create_synthetic_gguf_v3("gemma2", 32, &[]);
        let gguf = GgufFile::parse(&bytes).expect("parse gemma2 guardrail gguf");
        let recipe = BinaryRiskStubRecipe;
        let mut kv_arena = SingleSlotKvArena::new(gguf.metadata(), 32).expect("kv arena");
        let mut engine = SinglePromptEngine::new();
        let (score, summary) = engine
            .evaluate_prefill_binary_risk(&recipe, &gguf, &mut kv_arena, &[10, 20, 30], 16, 4, 7)
            .expect("prefill binary risk executes");
        assert_eq!(summary.timing.decode_steps, 0);
        assert!(score.unsafe_probability.is_finite());
        assert!((score.unsafe_probability - 0.880_797_1).abs() < 1e-5);
        assert_eq!(summary.generated_tokens, vec![4]);

        // 2. Verify MLCommons S1..S14 Llama-Guard parser
        assert_eq!(parse_llamaguard_hazard("safe"), None);
        assert_eq!(parse_llamaguard_hazard("safe\nS1"), None);
        assert_eq!(parse_llamaguard_hazard("unsafe\nS1"), Some("S1".to_owned()));
        assert_eq!(
            parse_llamaguard_hazard("  UNSAFE\r\n  S14  "),
            Some("S14".to_owned())
        );
        assert_eq!(parse_llamaguard_hazard("unsafe\nS0"), None);
        assert_eq!(parse_llamaguard_hazard("unsafe\nS15"), None);
        assert_eq!(parse_llamaguard_hazard(""), None);
    }

    #[cfg(feature = "jero-arch-synthetic")]
    #[test]
    fn test_generation_config_multi_eos_halt_ignore_eos_and_stop_reason() {
        use jero_arch_synthetic::SyntheticRecipe;

        let tensor_specs = [
            ("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 2][..]),
            ("output_norm.weight", QuantType::F32, &[16][..]),
        ];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");
        let recipe = SyntheticRecipe::new();

        // 1. Halts immediately on configured EOT/EOS token (11), excluding terminal token from stream
        let mut kv_arena = SingleSlotKvArena::new(gguf.metadata(), 32).expect("kv");
        let mut engine = SinglePromptEngine::new().with_stop_token_ids(vec![11]);
        let mut streamed = Vec::new();
        let summary = engine
            .evaluate_prompt(&recipe, &gguf, &mut kv_arena, &[1, 9, 10], 16, 6, |tok| {
                streamed.push(tok);
                Ok(StreamAction::Continue)
            })
            .expect("evaluate stop");
        assert_eq!(streamed, vec![9, 10]);
        assert_eq!(summary.generated_tokens, vec![9, 10, 11]);
        assert_eq!(
            summary.timing.stop_reason,
            StopReason::EosToken { token_id: 11 }
        );
        assert_eq!(summary.timing.decode_steps, 2);

        // 2. `--ignore-eos` ignores stop token 11 and runs all 4 requested tokens -> MaxTokens
        let mut kv_arena2 = SingleSlotKvArena::new(gguf.metadata(), 32).expect("kv");
        engine.set_generation_config(
            GenerationConfig::new()
                .with_stop_token_ids(vec![11])
                .with_ignore_eos(true),
        );
        let mut ignored_stream = Vec::new();
        let summary_ignored = engine
            .evaluate_prompt(&recipe, &gguf, &mut kv_arena2, &[1, 9, 10], 16, 4, |tok| {
                ignored_stream.push(tok);
                Ok(StreamAction::Continue)
            })
            .expect("evaluate ignore eos");
        assert_eq!(ignored_stream, vec![9, 10, 11, 12]);
        assert_eq!(summary_ignored.timing.stop_reason, StopReason::MaxTokens);

        // 3. StopReason serde roundtrip + backward-compatible PassTiming default
        let json_eos = serde_json::to_string(&summary.timing).expect("serialize timing");
        let parsed: PassTiming = serde_json::from_str(&json_eos).expect("deserialize timing");
        assert_eq!(parsed.stop_reason, StopReason::EosToken { token_id: 11 });
    }

    #[test]
    fn test_pass_timing_prefill_tokens_per_sec_and_zero_ns_guard() {
        let timing = PassTiming {
            prompt_tokens: 16,
            prefill_ns: 2_000_000,
            prefill_ms: 2.0,
            prefill_tokens_per_sec: 8000.0,
            ..PassTiming::zero()
        };
        assert!((timing.prefill_tokens_per_sec() - 8000.0).abs() < 1e-6);

        let zero_ns = PassTiming {
            prompt_tokens: 16,
            prefill_ns: 0,
            prefill_tokens_per_sec: 999.0,
            ..PassTiming::zero()
        };
        assert_eq!(zero_ns.prefill_tokens_per_sec(), 0.0);

        let zero_prompt = PassTiming {
            prompt_tokens: 0,
            prefill_ns: 1_000_000,
            ..PassTiming::zero()
        };
        assert_eq!(zero_prompt.prefill_tokens_per_sec(), 0.0);

        let legacy_json = r#"{
            "ttft_ms": 1.0,
            "prefill_ms": 1.0,
            "decode_ms": 2.0,
            "decode_tokens_per_sec": 500.0,
            "total_wall_time_ms": 3.0,
            "cumulative_barrier_wait_ms": 0.0,
            "barrier_wait_ratio": 0.0,
            "compute_utilization_ratio": 1.0,
            "decode_steps": 1
        }"#;
        let legacy: PassTiming =
            serde_json::from_str(legacy_json).expect("deserialize legacy PassTiming JSON");
        assert_eq!(legacy.prompt_tokens, 0);
        assert_eq!(legacy.prefill_ns, 0);
        assert_eq!(legacy.prefill_tokens_per_sec(), 0.0);
    }

    #[test]
    fn test_sample_greedy_argmax_large_vocab_parity_ties_nan_and_inf() {
        assert_eq!(sample_greedy_argmax(&[]), None);
        assert_eq!(sample_greedy_argmax(&[f32::NAN; 1024]), None);
        assert_eq!(
            sample_greedy_argmax(&[f32::NAN, 3.5, f32::NAN, 2.0]),
            Some(1)
        );
        assert_eq!(
            sample_greedy_argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]),
            Some(0)
        );

        for vocab_len in [32_768_usize, 65_537, 256_000] {
            let mut all_neg: Vec<f32> = (0..vocab_len)
                .map(|i| {
                    #[expect(clippy::cast_precision_loss, reason = "bounded test vocab index")]
                    let val = -100.0 - ((i % 97) as f32);
                    val
                })
                .collect();
            let peak_idx = vocab_len - 17;
            all_neg[peak_idx] = -0.25;
            all_neg[0] = f32::NEG_INFINITY;
            assert_eq!(
                sample_greedy_argmax(&all_neg),
                u32::try_from(peak_idx).ok(),
                "negative logit peak mismatch for vocab={vocab_len}"
            );

            // Lowest-index tie-breaking even with interior NaNs.
            let mut ties = vec![1.25_f32; vocab_len];
            let first_tie = 103_usize;
            let second_tie = vocab_len / 2 + 11;
            ties[0] = f32::NAN;
            ties[first_tie] = 42.5;
            ties[second_tie] = 42.5;
            ties[vocab_len - 1] = f32::NAN;
            assert_eq!(
                sample_greedy_argmax(&ties),
                u32::try_from(first_tie).ok(),
                "tie-break lowest ID mismatch for vocab={vocab_len}"
            );

            #[cfg(feature = "jero-kernels-rvv")]
            assert_eq!(
                sample_greedy_argmax(&ties),
                jero_kernels_rvv::argmax_f32_scalar(&ties).and_then(|id| u32::try_from(id).ok())
            );
        }
    }

    #[test]
    fn test_engine_fails_closed_on_all_nan_logits() {
        use jero_core::{GgufFile, QuantType, test_helpers::create_synthetic_gguf_v3};

        #[derive(Debug)]
        struct AllNanDecodeRecipe;

        impl ArchRecipe for AllNanDecodeRecipe {
            fn architecture_id(&self) -> &'static str {
                "all-nan-stub"
            }

            fn supports_quant(&self, _quant: QuantType) -> bool {
                true
            }

            fn prefill_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                _weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                ctx.advance_position(ctx.prompt_tokens().len())?;
                ctx.logits_mut().fill(0.0);
                ctx.logits_mut()[2] = 5.0;
                Ok(())
            }

            fn decode_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                _weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                ctx.advance_position(1)?;
                ctx.logits_mut().fill(f32::NAN);
                Ok(())
            }
        }

        let bytes = create_synthetic_gguf_v3(
            "all-nan-stub",
            64,
            &[("output_norm.weight", QuantType::F32, &[16][..])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");
        let mut kv = SingleSlotKvArena::new(gguf.metadata(), 64).expect("kv");
        let mut engine = SinglePromptEngine::new();
        let err = engine
            .evaluate_prompt(&AllNanDecodeRecipe, &gguf, &mut kv, &[1, 2], 16, 4, |_| {
                Ok(StreamAction::Continue)
            })
            .expect_err("all-NaN decode logits must fail closed");
        assert!(matches!(err, K3Error::CapabilityMismatch { .. }));
    }

    #[cfg(feature = "jero-arch-synthetic")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_engine_hoisted_decode_session_determinism_and_buffer_reuse_n_ctx_64() {
        use jero_arch_synthetic::SyntheticRecipe;
        use jero_core::CoordinationProfile;
        use std::cell::RefCell;
        use std::rc::Rc;

        let tensor_specs = [
            ("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 2][..]),
            ("output_norm.weight", QuantType::F32, &[16][..]),
        ];
        let bytes = create_synthetic_gguf_v3("synthetic", 64, &tensor_specs);
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");
        let recipe = SyntheticRecipe::new();

        let mut kv_ref = SingleSlotKvArena::new(gguf.metadata(), 64).expect("kv ref");
        let mut engine_ref = SinglePromptEngine::new();
        let ref_summary = engine_ref
            .evaluate_prompt(&recipe, &gguf, &mut kv_ref, &[1, 3, 5], 16, 8, |_| {
                Ok(StreamAction::Continue)
            })
            .expect("baseline evaluate_prompt");
        let logits_cap_after_first = engine_ref.logits_buf_capacity();
        let scratch_cap_after_first = engine_ref.scratch_capacity_bytes();
        assert!(logits_cap_after_first >= 16);
        assert!(scratch_cap_after_first >= MIN_DECODE_SCRATCH_BYTES);

        // Second pass with identical bounds reuses allocations in place (capacities stay equal).
        let mut kv_ref2 = SingleSlotKvArena::new(gguf.metadata(), 64).expect("kv ref2");
        let ref_summary2 = engine_ref
            .evaluate_prompt(&recipe, &gguf, &mut kv_ref2, &[1, 3, 5], 16, 8, |_| {
                Ok(StreamAction::Continue)
            })
            .expect("second pass reuse");
        assert_eq!(ref_summary.generated_tokens, ref_summary2.generated_tokens);
        assert_eq!(engine_ref.logits_buf_capacity(), logits_cap_after_first);
        assert_eq!(engine_ref.scratch_capacity_bytes(), scratch_cap_after_first);

        for profile in [
            CoordinationProfile::Spin,
            CoordinationProfile::Futex,
            CoordinationProfile::Rayon,
        ] {
            let pool = WorkerPool::for_phase_policy(
                ClusterPhasePolicy::X100Only,
                gguf.metadata(),
                8,
                None,
                Some(2),
                profile,
            )
            .expect("2-thread pool");
            let mut kv_pool = SingleSlotKvArena::new(gguf.metadata(), 64).expect("kv pool");
            let mut engine = SinglePromptEngine::new();
            // Verify `!Send` streaming callback remains supported with `with_phase_session`.
            let non_send_log = Rc::new(RefCell::new(Vec::new()));
            let log_ref = Rc::clone(&non_send_log);
            let summary = engine
                .evaluate_prompt_with_pool(
                    &recipe,
                    &gguf,
                    &mut kv_pool,
                    Some(&pool),
                    &[1, 3, 5],
                    16,
                    8,
                    move |tok| {
                        log_ref.borrow_mut().push(tok);
                        Ok(StreamAction::Continue)
                    },
                )
                .expect("evaluate_prompt_with_pool");
            assert_eq!(summary.generated_tokens, ref_summary.generated_tokens);
            assert_eq!(*non_send_log.borrow(), ref_summary.generated_tokens);
            assert_eq!(summary.final_position, ref_summary.final_position);
        }
    }
}
