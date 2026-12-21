//! Lossless speculative draft-target verification and Multi-Token Prediction (`MTP` / `Medusa` / `Eagle`)
//! tree-attention verification with exact KV cache rollback truncation (`#301`).
//!
//! Guarantees exact token-for-token greedy ($T = 0$) parity with standard autoregressive decode
//! while tracking draft acceptance-rate telemetry.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights};
use serde::{Deserialize, Serialize};

use crate::engine::{SinglePromptEngine, sample_greedy_argmax};
use crate::kv::SingleSlotKvArena;
use crate::media_parity::DeterministicRng;

/// Configuration for draft-target speculative decoding and MTP tree verification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeConfig {
    /// Number of lookahead tokens drafted per target verification round (`>= 1`).
    pub draft_window: usize,
    /// Sampling temperature (`0.0` enforces exact greedy argmax verification).
    pub temperature: f32,
    /// Fixed seed used for lossless rejection sampling when `temperature > 0.0`.
    pub seed: u64,
    /// Maximum total tokens to emit (prompt excluded).
    pub max_new_tokens: usize,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            draft_window: 4,
            temperature: 0.0,
            seed: 0,
            max_new_tokens: 16,
        }
    }
}

/// Throughput and acceptance telemetry for a speculative or MTP decoding session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeMetrics {
    /// Number of draft tokens proposed across all verification rounds.
    pub drafted_tokens: usize,
    /// Number of draft tokens accepted by the target verifier.
    pub accepted_tokens: usize,
    /// Number of draft tokens rejected and rolled back.
    pub rejected_tokens: usize,
    /// Number of bonus/correction tokens emitted by the target model.
    pub bonus_tokens: usize,
    /// Number of target verification rounds executed.
    pub target_verify_rounds: usize,
    /// Total tokens emitted (`accepted_tokens + bonus_tokens`).
    pub total_emitted: usize,
    /// Fraction of drafted tokens accepted (`accepted_tokens / drafted_tokens`).
    pub acceptance_rate: f64,
}

impl SpeculativeMetrics {
    #[allow(clippy::cast_precision_loss)]
    fn finalize(&mut self) {
        self.total_emitted = self.accepted_tokens.saturating_add(self.bonus_tokens);
        self.acceptance_rate = if self.drafted_tokens == 0 {
            0.0
        } else {
            (self.accepted_tokens as f64) / (self.drafted_tokens as f64)
        };
    }
}

/// Result of a speculative or MTP tree verification run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeResult {
    /// Emitted token sequence verified against the target model.
    pub generated_tokens: Vec<u32>,
    /// Final KV cursor position after any rollback truncation.
    pub final_position: usize,
    /// Verification acceptance telemetry.
    pub metrics: SpeculativeMetrics,
}

/// Single candidate branch in an Eagle/Medusa/MTP verification tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpTreeBranch {
    /// Speculative continuation token IDs relative to the current accepted prefix.
    pub tokens: Vec<u32>,
}

/// Verifies drafted tokens greedily (`T = 0`) against target argmax logits, returning
/// `(accepted_count, correction_or_bonus_token)`.
#[must_use]
pub fn verify_speculative_greedy(
    draft_tokens: &[u32],
    target_logits_per_step: &[Vec<f32>],
) -> (usize, Option<u32>) {
    let steps = draft_tokens.len().min(target_logits_per_step.len());
    let mut accepted = 0_usize;
    for i in 0..steps {
        let Some(target_tok) = sample_greedy_argmax(&target_logits_per_step[i]) else {
            return (accepted, None);
        };
        if draft_tokens[i] == target_tok {
            accepted += 1;
        } else {
            return (accepted, Some(target_tok));
        }
    }
    let bonus = target_logits_per_step
        .get(steps)
        .and_then(|logits| sample_greedy_argmax(logits));
    (accepted, bonus)
}

fn softmax_f64(logits: &[f32], temperature: f32) -> Result<Vec<f64>, K3Error> {
    if logits.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "speculative_logits".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: "logits must be non-empty".to_owned(),
        });
    }
    let temp = if temperature <= 0.0 {
        1.0_f64
    } else {
        f64::from(temperature)
    };
    let max_val = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |acc, v| acc.max(f64::from(v) / temp));
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &v in logits {
        let e = (f64::from(v) / temp - max_val).exp();
        probs.push(e);
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "speculative_softmax".to_owned(),
            offset: 0,
            byte_len: logits.len(),
            buffer_len: logits.len(),
            reason: "non-finite softmax normalizer".to_owned(),
        });
    }
    for p in &mut probs {
        *p /= sum;
    }
    Ok(probs)
}

fn sample_categorical(probs: &[f64], rng: &mut DeterministicRng) -> u32 {
    let u = f64::from(rng.next_f32_unit());
    let mut cdf = 0.0_f64;
    for (idx, &p) in probs.iter().enumerate() {
        cdf += p;
        if u <= cdf {
            return u32::try_from(idx).unwrap_or(u32::MAX);
        }
    }
    u32::try_from(probs.len().saturating_sub(1)).unwrap_or(0)
}

/// Lossless speculative rejection sampling (Leviathan et al. 2023) for stochastic decoding.
///
/// Accepts `draft[i]` with probability `min(1, p_target(d) / p_draft(d))`. On first rejection,
/// resamples from the clamped residual distribution `normalize(max(0, p_target - p_draft))`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if logit slices mismatch or contain invalid dimensions.
pub fn verify_speculative_lossless_rejection(
    draft_tokens: &[u32],
    draft_logits_per_step: &[Vec<f32>],
    target_logits_per_step: &[Vec<f32>],
    temperature: f32,
    rng: &mut DeterministicRng,
) -> Result<(usize, u32), K3Error> {
    if temperature <= 0.0 {
        let (acc, tok) = verify_speculative_greedy(draft_tokens, target_logits_per_step);
        return Ok((acc, tok.unwrap_or(0)));
    }
    let steps = draft_tokens
        .len()
        .min(draft_logits_per_step.len())
        .min(target_logits_per_step.len());
    let mut accepted = 0_usize;
    for i in 0..steps {
        let p_t = softmax_f64(&target_logits_per_step[i], temperature)?;
        let p_d = softmax_f64(&draft_logits_per_step[i], temperature)?;
        if p_t.len() != p_d.len() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "speculative_vocab".to_owned(),
                offset: i,
                byte_len: p_d.len(),
                buffer_len: p_t.len(),
                reason: "draft and target vocab sizes differ".to_owned(),
            });
        }
        let d_idx = draft_tokens[i] as usize;
        let pt = p_t.get(d_idx).copied().unwrap_or(0.0);
        let pd = p_d.get(d_idx).copied().unwrap_or(0.0);
        let accept_prob = if pd <= 0.0 { 1.0 } else { (pt / pd).min(1.0) };
        if f64::from(rng.next_f32_unit()) <= accept_prob {
            accepted += 1;
        } else {
            let mut residual: Vec<f64> = p_t
                .iter()
                .zip(p_d.iter())
                .map(|(t, d)| (t - d).max(0.0))
                .collect();
            let norm: f64 = residual.iter().sum();
            if norm > 0.0 {
                for r in &mut residual {
                    *r /= norm;
                }
                return Ok((accepted, sample_categorical(&residual, rng)));
            }
            return Ok((accepted, sample_categorical(&p_t, rng)));
        }
    }
    let bonus = if let Some(logits) = target_logits_per_step.get(steps) {
        let p_t = softmax_f64(logits, temperature)?;
        sample_categorical(&p_t, rng)
    } else {
        0
    };
    Ok((accepted, bonus))
}

/// Evaluates an Eagle/Medusa/MTP candidate tree against target greedy logits and selects the
/// longest exact greedy prefix match plus the target correction/bonus token.
#[must_use]
pub fn verify_mtp_tree_greedy(
    branches: &[MtpTreeBranch],
    target_prefix_logits: &[Vec<f32>],
) -> (Vec<u32>, Option<u32>) {
    let mut best_accepted: Vec<u32> = Vec::new();
    let mut best_bonus: Option<u32> = target_prefix_logits
        .first()
        .and_then(|l| sample_greedy_argmax(l));

    for branch in branches {
        let mut matched = Vec::new();
        let mut bonus: Option<u32> = None;
        let steps = branch.tokens.len().min(target_prefix_logits.len());
        for (&branch_tok, target_logits) in branch
            .tokens
            .iter()
            .zip(target_prefix_logits.iter())
            .take(steps)
        {
            let Some(t_tok) = sample_greedy_argmax(target_logits) else {
                break;
            };
            if branch_tok == t_tok {
                matched.push(t_tok);
            } else {
                bonus = Some(t_tok);
                break;
            }
        }
        if bonus.is_none() && matched.len() == steps {
            bonus = target_prefix_logits
                .get(steps)
                .and_then(|l| sample_greedy_argmax(l));
        }
        if matched.len() > best_accepted.len() {
            best_accepted = matched;
            best_bonus = bonus;
        }
    }
    (best_accepted, best_bonus)
}

/// Rolls back a KV slice region strictly after `keep_position` by zeroing truncated slots.
///
/// Guarantees deterministic clean state across draft rejections.
pub fn rollback_kv_cache(
    kv_arena: &mut SingleSlotKvArena,
    keep_position: usize,
    total_positions: usize,
    elems_per_pos: usize,
) {
    let buf = kv_arena.as_mut_slice();
    let start = keep_position.saturating_mul(elems_per_pos).min(buf.len());
    let end = total_positions.saturating_mul(elems_per_pos).min(buf.len());
    if start < end {
        buf[start..end].fill(0.0_f32);
    }
}

impl SinglePromptEngine {
    /// Executes draft-target speculative decoding with exact KV rollback truncation (`#301`).
    ///
    /// At `temperature == 0.0`, emitted tokens are guaranteed 100% identical to standard greedy
    /// target-only decoding.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid bounds, empty prompt, or underlying recipe errors.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn evaluate_speculative(
        &mut self,
        target_recipe: &dyn ArchRecipe,
        target_weights: &dyn ModelWeights,
        draft_recipe: &dyn ArchRecipe,
        draft_weights: &dyn ModelWeights,
        target_kv: &mut SingleSlotKvArena,
        draft_kv: &mut SingleSlotKvArena,
        prompt_tokens: &[u32],
        vocab_size: usize,
        config: SpeculativeConfig,
    ) -> Result<SpeculativeResult, K3Error> {
        if prompt_tokens.is_empty() || vocab_size == 0 || config.draft_window == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: target_recipe.architecture_id().to_owned(),
                reason: "prompt_tokens, vocab_size, and draft_window must be non-empty".to_owned(),
            });
        }
        let n_ctx = target_kv.n_ctx().min(draft_kv.n_ctx());
        let max_total = prompt_tokens.len().saturating_add(config.max_new_tokens);
        if max_total > n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: max_total,
                max_context_tokens: n_ctx,
            });
        }

        // Prefill both target and draft deterministically.
        let mut target_logits = vec![0.0_f32; vocab_size];
        let mut draft_logits = vec![0.0_f32; vocab_size];
        let mut t_ctx = ExecutionContext::new(
            prompt_tokens,
            n_ctx,
            &mut target_logits,
            target_kv.as_mut_slice(),
        )?;
        target_recipe.prefill_step(&mut t_ctx, target_weights)?;
        let mut base_pos = t_ctx.position();
        drop(t_ctx);

        let mut d_ctx = ExecutionContext::new(
            prompt_tokens,
            n_ctx,
            &mut draft_logits,
            draft_kv.as_mut_slice(),
        )?;
        draft_recipe.prefill_step(&mut d_ctx, draft_weights)?;
        let mut draft_pos = d_ctx.position();
        drop(d_ctx);

        let mut emitted = Vec::with_capacity(config.max_new_tokens);
        let mut metrics = SpeculativeMetrics::default();
        let mut rng = DeterministicRng::new(config.seed);

        let first_token = if config.temperature <= 0.0 {
            sample_greedy_argmax(&target_logits).unwrap_or(0)
        } else {
            let probs = softmax_f64(&target_logits, config.temperature)?;
            sample_categorical(&probs, &mut rng)
        };
        emitted.push(first_token);
        metrics.bonus_tokens += 1;

        let elems_per_pos = target_kv.as_slice().len() / n_ctx.max(1);
        let draft_elems_per_pos = draft_kv.as_slice().len() / n_ctx.max(1);

        while emitted.len() < config.max_new_tokens {
            if self
                .generation_config()
                .is_stop_token(*emitted.last().unwrap_or(&0))
            {
                break;
            }
            let remaining = config.max_new_tokens.saturating_sub(emitted.len());
            let k = config
                .draft_window
                .min(remaining)
                .min(n_ctx.saturating_sub(base_pos + 1));
            if k == 0 {
                break;
            }

            // Draft K tokens forward from last emitted token.
            let mut drafted = Vec::with_capacity(k);
            let mut d_logits_steps = Vec::with_capacity(k);
            let mut cur_tok = *emitted.last().unwrap_or(&0);
            let saved_draft_pos = draft_pos;
            for _ in 0..k {
                let mut step_d_logits = vec![0.0_f32; vocab_size];
                let mut d_step =
                    ExecutionContext::new(&[], n_ctx, &mut step_d_logits, draft_kv.as_mut_slice())?
                        .with_position(draft_pos)?;
                d_step.prepare_decode(cur_tok)?;
                draft_recipe.decode_step(&mut d_step, draft_weights)?;
                draft_pos = d_step.position();
                drop(d_step);

                let next_d = if config.temperature <= 0.0 {
                    sample_greedy_argmax(&step_d_logits).unwrap_or(0)
                } else {
                    let probs = softmax_f64(&step_d_logits, config.temperature)?;
                    sample_categorical(&probs, &mut rng)
                };
                drafted.push(next_d);
                d_logits_steps.push(step_d_logits);
                cur_tok = next_d;
            }

            // Target verifies `last_emitted` + drafted[0..k-1] sequentially with rollback position saved.
            metrics.target_verify_rounds += 1;
            metrics.drafted_tokens += drafted.len();
            let mut t_logits_steps = Vec::with_capacity(k + 1);
            let saved_target_pos = base_pos;
            let mut verify_tok = *emitted.last().unwrap_or(&0);
            for &next_draft in &drafted[..k] {
                let mut step_t_logits = vec![0.0_f32; vocab_size];
                let mut t_step = ExecutionContext::new(
                    &[],
                    n_ctx,
                    &mut step_t_logits,
                    target_kv.as_mut_slice(),
                )?
                .with_position(base_pos)?;
                t_step.prepare_decode(verify_tok)?;
                target_recipe.decode_step(&mut t_step, target_weights)?;
                base_pos = t_step.position();
                drop(t_step);
                t_logits_steps.push(step_t_logits);
                verify_tok = next_draft;
            }

            let (accepted, bonus_opt) = if config.temperature <= 0.0 {
                verify_speculative_greedy(&drafted, &t_logits_steps)
            } else {
                let (acc, tok) = verify_speculative_lossless_rejection(
                    &drafted,
                    &d_logits_steps,
                    &t_logits_steps,
                    config.temperature,
                    &mut rng,
                )?;
                (acc, Some(tok))
            };

            let rejected = drafted.len().saturating_sub(accepted);
            metrics.accepted_tokens += accepted;
            metrics.rejected_tokens += rejected;

            for &tok in &drafted[..accepted] {
                if emitted.len() < config.max_new_tokens {
                    emitted.push(tok);
                }
            }

            // Roll back KV strictly to the last accepted position.
            let target_keep_pos = saved_target_pos.saturating_add(accepted);
            let draft_keep_pos = saved_draft_pos.saturating_add(accepted);
            if target_keep_pos < base_pos {
                rollback_kv_cache(target_kv, target_keep_pos, base_pos, elems_per_pos);
                base_pos = target_keep_pos;
            }
            if draft_keep_pos < draft_pos {
                rollback_kv_cache(draft_kv, draft_keep_pos, draft_pos, draft_elems_per_pos);
                draft_pos = draft_keep_pos;
            }

            // If all drafted tokens accepted, advance target once more for bonus token.
            if accepted == drafted.len()
                && emitted.len() < config.max_new_tokens
                && base_pos < n_ctx
            {
                let mut bonus_logits = vec![0.0_f32; vocab_size];
                let last_acc = *emitted.last().unwrap_or(&0);
                let mut t_step =
                    ExecutionContext::new(&[], n_ctx, &mut bonus_logits, target_kv.as_mut_slice())?
                        .with_position(base_pos)?;
                t_step.prepare_decode(last_acc)?;
                target_recipe.decode_step(&mut t_step, target_weights)?;
                base_pos = t_step.position();
                drop(t_step);
                let b_tok = if config.temperature <= 0.0 {
                    sample_greedy_argmax(&bonus_logits).unwrap_or(0)
                } else {
                    let probs = softmax_f64(&bonus_logits, config.temperature)?;
                    sample_categorical(&probs, &mut rng)
                };
                emitted.push(b_tok);
                metrics.bonus_tokens += 1;
                // Advance draft cursor to stay aligned with accepted + bonus token.
                let mut d_sync_logits = vec![0.0_f32; vocab_size];
                let mut d_step =
                    ExecutionContext::new(&[], n_ctx, &mut d_sync_logits, draft_kv.as_mut_slice())?
                        .with_position(draft_pos)?;
                d_step.prepare_decode(last_acc)?;
                draft_recipe.decode_step(&mut d_step, draft_weights)?;
                draft_pos = d_step.position();
                drop(d_step);
            } else if let Some(corr) = bonus_opt
                && emitted.len() < config.max_new_tokens
            {
                emitted.push(corr);
                metrics.bonus_tokens += 1;
            }
        }

        metrics.finalize();
        Ok(SpeculativeResult {
            generated_tokens: emitted,
            final_position: base_pos,
            metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_speculative_verification_accepts_prefix_and_emits_correction() {
        let draft = [1_u32, 2, 99, 4];
        let target_logits = vec![
            vec![0.0_f32, 5.0, 0.0, 0.0], // argmax 1 (accept)
            vec![0.0_f32, 0.0, 5.0, 0.0], // argmax 2 (accept)
            vec![0.0_f32, 0.0, 0.0, 9.0], // argmax 3 (reject 99, emit 3)
            vec![9.0_f32, 0.0, 0.0, 0.0],
        ];
        let (acc, corr) = verify_speculative_greedy(&draft, &target_logits);
        assert_eq!(acc, 2);
        assert_eq!(corr, Some(3));
    }

    #[test]
    fn mtp_tree_verification_selects_longest_matching_branch() {
        let branches = vec![
            MtpTreeBranch { tokens: vec![1, 5] },
            MtpTreeBranch {
                tokens: vec![1, 2, 3],
            },
        ];
        let target_logits = vec![
            vec![0.0_f32, 5.0, 0.0, 0.0], // 1
            vec![0.0_f32, 0.0, 5.0, 0.0], // 2
            vec![0.0_f32, 0.0, 0.0, 5.0], // 3
            vec![5.0_f32, 0.0, 0.0, 0.0], // bonus 0
        ];
        let (matched, bonus) = verify_mtp_tree_greedy(&branches, &target_logits);
        assert_eq!(matched, vec![1, 2, 3]);
        assert_eq!(bonus, Some(0));
    }

    #[test]
    fn lossless_rejection_sampling_is_deterministic_and_bounded() {
        let draft = [1_u32, 2];
        let d_logits = vec![vec![1.0_f32, 3.0, 0.5], vec![0.2_f32, 0.3, 4.0]];
        let t_logits = vec![vec![1.0_f32, 2.8, 0.6], vec![0.1_f32, 0.4, 3.9]];
        let mut r1 = DeterministicRng::new(12345);
        let mut r2 = DeterministicRng::new(12345);
        let out1 =
            verify_speculative_lossless_rejection(&draft, &d_logits, &t_logits, 0.8, &mut r1)
                .expect("rejection run 1");
        let out2 =
            verify_speculative_lossless_rejection(&draft, &d_logits, &t_logits, 0.8, &mut r2)
                .expect("rejection run 2");
        assert_eq!(out1, out2);
        assert!(out1.0 <= 2);
        assert!(out1.1 < 3);
    }
}
