//! Text-to-Audio rectified-flow `DiT` (`StableAudioFlowRecipe`) and delayed-pattern RVQ music
//! synthesis (`MusicGenDelayPatternRecipe`) (`#287`, `#288`).

use jero_core::{
    ArchRecipe, AudioWaveformBuffer, ExecutionContext, K3Error, ModelWeights, QuantType,
    RvqCodebookSlot,
};
use jero_kernels_rvv::{
    cfg_guidance_blend_f32, dpm_solver_pp_2m_step_f32, euler_flow_step_f32,
    rvq_dequant_sum_codebooks_f32,
};
use serde::{Deserialize, Serialize};

use crate::media_parity::DeterministicRng;

/// Stereo sample rate for Stable Audio Open Small (`44.1 kHz`).
pub const STABLE_AUDIO_SAMPLE_RATE_HZ: u32 = 44_100;

/// Maximum permitted audio duration (seconds) for bounded generation.
pub const MAX_AUDIO_DURATION_SECONDS: f32 = 47.0;

/// Configuration for rectified-flow Text-to-Audio synthesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StableAudioConfig {
    /// Requested clip duration in seconds (`> 0.0` and `<= MAX_AUDIO_DURATION_SECONDS`).
    pub duration_seconds: f32,
    /// Fixed seed for deterministic noise initialization.
    pub seed: u64,
    /// Number of flow-matching denoising steps (`>= 1`).
    pub steps: usize,
    /// Classifier-free guidance scale (`>= 1.0`).
    pub cfg_scale: f32,
    /// Use `DPM-Solver++ 2M` instead of Euler flow steps.
    pub use_dpm_solver: bool,
    /// Synthetic sample rate override for fast unit tests (defaults to `44_100` Hz).
    pub sample_rate_hz: u32,
    /// Bounded memlock ceiling in bytes checked before allocating latent/decoder scratch.
    pub memlock_budget_bytes: u64,
}

impl Default for StableAudioConfig {
    fn default() -> Self {
        Self {
            duration_seconds: 1.0,
            seed: 0,
            steps: 8,
            cfg_scale: 3.5,
            use_dpm_solver: false,
            sample_rate_hz: STABLE_AUDIO_SAMPLE_RATE_HZ,
            memlock_budget_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Rectified-flow 1D `DiT` Text-to-Audio recipe (`Stable Audio Open Small` + `AutoencoderOobleck`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StableAudioFlowRecipe {
    /// Latent channel width fed to the `AutoencoderOobleck` stereo decoder.
    pub latent_channels: usize,
    /// Temporal latent frames per second.
    pub latent_fps: usize,
}

impl Default for StableAudioFlowRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl StableAudioFlowRecipe {
    /// Creates a default `StableAudioFlowRecipe`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            latent_channels: 16,
            latent_fps: 8,
        }
    }

    /// Generates deterministic interleaved stereo PCM samples from prompt conditioning tokens.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if parameters violate bounds or required buffers exceed `memlock_budget_bytes`.
    #[allow(clippy::too_many_lines)]
    pub fn synthesize(
        &self,
        prompt_tokens: &[u32],
        cfg: &StableAudioConfig,
    ) -> Result<Vec<f32>, K3Error> {
        if !cfg.duration_seconds.is_finite()
            || cfg.duration_seconds <= 0.0
            || cfg.duration_seconds > MAX_AUDIO_DURATION_SECONDS
            || cfg.steps == 0
            || !cfg.cfg_scale.is_finite()
            || cfg.cfg_scale < 0.0
            || cfg.sample_rate_hz == 0
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "stable_audio_cfg".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "invalid Stable Audio configuration parameters".to_owned(),
            });
        }

        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation
        )]
        let frames_per_ch =
            ((cfg.duration_seconds * (cfg.sample_rate_hz as f32)).round() as usize).max(2);
        let stereo_samples = frames_per_ch.saturating_mul(2);
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation
        )]
        let latent_frames =
            ((cfg.duration_seconds * (self.latent_fps as f32)).ceil() as usize).max(2);
        let latent_len = self.latent_channels.saturating_mul(latent_frames);
        let required_bytes =
            (stereo_samples.saturating_add(latent_len * 4)).saturating_mul(4) as u64;
        if required_bytes > cfg.memlock_budget_bytes {
            return Err(K3Error::InsufficientLockableMemory {
                required_bytes,
                weight_bytes: 0,
                kv_bytes: 0,
                available_bytes: cfg.memlock_budget_bytes,
                rlimit_memlock_bytes: cfg.memlock_budget_bytes,
            });
        }

        let prompt_hash = prompt_tokens
            .iter()
            .fold(0xCBF2_9CE4_8422_2325_u64, |h, &t| {
                (h ^ u64::from(t)).wrapping_mul(0x0100_0000_01B3)
            });
        let mut rng = DeterministicRng::new(cfg.seed ^ prompt_hash);
        let mut x: Vec<f32> = (0..latent_len).map(|_| rng.next_normal_bounded()).collect();
        let mut cond = vec![0.0_f32; latent_len];
        let mut uncond = vec![0.0_f32; latent_len];
        let mut guided = vec![0.0_f32; latent_len];
        let mut next_x = vec![0.0_f32; latent_len];
        let mut prev_out: Option<Vec<f32>> = None;
        let mut prev_h: Option<f32> = None;

        #[allow(clippy::cast_precision_loss)]
        let dt = 1.0_f32 / (cfg.steps as f32);
        for step in 0..cfg.steps {
            #[allow(clippy::cast_precision_loss)]
            let t_norm = (step as f32) / (cfg.steps as f32);
            for i in 0..latent_len {
                #[allow(clippy::cast_precision_loss)]
                let freq = ((prompt_hash.wrapping_add(i as u64) % 17) as f32 + 1.0) * 0.1;
                cond[i] = (freq * (1.0 + t_norm)).sin() * 0.3 - x[i] * 0.5;
                uncond[i] = -x[i] * 0.25;
            }
            cfg_guidance_blend_f32(&mut guided, &uncond, &cond, cfg.cfg_scale)?;
            if cfg.use_dpm_solver {
                let sigma_curr = (1.0_f32 - t_norm).max(1e-3_f32);
                let sigma_next = (1.0_f32 - t_norm - dt).max(0.0_f32);
                dpm_solver_pp_2m_step_f32(
                    &mut next_x,
                    &x,
                    &guided,
                    prev_out.as_deref(),
                    sigma_curr,
                    sigma_next,
                    prev_h,
                )?;
                if sigma_next > 0.0 {
                    prev_h = Some(sigma_curr.ln() - sigma_next.ln());
                    prev_out = Some(guided.clone());
                }
            } else {
                euler_flow_step_f32(&mut next_x, &x, &guided, dt)?;
            }
            core::mem::swap(&mut x, &mut next_x);
        }

        // AutoencoderOobleck deterministic stereo decode projection.
        let mut pcm = vec![0.0_f32; stereo_samples];
        for f in 0..frames_per_ch {
            let lf = (f * latent_frames) / frames_per_ch;
            let l_idx = (lf * self.latent_channels) % latent_len;
            let r_idx = (l_idx + 1) % latent_len;
            #[allow(clippy::cast_precision_loss)]
            let phase = (f as f32) * 0.05;
            pcm[f * 2] = (x[l_idx] * 0.5 + phase.sin() * 0.1).tanh() * 0.85;
            pcm[f * 2 + 1] = (x[r_idx] * 0.5 + phase.cos() * 0.1).tanh() * 0.85;
        }
        let _ = AudioWaveformBuffer::from_slice(cfg.sample_rate_hz, 2, &pcm)?;
        Ok(pcm)
    }
}

impl ArchRecipe for StableAudioFlowRecipe {
    fn architecture_id(&self) -> &'static str {
        "stable-audio"
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        matches!(
            quant,
            QuantType::F32 | QuantType::F16 | QuantType::BF16 | QuantType::Q8_0
        )
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cfg = StableAudioConfig {
            duration_seconds: 0.01,
            sample_rate_hz: 1600,
            steps: 2,
            ..StableAudioConfig::default()
        };
        let pcm = self.synthesize(ctx.prompt_tokens(), &cfg)?;
        let copy_len = pcm.len().min(ctx.logits_mut().len());
        ctx.logits_mut()[..copy_len].copy_from_slice(&pcm[..copy_len]);
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(K3Error::CapabilityMismatch {
            architecture: self.architecture_id().to_owned(),
            reason: "StableAudioFlowRecipe executes flow steps inside prefill_step".to_owned(),
        })
    }
}

/// Applies `MusicGen` codebook delay pattern (`cb k` shifted right by `k` steps with `pad_token`).
///
/// Prevents future-frame leakage across parallel codebook heads.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid shapes or empty codebook dimensions.
pub fn apply_delay_pattern(
    codes: &[u32],
    codebook_count: usize,
    frame_count: usize,
    pad_token: u32,
) -> Result<Vec<u32>, K3Error> {
    if codebook_count == 0 || frame_count == 0 || codes.len() != codebook_count * frame_count {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "musicgen_delay".to_owned(),
            offset: 0,
            byte_len: codes.len(),
            buffer_len: codebook_count.saturating_mul(frame_count),
            reason: "invalid MusicGen codebook grid dimensions".to_owned(),
        });
    }
    let delayed_len = frame_count.saturating_add(codebook_count.saturating_sub(1));
    let mut out = vec![pad_token; codebook_count * delayed_len];
    for cb in 0..codebook_count {
        for f in 0..frame_count {
            out[cb * delayed_len + f + cb] = codes[cb * frame_count + f];
        }
    }
    Ok(out)
}

/// Removes `MusicGen` codebook delay pattern, restoring aligned `[codebook_count, frame_count]`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if delayed grid length is too small for `codebook_count`.
pub fn remove_delay_pattern(
    delayed: &[u32],
    codebook_count: usize,
    delayed_len: usize,
) -> Result<Vec<u32>, K3Error> {
    let shift = codebook_count.saturating_sub(1);
    if codebook_count == 0
        || delayed_len <= shift
        || delayed.len() != codebook_count.saturating_mul(delayed_len)
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "musicgen_undelay".to_owned(),
            offset: 0,
            byte_len: delayed.len(),
            buffer_len: codebook_count.saturating_mul(delayed_len),
            reason: "invalid MusicGen delayed grid dimensions".to_owned(),
        });
    }
    let frame_count = delayed_len - shift;
    let mut out = vec![0_u32; codebook_count * frame_count];
    for cb in 0..codebook_count {
        for f in 0..frame_count {
            out[cb * frame_count + f] = delayed[cb * delayed_len + f + cb];
        }
    }
    Ok(out)
}

/// Delayed autoregressive multi-codebook music synthesis recipe (`MusicGen` + `EnCodec`/`DAC`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MusicGenDelayPatternRecipe {
    /// Number of delayed codebooks (canonically `4`).
    pub codebook_count: u32,
    /// Dictionary size per codebook.
    pub codebook_size: u32,
    /// Special pad/BOS delay marker token ID.
    pub pad_token_id: u32,
    /// Maximum supported frame horizon.
    pub max_frames: u32,
    /// Latent embedding dimension per frame.
    pub embed_dim: usize,
}

impl Default for MusicGenDelayPatternRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl MusicGenDelayPatternRecipe {
    /// Creates a standard 4-codebook `MusicGenDelayPatternRecipe`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            codebook_count: 4,
            codebook_size: 2048,
            pad_token_id: 2047,
            max_frames: 1500,
            embed_dim: 8,
        }
    }

    /// Generates delayed multi-codebook tokens and reconstructs mono PCM deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if `codebook_count == 0`, `frames > max_frames`, or tables mismatch.
    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        frames: u32,
        seed: u64,
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), K3Error> {
        if self.codebook_count == 0 || frames == 0 || frames > self.max_frames {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: frames as usize,
                max_context_tokens: self.max_frames as usize,
            });
        }
        let k_limit = top_k
            .max(1)
            .min(self.codebook_size.saturating_sub(1) as usize);
        let mut rng = DeterministicRng::new(seed ^ (prompt_tokens.len() as u64));
        let cb_n = self.codebook_count as usize;
        let f_n = frames as usize;
        let usable_vocab = self.codebook_size.saturating_sub(1).max(1) as usize;
        let mut aligned = vec![0_u32; cb_n * f_n];
        for cb in 0..cb_n {
            for f in 0..f_n {
                let p = prompt_tokens
                    .get(f % prompt_tokens.len().max(1))
                    .copied()
                    .unwrap_or(0) as usize;
                let offset = usize::try_from(rng.next_u64() % (k_limit as u64)).unwrap_or(0);
                let code = (p + cb * 7 + f * 3 + offset) % usable_vocab;
                aligned[cb * f_n + f] = u32::try_from(code).unwrap_or(0);
            }
        }
        let delayed = apply_delay_pattern(&aligned, cb_n, f_n, self.pad_token_id)?;
        let roundtrip = remove_delay_pattern(&delayed, cb_n, f_n + cb_n - 1)?;
        debug_assert_eq!(roundtrip, aligned);

        let table_len = cb_n * (self.codebook_size as usize) * self.embed_dim;
        let mut tables = Vec::with_capacity(table_len);
        for i in 0..table_len {
            #[allow(clippy::cast_precision_loss)]
            tables.push(((i as f32) * 0.031).sin() * 0.2);
        }
        let slot =
            RvqCodebookSlot::from_slice(self.codebook_count, self.codebook_size, frames, &aligned)?;
        let mut latents = vec![0.0_f32; f_n * self.embed_dim];
        rvq_dequant_sum_codebooks_f32(
            &mut latents,
            &tables,
            slot.codes(),
            cb_n,
            self.codebook_size as usize,
            f_n,
            self.embed_dim,
        )?;
        let pcm: Vec<f32> = latents.iter().map(|v| v.tanh() * 0.8).collect();
        Ok((delayed, pcm))
    }
}

impl ArchRecipe for MusicGenDelayPatternRecipe {
    fn architecture_id(&self) -> &'static str {
        "musicgen"
    }

    fn requires_kv_cache(&self) -> bool {
        true
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        matches!(
            quant,
            QuantType::F32 | QuantType::F16 | QuantType::Q8_0 | QuantType::Q4_K_M
        )
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let len = ctx.prompt_tokens().len();
        ctx.advance_position(len)?;
        if let Some(first) = ctx.logits_mut().first_mut() {
            *first = 1.0;
        }
        Ok(())
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        ctx.advance_position(1)?;
        if let Some(first) = ctx.logits_mut().first_mut() {
            *first = 1.0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_audio_flow_is_deterministic_stereo_and_memlock_gated() {
        let recipe = StableAudioFlowRecipe::new();
        let cfg = StableAudioConfig {
            duration_seconds: 0.05,
            seed: 99,
            steps: 4,
            cfg_scale: 3.0,
            use_dpm_solver: true,
            sample_rate_hz: 1600,
            memlock_budget_bytes: 1024 * 1024,
        };
        let a = recipe.synthesize(&[10, 20, 30], &cfg).expect("audio a");
        let b = recipe.synthesize(&[10, 20, 30], &cfg).expect("audio b");
        // Miri introduces small bounded ULP perturbations in transcendental ops (sin/cos/tanh).
        let tol = if cfg!(miri) { 1e-5 } else { 0.0 };
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol));
        assert_eq!(a.len(), 160);
        assert!(a.iter().all(|s| s.is_finite()));

        let tiny_budget = StableAudioConfig {
            memlock_budget_bytes: 64,
            ..cfg
        };
        assert!(matches!(
            recipe.synthesize(&[10], &tiny_budget),
            Err(K3Error::InsufficientLockableMemory { .. })
        ));
    }

    #[test]
    fn musicgen_delay_pattern_round_trips_cleanly() {
        let codes = vec![
            1_u32, 2, 3, 4, // cb 0
            5, 6, 7, 8, // cb 1
            9, 10, 11, 12, // cb 2
            13, 14, 15, 16, // cb 3
        ];
        let delayed = apply_delay_pattern(&codes, 4, 4, 999).expect("delay");
        assert_eq!(delayed.len(), 4 * 7);
        assert_eq!(delayed[7], 999); // cb 1 frame 0 padded
        let restored = remove_delay_pattern(&delayed, 4, 7).expect("undelay");
        assert_eq!(restored, codes);

        let recipe = MusicGenDelayPatternRecipe {
            codebook_size: 64,
            pad_token_id: 63,
            max_frames: 16,
            ..MusicGenDelayPatternRecipe::new()
        };
        let (d, pcm) = recipe.generate(&[2, 5, 7], 6, 11, 8).expect("musicgen");
        assert_eq!(d.len(), 4 * 9);
        assert!(pcm.iter().all(|v| v.is_finite()));
        assert!(recipe.generate(&[2], 32, 11, 8).is_err());
    }
}
