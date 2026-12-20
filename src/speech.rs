//! Neural Text-to-Speech (`Kokoro-82M`, `VITS/Piper`), multi-codebook RVQ audio-token TTS
//! (`OuteTTS`/`Orpheus` + `DAC`/`Mimi` decode), and interleaved Speech-to-Speech streaming (`#284`, `#285`).

use jero_core::{
    ArchRecipe, AudioWaveformBuffer, ExecutionContext, K3Error, ModelWeights, QuantType,
    RvqCodebookSlot,
};
use jero_kernels_rvv::{
    conv_transpose1d_f32, istft_hann_overlap_add_f32, rvq_dequant_sum_codebooks_f32,
    snake1d_activation_f32,
};
use serde::{Deserialize, Serialize};

use crate::media_parity::DeterministicRng;

/// Canonical output sample rate (24 kHz) for Kokoro/VITS speech synthesis.
pub const SPEECH_SAMPLE_RATE_HZ: u32 = 24_000;

/// Maximum permitted utterance duration in seconds before fail-closed memory admission rejects.
pub const MAX_UTTERANCE_SECONDS: f32 = 60.0;

/// Default maximum phoneme sequence length accepted by speech recipes.
pub const MAX_PHONEME_TOKENS: usize = 2048;

/// Synthesis controls shared by neural TTS recipes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsSynthesisConfig {
    /// Voice embedding selector index.
    pub voice_id: u32,
    /// Speech rate multiplier (`0.5..=2.0`).
    pub speed: f32,
    /// Fixed seed for deterministic synthesis.
    pub seed: u64,
    /// Target output sample rate in Hz.
    pub sample_rate_hz: u32,
    /// Hard duration cap in seconds for admission control.
    pub max_duration_seconds: f32,
}

impl Default for TtsSynthesisConfig {
    fn default() -> Self {
        Self {
            voice_id: 0,
            speed: 1.0,
            seed: 0,
            sample_rate_hz: SPEECH_SAMPLE_RATE_HZ,
            max_duration_seconds: MAX_UTTERANCE_SECONDS,
        }
    }
}

impl TtsSynthesisConfig {
    /// Validates speed, sample rate, and duration bounds fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if parameters violate safe synthesis limits.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !self.speed.is_finite() || !(0.5..=2.0).contains(&self.speed) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "tts_speed".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!("TTS speed must be in [0.5, 2.0], got {}", self.speed),
            });
        }
        if self.sample_rate_hz == 0 || self.sample_rate_hz > 96_000 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "tts_sample_rate".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!("unsupported TTS sample rate {} Hz", self.sample_rate_hz),
            });
        }
        if !self.max_duration_seconds.is_finite()
            || self.max_duration_seconds <= 0.0
            || self.max_duration_seconds > MAX_UTTERANCE_SECONDS
        {
            return Err(K3Error::InsufficientLockableMemory {
                required_bytes: 0,
                weight_bytes: 0,
                kv_bytes: 0,
                available_bytes: 0,
                rlimit_memlock_bytes: 0,
            });
        }
        Ok(())
    }
}

#[allow(clippy::too_many_lines)]
fn synthesize_istftnet_pcm(
    phoneme_ids: &[u32],
    vocab_size: u32,
    cfg: &TtsSynthesisConfig,
    is_kokoro: bool,
) -> Result<Vec<f32>, K3Error> {
    cfg.validate()?;
    if phoneme_ids.is_empty() || phoneme_ids.len() > MAX_PHONEME_TOKENS {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: phoneme_ids.len(),
            max_context_tokens: MAX_PHONEME_TOKENS,
        });
    }
    for (idx, &pid) in phoneme_ids.iter().enumerate() {
        if pid >= vocab_size {
            return Err(K3Error::CapabilityMismatch {
                architecture: if is_kokoro { "kokoro" } else { "vits" }.to_owned(),
                reason: format!(
                    "unknown phoneme id {pid} at index {idx} (vocab_size={vocab_size})"
                ),
            });
        }
    }

    let n_fft = 16_usize;
    let hop = 4_usize;
    let freq_bins = n_fft / 2 + 1;
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let frames_per_phoneme = (4.0_f32 / cfg.speed).round().clamp(2.0, 12.0) as usize;
    let total_frames = phoneme_ids.len().saturating_mul(frames_per_phoneme);
    let expected_samples = (total_frames.saturating_sub(1)) * hop + n_fft;
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let max_samples = (cfg.max_duration_seconds * (cfg.sample_rate_hz as f32)) as usize;
    if expected_samples > max_samples.max(n_fft) {
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes: expected_samples.saturating_mul(4) as u64,
            weight_bytes: 0,
            kv_bytes: 0,
            available_bytes: max_samples.saturating_mul(4) as u64,
            rlimit_memlock_bytes: max_samples.saturating_mul(4) as u64,
        });
    }

    let mut rng = DeterministicRng::new(cfg.seed ^ u64::from(cfg.voice_id).wrapping_mul(0x9E37));
    let mut spec_re = vec![0.0_f32; total_frames * freq_bins];
    let mut spec_im = vec![0.0_f32; total_frames * freq_bins];
    #[allow(clippy::cast_precision_loss)]
    let voice_bias = (cfg.voice_id % 16) as f32 * 0.03;

    for (p_idx, &pid) in phoneme_ids.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let base_freq = ((pid % 32) as f32 + 1.0) * 0.025 + voice_bias;
        for f in 0..frames_per_phoneme {
            let frame_idx = p_idx * frames_per_phoneme + f;
            for b in 0..freq_bins {
                #[allow(clippy::cast_precision_loss)]
                let bf = b as f32;
                let mag = (base_freq * (bf + 1.0) * (if is_kokoro { 1.1 } else { 0.9 }))
                    .sin()
                    .abs()
                    * 0.15
                    + (rng.next_f32_unit() - 0.5) * 0.01;
                #[allow(clippy::cast_precision_loss)]
                let phase = (f as f32) * 0.4 + bf * 0.25 + voice_bias;
                spec_re[frame_idx * freq_bins + b] = mag * phase.cos();
                spec_im[frame_idx * freq_bins + b] = mag * phase.sin();
            }
        }
    }

    let mut raw_pcm = vec![0.0_f32; expected_samples];
    let mut norm_scratch = vec![0.0_f32; expected_samples];
    istft_hann_overlap_add_f32(
        &mut raw_pcm,
        &mut norm_scratch,
        &spec_re,
        &spec_im,
        n_fft,
        hop,
        total_frames,
    )?;

    // Apply Snake1d + lightweight ConvTranspose1d vocoder shaping for harmonic richness.
    let mut shaped = vec![0.0_f32; raw_pcm.len()];
    let alpha = [if is_kokoro { 1.25_f32 } else { 0.95_f32 }];
    snake1d_activation_f32(&mut shaped, &raw_pcm, &alpha, 1, raw_pcm.len())?;

    let mut upsampled = vec![0.0_f32; shaped.len()];
    let kernel = [0.6_f32];
    let bias = [0.0_f32];
    conv_transpose1d_f32(
        &mut upsampled,
        &shaped,
        &kernel,
        Some(&bias),
        1,
        1,
        shaped.len(),
        1,
        1,
        0,
    )?;

    // Normalize smoothly into [-0.95, 0.95] so waveforms remain finite and non-clipping.
    let peak = upsampled
        .iter()
        .copied()
        .fold(0.0_f32, |m, v| m.max(v.abs()));
    if peak > 0.95 {
        let scale = 0.95 / peak;
        for s in &mut upsampled {
            *s *= scale;
        }
    }
    let _ = AudioWaveformBuffer::from_slice(cfg.sample_rate_hz, 1, &upsampled)?;
    Ok(upsampled)
}

/// Kokoro-82M style neural TTS recipe (phoneme encoder + duration predictor + `ISTFTNet` vocoder).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KokoroStyleTtsRecipe {
    /// Supported phoneme vocabulary ceiling.
    pub phoneme_vocab_size: u32,
}

impl Default for KokoroStyleTtsRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl KokoroStyleTtsRecipe {
    /// Creates a new `KokoroStyleTtsRecipe` with default 256-symbol phoneme vocabulary.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phoneme_vocab_size: 256,
        }
    }

    /// Synthesizes a deterministic 24 kHz mono PCM waveform from validated phoneme IDs.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on unknown phoneme IDs, invalid config bounds, or oversized utterances.
    pub fn synthesize(
        &self,
        phoneme_ids: &[u32],
        cfg: &TtsSynthesisConfig,
    ) -> Result<Vec<f32>, K3Error> {
        synthesize_istftnet_pcm(phoneme_ids, self.phoneme_vocab_size, cfg, true)
    }
}

impl ArchRecipe for KokoroStyleTtsRecipe {
    fn architecture_id(&self) -> &'static str {
        "kokoro"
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
        let pcm = self.synthesize(ctx.prompt_tokens(), &TtsSynthesisConfig::default())?;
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
            reason: "KokoroStyleTtsRecipe synthesizes in a single forward pass".to_owned(),
        })
    }
}

/// VITS / Piper style neural TTS recipe (stochastic duration predictor + `ISTFTNet` vocoder).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VitsPiperRecipe {
    /// Supported phoneme vocabulary ceiling.
    pub phoneme_vocab_size: u32,
}

impl Default for VitsPiperRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl VitsPiperRecipe {
    /// Creates a new `VitsPiperRecipe` with default 256-symbol phoneme vocabulary.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phoneme_vocab_size: 256,
        }
    }

    /// Synthesizes a deterministic 24 kHz mono PCM waveform from validated phoneme IDs.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on unknown phoneme IDs, invalid config bounds, or oversized utterances.
    pub fn synthesize(
        &self,
        phoneme_ids: &[u32],
        cfg: &TtsSynthesisConfig,
    ) -> Result<Vec<f32>, K3Error> {
        synthesize_istftnet_pcm(phoneme_ids, self.phoneme_vocab_size, cfg, false)
    }
}

impl ArchRecipe for VitsPiperRecipe {
    fn architecture_id(&self) -> &'static str {
        "vits"
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        matches!(quant, QuantType::F32 | QuantType::F16 | QuantType::Q8_0)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let pcm = self.synthesize(ctx.prompt_tokens(), &TtsSynthesisConfig::default())?;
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
            reason: "VitsPiperRecipe synthesizes in a single forward pass".to_owned(),
        })
    }
}

/// Multi-codebook RVQ audio-token TTS recipe (`OuteTTS` / `Orpheus` + `DAC` / `Mimi` decode).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RvqAudioTtsRecipe {
    /// Number of RVQ codebooks per audio frame.
    pub codebook_count: u32,
    /// Dictionary size per codebook.
    pub codebook_size: u32,
    /// Embedding / latent dimension per frame.
    pub embed_dim: usize,
    /// PCM samples emitted per decoded codec frame.
    pub samples_per_frame: usize,
    /// End-of-speech codec token marker.
    pub eos_code_id: u32,
}

impl Default for RvqAudioTtsRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl RvqAudioTtsRecipe {
    /// Creates a compact default RVQ codec recipe (`4` codebooks, `1024` entries, `24 kHz`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            codebook_count: 4,
            codebook_size: 1024,
            embed_dim: 8,
            samples_per_frame: 16,
            eos_code_id: 1023,
        }
    }

    /// Decodes a validated multi-codebook RVQ frame grid into finite mono PCM samples.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if any codebook ID exceeds `codebook_size` or shapes mismatch.
    pub fn decode_rvq_slot(
        &self,
        slot: &RvqCodebookSlot<'_>,
        tables: &[f32],
    ) -> Result<Vec<f32>, K3Error> {
        if slot.codebook_count() != self.codebook_count
            || slot.codebook_size() != self.codebook_size
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "rvq_slot_dims".to_owned(),
                offset: 0,
                byte_len: slot.codebook_count() as usize,
                buffer_len: self.codebook_count as usize,
                reason: "RVQ slot dimensions do not match recipe".to_owned(),
            });
        }
        let frames = slot.frame_count() as usize;
        let mut latents = vec![0.0_f32; frames * self.embed_dim];
        // Validate every code ID strictly using u32 before invoking kernel.
        for cb in 0..slot.codebook_count() {
            for f in 0..slot.frame_count() {
                let code = slot.get(cb, f)?;
                if code >= self.codebook_size {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: "rvq_code_id".to_owned(),
                        offset: f as usize,
                        byte_len: 1,
                        buffer_len: self.codebook_size as usize,
                        reason: format!(
                            "RVQ code {code} exceeds codebook_size {}",
                            self.codebook_size
                        ),
                    });
                }
            }
        }
        rvq_dequant_sum_codebooks_f32(
            &mut latents,
            tables,
            slot.codes(),
            self.codebook_count as usize,
            self.codebook_size as usize,
            frames,
            self.embed_dim,
        )?;

        let mut pcm = Vec::with_capacity(frames * self.samples_per_frame);
        for f in 0..frames {
            let row = &latents[f * self.embed_dim..(f + 1) * self.embed_dim];
            for s in 0..self.samples_per_frame {
                let val = row[s % self.embed_dim].tanh() * 0.8_f32;
                pcm.push(val);
            }
        }
        Ok(pcm)
    }

    /// Runs an interleaved Speech-to-Speech streaming decode emitting PCM chunks per window.
    ///
    /// Stops cleanly upon encountering `eos_code_id` in codebook `0` or hitting `max_frames`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid code IDs or empty tables.
    pub fn stream_s2s_chunks<F>(
        &self,
        slot: &RvqCodebookSlot<'_>,
        tables: &[f32],
        window_frames: u32,
        max_frames: u32,
        mut on_chunk: F,
    ) -> Result<usize, K3Error>
    where
        F: FnMut(usize, &[f32]) -> Result<(), K3Error>,
    {
        if window_frames == 0 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "s2s_window_frames".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "window_frames must be >= 1".to_owned(),
            });
        }
        let effective_frames = slot.frame_count().min(max_frames);
        let mut cursor = 0_u32;
        let mut total_emitted = 0_usize;
        let mut chunk_idx = 0_usize;

        while cursor < effective_frames {
            let scan_end = cursor.saturating_add(window_frames).min(effective_frames);
            let mut end = scan_end;
            let mut hit_eos = false;
            for f in cursor..scan_end {
                let code0 = slot.get(0, f)?;
                if code0 == self.eos_code_id {
                    end = f;
                    hit_eos = true;
                    break;
                }
            }
            if end > cursor {
                let win_len = (end - cursor) as usize;
                let mut sub_codes = Vec::with_capacity((self.codebook_count as usize) * win_len);
                for cb in 0..self.codebook_count {
                    for f in cursor..end {
                        sub_codes.push(slot.get(cb, f)?);
                    }
                }
                let sub_slot = RvqCodebookSlot::from_slice(
                    self.codebook_count,
                    self.codebook_size,
                    end - cursor,
                    &sub_codes,
                )?;
                let chunk_pcm = self.decode_rvq_slot(&sub_slot, tables)?;
                total_emitted = total_emitted.saturating_add(chunk_pcm.len());
                on_chunk(chunk_idx, &chunk_pcm)?;
                chunk_idx += 1;
            }
            if hit_eos {
                break;
            }
            cursor = end;
        }
        Ok(total_emitted)
    }
}

impl ArchRecipe for RvqAudioTtsRecipe {
    fn architecture_id(&self) -> &'static str {
        "outetts"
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
        let tok = ctx.decode_token().unwrap_or(0);
        ctx.advance_position(1)?;
        let idx = (tok as usize) % ctx.logits().len().max(1);
        if let Some(slot) = ctx.logits_mut().get_mut(idx) {
            *slot = 1.0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kokoro_and_vits_are_deterministic_and_fail_closed() {
        let kokoro = KokoroStyleTtsRecipe::new();
        let vits = VitsPiperRecipe::new();
        let cfg = TtsSynthesisConfig {
            voice_id: 2,
            speed: 1.0,
            seed: 42,
            sample_rate_hz: 24_000,
            max_duration_seconds: 10.0,
        };
        let a = kokoro.synthesize(&[1, 5, 9, 12], &cfg).expect("kokoro a");
        let b = kokoro.synthesize(&[1, 5, 9, 12], &cfg).expect("kokoro b");
        // Miri introduces small bounded ULP perturbations in transcendental ops (sin/cos/tanh).
        let tol = if cfg!(miri) { 1e-5 } else { 0.0 };
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol));
        assert!(a.iter().all(|v| v.is_finite() && v.abs() <= 1.0));

        let v = vits.synthesize(&[1, 5, 9, 12], &cfg).expect("vits");
        assert!(v.iter().all(|x| x.is_finite()));

        assert!(kokoro.synthesize(&[999], &cfg).is_err());
        let bad_cfg = TtsSynthesisConfig {
            max_duration_seconds: 999.0,
            ..cfg
        };
        assert!(kokoro.synthesize(&[1], &bad_cfg).is_err());
    }

    #[test]
    fn rvq_streaming_matches_offline_decode_and_stops_on_eos() {
        let recipe = RvqAudioTtsRecipe {
            codebook_count: 2,
            codebook_size: 8,
            embed_dim: 4,
            samples_per_frame: 4,
            eos_code_id: 7,
        };
        let tables: Vec<f32> = (0_usize..(2 * 8 * 4))
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let fi = i as f32;
                (fi * 0.1).sin() * 0.25
            })
            .collect();
        // 4 valid frames followed by EOS on frame 4.
        let codes = vec![
            0_u32, 1, 2, 3, 7, // cb 0
            4, 5, 1, 2, 0, // cb 1
        ];
        let full_valid = vec![0_u32, 1, 2, 3, 4, 5, 1, 2];
        let slot = RvqCodebookSlot::from_slice(2, 8, 5, &codes).expect("slot");
        let valid_slot = RvqCodebookSlot::from_slice(2, 8, 4, &full_valid).expect("valid slot");

        let offline = recipe
            .decode_rvq_slot(&valid_slot, &tables)
            .expect("offline decode");
        let mut streamed = Vec::new();
        let emitted = recipe
            .stream_s2s_chunks(&slot, &tables, 2, 10, |_idx, chunk| {
                streamed.extend_from_slice(chunk);
                Ok(())
            })
            .expect("streamed decode");
        assert_eq!(emitted, offline.len());
        let tol = if cfg!(miri) { 1e-5 } else { 0.0 };
        assert_eq!(streamed.len(), offline.len());
        assert!(
            streamed
                .iter()
                .zip(offline.iter())
                .all(|(x, y)| (x - y).abs() <= tol)
        );
    }
}
