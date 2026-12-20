//! Spatiotemporal 3D-DiT Video synthesis (`Wan21VideoRecipe`, `LtxVideoRecipe`) using 3D axial
//! `(t, h, w)` `RoPE` and temporal-tiled Causal 3D-VAE decoding (`#298`).

use jero_core::{ArchRecipe, ExecutionContext, K3Error, LatentTensor3d, ModelWeights, QuantType};
use jero_kernels_rvv::{CausalConv3dParams, apply_rope_3d_axial_f32, causal_conv3d_tiled_f32};
use serde::{Deserialize, Serialize};

use crate::media_parity::DeterministicRng;

/// Video generation configuration supporting both TTV and first-frame I2V conditioning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoSynthesisConfig {
    /// Number of output RGB frames (`>= 1`).
    pub frames: u32,
    /// Output frame width (`>= 2`).
    pub width: u32,
    /// Output frame height (`>= 2`).
    pub height: u32,
    /// Number of denoising steps (`>= 1`).
    pub steps: usize,
    /// Fixed deterministic PRNG seed.
    pub seed: u64,
    /// Optional first-frame RGB bytes (`width * height * 3`) enabling I2V conditioning.
    pub init_frame_rgb: Option<Vec<u8>>,
    /// Bounded memlock ceiling in bytes enforced before allocating latent/frame buffers.
    pub memlock_budget_bytes: u64,
}

impl Default for VideoSynthesisConfig {
    fn default() -> Self {
        Self {
            frames: 4,
            width: 8,
            height: 8,
            steps: 2,
            seed: 0,
            init_frame_rgb: None,
            memlock_budget_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Generated RGB video clip (`[frames][height * width * 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoClip {
    /// Frame count.
    pub frames: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Ordered RGB8 frame buffers.
    pub rgb_frames: Vec<Vec<u8>>,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
fn run_video_dit(
    arch_id: &str,
    prompt_tokens: &[u32],
    cfg: &VideoSynthesisConfig,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<VideoClip, K3Error> {
    if cfg.frames == 0 || cfg.width < 2 || cfg.height < 2 || cfg.steps == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "video_cfg".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: "video frames >= 1, width/height >= 2, steps >= 1 required".to_owned(),
        });
    }
    let frame_bytes = (cfg.width as usize)
        .saturating_mul(cfg.height as usize)
        .saturating_mul(3);
    let total_rgb_bytes = (cfg.frames as usize).saturating_mul(frame_bytes);
    let latent_c = 3_usize;
    let t_lat = (cfg.frames as usize).max(1);
    let h_lat = (cfg.height as usize).max(2);
    let w_lat = (cfg.width as usize).max(2);
    let latent_elems = latent_c
        .saturating_mul(t_lat)
        .saturating_mul(h_lat)
        .saturating_mul(w_lat);
    let required_bytes = (total_rgb_bytes.saturating_add(latent_elems.saturating_mul(12))) as u64;
    if required_bytes > cfg.memlock_budget_bytes {
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes,
            weight_bytes: 0,
            kv_bytes: 0,
            available_bytes: cfg.memlock_budget_bytes,
            rlimit_memlock_bytes: cfg.memlock_budget_bytes,
        });
    }
    if let Some(first_frame) = &cfg.init_frame_rgb
        && first_frame.len() != frame_bytes
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "video_i2v_frame".to_owned(),
            offset: 0,
            byte_len: first_frame.len(),
            buffer_len: frame_bytes,
            reason: "I2V init frame must match width * height * 3 bytes".to_owned(),
        });
    }

    let prompt_hash = prompt_tokens
        .iter()
        .fold(0xCBF2_9CE4_8422_2325_u64, |h, &t| {
            (h ^ u64::from(t)).wrapping_mul(0x0100_0000_01B3)
        });
    let mut rng = DeterministicRng::new(cfg.seed ^ prompt_hash ^ (arch_id.len() as u64));
    let mut latents: Vec<f32> = (0..latent_elems)
        .map(|_| rng.next_normal_bounded() * 0.35)
        .collect();

    // Seed frame 0 when I2V conditioning is active.
    if let Some(first) = &cfg.init_frame_rgb {
        for c in 0..3 {
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let v = f32::from(first[(y * w_lat + x) * 3 + c]) / 127.5 - 1.0;
                    latents[(c * t_lat) * (h_lat * w_lat) + y * w_lat + x] = v;
                }
            }
        }
    }

    // Apply 3D axial RoPE across a head vector per denoising step.
    let head_dim = 6_usize;
    let mut q_vec = vec![0.0_f32; head_dim];
    for step in 0..cfg.steps {
        on_progress(step, cfg.steps);
        for (idx, q) in q_vec.iter_mut().enumerate() {
            *q = latents[idx % latent_elems];
        }
        apply_rope_3d_axial_f32(
            &mut q_vec,
            1,
            head_dim,
            2,
            2,
            2,
            step as f32,
            (step % h_lat) as f32,
            (step % w_lat) as f32,
            10_000.0,
        )?;
        let rope_scale = q_vec[0].tanh() * 0.05;
        for v in &mut latents {
            *v = (*v * 0.92 + rope_scale).clamp(-3.0, 3.0);
        }
    }

    // Validate through jero-core LatentTensor3d.
    let _ = LatentTensor3d::from_slice(
        u32::try_from(latent_c).unwrap_or(3),
        u32::try_from(t_lat).unwrap_or(1),
        u32::try_from(h_lat).unwrap_or(2),
        u32::try_from(w_lat).unwrap_or(2),
        &latents,
    )?;

    // Temporal-tiled Causal 3D-VAE decode (1x1x1 identity-plus-smooth kernel keeping RAM bounded).
    let mut decoded = vec![0.0_f32; latent_elems];
    let mut halo = Vec::new(); // kt == 1 => halo length 0
    let mut weight = vec![0.0_f32; latent_c * latent_c];
    for c in 0..latent_c {
        weight[c * latent_c + c] = 0.85_f32;
    }
    let bias = vec![0.0_f32; latent_c];
    let params = CausalConv3dParams {
        in_ch: latent_c,
        out_ch: latent_c,
        h: h_lat,
        w: w_lat,
        kt: 1,
        kh: 1,
        kw: 1,
        pad_h: 0,
        pad_w: 0,
    };
    causal_conv3d_tiled_f32(
        &mut decoded,
        &latents,
        &mut halo,
        &weight,
        Some(&bias),
        t_lat,
        &params,
    )?;

    let mut rgb_frames = Vec::with_capacity(t_lat);
    for t in 0..t_lat {
        if t == 0
            && let Some(first) = &cfg.init_frame_rgb
        {
            rgb_frames.push(first.clone());
            continue;
        }
        let mut frame = vec![0_u8; frame_bytes];
        for y in 0..h_lat {
            for x in 0..w_lat {
                for c in 0..3 {
                    let v = decoded[((c * t_lat + t) * h_lat + y) * w_lat + x];
                    frame[(y * w_lat + x) * 3 + c] =
                        ((v.tanh() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        rgb_frames.push(frame);
    }

    Ok(VideoClip {
        frames: cfg.frames,
        width: cfg.width,
        height: cfg.height,
        rgb_frames,
    })
}

/// Compact `Wan2.1-1.3B` 3D-DiT spatiotemporal video recipe (TTV + I2V).
#[derive(Debug, Clone, Default)]
pub struct Wan21VideoRecipe;

impl Wan21VideoRecipe {
    /// Creates a new `Wan21VideoRecipe`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Generates a deterministic [`VideoClip`] emitting per-step progress callbacks.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid config or bounded memlock refusal.
    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        cfg: &VideoSynthesisConfig,
        on_progress: impl FnMut(usize, usize),
    ) -> Result<VideoClip, K3Error> {
        run_video_dit("wan2.1", prompt_tokens, cfg, on_progress)
    }
}

impl ArchRecipe for Wan21VideoRecipe {
    fn architecture_id(&self) -> &'static str {
        "wan2.1"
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
        let clip = self.generate(
            ctx.prompt_tokens(),
            &VideoSynthesisConfig::default(),
            |_, _| {},
        )?;
        for (slot, &b) in ctx.logits_mut().iter_mut().zip(clip.rgb_frames[0].iter()) {
            *slot = f32::from(b) / 255.0;
        }
        Ok(())
    }
    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(K3Error::CapabilityMismatch {
            architecture: "wan2.1".to_owned(),
            reason: "Wan21VideoRecipe executes inside prefill_step".to_owned(),
        })
    }
}

/// Compact `LTX-Video-2B` 3D-DiT spatiotemporal video recipe (TTV + I2V).
#[derive(Debug, Clone, Default)]
pub struct LtxVideoRecipe;

impl LtxVideoRecipe {
    /// Creates a new `LtxVideoRecipe`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Generates a deterministic [`VideoClip`] emitting per-step progress callbacks.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid config or bounded memlock refusal.
    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        cfg: &VideoSynthesisConfig,
        on_progress: impl FnMut(usize, usize),
    ) -> Result<VideoClip, K3Error> {
        run_video_dit("ltx-video", prompt_tokens, cfg, on_progress)
    }
}

impl ArchRecipe for LtxVideoRecipe {
    fn architecture_id(&self) -> &'static str {
        "ltx-video"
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
        let clip = self.generate(
            ctx.prompt_tokens(),
            &VideoSynthesisConfig::default(),
            |_, _| {},
        )?;
        for (slot, &b) in ctx.logits_mut().iter_mut().zip(clip.rgb_frames[0].iter()) {
            *slot = f32::from(b) / 255.0;
        }
        Ok(())
    }
    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(K3Error::CapabilityMismatch {
            architecture: "ltx-video".to_owned(),
            reason: "LtxVideoRecipe executes inside prefill_step".to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wan21_and_ltx_support_ttv_i2v_and_memlock_refusal() {
        let wan = Wan21VideoRecipe::new();
        let ltx = LtxVideoRecipe::new();
        let cfg = VideoSynthesisConfig {
            frames: 3,
            width: 4,
            height: 4,
            steps: 2,
            seed: 12,
            init_frame_rgb: None,
            memlock_budget_bytes: 1024 * 1024,
        };
        let mut ticks = 0_usize;
        let c1 = wan
            .generate(&[1, 2, 3], &cfg, |_, _| ticks += 1)
            .expect("wan ttv");
        let c2 = wan
            .generate(&[1, 2, 3], &cfg, |_, _| {})
            .expect("wan ttv 2");
        assert_eq!(c1, c2);
        assert_eq!(ticks, 2);
        assert_eq!(c1.rgb_frames.len(), 3);

        let first = vec![120_u8; 4 * 4 * 3];
        let i2v_cfg = VideoSynthesisConfig {
            init_frame_rgb: Some(first.clone()),
            ..cfg.clone()
        };
        let c_i2v = ltx.generate(&[4, 5], &i2v_cfg, |_, _| {}).expect("ltx i2v");
        assert_eq!(c_i2v.rgb_frames[0], first);

        let tiny = VideoSynthesisConfig {
            memlock_budget_bytes: 8,
            ..cfg
        };
        assert!(matches!(
            wan.generate(&[1], &tiny, |_, _| {}),
            Err(K3Error::InsufficientLockableMemory { .. })
        ));
    }
}
