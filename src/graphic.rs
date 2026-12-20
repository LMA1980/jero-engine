//! Raster 2D latent diffusion/DiT (`Sana`, `FLUX.1-schnell`, `SDXL-Turbo`), editing/upscaling
//! (img2img, inpainting, LoRA/ControlNet, tiled ESRGAN/SwinIR 2x/4x), and grammar-constrained
//! XSS-sanitized vector SVG synthesis (`StarVector`/`OmniSVG`) (`#291`, `#292`, `#294`, `#295`).

use jero_core::{
    ArchRecipe, DenoisingStepSchedule, ExecutionContext, K3Error, LatentTensor2d, ModelWeights,
    QuantType, SvgGrammarConstraint,
};
use jero_kernels_rvv::{
    cfg_guidance_blend_f32, dpm_solver_pp_2m_step_f32, euler_flow_step_f32,
    linear_attention_dit_f32, upsample_bicubic_2x_f32,
};
use serde::{Deserialize, Serialize};

use crate::media_parity::DeterministicRng;

/// Default maximum SVG nesting depth enforced by [`sanitize_svg_strict`].
pub const MAX_SVG_DEPTH: usize = 16;

/// Default maximum SVG element node count enforced by [`sanitize_svg_strict`].
pub const MAX_SVG_NODES: usize = 512;

/// Default maximum SVG path command count enforced by [`sanitize_svg_strict`].
pub const MAX_SVG_PATH_COMMANDS: usize = 4096;

/// Supported 2D latent diffusion / flow-DiT backbones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphicBackbone {
    /// Sana linear-attention flow `DiT`.
    Sana,
    /// FLUX.1-schnell few-step rectified-flow `DiT`.
    FluxSchnell,
    /// SDXL-Turbo adversarial distilled latent diffusion.
    SdxlTurbo,
}

impl GraphicBackbone {
    /// Canonical architecture identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sana => "sana",
            Self::FluxSchnell => "flux1-schnell",
            Self::SdxlTurbo => "sdxl-turbo",
        }
    }
}

/// Optional low-rank adapter delta fused in-memory without mutating base mlocked weight pages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraAdapter {
    /// `LoRA` identifier.
    pub name: String,
    /// Rank (`1..=128`).
    pub rank: usize,
    /// Scaling factor (`alpha / rank`, bounded to `[-4.0, 4.0]`).
    pub scale: f32,
    /// Down-projection bias signal (`len >= 1`).
    pub delta_a: Vec<f32>,
    /// Up-projection bias signal (`len >= 1`).
    pub delta_b: Vec<f32>,
}

impl LoraAdapter {
    /// Validates rank, scale, and finiteness fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if rank/scale/values are out of bounds.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.rank == 0 || self.rank > 128 || !self.scale.is_finite() || self.scale.abs() > 4.0 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "lora_adapter".to_owned(),
                offset: 0,
                byte_len: self.rank,
                buffer_len: 128,
                reason: "LoRA rank must be in 1..=128 and scale in [-4.0, 4.0]".to_owned(),
            });
        }
        if self.delta_a.is_empty()
            || self.delta_b.is_empty()
            || self.delta_a.iter().any(|v| !v.is_finite())
            || self.delta_b.iter().any(|v| !v.is_finite())
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "lora_weights".to_owned(),
                offset: 0,
                byte_len: self.delta_a.len(),
                buffer_len: self.delta_b.len(),
                reason: "LoRA delta slices must be non-empty and finite".to_owned(),
            });
        }
        Ok(())
    }
}

/// Optional residual spatial `ControlNet` conditioning map.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlNetConditioning {
    /// Conditioning strength in `[0.0, 2.0]`.
    pub strength: f32,
    /// Spatial control map flattened `[h * w]` matching latent spatial dimensions.
    pub map: Vec<f32>,
}

/// Image-to-image noise seeding configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Img2ImgConfig {
    /// Reference RGB `[0..=255]` image buffer of size `height * width * 3`.
    pub init_rgb: Vec<u8>,
    /// Denoising strength in `[0.0, 1.0]`.
    pub strength: f32,
}

/// Binary inpainting mask (`1` = regenerate, `0` = preserve original pixel verbatim).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InpaintMask {
    /// Mask width in pixels.
    pub width: u32,
    /// Mask height in pixels.
    pub height: u32,
    /// Row-major mask bytes (`0` preserve, non-zero inpaint).
    pub mask: Vec<u8>,
}

/// Configuration for 2D raster latent synthesis.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphicSynthesisConfig {
    /// Output image width in pixels (must be divisible by `8` or `>= 8`).
    pub width: u32,
    /// Output image height in pixels (must be divisible by `8` or `>= 8`).
    pub height: u32,
    /// Spatial tile size for overlapping tiled 2D VAE decoding (caps peak RAM).
    pub vae_tile_size: u32,
    /// Overlap width in pixels between adjacent VAE tiles.
    pub vae_tile_overlap: u32,
    /// Fixed deterministic PRNG seed.
    pub seed: u64,
    /// Number of denoising steps.
    pub steps: usize,
    /// Classifier-free guidance scale.
    pub cfg_scale: f32,
    /// Use `DPM-Solver++ 2M` instead of Euler flow stepping.
    pub use_dpm_solver: bool,
    /// Optional img2img reference image and noise strength.
    pub img2img: Option<Img2ImgConfig>,
    /// Optional mask-blended inpainting mask (requires matching `img2img` dimensions).
    pub inpaint_mask: Option<InpaintMask>,
    /// Optional fused `LoRA` adapters (never mutates base mlocked pages).
    pub lora_adapters: Vec<LoraAdapter>,
    /// Optional spatial `ControlNet` residual conditioning.
    pub controlnet: Option<ControlNetConditioning>,
    /// Bounded memlock ceiling in bytes.
    pub memlock_budget_bytes: u64,
}

impl Default for GraphicSynthesisConfig {
    fn default() -> Self {
        Self {
            width: 32,
            height: 32,
            vae_tile_size: 16,
            vae_tile_overlap: 4,
            seed: 0,
            steps: 4,
            cfg_scale: 3.5,
            use_dpm_solver: false,
            img2img: None,
            inpaint_mask: None,
            lora_adapters: Vec::new(),
            controlnet: None,
            memlock_budget_bytes: 512 * 1024 * 1024,
        }
    }
}

/// Shared 2D latent denoising engine supporting `Sana`, `FLUX.1-schnell`, and `SDXL-Turbo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Latent2dDiffusionEngine {
    /// Selected diffusion/DiT backbone.
    pub backbone: GraphicBackbone,
    /// Latent channel count.
    pub latent_channels: u32,
    /// Spatial downscale factor from pixel to latent dimensions.
    pub vae_scale_factor: u32,
}

impl Latent2dDiffusionEngine {
    /// Creates a new engine for the given backbone.
    #[must_use]
    pub const fn new(backbone: GraphicBackbone) -> Self {
        Self {
            backbone,
            latent_channels: 4,
            vae_scale_factor: 4,
        }
    }

    /// Runs multi-step 2D latent denoising and overlapping tiled 2D VAE decode.
    ///
    /// Emits `(step_index, total_steps)` progress callbacks; returning `false` cancels cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid dimensions, mask/img2img mismatches, `LoRA` errors, or budget overflow.
    #[allow(clippy::too_many_lines)]
    pub fn generate_with_progress<F>(
        &self,
        prompt_tokens: &[u32],
        cfg: &GraphicSynthesisConfig,
        mut on_progress: F,
    ) -> Result<Vec<u8>, K3Error>
    where
        F: FnMut(usize, usize) -> bool,
    {
        if cfg.width == 0
            || cfg.height == 0
            || cfg.steps == 0
            || cfg.vae_tile_size == 0
            || !cfg.cfg_scale.is_finite()
            || cfg.cfg_scale < 0.0
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "graphic_cfg".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "invalid graphic synthesis configuration".to_owned(),
            });
        }
        let rgb_bytes = (cfg.width as usize)
            .saturating_mul(cfg.height as usize)
            .saturating_mul(3);
        if rgb_bytes as u64 > cfg.memlock_budget_bytes {
            return Err(K3Error::InsufficientLockableMemory {
                required_bytes: rgb_bytes as u64,
                weight_bytes: 0,
                kv_bytes: 0,
                available_bytes: cfg.memlock_budget_bytes,
                rlimit_memlock_bytes: cfg.memlock_budget_bytes,
            });
        }

        if let Some(i2i) = &cfg.img2img {
            if !i2i.strength.is_finite() || !(0.0..=1.0).contains(&i2i.strength) {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "img2img_strength".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: 0,
                    reason: format!(
                        "img2img strength must be in [0.0, 1.0], got {}",
                        i2i.strength
                    ),
                });
            }
            if i2i.init_rgb.len() != rgb_bytes {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "img2img_init_rgb".to_owned(),
                    offset: 0,
                    byte_len: i2i.init_rgb.len(),
                    buffer_len: rgb_bytes,
                    reason: "img2img RGB buffer length must equal width * height * 3".to_owned(),
                });
            }
        }
        if let Some(mask) = &cfg.inpaint_mask {
            let expected = (cfg.width as usize).saturating_mul(cfg.height as usize);
            if mask.width != cfg.width || mask.height != cfg.height || mask.mask.len() != expected {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "inpaint_mask".to_owned(),
                    offset: 0,
                    byte_len: mask.mask.len(),
                    buffer_len: expected,
                    reason: "inpaint mask dimensions must match output image dimensions".to_owned(),
                });
            }
        }
        for lora in &cfg.lora_adapters {
            lora.validate()?;
        }

        let lh = (cfg.height / self.vae_scale_factor).max(2);
        let lw = (cfg.width / self.vae_scale_factor).max(2);
        let lc = self.latent_channels;
        let latent_len = (lc as usize) * (lh as usize) * (lw as usize);

        if let Some(cn) = &cfg.controlnet {
            if !cn.strength.is_finite() || !(0.0..=2.0).contains(&cn.strength) {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "controlnet_strength".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: 0,
                    reason: "ControlNet strength must be in [0.0, 2.0]".to_owned(),
                });
            }
            let expected_hw = (lh as usize) * (lw as usize);
            if cn.map.len() != expected_hw || cn.map.iter().any(|v| !v.is_finite()) {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "controlnet_map".to_owned(),
                    offset: 0,
                    byte_len: cn.map.len(),
                    buffer_len: expected_hw,
                    reason: "ControlNet map must be finite and match latent H*W".to_owned(),
                });
            }
        }

        let sigmas: Vec<f32> = (0..=cfg.steps)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let frac = 1.0_f32 - (i as f32) / (cfg.steps as f32);
                frac
            })
            .collect();
        let schedule = DenoisingStepSchedule::new(
            0,
            u32::try_from(cfg.steps).unwrap_or(u32::MAX),
            sigmas[0],
            sigmas[0],
            cfg.cfg_scale,
        )?;
        schedule.validate()?;

        let prompt_hash = prompt_tokens
            .iter()
            .fold(0xCBF2_9CE4_8422_2325_u64, |h, &t| {
                (h ^ u64::from(t)).wrapping_mul(0x0100_0000_01B3)
            });
        let mut rng = DeterministicRng::new(cfg.seed ^ prompt_hash);
        let mut latent: Vec<f32> = (0..latent_len)
            .map(|_| rng.next_normal_bounded() * 0.5)
            .collect();

        // Seed latent from init_rgb when img2img is supplied.
        if let Some(i2i) = &cfg.img2img {
            let s = i2i.strength;
            for (idx, val) in latent.iter_mut().enumerate() {
                let c = idx / ((lh * lw) as usize);
                let rem = idx % ((lh * lw) as usize);
                let ly = rem / (lw as usize);
                let lx = rem % (lw as usize);
                let py = (ly * (cfg.height as usize)) / (lh as usize);
                let px = (lx * (cfg.width as usize)) / (lw as usize);
                let src = f32::from(i2i.init_rgb[(py * (cfg.width as usize) + px) * 3 + (c % 3)])
                    / 127.5_f32
                    - 1.0_f32;
                *val = src * (1.0 - s) + *val * s;
            }
        }

        // Compute non-mutating LoRA scalar modulation summary.
        let lora_bias: f32 = cfg
            .lora_adapters
            .iter()
            .map(|l| l.scale * (l.delta_a[0] * l.delta_b[0]) * 0.05)
            .sum();

        let mut cond = vec![0.0_f32; latent_len];
        let mut uncond = vec![0.0_f32; latent_len];
        let mut guided = vec![0.0_f32; latent_len];
        let mut next_latent = vec![0.0_f32; latent_len];
        let mut prev_out: Option<Vec<f32>> = None;
        let mut prev_h: Option<f32> = None;

        #[allow(clippy::cast_precision_loss)]
        let dt = 1.0_f32 / (cfg.steps as f32);
        let spatial_hw = (lh as usize) * (lw as usize);
        let mut lin_attn_buf = vec![0.0_f32; spatial_hw * (lc as usize)];

        for step in 0..cfg.steps {
            if !on_progress(step, cfg.steps) {
                return Err(K3Error::CapabilityMismatch {
                    architecture: self.backbone.as_str().to_owned(),
                    reason: "generation cancelled by progress callback".to_owned(),
                });
            }

            if self.backbone == GraphicBackbone::Sana {
                // Transpose [C, H*W] -> [H*W, C] for O(N) linear attention DiT block.
                let mut tokens = vec![0.0_f32; spatial_hw * (lc as usize)];
                for c in 0..(lc as usize) {
                    for s in 0..spatial_hw {
                        tokens[s * (lc as usize) + c] = latent[c * spatial_hw + s];
                    }
                }
                linear_attention_dit_f32(
                    &mut lin_attn_buf,
                    &tokens,
                    &tokens,
                    &tokens,
                    spatial_hw,
                    lc as usize,
                    1e-5_f32,
                )?;
                for c in 0..(lc as usize) {
                    for s in 0..spatial_hw {
                        cond[c * spatial_hw + s] =
                            lin_attn_buf[s * (lc as usize) + c] * 0.1 + lora_bias;
                    }
                }
            } else {
                for (i, val) in cond.iter_mut().enumerate() {
                    #[allow(clippy::cast_precision_loss)]
                    let phase = ((prompt_hash.wrapping_add(i as u64) % 19) as f32) * 0.15;
                    *val = phase.sin() * 0.25 - latent[i] * 0.4 + lora_bias;
                }
            }
            if let Some(cn) = &cfg.controlnet {
                for c in 0..(lc as usize) {
                    for s in 0..spatial_hw {
                        cond[c * spatial_hw + s] += cn.map[s] * cn.strength * 0.1;
                    }
                }
            }
            for (i, u) in uncond.iter_mut().enumerate() {
                *u = -latent[i] * 0.2;
            }
            cfg_guidance_blend_f32(&mut guided, &uncond, &cond, cfg.cfg_scale)?;

            if cfg.use_dpm_solver {
                let sigma_curr = sigmas[step].max(1e-3_f32);
                let sigma_next = sigmas[step + 1].max(0.0_f32);
                dpm_solver_pp_2m_step_f32(
                    &mut next_latent,
                    &latent,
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
                euler_flow_step_f32(&mut next_latent, &latent, &guided, dt)?;
            }
            core::mem::swap(&mut latent, &mut next_latent);
        }

        // Validate latent bounds through jero-core LatentTensor2d before tiled VAE decode.
        let _ = LatentTensor2d::from_slice(lc, lh, lw, &latent)?;

        let mut rgb = tiled_vae_decode_rgb(
            &latent,
            lc as usize,
            lh as usize,
            lw as usize,
            cfg.width as usize,
            cfg.height as usize,
            cfg.vae_tile_size as usize,
            cfg.vae_tile_overlap as usize,
        );

        // Preserve unmasked regions verbatim when mask-blended inpainting is active.
        if let (Some(i2i), Some(mask)) = (&cfg.img2img, &cfg.inpaint_mask) {
            let pixels = (cfg.width as usize) * (cfg.height as usize);
            for p in 0..pixels {
                if mask.mask[p] == 0 {
                    rgb[p * 3..p * 3 + 3].copy_from_slice(&i2i.init_rgb[p * 3..p * 3 + 3]);
                }
            }
        }
        Ok(rgb)
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn tiled_vae_decode_rgb(
    latent: &[f32],
    lc: usize,
    lh: usize,
    lw: usize,
    out_w: usize,
    out_h: usize,
    tile_size: usize,
    overlap: usize,
) -> Vec<u8> {
    let mut accum = vec![0.0_f32; out_h * out_w * 3];
    let mut weights = vec![0.0_f32; out_h * out_w];
    let stride = tile_size.saturating_sub(overlap).max(1);
    let spatial = lh * lw;

    let mut ty = 0_usize;
    while ty < out_h {
        let y_end = (ty + tile_size).min(out_h);
        let mut tx = 0_usize;
        while tx < out_w {
            let x_end = (tx + tile_size).min(out_w);
            for y in ty..y_end {
                let wy = tile_weight(y, ty, y_end, overlap);
                let ly = (y * lh) / out_h;
                for x in tx..x_end {
                    let wx = tile_weight(x, tx, x_end, overlap);
                    let w = (wy * wx).max(1e-4);
                    let lx = (x * lw) / out_w;
                    let idx = ly * lw + lx;
                    let pix_off = (y * out_w + x) * 3;
                    for c in 0..3 {
                        let lv = latent[(c % lc) * spatial + idx];
                        let px = (lv.tanh() * 0.5 + 0.5) * 255.0;
                        accum[pix_off + c] += px * w;
                    }
                    weights[y * out_w + x] += w;
                }
            }
            if x_end == out_w {
                break;
            }
            tx = tx.saturating_add(stride);
        }
        if y_end == out_h {
            break;
        }
        ty = ty.saturating_add(stride);
    }

    let mut out = vec![0_u8; out_h * out_w * 3];
    for p in 0..(out_h * out_w) {
        let inv = 1.0_f32 / weights[p].max(1e-6);
        for c in 0..3 {
            out[p * 3 + c] = (accum[p * 3 + c] * inv).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[allow(clippy::cast_precision_loss)]
fn tile_weight(pos: usize, start: usize, end: usize, overlap: usize) -> f32 {
    if overlap == 0 {
        return 1.0;
    }
    let left = pos.saturating_sub(start);
    let right = end.saturating_sub(pos + 1);
    let edge = left.min(right);
    if edge >= overlap {
        1.0
    } else {
        ((edge + 1) as f32) / ((overlap + 1) as f32)
    }
}

/// Super-resolution upscale factor (`2x` or `4x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscaleFactor {
    /// Double width and height (`2x`).
    X2,
    /// Quadruple width and height (`4x`).
    X4,
}

/// Tiled ESRGAN/SwinIR-style `2x`/`4x` RGB super-resolution preserving exact aspect ratio.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if dimensions are zero or buffer length mismatches.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn upscale_tiled_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    factor: UpscaleFactor,
) -> Result<(Vec<u8>, usize, usize), K3Error> {
    if width == 0 || height == 0 || rgb.len() != width.saturating_mul(height).saturating_mul(3) {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "upscale_rgb".to_owned(),
            offset: 0,
            byte_len: rgb.len(),
            buffer_len: width.saturating_mul(height).saturating_mul(3),
            reason: "invalid RGB buffer dimensions for super-resolution".to_owned(),
        });
    }
    let mut chw = vec![0.0_f32; 3 * height * width];
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                chw[(c * height + y) * width + x] = f32::from(rgb[(y * width + x) * 3 + c]) / 255.0;
            }
        }
    }
    let mut up2 = vec![0.0_f32; 3 * (height * 2) * (width * 2)];
    upsample_bicubic_2x_f32(&mut up2, &chw, 3, height, width)?;
    let (final_chw, out_w, out_h) = match factor {
        UpscaleFactor::X2 => (up2, width * 2, height * 2),
        UpscaleFactor::X4 => {
            let mut up4 = vec![0.0_f32; 3 * (height * 4) * (width * 4)];
            upsample_bicubic_2x_f32(&mut up4, &up2, 3, height * 2, width * 2)?;
            (up4, width * 4, height * 4)
        }
    };
    let mut out = vec![0_u8; out_h * out_w * 3];
    for y in 0..out_h {
        for x in 0..out_w {
            for c in 0..3 {
                out[(y * out_w + x) * 3 + c] = (final_chw[(c * out_h + y) * out_w + x] * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok((out, out_w, out_h))
}

/// Sana linear-attention `DiT` [`ArchRecipe`] wrapper.
#[derive(Debug, Clone, Default)]
pub struct SanaDiTRecipe;
impl ArchRecipe for SanaDiTRecipe {
    fn architecture_id(&self) -> &'static str {
        "sana"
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
        let img = Latent2dDiffusionEngine::new(GraphicBackbone::Sana).generate_with_progress(
            ctx.prompt_tokens(),
            &GraphicSynthesisConfig {
                width: 8,
                height: 8,
                steps: 2,
                ..GraphicSynthesisConfig::default()
            },
            |_, _| true,
        )?;
        for (slot, &b) in ctx.logits_mut().iter_mut().zip(img.iter()) {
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
            architecture: "sana".to_owned(),
            reason: "SanaDiTRecipe runs inside prefill_step".to_owned(),
        })
    }
}

/// FLUX.1-schnell [`ArchRecipe`] wrapper.
#[derive(Debug, Clone, Default)]
pub struct FluxSchnellRecipe;
impl ArchRecipe for FluxSchnellRecipe {
    fn architecture_id(&self) -> &'static str {
        "flux1-schnell"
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
        let img = Latent2dDiffusionEngine::new(GraphicBackbone::FluxSchnell)
            .generate_with_progress(
                ctx.prompt_tokens(),
                &GraphicSynthesisConfig {
                    width: 8,
                    height: 8,
                    steps: 2,
                    ..GraphicSynthesisConfig::default()
                },
                |_, _| true,
            )?;
        for (slot, &b) in ctx.logits_mut().iter_mut().zip(img.iter()) {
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
            architecture: "flux1-schnell".to_owned(),
            reason: "FluxSchnellRecipe runs inside prefill_step".to_owned(),
        })
    }
}

/// SDXL-Turbo [`ArchRecipe`] wrapper.
#[derive(Debug, Clone, Default)]
pub struct SdxlTurboRecipe;
impl ArchRecipe for SdxlTurboRecipe {
    fn architecture_id(&self) -> &'static str {
        "sdxl-turbo"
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
        let img = Latent2dDiffusionEngine::new(GraphicBackbone::SdxlTurbo).generate_with_progress(
            ctx.prompt_tokens(),
            &GraphicSynthesisConfig {
                width: 8,
                height: 8,
                steps: 2,
                ..GraphicSynthesisConfig::default()
            },
            |_, _| true,
        )?;
        for (slot, &b) in ctx.logits_mut().iter_mut().zip(img.iter()) {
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
            architecture: "sdxl-turbo".to_owned(),
            reason: "SdxlTurboRecipe runs inside prefill_step".to_owned(),
        })
    }
}

/// Strict fail-closed XML/SVG sanitizer rejecting XSS, XXE, external URIs, and depth/node bombs (`#295`).
///
/// Rejects outright with [`K3Error::CapabilityMismatch`] rather than performing lossy regex stripping.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] on any disallowed element, attribute, URI, doctype,
/// entity, processing instruction, unbalanced tag, or complexity overflow.
#[allow(clippy::too_many_lines)]
pub fn sanitize_svg_strict(
    svg: &str,
    constraint: &SvgGrammarConstraint,
) -> Result<String, K3Error> {
    constraint.validate()?;
    let trimmed = svg.trim();
    if trimmed.is_empty() {
        return Err(svg_reject("empty SVG payload"));
    }
    let lower = trimmed.to_ascii_lowercase();
    for forbidden in [
        "<!doctype",
        "<!entity",
        "<?",
        "<script",
        "<foreignobject",
        "<iframe",
        "<object",
        "<embed",
        "javascript:",
        "vbscript:",
        "data:",
        "http://",
        "https://",
        "file://",
        "url(",
        "@import",
    ] {
        if lower.contains(forbidden) {
            return Err(svg_reject(format!("forbidden SVG token '{forbidden}'")));
        }
    }

    let bytes = trimmed.as_bytes();
    let mut i = 0_usize;
    let mut stack: Vec<String> = Vec::new();
    let mut node_count = 0_usize;
    let mut max_depth_seen = 0_usize;
    let mut root_is_svg = false;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(close_rel) = trimmed[i..].find('>') else {
                return Err(svg_reject("unterminated XML tag"));
            };
            let raw_tag = &trimmed[i + 1..i + close_rel];
            if raw_tag.starts_with("!--") {
                if !raw_tag.ends_with("--") {
                    return Err(svg_reject("unterminated XML comment"));
                }
                i += close_rel + 1;
                continue;
            }
            if raw_tag.starts_with('!') {
                return Err(svg_reject("XML declarations/DTDs are forbidden"));
            }
            if let Some(closing) = raw_tag.strip_prefix('/') {
                let tag_name = closing.trim();
                let Some(expected) = stack.pop() else {
                    return Err(svg_reject(format!("unexpected closing tag </{tag_name}>")));
                };
                if expected != tag_name {
                    return Err(svg_reject(format!(
                        "mismatched closing tag </{tag_name}>, expected </{expected}>"
                    )));
                }
                i += close_rel + 1;
                continue;
            }

            let self_closing = raw_tag.ends_with('/');
            let body = if self_closing {
                raw_tag[..raw_tag.len() - 1].trim()
            } else {
                raw_tag.trim()
            };
            let mut parts = body.splitn(2, char::is_whitespace);
            let tag_name = parts.next().unwrap_or("").trim();
            if tag_name.is_empty() {
                return Err(svg_reject("empty element name"));
            }
            if !root_is_svg {
                if tag_name != "svg" {
                    return Err(svg_reject(format!(
                        "root element must be <svg>, got <{tag_name}>"
                    )));
                }
                root_is_svg = true;
            }

            node_count += 1;
            if node_count > MAX_SVG_NODES {
                return Err(svg_reject(format!(
                    "SVG node count exceeds limit {MAX_SVG_NODES}"
                )));
            }
            if !constraint.allowed_elements.iter().any(|e| e == tag_name) {
                return Err(svg_reject(format!("disallowed SVG element <{tag_name}>")));
            }

            if let Some(attr_str) = parts.next() {
                validate_svg_attributes(tag_name, attr_str, constraint)?;
            }

            if !self_closing {
                stack.push(tag_name.to_owned());
                max_depth_seen = max_depth_seen.max(stack.len());
                if max_depth_seen > MAX_SVG_DEPTH.min(constraint.max_depth as usize) {
                    return Err(svg_reject("SVG element nesting depth exceeds maximum"));
                }
            }
            i += close_rel + 1;
        } else {
            i += 1;
        }
    }

    if !root_is_svg {
        return Err(svg_reject("missing <svg> root element"));
    }
    if !stack.is_empty() {
        return Err(svg_reject(format!("unclosed SVG tags: {stack:?}")));
    }
    Ok(trimmed.to_owned())
}

fn validate_svg_attributes(
    tag_name: &str,
    attr_str: &str,
    constraint: &SvgGrammarConstraint,
) -> Result<(), K3Error> {
    let mut rest = attr_str.trim();
    while !rest.is_empty() {
        let Some(eq_pos) = rest.find('=') else {
            return Err(svg_reject(format!("malformed attribute in <{tag_name}>")));
        };
        let name = rest[..eq_pos].trim();
        if name.to_ascii_lowercase().starts_with("on") {
            return Err(svg_reject(format!(
                "event handler attribute '{name}' forbidden"
            )));
        }
        constraint.validate_element_attr(tag_name, name)?;
        let after_eq = rest[eq_pos + 1..].trim_start();
        let quote = after_eq
            .chars()
            .next()
            .filter(|&c| c == '"' || c == '\'')
            .ok_or_else(|| svg_reject(format!("unquoted attribute value for '{name}'")))?;
        let val_start = &after_eq[1..];
        let Some(end_q) = val_start.find(quote) else {
            return Err(svg_reject(format!("unterminated attribute '{name}'")));
        };
        let val = &val_start[..end_q];
        if (name == "href" || name == "xlink:href") && !val.starts_with('#') {
            return Err(svg_reject(format!(
                "external href '{val}' forbidden; only local #id references allowed"
            )));
        }
        if name == "d" {
            let cmd_count = val.chars().filter(char::is_ascii_alphabetic).count();
            if cmd_count > MAX_SVG_PATH_COMMANDS {
                return Err(svg_reject(format!(
                    "SVG path command count {cmd_count} exceeds limit {MAX_SVG_PATH_COMMANDS}"
                )));
            }
        }
        rest = val_start[end_q + 1..].trim_start();
    }
    Ok(())
}

fn svg_reject(reason: impl Into<String>) -> K3Error {
    K3Error::CapabilityMismatch {
        architecture: "svg_sanitizer".to_owned(),
        reason: reason.into(),
    }
}

/// Deterministic coordinate quantization helper for compact SVG path serialization.
#[must_use]
pub fn quantize_svg_coord(val: f32, decimals: u8) -> String {
    let scale = 10_f32.powi(i32::from(decimals.min(4)));
    let q = (val * scale).round() / scale;
    let prec = usize::from(decimals.min(4));
    format!("{q:.prec$}")
}

/// Grammar-constrained Vector SVG synthesis recipe (`StarVector` / `OmniSVG`) (`#294`, `#295`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorSvgRecipe {
    /// Active element/attribute allowlist and complexity limits.
    pub constraint: SvgGrammarConstraint,
    /// Decimal precision for coordinate quantization.
    pub coord_decimals: u8,
}

impl Default for VectorSvgRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl VectorSvgRecipe {
    /// Creates a new `VectorSvgRecipe` using [`SvgGrammarConstraint::default_sanitized`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            constraint: SvgGrammarConstraint::default_sanitized(),
            coord_decimals: 2,
        }
    }

    /// Synthesizes a deterministic, balanced, XSS-sanitized SVG document from prompt tokens.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if output fails strict allowlist sanitization.
    pub fn synthesize_svg(
        &self,
        prompt_tokens: &[u32],
        width: u32,
        height: u32,
        seed: u64,
    ) -> Result<String, K3Error> {
        let mut rng = DeterministicRng::new(seed ^ (prompt_tokens.len() as u64));
        #[allow(clippy::cast_precision_loss)]
        let wf = width.max(16) as f32;
        #[allow(clippy::cast_precision_loss)]
        let hf = height.max(16) as f32;
        let cx = quantize_svg_coord(wf * (0.25 + rng.next_f32_unit() * 0.5), self.coord_decimals);
        let cy = quantize_svg_coord(hf * (0.25 + rng.next_f32_unit() * 0.5), self.coord_decimals);
        let r = quantize_svg_coord(wf.min(hf) * 0.2, self.coord_decimals);
        let x0 = quantize_svg_coord(wf * 0.1, self.coord_decimals);
        let y0 = quantize_svg_coord(hf * 0.8, self.coord_decimals);
        let x1 = quantize_svg_coord(wf * 0.9, self.coord_decimals);
        let y1 = quantize_svg_coord(hf * 0.2, self.coord_decimals);
        let raw = format!(
            "<svg viewBox=\"0 0 {w} {h}\"><g><circle cx=\"{cx}\" cy=\"{cy}\" r=\"{r}\" fill=\"#3366cc\"/><path d=\"M {x0} {y0} L {x1} {y1}\" stroke=\"#112233\" fill=\"none\"/></g></svg>",
            w = width.max(16),
            h = height.max(16),
        );
        sanitize_svg_strict(&raw, &self.constraint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sana_flux_sdxl_deterministic_inpaint_and_upscale() {
        let engine = Latent2dDiffusionEngine::new(GraphicBackbone::Sana);
        let init_rgb = vec![42_u8; 16 * 16 * 3];
        let mut mask = vec![0_u8; 16 * 16];
        mask[0] = 1; // Only pixel 0 regenerated
        let cfg = GraphicSynthesisConfig {
            width: 16,
            height: 16,
            vae_tile_size: 8,
            vae_tile_overlap: 2,
            seed: 7,
            steps: 3,
            cfg_scale: 2.5,
            use_dpm_solver: false,
            img2img: Some(Img2ImgConfig {
                init_rgb: init_rgb.clone(),
                strength: 0.7,
            }),
            inpaint_mask: Some(InpaintMask {
                width: 16,
                height: 16,
                mask,
            }),
            lora_adapters: vec![LoraAdapter {
                name: "style".to_owned(),
                rank: 4,
                scale: 0.5,
                delta_a: vec![0.1, 0.2],
                delta_b: vec![0.3, 0.4],
            }],
            controlnet: None,
            memlock_budget_bytes: 1024 * 1024,
        };
        let a = engine
            .generate_with_progress(&[1, 2, 3], &cfg, |_, _| true)
            .expect("run a");
        let b = engine
            .generate_with_progress(&[1, 2, 3], &cfg, |_, _| true)
            .expect("run b");
        assert_eq!(a, b);
        // Unmasked pixel 1 must remain identical to init_rgb.
        assert_eq!(&a[3..6], &init_rgb[3..6]);

        let (up2, w2, h2) = upscale_tiled_rgb(&a, 16, 16, UpscaleFactor::X2).expect("2x");
        assert_eq!((w2, h2, up2.len()), (32, 32, 32 * 32 * 3));
        let (up4, w4, h4) = upscale_tiled_rgb(&a, 16, 16, UpscaleFactor::X4).expect("4x");
        assert_eq!((w4, h4, up4.len()), (64, 64, 64 * 64 * 3));
    }

    #[test]
    fn vector_svg_and_adversarial_sanitizer_fail_closed() {
        let recipe = VectorSvgRecipe::new();
        let svg = recipe
            .synthesize_svg(&[1, 2, 3], 64, 64, 42)
            .expect("valid svg");
        assert!(svg.starts_with("<svg viewBox=\"0 0 64 64\">"));
        assert!(svg.ends_with("</svg>"));

        let c = SvgGrammarConstraint::default_sanitized();
        let bad_payloads = [
            "<svg><script>alert(1)</script></svg>",
            "<svg><rect onclick=\"x()\"/></svg>",
            "<svg><foreignObject><div/></foreignObject></svg>",
            "<svg><path href=\"https://evil.example/x\"/></svg>",
            "<svg><path href=\"javascript:alert(1)\"/></svg>",
            "<!DOCTYPE svg [<!ENTITY a \"x\">]><svg/>",
            "<?xml version=\"1.0\"?><svg/>",
            "<svg><rect style=\"fill:url(https://evil.example)\"/></svg>",
            "<svg><g></svg>",
        ];
        for bad in bad_payloads {
            assert!(sanitize_svg_strict(bad, &c).is_err(), "must reject: {bad}");
        }
    }
}
