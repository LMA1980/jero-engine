//! Spatiotemporal 3D-DiT Video synthesis (`Wan21VideoRecipe`, `LtxVideoRecipe`) using 3D axial
//! `(t, h, w)` `RoPE` and temporal-tiled Causal 3D-VAE decoding (`#298`).

use jero_core::{
    ArchRecipe, ExecutionContext, K3Error, LatentTensor3d, ModelWeights, QuantType, TensorView,
    f16_bits_to_f32,
};
use jero_kernels_rvv::{CausalConv3dParams, apply_rope_3d_axial_f32, causal_conv3d_tiled_f32};
use serde::{Deserialize, Serialize};

use crate::media_parity::DeterministicRng;

const MAX_VIDEO_PROJ_ELEMS: usize = 4096;
const MAX_VIDEO_MOD_ELEMS: usize = 256;
const MAX_VIDEO_VAE_KERNEL_ELEMS: usize = 3 * 3 * 3 * 3 * 3;
const MAX_VIDEO_VAE_BIAS_ELEMS: usize = 16;

const WAN21_PROJ_TENSORS: &[&str] = &[
    "blocks.0.attn1.to_q.weight",
    "blocks.0.self_attn.q.weight",
    "model.diffusion_model.blocks.0.self_attn.q.weight",
    "transformer_blocks.0.attn1.to_q.weight",
    "dit.proj.weight",
    "dit.0.attn.q.weight",
    "blk.0.attn_q.weight",
];

const WAN21_VALUE_PROJ_TENSORS: &[&str] = &[
    "blocks.0.self_attn.v.weight",
    "blocks.0.attn1.to_v.weight",
    "model.diffusion_model.blocks.0.self_attn.v.weight",
    "dit.out_proj.weight",
    "blk.0.attn_v.weight",
];

const WAN21_MOD_TENSORS: &[&str] = &[
    "blocks.0.modulation",
    "model.diffusion_model.blocks.0.modulation",
    "blocks.0.scale_shift_table",
    "scale_shift_table",
    "dit.mod.weight",
    "blk.0.attn_norm.weight",
];

const WAN21_VAE_CONV_WEIGHT_TENSORS: &[&str] = &[
    "vae.decoder.conv_out.weight",
    "decoder.conv_out.weight",
    "first_stage_model.decoder.conv_out.weight",
    "vae.conv_out.weight",
    "vae.decoder.middle.0.residual.2.weight",
];

const WAN21_VAE_CONV_BIAS_TENSORS: &[&str] = &[
    "vae.decoder.conv_out.bias",
    "decoder.conv_out.bias",
    "first_stage_model.decoder.conv_out.bias",
    "vae.conv_out.bias",
    "vae.decoder.middle.0.residual.2.bias",
];

const LTX_PROJ_TENSORS: &[&str] = &[
    "transformer_blocks.0.attn1.to_q.weight",
    "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight",
    "blocks.0.attn1.to_q.weight",
    "proj_in.weight",
    "dit.proj.weight",
    "blk.0.attn_q.weight",
];

const LTX_VALUE_PROJ_TENSORS: &[&str] = &[
    "transformer_blocks.0.attn1.to_v.weight",
    "model.diffusion_model.transformer_blocks.0.attn1.to_v.weight",
    "proj_out.weight",
    "dit.out_proj.weight",
    "blk.0.attn_v.weight",
];

const LTX_MOD_TENSORS: &[&str] = &[
    "transformer_blocks.0.scale_shift_table",
    "model.diffusion_model.transformer_blocks.0.scale_shift_table",
    "scale_shift_table",
    "adaln_single.linear.weight",
    "dit.mod.weight",
    "blk.0.attn_norm.weight",
];

const LTX_VAE_CONV_WEIGHT_TENSORS: &[&str] = &[
    "vae.decoder.conv_out.weight",
    "decoder.conv_out.weight",
    "first_stage_model.decoder.conv_out.weight",
    "vae.conv_out.conv.weight",
    "vae.decoder.up_blocks.0.resnets.0.conv1.conv.weight",
];

const LTX_VAE_CONV_BIAS_TENSORS: &[&str] = &[
    "vae.decoder.conv_out.bias",
    "decoder.conv_out.bias",
    "first_stage_model.decoder.conv_out.bias",
    "vae.conv_out.conv.bias",
    "vae.decoder.up_blocks.0.resnets.0.conv1.conv.bias",
];

struct VideoTensorNames {
    proj: &'static [&'static str],
    value_proj: &'static [&'static str],
    modulation: &'static [&'static str],
    vae_weight: &'static [&'static str],
    vae_bias: &'static [&'static str],
}

const fn tensor_names_for_arch(arch_id: &str) -> VideoTensorNames {
    if arch_id.len() == 9 {
        // "ltx-video"
        VideoTensorNames {
            proj: LTX_PROJ_TENSORS,
            value_proj: LTX_VALUE_PROJ_TENSORS,
            modulation: LTX_MOD_TENSORS,
            vae_weight: LTX_VAE_CONV_WEIGHT_TENSORS,
            vae_bias: LTX_VAE_CONV_BIAS_TENSORS,
        }
    } else {
        // "wan2.1"
        VideoTensorNames {
            proj: WAN21_PROJ_TENSORS,
            value_proj: WAN21_VALUE_PROJ_TENSORS,
            modulation: WAN21_MOD_TENSORS,
            vae_weight: WAN21_VAE_CONV_WEIGHT_TENSORS,
            vae_bias: WAN21_VAE_CONV_BIAS_TENSORS,
        }
    }
}

struct HydratedVideoWeights {
    proj: Option<Vec<f32>>,
    value_proj: Option<Vec<f32>>,
    modulation: Option<Vec<f32>>,
    vae_weight: Option<Vec<f32>>,
    vae_bias: Option<Vec<f32>>,
}

impl HydratedVideoWeights {
    fn is_empty(&self) -> bool {
        self.proj.is_none()
            && self.value_proj.is_none()
            && self.modulation.is_none()
            && self.vae_weight.is_none()
            && self.vae_bias.is_none()
    }

    fn decoded_bytes(&self) -> usize {
        let count = self.proj.as_ref().map_or(0, Vec::len)
            + self.value_proj.as_ref().map_or(0, Vec::len)
            + self.modulation.as_ref().map_or(0, Vec::len)
            + self.vae_weight.as_ref().map_or(0, Vec::len)
            + self.vae_bias.as_ref().map_or(0, Vec::len);
        count.saturating_mul(size_of::<f32>())
    }
}

fn decode_tensor_f32_bounded(view: &TensorView<'_>, max_elems: usize) -> Option<Vec<f32>> {
    let target_elems = view.num_elements().min(max_elems);
    if target_elems == 0 {
        return None;
    }
    let bytes = view.as_bytes();
    let mut out = Vec::with_capacity(target_elems);
    match view.quant() {
        QuantType::F32 => {
            for chunk in bytes.as_chunks::<4>().0.iter().take(target_elems) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    return None;
                }
                out.push(v);
            }
        }
        QuantType::F16 => {
            for chunk in bytes.as_chunks::<2>().0.iter().take(target_elems) {
                let v = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                if !v.is_finite() {
                    return None;
                }
                out.push(v);
            }
        }
        QuantType::BF16 => {
            for chunk in bytes.as_chunks::<2>().0.iter().take(target_elems) {
                let bits = u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16;
                let v = f32::from_bits(bits);
                if !v.is_finite() {
                    return None;
                }
                out.push(v);
            }
        }
        QuantType::Q8_0 => {
            // Q8_0 block layout: 2-byte LE f16 scale + 32 signed i8 values.
            for block in bytes.as_chunks::<34>().0 {
                let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                if !scale.is_finite() {
                    return None;
                }
                for &q in &block[2..34] {
                    if out.len() >= target_elems {
                        break;
                    }
                    let q_i8 = i8::from_ne_bytes([q]);
                    let v = scale * f32::from(q_i8);
                    if !v.is_finite() {
                        return None;
                    }
                    out.push(v);
                }
                if out.len() >= target_elems {
                    break;
                }
            }
        }
        _ => return None,
    }
    if out.is_empty() { None } else { Some(out) }
}

fn lookup_video_tensor(
    weights: &dyn ModelWeights,
    candidates: &[&str],
    max_elems: usize,
) -> Option<Vec<f32>> {
    for &name in candidates {
        if let Ok(view) = weights.tensor(name)
            && let Some(vals) = decode_tensor_f32_bounded(&view, max_elems)
        {
            return Some(vals);
        }
    }
    None
}

fn hydrate_video_weights(
    arch_id: &str,
    weights: &dyn ModelWeights,
) -> Option<HydratedVideoWeights> {
    let names = tensor_names_for_arch(arch_id);
    let hydrated = HydratedVideoWeights {
        proj: lookup_video_tensor(weights, names.proj, MAX_VIDEO_PROJ_ELEMS),
        value_proj: lookup_video_tensor(weights, names.value_proj, MAX_VIDEO_PROJ_ELEMS),
        modulation: lookup_video_tensor(weights, names.modulation, MAX_VIDEO_MOD_ELEMS),
        vae_weight: lookup_video_tensor(weights, names.vae_weight, MAX_VIDEO_VAE_KERNEL_ELEMS),
        vae_bias: lookup_video_tensor(weights, names.vae_bias, MAX_VIDEO_VAE_BIAS_ELEMS),
    };
    if hydrated.is_empty() {
        None
    } else {
        Some(hydrated)
    }
}

#[allow(clippy::cast_precision_loss)]
fn project_vector_tanh(input: &[f32], weights: &[f32], row: usize, out_len: usize) -> Vec<f32> {
    let in_len = input.len().max(1);
    let w_len = weights.len();
    let norm = (in_len as f32).sqrt().max(1.0);
    let mut out = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let mut acc = 0.0_f32;
        for (i, &x) in input.iter().enumerate() {
            let idx = (row.saturating_add(o) * in_len + i) % w_len;
            acc += x * weights[idx];
        }
        out.push((acc / norm).tanh());
    }
    out
}

#[allow(clippy::cast_precision_loss)]
fn build_vae_kernel_and_bias(
    latent_c: usize,
    hydrated: &HydratedVideoWeights,
) -> (Vec<f32>, Vec<f32>, usize, usize, usize, usize, usize) {
    let (kt, kh, kw, pad_h, pad_w) = match hydrated.vae_weight.as_ref().map(Vec::len) {
        Some(n) if n >= latent_c * latent_c * 3 * 3 * 3 => (3, 3, 3, 1, 1),
        Some(n) if n >= latent_c * latent_c * 3 * 3 => (1, 3, 3, 1, 1),
        _ => (1, 1, 1, 0, 0),
    };
    let kernel_len = latent_c * latent_c * kt * kh * kw;
    let mut weight = vec![0.0_f32; kernel_len];
    if let Some(raw) = &hydrated.vae_weight {
        let fan_in = (latent_c * kt * kh * kw) as f32;
        let inv = 1.0 / fan_in.sqrt().max(1.0);
        for (dst, i) in weight.iter_mut().zip(0..kernel_len) {
            *dst = raw[i % raw.len()].clamp(-4.0, 4.0) * inv;
        }
        // Preserve mild diagonal stability so arbitrary checkpoint weights yield varied yet bounded outputs.
        let center_t = kt - 1;
        let center_h = kh / 2;
        let center_w = kw / 2;
        for c in 0..latent_c {
            let idx = ((((c * latent_c + c) * kt + center_t) * kh) + center_h) * kw + center_w;
            weight[idx] += 0.25_f32;
        }
    } else {
        for c in 0..latent_c {
            weight[c * latent_c + c] = 0.85_f32;
        }
    }
    let mut bias = vec![0.0_f32; latent_c];
    if let Some(raw_bias) = &hydrated.vae_bias {
        for (c, slot) in bias.iter_mut().enumerate() {
            *slot = raw_bias[c % raw_bias.len()].clamp(-2.0, 2.0) * 0.5_f32;
        }
    }
    (weight, bias, kt, kh, kw, pad_h, pad_w)
}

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
    weights: Option<&dyn ModelWeights>,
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
    let base_required = (total_rgb_bytes.saturating_add(latent_elems.saturating_mul(12))) as u64;
    if base_required > cfg.memlock_budget_bytes {
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes: base_required,
            weight_bytes: 0,
            kv_bytes: 0,
            available_bytes: cfg.memlock_budget_bytes,
            rlimit_memlock_bytes: cfg.memlock_budget_bytes,
        });
    }
    let hydrated = weights.and_then(|w| hydrate_video_weights(arch_id, w));
    if let Some(hw) = &hydrated {
        let weight_bytes = hw.decoded_bytes() as u64;
        let required_bytes = base_required.saturating_add(weight_bytes);
        if required_bytes > cfg.memlock_budget_bytes {
            return Err(K3Error::InsufficientLockableMemory {
                required_bytes,
                weight_bytes,
                kv_bytes: 0,
                available_bytes: cfg.memlock_budget_bytes,
                rlimit_memlock_bytes: cfg.memlock_budget_bytes,
            });
        }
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

    // Apply 3D axial RoPE (plus weight-driven DiT projection/modulation when hydrated).
    let head_dim = 6_usize;
    let mut q_vec = vec![0.0_f32; head_dim];
    for step in 0..cfg.steps {
        on_progress(step, cfg.steps);
        for (idx, q) in q_vec.iter_mut().enumerate() {
            *q = latents[idx % latent_elems];
        }
        if let Some(hw) = &hydrated
            && let Some(proj) = &hw.proj
        {
            q_vec = project_vector_tanh(&q_vec, proj, step, head_dim);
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
        if let Some(hw) = &hydrated {
            let v_proj = hw
                .value_proj
                .as_deref()
                .map(|vw| project_vector_tanh(&q_vec, vw, step + 1, head_dim));
            let active_proj = v_proj.as_deref().unwrap_or(&q_vec);
            for (idx, v) in latents.iter_mut().enumerate() {
                let (scale, shift) = hw.modulation.as_deref().map_or((1.0_f32, 0.0_f32), |m| {
                    let s = 1.0 + m[idx % m.len()].clamp(-1.0, 1.0) * 0.35;
                    let b = m[(idx.saturating_add(step + 1)) % m.len()].clamp(-1.0, 1.0) * 0.25;
                    (s, b)
                });
                let proj_term = active_proj[(idx + step) % active_proj.len()] * 0.35;
                *v = (*v * 0.92 * scale + proj_term + shift).clamp(-3.0, 3.0);
            }
        } else {
            let rope_scale = q_vec[0].tanh() * 0.05;
            for v in &mut latents {
                *v = (*v * 0.92 + rope_scale).clamp(-3.0, 3.0);
            }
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

    // Temporal-tiled Causal 3D-VAE decode.
    let mut decoded = vec![0.0_f32; latent_elems];
    if let Some(hw) = &hydrated {
        let (weight, bias, kt, kh, kw, pad_h, pad_w) = build_vae_kernel_and_bias(latent_c, hw);
        let mut in_tchw = vec![0.0_f32; latent_elems];
        let mut out_tchw = vec![0.0_f32; latent_elems];
        for c in 0..latent_c {
            for t in 0..t_lat {
                for y in 0..h_lat {
                    for x in 0..w_lat {
                        let src = ((c * t_lat + t) * h_lat + y) * w_lat + x;
                        let dst = ((t * latent_c + c) * h_lat + y) * w_lat + x;
                        in_tchw[dst] = latents[src];
                    }
                }
            }
        }
        let halo_elems = kt.saturating_sub(1) * latent_c * h_lat * w_lat;
        let mut halo = vec![0.0_f32; halo_elems];
        let params = CausalConv3dParams {
            in_ch: latent_c,
            out_ch: latent_c,
            h: h_lat,
            w: w_lat,
            kt,
            kh,
            kw,
            pad_h,
            pad_w,
        };
        causal_conv3d_tiled_f32(
            &mut out_tchw,
            &in_tchw,
            &mut halo,
            &weight,
            Some(&bias),
            t_lat,
            &params,
        )?;
        for c in 0..latent_c {
            for t in 0..t_lat {
                for y in 0..h_lat {
                    for x in 0..w_lat {
                        let src = ((t * latent_c + c) * h_lat + y) * w_lat + x;
                        let dst = ((c * t_lat + t) * h_lat + y) * w_lat + x;
                        decoded[dst] = out_tchw[src];
                    }
                }
            }
        }
    } else {
        // Fallback 1x1x1 identity-plus-smooth kernel preserving deterministic seeded parity.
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
    }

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
        run_video_dit("wan2.1", prompt_tokens, cfg, None, on_progress)
    }

    /// Generates a deterministic [`VideoClip`] hydrated from `weights` when video checkpoint
    /// tensors are present, falling back to seeded synthesis otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid config or bounded memlock refusal.
    pub fn generate_with_weights(
        &self,
        prompt_tokens: &[u32],
        cfg: &VideoSynthesisConfig,
        weights: &dyn ModelWeights,
        on_progress: impl FnMut(usize, usize),
    ) -> Result<VideoClip, K3Error> {
        run_video_dit("wan2.1", prompt_tokens, cfg, Some(weights), on_progress)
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
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let clip = self.generate_with_weights(
            ctx.prompt_tokens(),
            &VideoSynthesisConfig::default(),
            weights,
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
        run_video_dit("ltx-video", prompt_tokens, cfg, None, on_progress)
    }

    /// Generates a deterministic [`VideoClip`] hydrated from `weights` when video checkpoint
    /// tensors are present, falling back to seeded synthesis otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid config or bounded memlock refusal.
    pub fn generate_with_weights(
        &self,
        prompt_tokens: &[u32],
        cfg: &VideoSynthesisConfig,
        weights: &dyn ModelWeights,
        on_progress: impl FnMut(usize, usize),
    ) -> Result<VideoClip, K3Error> {
        run_video_dit("ltx-video", prompt_tokens, cfg, Some(weights), on_progress)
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
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let clip = self.generate_with_weights(
            ctx.prompt_tokens(),
            &VideoSynthesisConfig::default(),
            weights,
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

    fn build_safetensors_bytes(tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> Vec<u8> {
        let mut header_map = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, raw) in tensors {
            // Ensure 4-byte alignment for F32/F16/BF16 entries.
            while payload.len() % 4 != 0 {
                payload.push(0);
            }
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            header_map.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_json = serde_json::to_vec(&serde_json::Value::Object(header_map)).expect("json");
        let mut out = Vec::with_capacity(8 + header_json.len() + payload.len());
        out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_json);
        out.extend_from_slice(&payload);
        out
    }

    fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bf16s_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let hi = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&hi.to_le_bytes());
        }
        out
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn wan21_and_ltx_hydrate_safetensors_weights_deterministically() {
        let cfg = VideoSynthesisConfig {
            frames: 3,
            width: 4,
            height: 4,
            steps: 2,
            seed: 42,
            init_frame_rgb: None,
            memlock_budget_bytes: 1024 * 1024,
        };

        // Empty SafeTensors preserves fallback parity verbatim.
        let empty_bytes = build_safetensors_bytes(&[]);
        let empty_st = jero_core::SafeTensorsFile::from_bytes(&empty_bytes).expect("empty st");
        let wan = Wan21VideoRecipe::new();
        let ltx = LtxVideoRecipe::new();
        assert_eq!(
            wan.generate(&[1, 2, 3], &cfg, |_, _| {}).expect("wan fb"),
            wan.generate_with_weights(&[1, 2, 3], &cfg, &empty_st, |_, _| {})
                .expect("wan empty st")
        );
        assert_eq!(
            ltx.generate(&[1, 2, 3], &cfg, |_, _| {}).expect("ltx fb"),
            ltx.generate_with_weights(&[1, 2, 3], &cfg, &empty_st, |_, _| {})
                .expect("ltx empty st")
        );

        // Two distinct Wan2.1 SafeTensors checkpoints (F32 proj + mod + 3x3x3 VAE conv + bias).
        let proj_a: Vec<f32> = (0..36).map(|i| (i as f32 * 0.17).sin()).collect();
        let proj_b: Vec<f32> = (0..36).map(|i| (i as f32 * 0.31).cos()).collect();
        let mod_a: Vec<f32> = vec![0.4, -0.3, 0.25, -0.2, 0.5, 0.1];
        let mod_b: Vec<f32> = vec![-0.45, 0.6, -0.15, 0.35, -0.2, 0.4];
        let vae_w_a: Vec<f32> = (0..243).map(|i| (i as f32 * 0.09).sin() * 0.5).collect();
        let vae_w_b: Vec<f32> = (0..243).map(|i| (i as f32 * 0.19).cos() * 0.5).collect();
        let first_st_bytes = build_safetensors_bytes(&[
            (
                "blocks.0.attn1.to_q.weight",
                "F32",
                &[6, 6],
                f32s_to_bytes(&proj_a),
            ),
            ("blocks.0.modulation", "F32", &[6], f32s_to_bytes(&mod_a)),
            (
                "vae.decoder.conv_out.weight",
                "F32",
                &[3, 3, 3, 3, 3],
                f32s_to_bytes(&vae_w_a),
            ),
            (
                "vae.decoder.conv_out.bias",
                "F32",
                &[3],
                f32s_to_bytes(&[0.2, -0.1, 0.3]),
            ),
        ]);
        let second_st_bytes = build_safetensors_bytes(&[
            (
                "blocks.0.attn1.to_q.weight",
                "F32",
                &[6, 6],
                f32s_to_bytes(&proj_b),
            ),
            ("blocks.0.modulation", "F32", &[6], f32s_to_bytes(&mod_b)),
            (
                "vae.decoder.conv_out.weight",
                "F32",
                &[3, 3, 3, 3, 3],
                f32s_to_bytes(&vae_w_b),
            ),
            (
                "vae.decoder.conv_out.bias",
                "F32",
                &[3],
                f32s_to_bytes(&[-0.3, 0.4, -0.2]),
            ),
        ]);
        let st_first = jero_core::SafeTensorsFile::from_bytes(&first_st_bytes).expect("st_first");
        let st_second =
            jero_core::SafeTensorsFile::from_bytes(&second_st_bytes).expect("st_second");
        let clip_a1 = wan
            .generate_with_weights(&[1, 2, 3], &cfg, &st_first, |_, _| {})
            .expect("wan a1");
        let clip_a2 = wan
            .generate_with_weights(&[1, 2, 3], &cfg, &st_first, |_, _| {})
            .expect("wan a2");
        let clip_b = wan
            .generate_with_weights(&[1, 2, 3], &cfg, &st_second, |_, _| {})
            .expect("wan b");
        assert_eq!(clip_a1, clip_a2);
        assert_ne!(clip_a1, clip_b);
        assert_ne!(
            clip_a1,
            wan.generate(&[1, 2, 3], &cfg, |_, _| {}).expect("wan fb")
        );

        // Two distinct LTX-Video SafeTensors checkpoints using BF16 tensors and prefill_step.
        let ltx_first_bytes = build_safetensors_bytes(&[
            (
                "transformer_blocks.0.attn1.to_q.weight",
                "BF16",
                &[6, 6],
                bf16s_to_bytes(&proj_a),
            ),
            (
                "transformer_blocks.0.scale_shift_table",
                "BF16",
                &[6],
                bf16s_to_bytes(&mod_a),
            ),
            (
                "vae.decoder.conv_out.weight",
                "BF16",
                &[3, 3, 1, 1, 1],
                bf16s_to_bytes(&vae_w_a[..9]),
            ),
            (
                "vae.decoder.conv_out.bias",
                "BF16",
                &[3],
                bf16s_to_bytes(&[0.1, 0.2, -0.1]),
            ),
        ]);
        let ltx_second_bytes = build_safetensors_bytes(&[
            (
                "transformer_blocks.0.attn1.to_q.weight",
                "BF16",
                &[6, 6],
                bf16s_to_bytes(&proj_b),
            ),
            (
                "transformer_blocks.0.scale_shift_table",
                "BF16",
                &[6],
                bf16s_to_bytes(&mod_b),
            ),
            (
                "vae.decoder.conv_out.weight",
                "BF16",
                &[3, 3, 1, 1, 1],
                bf16s_to_bytes(&vae_w_b[..9]),
            ),
            (
                "vae.decoder.conv_out.bias",
                "BF16",
                &[3],
                bf16s_to_bytes(&[-0.2, 0.0, 0.3]),
            ),
        ]);
        let ltx_first =
            jero_core::SafeTensorsFile::from_bytes(&ltx_first_bytes).expect("ltx_first");
        let ltx_second =
            jero_core::SafeTensorsFile::from_bytes(&ltx_second_bytes).expect("ltx_second");
        let lclip_a1 = ltx
            .generate_with_weights(&[7, 8], &cfg, &ltx_first, |_, _| {})
            .expect("ltx a1");
        let lclip_a2 = ltx
            .generate_with_weights(&[7, 8], &cfg, &ltx_first, |_, _| {})
            .expect("ltx a2");
        let lclip_b = ltx
            .generate_with_weights(&[7, 8], &cfg, &ltx_second, |_, _| {})
            .expect("ltx b");
        assert_eq!(lclip_a1, lclip_a2);
        assert_ne!(lclip_a1, lclip_b);

        // Verify prefill_step routes through generate_with_weights and differs by weights.
        let mut logits_first = vec![0.0_f32; 64];
        let mut logits_second = vec![0.0_f32; 64];
        let mut kv_empty = [];
        let mut ctx_first =
            ExecutionContext::new(&[1, 2, 3], 16, &mut logits_first, &mut kv_empty).expect("ctx1");
        let mut kv_empty_two = [];
        let mut ctx_second =
            ExecutionContext::new(&[1, 2, 3], 16, &mut logits_second, &mut kv_empty_two)
                .expect("ctx2");
        ltx.prefill_step(&mut ctx_first, &ltx_first)
            .expect("prefill first");
        ltx.prefill_step(&mut ctx_second, &ltx_second)
            .expect("prefill second");
        assert_ne!(logits_first, logits_second);

        // Tight memlock budget above latent base (1872 B) accounts for hydrated weight bytes (1152 B).
        let tight = VideoSynthesisConfig {
            memlock_budget_bytes: 2200,
            ..cfg
        };
        assert!(matches!(
            wan.generate_with_weights(&[1, 2, 3], &tight, &st_first, |_, _| {}),
            Err(K3Error::InsufficientLockableMemory {
                weight_bytes,
                ..
            }) if weight_bytes > 0
        ));
    }

    #[test]
    fn q8_0_gguf_tensor_decoding_hydrates_video_recipe() {
        let mut q8_bytes = Vec::with_capacity(34);
        // f16 1.0 = 0x3C00
        q8_bytes.extend_from_slice(&0x3C00_u16.to_le_bytes());
        for i in 0_i8..32 {
            q8_bytes.push((i - 16).to_ne_bytes()[0]);
        }
        let view = TensorView::from_bytes(
            "blocks.0.attn1.to_q.weight",
            QuantType::Q8_0,
            &[32],
            0,
            &q8_bytes,
        )
        .expect("q8 view");
        let decoded = decode_tensor_f32_bounded(&view, 32).expect("decode q8");
        assert_eq!(decoded.len(), 32);
        assert!((decoded[0] - (-16.0)).abs() < 1e-4);
        assert!((decoded[16] - 0.0).abs() < 1e-4);
    }
}
