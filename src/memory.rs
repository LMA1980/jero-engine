//! Pre-flight memory footprint calculation and physical RAM admission checks.
//!
//! Enforces deterministic upfront admission checking against available physical memory
//! (`MemAvailable` in `/proc/meminfo`) and process lockable limits (`RLIMIT_MEMLOCK`),
//! refusing runs before forward passes begin (ADR-027, ADR-037, US-01 Scenario 3).

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;

use jero_core::{DoryKvCacheMode, K3Error, ModelMetadata, QuantType, align_up};

/// Default sliding-window attention span (`dory.attention.sliding_window`) for `Dory1.0-4B`.
pub const DORY_DEFAULT_SLIDING_WINDOW: usize = 1024;

/// Estimates the raw unaligned single-slot KV cache footprint in bytes for a Dory looped nGPT model,
/// accounting for disaggregated sub-layers (`'-'` MLP = 0 bytes, `'S'` SWA bounded by `min(n_ctx, 1024)`,
/// `'*'` full attention = `n_ctx`) and `recurrent_kv_cache_mode` (`"per_loop"` vs `"last_loop"`).
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx == 0`, `loop_override` is outside `1..=4`,
/// `mode_override` is invalid, or `dory.layer_pattern` contains unrecognized characters.
/// Returns [`K3Error::ContextLengthExceeded`] if `n_ctx` exceeds `metadata.context_length()`.
#[expect(
    clippy::too_many_lines,
    reason = "computes disaggregated SWA/Full/MLP KV cache bytes across 3 Dory loop segments"
)]
pub fn estimate_dory_kv_cache_bytes(
    metadata: &ModelMetadata,
    n_ctx: usize,
    loop_override: Option<u32>,
    mode_override: Option<&str>,
) -> Result<usize, K3Error> {
    if n_ctx == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: metadata.architecture().to_owned(),
            reason: "requested context length n_ctx must be greater than zero".to_owned(),
        });
    }
    if metadata.context_length() > 0 && n_ctx > metadata.context_length() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: n_ctx,
            max_context_tokens: metadata.context_length(),
        });
    }

    let (n_input, n_recurrent, n_output, default_loops, default_mode, pattern) =
        if let Some(dory) = metadata.dory() {
            (
                dory.input_layer_count(),
                dory.recurrent_layer_count(),
                dory.output_layer_count(),
                dory.num_loops(),
                dory.recurrent_kv_cache_mode(),
                dory.layer_pattern(),
            )
        } else {
            (
                16_u32,
                40_u32,
                16_u32,
                2_u32,
                DoryKvCacheMode::PerLoop,
                "S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-",
            )
        };

    let n_loops = loop_override.unwrap_or(default_loops);
    if n_loops == 0 || n_loops > 4 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: format!("dory recurrent loop count must be in 1..=4, got {n_loops}"),
        });
    }

    let kv_mode = match mode_override {
        Some(raw) => DoryKvCacheMode::parse_mode(raw)?,
        None => default_mode,
    };

    let n_physical = (n_input + n_recurrent + n_output) as usize;
    if pattern.len() < n_physical {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: format!(
                "dory.layer_pattern length ({}) is shorter than physical layer count ({n_physical})",
                pattern.len()
            ),
        });
    }

    let head_count_kv = metadata.head_count_kv().max(1);
    let head_dim = if metadata.embedding_dim() == 2560 && metadata.head_count() == 16 {
        256_usize
    } else if metadata.head_count() > 0 {
        (metadata.embedding_dim() / metadata.head_count()).max(1)
    } else {
        256_usize
    };

    let elements_per_kv_token = 2_usize
        .checked_mul(head_count_kv)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "dory kv elements per token overflowed usize".to_owned(),
        })?;

    let full_tokens = n_ctx.div_ceil(KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
    let swa_tokens = n_ctx
        .min(DORY_DEFAULT_SLIDING_WINDOW)
        .div_ceil(KV_BLOCK_SIZE)
        * KV_BLOCK_SIZE;

    let mut total_elements = 0_usize;
    for (p, ch) in pattern.chars().take(n_physical).enumerate() {
        let p_u32 = u32::try_from(p).unwrap_or(0);
        let is_recurrent = p_u32 >= n_input && p_u32 < (n_input + n_recurrent);
        let loop_multiplier = if is_recurrent && kv_mode == DoryKvCacheMode::PerLoop {
            n_loops as usize
        } else {
            1_usize
        };

        let layer_tokens = match ch {
            '-' => 0_usize,
            'S' => swa_tokens,
            '*' => full_tokens,
            other => {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "dory".to_owned(),
                    reason: format!(
                        "invalid sub-layer character '{other}' at physical layer {p} in dory.layer_pattern"
                    ),
                });
            }
        };

        let layer_elements = loop_multiplier
            .checked_mul(layer_tokens)
            .and_then(|v| v.checked_mul(elements_per_kv_token))
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "dory layer kv elements overflowed usize".to_owned(),
            })?;
        total_elements = total_elements.checked_add(layer_elements).ok_or_else(|| {
            K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "dory total kv elements overflowed usize".to_owned(),
            }
        })?;
    }

    total_elements
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "dory raw kv bytes overflowed usize".to_owned(),
        })
}

/// Returns `true` if `tensor_name` matches a Gemma 3n Per-Layer Embedding (`PLE`) table alias
/// that should be classified as `SparseRandom` for demand-paged `NVMe` access rather than eager
/// dense repacking.
#[must_use]
pub(crate) fn is_gemma3n_ple_tensor_name(tensor_name: &str) -> bool {
    matches!(
        tensor_name,
        "per_layer_token_embd.weight"
            | "per_layer_embed_tokens.weight"
            | "embed_tokens_per_layer.weight"
    ) || tensor_name.ends_with("per_layer_token_embd.weight")
        || tensor_name.ends_with("per_layer_embed_tokens.weight")
        || tensor_name.ends_with("embed_tokens_per_layer.weight")
}

/// Computed attention KV + per-virtual-`'M'`-pass GDP state layout for a `dory2` model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Dory2ArenaLayout {
    pub(crate) attn_layers: usize,
    pub(crate) head_count_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) attn_elements: usize,
    pub(crate) gdp_elements: usize,
    pub(crate) total_elements: usize,
}

#[cfg(feature = "jero-arch-dory")]
pub(crate) fn compute_dory2_arena_layout_from_recipe(
    recipe: &jero_arch_dory::Dory2Recipe,
    n_ctx: usize,
    loop_override: Option<u32>,
    mode_override: Option<&str>,
) -> Result<Dory2ArenaLayout, K3Error> {
    if n_ctx == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory2".to_owned(),
            reason: "requested context length n_ctx must be greater than zero".to_owned(),
        });
    }
    let mut configured = recipe.clone();
    if let Some(loops) = loop_override {
        configured = configured.with_loops(loops)?;
    }
    if let Some(raw_mode) = mode_override {
        configured.kv_cache_mode = jero_arch_dory::Dory2Recipe::parse_kv_cache_mode(raw_mode)?;
    }
    configured.validate_hyperparams()?;

    let full_tokens = n_ctx
        .div_ceil(KV_BLOCK_SIZE)
        .checked_mul(KV_BLOCK_SIZE)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "dory2 block-aligned tokens overflowed usize".to_owned(),
        })?;
    let attn_layers = configured.attention_kv_layer_count()?;
    let head_count_kv = configured.num_kv_heads as usize;
    let head_dim = configured.head_dim as usize;
    let attn_elements = attn_layers
        .checked_mul(2)
        .and_then(|v| v.checked_mul(head_count_kv))
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(full_tokens))
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "dory2 attention kv elements overflowed usize".to_owned(),
        })?;
    // GDP [sk, sv, hv] + conv1d state stays isolated per virtual 'M' pass regardless of kv_cache_mode.
    let gdp_elements = configured.gdp_state_f32_len()?;
    let total_elements =
        attn_elements
            .checked_add(gdp_elements)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "dory2 combined KV + GDP elements overflowed usize".to_owned(),
            })?;
    Ok(Dory2ArenaLayout {
        attn_layers,
        head_count_kv,
        head_dim,
        attn_elements,
        gdp_elements,
        total_elements,
    })
}

#[cfg(feature = "jero-arch-dory")]
fn hydrate_dory2_recipe_from_metadata(metadata: &ModelMetadata) -> jero_arch_dory::Dory2Recipe {
    let mut recipe = jero_arch_dory::Dory2Recipe::new();
    if let Some(dim) = u32::try_from(metadata.embedding_dim())
        .ok()
        .filter(|&v| v > 0)
    {
        recipe.hidden_dim = dim;
    }
    if let Some(ffn) = metadata
        .feed_forward_length()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        recipe.ffn_dim = ffn;
    }
    if let Some(nh) = u32::try_from(metadata.head_count()).ok().filter(|&v| v > 0) {
        recipe.num_heads = nh;
    }
    if let Some(nkv) = u32::try_from(metadata.head_count_kv())
        .ok()
        .filter(|&v| v > 0)
    {
        recipe.num_kv_heads = nkv;
    }
    if let Some(kl) = metadata
        .key_length()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        recipe.head_dim = kl;
    } else if recipe.hidden_dim != 3072 && recipe.num_heads > 0 {
        recipe.head_dim = (recipe.hidden_dim / recipe.num_heads).max(2);
    }
    if let Some(eps) = metadata.rms_norm_eps() {
        recipe.rms_norm_eps = eps;
    }
    if let Some(freq) = metadata.rope_freq_base() {
        recipe.rope_theta = freq;
    }
    if let Some(vs) = metadata.vocab_size().filter(|&v| v > 0) {
        recipe.vocab_size = vs;
    }
    if let Some(dory) = metadata.dory() {
        recipe.n_input_layers = dory.input_layer_count();
        recipe.n_recurrent_layers = dory.recurrent_layer_count();
        recipe.n_output_layers = dory.output_layer_count();
        recipe.n_loops = dory.num_loops();
        recipe.kv_cache_mode = match dory.recurrent_kv_cache_mode() {
            DoryKvCacheMode::PerLoop => jero_arch_dory::DoryKvCacheMode::PerLoop,
            DoryKvCacheMode::LastLoop => jero_arch_dory::DoryKvCacheMode::LastLoop,
        };
        if !dory.layer_pattern().is_empty() {
            recipe = recipe.with_layer_pattern(dory.layer_pattern().to_owned());
        }
    }
    if recipe.hidden_dim >= 2 && recipe.loop_cond_hidden_size > recipe.hidden_dim {
        recipe.loop_cond_hidden_size = (recipe.hidden_dim & !1).max(2);
    }
    if recipe.loop_adapter_rank > recipe.hidden_dim {
        recipe.loop_adapter_rank = recipe.hidden_dim;
    }
    recipe
}

#[cfg(feature = "jero-arch-dory")]
pub(crate) fn hydrate_dory2_recipe_from_gguf_for_sizing(
    gguf: &jero_core::GgufFile<'_>,
) -> Result<jero_arch_dory::Dory2Recipe, K3Error> {
    if let Ok(recipe) = jero_arch_dory::Dory2Recipe::from_gguf(gguf) {
        return Ok(recipe);
    }
    if gguf.architecture() != "dory2" {
        return jero_arch_dory::Dory2Recipe::from_gguf(gguf);
    }
    let mut recipe = hydrate_dory2_recipe_from_metadata(gguf.metadata());
    let read_u32 = |key: &str| {
        gguf.metadata_value(key)
            .and_then(jero_core::GgufValue::as_u32)
    };
    if let Some(v) = read_u32("dory2.input_layer_count") {
        recipe.n_input_layers = v;
    }
    if let Some(v) = read_u32("dory2.recurrent_layer_count") {
        recipe.n_recurrent_layers = v;
    }
    if let Some(v) = read_u32("dory2.output_layer_count") {
        recipe.n_output_layers = v;
    }
    if let Some(v) = read_u32("dory2.num_loops").or_else(|| read_u32("dory2.n_loops")) {
        recipe = recipe.with_loops(v)?;
    }
    if let Some(pat) = gguf
        .metadata_value("dory2.layer_pattern")
        .and_then(jero_core::GgufValue::as_str)
    {
        recipe = recipe.with_layer_pattern(pat.to_owned());
    }
    if let Some(mode) = gguf
        .metadata_value("dory2.recurrent_kv_cache_mode")
        .and_then(jero_core::GgufValue::as_str)
    {
        recipe.kv_cache_mode = jero_arch_dory::Dory2Recipe::parse_kv_cache_mode(mode)?;
    }
    if let Some(v) = read_u32("dory2.loop_conditioning.hidden_size") {
        recipe.loop_cond_hidden_size = v;
    }
    if let Some(v) = read_u32("dory2.loop_adapter_rank") {
        recipe.loop_adapter_rank = v;
    }
    if let Some(v) = read_u32("dory2.ssm.conv_kernel") {
        recipe.ssm_conv_kernel = v;
    }
    if let Some(v) = read_u32("dory2.ssm.inner_size") {
        recipe.ssm_d_inner = v;
    }
    if let Some(v) = read_u32("dory2.ssm.state_size") {
        recipe.ssm_d_state = v;
    }
    if let Some(v) = read_u32("dory2.ssm.time_step_rank") {
        recipe.ssm_dt_rank = v;
    }
    if let Some(v) = read_u32("dory2.ssm.group_count") {
        recipe.ssm_n_group = v;
    }
    if let Some(v) = read_u32("dory2.ssm.householder_count") {
        recipe.ssm_n_householder = v;
    }
    recipe.validate_hyperparams()?;
    Ok(recipe)
}

#[expect(
    clippy::too_many_lines,
    reason = "computes dory2 attention KV + GDP state across both compiled and fallback feature paths"
)]
pub(crate) fn compute_dory2_arena_layout(
    metadata: &ModelMetadata,
    n_ctx: usize,
    loop_override: Option<u32>,
    mode_override: Option<&str>,
) -> Result<Dory2ArenaLayout, K3Error> {
    if n_ctx == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: metadata.architecture().to_owned(),
            reason: "requested context length n_ctx must be greater than zero".to_owned(),
        });
    }
    if metadata.context_length() > 0 && n_ctx > metadata.context_length() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: n_ctx,
            max_context_tokens: metadata.context_length(),
        });
    }

    #[cfg(feature = "jero-arch-dory")]
    {
        let recipe = hydrate_dory2_recipe_from_metadata(metadata);
        compute_dory2_arena_layout_from_recipe(&recipe, n_ctx, loop_override, mode_override)
    }

    #[cfg(not(feature = "jero-arch-dory"))]
    {
        const FALLBACK_PATTERN: &str = "M-M-M-*-M-M-*-M-M-M-*-M-M-M-*-M-M-M-*-M-M-M-*-M-M-*-";
        let (n_input, n_recurrent, n_output, default_loops, default_mode, pattern) =
            if let Some(dory) = metadata.dory() {
                (
                    dory.input_layer_count(),
                    dory.recurrent_layer_count(),
                    dory.output_layer_count(),
                    dory.num_loops(),
                    dory.recurrent_kv_cache_mode(),
                    dory.layer_pattern(),
                )
            } else {
                (
                    14_u32,
                    24_u32,
                    14_u32,
                    2_u32,
                    DoryKvCacheMode::PerLoop,
                    FALLBACK_PATTERN,
                )
            };
        let n_loops = loop_override.unwrap_or(default_loops);
        if n_loops == 0 || n_loops > 4 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("dory2.num_loops must be in 1..=4, got {n_loops}"),
            });
        }
        let kv_mode = match mode_override {
            Some(raw) => DoryKvCacheMode::parse_mode(raw)?,
            None => default_mode,
        };
        let n_phys = (n_input + n_recurrent + n_output) as usize;
        if pattern.len() < n_phys {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!(
                    "dory2.layer_pattern length ({}) shorter than physical layer count ({n_phys})",
                    pattern.len()
                ),
            });
        }
        let mut attn_layers = 0_usize;
        let mut gdp_slots = 0_usize;
        for (p, ch) in pattern.chars().take(n_phys).enumerate() {
            let p_u32 = u32::try_from(p).unwrap_or(0);
            let is_rec = p_u32 >= n_input && p_u32 < (n_input + n_recurrent);
            match ch {
                '*' => {
                    attn_layers += if is_rec && kv_mode == DoryKvCacheMode::PerLoop {
                        n_loops as usize
                    } else {
                        1
                    };
                }
                'M' => {
                    gdp_slots += if is_rec { n_loops as usize } else { 1 };
                }
                '-' => {}
                other => {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: "dory2".to_owned(),
                        reason: format!("invalid dory2 sub-layer char '{other}' at layer {p}"),
                    });
                }
            }
        }
        let head_count_kv = metadata.head_count_kv().max(1);
        let head_dim = metadata
            .key_length()
            .unwrap_or_else(|| {
                if metadata.head_count() > 0 {
                    (metadata.embedding_dim() / metadata.head_count()).max(1)
                } else {
                    128
                }
            })
            .max(1);
        let full_tokens = n_ctx.div_ceil(KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
        let attn_elements = attn_layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(head_count_kv))
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(full_tokens))
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "dory2 attention kv elements overflowed usize".to_owned(),
            })?;
        let d_conv = metadata.ssm_conv_kernel().unwrap_or(4).max(2);
        let d_inner = metadata.ssm_inner_size().unwrap_or(3072).max(1);
        let d_state = metadata.ssm_state_size().unwrap_or(64).max(1);
        let n_group = metadata.ssm_group_count().unwrap_or(8).max(1);
        let m_hh = 3_usize;
        let conv_dim = m_hh * d_inner + (m_hh + 1) * n_group * d_state;
        let per_m_elems = (d_conv - 1) * conv_dim + d_state * d_inner;
        let gdp_elements =
            gdp_slots
                .checked_mul(per_m_elems)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: "kv_cache".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: usize::MAX,
                    reason: "dory2 GDP elements overflowed usize".to_owned(),
                })?;
        let total_elements =
            attn_elements
                .checked_add(gdp_elements)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: "kv_cache".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: usize::MAX,
                    reason: "dory2 total elements overflowed usize".to_owned(),
                })?;
        Ok(Dory2ArenaLayout {
            attn_layers,
            head_count_kv,
            head_dim,
            attn_elements,
            gdp_elements,
            total_elements,
        })
    }
}

/// Estimates raw unaligned single-slot hybrid arena bytes for a `dory2` looped architecture:
/// full-attention `'*'` KV cache (`last_loop` shares recurrent `'*'` slots; `per_loop` keeps
/// distinct slots per loop) **plus** distinct per-virtual-`'M'`-pass Gated `DeltaProduct`
/// `[sk, sv, hv]` and `conv1d` recurrent state bytes.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx == 0`, `loop_override` is outside `1..=4`,
/// `mode_override` is invalid, or the `dory2` layer pattern is malformed.
/// Returns [`K3Error::ContextLengthExceeded`] if `n_ctx` exceeds `metadata.context_length()`.
pub fn estimate_dory2_kv_cache_bytes(
    metadata: &ModelMetadata,
    n_ctx: usize,
    loop_override: Option<u32>,
    mode_override: Option<&str>,
) -> Result<usize, K3Error> {
    let layout = compute_dory2_arena_layout(metadata, n_ctx, loop_override, mode_override)?;
    layout
        .total_elements
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "dory2 raw kv+gdp bytes overflowed usize".to_owned(),
        })
}

/// Estimates raw unaligned single-slot hybrid arena bytes from a hydrated [`jero_arch_dory::Dory2Recipe`].
///
/// # Errors
///
/// Same as [`estimate_dory2_kv_cache_bytes`].
#[cfg(feature = "jero-arch-dory")]
pub fn estimate_dory2_kv_cache_bytes_from_recipe(
    recipe: &jero_arch_dory::Dory2Recipe,
    n_ctx: usize,
    loop_override: Option<u32>,
    mode_override: Option<&str>,
) -> Result<usize, K3Error> {
    let layout =
        compute_dory2_arena_layout_from_recipe(recipe, n_ctx, loop_override, mode_override)?;
    layout
        .total_elements
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "dory2 raw kv+gdp bytes overflowed usize".to_owned(),
        })
}

/// Estimates raw unaligned single-slot hybrid arena bytes directly from a parsed `dory2` [`jero_core::GgufFile`].
///
/// # Errors
///
/// Same as [`estimate_dory2_kv_cache_bytes`].
#[cfg(feature = "jero-arch-dory")]
pub fn estimate_dory2_kv_cache_bytes_from_gguf(
    gguf: &jero_core::GgufFile<'_>,
    n_ctx: usize,
    loop_override: Option<u32>,
    mode_override: Option<&str>,
) -> Result<usize, K3Error> {
    if gguf.metadata().context_length() > 0 && n_ctx > gguf.metadata().context_length() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: n_ctx,
            max_context_tokens: gguf.metadata().context_length(),
        });
    }
    let recipe = hydrate_dory2_recipe_from_gguf_for_sizing(gguf)?;
    estimate_dory2_kv_cache_bytes_from_recipe(&recipe, n_ctx, loop_override, mode_override)
}

/// Per-layer KV cache retention policy for hybrid local sliding-window and global full-context
/// architectures (such as `gemma2`, `gemma3`, and `gemma4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKvPolicy {
    /// Retains all tokens up to `n_ctx`.
    GlobalFullContext,
    /// Retains a bounded cyclic ring buffer of at most `min(n_ctx, window_tokens)` tokens.
    SlidingWindow {
        /// Sliding window token capacity for this layer.
        window_tokens: usize,
    },
}

/// Builds the canonical per-layer KV retention policies for Gemma architectures:
/// - `gemma2`: 1:1 alternating (`layer_idx % 2 == 0` sliding window, odd global)
/// - `gemma3` / `gemma4`: 5:1 interleaved (`(layer_idx + 1) % 6 == 0` global, all others local)
#[must_use]
pub fn gemma_layer_kv_policies(
    architecture: &str,
    layer_count: usize,
    sliding_window: Option<usize>,
) -> Vec<LayerKvPolicy> {
    let default_window = match architecture {
        "gemma2" => 4096,
        _ => 1024,
    };
    let window_tokens = sliding_window.unwrap_or(default_window).max(1);

    (0..layer_count)
        .map(|layer_idx| {
            let is_global = if architecture == "gemma2" {
                layer_idx % 2 == 1
            } else {
                (layer_idx + 1) % 6 == 0
            };
            if is_global {
                LayerKvPolicy::GlobalFullContext
            } else {
                LayerKvPolicy::SlidingWindow { window_tokens }
            }
        })
        .collect()
}

#[cfg(feature = "jero-arch-ssm")]
pub use jero_arch_ssm::HybridLayerKind;

/// Disambiguates per-layer state backing across hybrid SSM/short-conv/attention architectures (`#59`).
#[cfg(not(feature = "jero-arch-ssm"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridLayerKind {
    /// Standard transformer GQA attention layer backed by paged KV cache blocks.
    GqaAttention {
        /// Compact attention-only KV layer slot index (`0..num_attention_layers`).
        kv_layer_slot: usize,
    },
    /// Mamba-2 Selective State-Space Duality (SSD) layer backed by O(1) ping-pong recurrent slots.
    Mamba2Ssd {
        /// Compact recurrent layer slot index (`0..num_recurrent_layers`).
        recurrent_layer_slot: usize,
    },
    /// `LiquidAI` LFM2 gated causal short-convolution layer backed by O(1) ping-pong recurrent slots.
    Lfm2ShortConv {
        /// Compact recurrent layer slot index (`0..num_recurrent_layers`).
        recurrent_layer_slot: usize,
    },
}

/// Computes the combined paged-KV + O(1) double-buffered ping-pong recurrent arena byte budget
/// for a hybrid [`HybridLayerKind`] schedule (`#62`).
///
/// Only [`HybridLayerKind::GqaAttention`] layers scale with `kv_bytes_per_attn_layer`, while
/// [`HybridLayerKind::Mamba2Ssd`] and [`HybridLayerKind::Lfm2ShortConv`] layers reserve fixed O(1)
/// dual-bank ping-pong slots sized by `state_bytes_per_ssm_layer` plus the checkpoint header.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx == 0`, or [`K3Error::TensorBoundsError`] if
/// byte accumulation overflows `usize`.
pub fn estimate_hybrid_ssm_arena_bytes(
    schedule: &[HybridLayerKind],
    n_ctx: usize,
    kv_bytes_per_attn_layer: usize,
    state_bytes_per_ssm_layer: usize,
) -> Result<usize, K3Error> {
    if n_ctx == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "hybrid".to_owned(),
            reason: "requested context length n_ctx must be greater than zero".to_owned(),
        });
    }

    let mut attn_layers = 0_usize;
    let mut recurrent_layers = 0_usize;
    for kind in schedule {
        match kind {
            HybridLayerKind::GqaAttention { .. } => attn_layers += 1,
            HybridLayerKind::Mamba2Ssd { .. } | HybridLayerKind::Lfm2ShortConv { .. } => {
                recurrent_layers += 1;
            }
        }
    }

    let overflow = |reason: &str| K3Error::TensorBoundsError {
        tensor_name: "hybrid_ssm_arena".to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: usize::MAX,
        reason: reason.to_owned(),
    };

    let kv_total = attn_layers
        .checked_mul(kv_bytes_per_attn_layer)
        .ok_or_else(|| overflow("hybrid KV bytes overflowed usize"))?;

    let recurrent_total = if recurrent_layers == 0 {
        0
    } else {
        let header_bytes = size_of::<jero_core::RecurrentStateSlotHeader>();
        let banks_bytes = recurrent_layers
            .checked_mul(2)
            .and_then(|slots| slots.checked_mul(state_bytes_per_ssm_layer))
            .ok_or_else(|| overflow("hybrid dual-bank recurrent bytes overflowed usize"))?;
        header_bytes
            .checked_add(banks_bytes)
            .ok_or_else(|| overflow("hybrid recurrent region bytes overflowed usize"))?
    };

    kv_total
        .checked_add(recurrent_total)
        .ok_or_else(|| overflow("combined hybrid arena bytes overflowed usize"))
}

/// Returns `true` when `arch` is a pure linear-time SSM/RNN architecture (`mamba`, `mamba2`,
/// `rwkv6`, `rwkv7`) whose persistent state size is strictly O(1) independent of `n_ctx`.
#[must_use]
pub(crate) const fn is_pure_recurrent_arch(arch: &str) -> bool {
    matches!(arch.as_bytes(), b"mamba" | b"mamba2" | b"rwkv6" | b"rwkv7")
}

/// Returns `true` when `arch` interleaves attention layers with SSM/short-conv/linear-attention layers
/// (`jamba`, `zamba2`, `granitehybrid`, `lfm2`, `lfm2moe`, `lfm3`, `nemotron_h`, `nemotron_h_moe`,
/// `falcon-h1`, `zaya1`, `metis16`, `plamo2`, `qwen3next`, `kimi_linear`, `kimi_k3`, `bailingmoe3`).
#[must_use]
pub(crate) const fn is_hybrid_ssm_arch(arch: &str) -> bool {
    matches!(
        arch.as_bytes(),
        b"jamba"
            | b"zamba2"
            | b"granitehybrid"
            | b"lfm2"
            | b"lfm2moe"
            | b"lfm3"
            | b"nemotron_h"
            | b"nemotron_h_moe"
            | b"falcon-h1"
            | b"zaya1"
            | b"metis16"
            | b"plamo2"
            | b"qwen3next"
            | b"kimi_linear"
            | b"kimi_k3"
            | b"bailingmoe3"
    )
}

/// Computes single-slot O(1) dual-bank ping-pong recurrent state bytes for pure SSM/RWKV checkpoints.
pub(crate) fn estimate_pure_recurrent_raw_bytes_per_slot(
    metadata: &ModelMetadata,
) -> Result<usize, K3Error> {
    let arch = metadata.architecture();
    let num_layers = metadata.layer_count().max(1);
    let overflow = |reason: &str| K3Error::TensorBoundsError {
        tensor_name: "recurrent_state_arena".to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: usize::MAX,
        reason: reason.to_owned(),
    };

    let (conv_bytes_per_layer, ssm_bytes_per_layer) = if matches!(arch, "rwkv6" | "rwkv7") {
        let dim = metadata.embedding_dim().max(1);
        let head_size = metadata.wkv_head_size().unwrap_or(64).min(dim).max(1);
        let n_heads = (dim / head_size).max(1);
        let conv_bytes = 2_usize
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| overflow("rwkv token-shift state bytes overflowed usize"))?;
        let ssm_bytes = n_heads
            .checked_mul(head_size)
            .and_then(|v| v.checked_mul(head_size))
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| overflow("rwkv wkv state bytes overflowed usize"))?;
        (conv_bytes, ssm_bytes)
    } else {
        let d_inner = metadata
            .ssm_inner_size()
            .unwrap_or_else(|| metadata.embedding_dim().saturating_mul(2))
            .max(1);
        let d_conv = metadata.ssm_conv_kernel().unwrap_or(4).max(1);
        let d_state = metadata.ssm_state_size().unwrap_or(16).max(1);
        let conv_bytes = d_inner
            .checked_mul(d_conv)
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| overflow("mamba2 conv state bytes overflowed usize"))?;
        let ssm_bytes = d_inner
            .checked_mul(d_state)
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| overflow("mamba2 ssm state bytes overflowed usize"))?;
        (conv_bytes, ssm_bytes)
    };

    let per_layer = conv_bytes_per_layer
        .checked_add(ssm_bytes_per_layer)
        .ok_or_else(|| overflow("recurrent per-layer state bytes overflowed usize"))?;
    let bank_bytes = num_layers
        .checked_mul(per_layer)
        .ok_or_else(|| overflow("recurrent bank bytes overflowed usize"))?;
    let header_bytes = size_of::<jero_core::RecurrentStateSlotHeader>();
    header_bytes
        .checked_add(
            bank_bytes
                .checked_mul(2)
                .ok_or_else(|| overflow("dual-bank recurrent bytes overflowed usize"))?,
        )
        .ok_or_else(|| overflow("total recurrent state bytes overflowed usize"))
}

/// Counts `(attention_layers, recurrent_layers)` across a hybrid checkpoint using GGUF per-layer
/// `head_count_kv` arrays or layer tensor names (`blk.{i}.attn_q.weight` vs SSM/shortconv).
#[must_use]
const fn even_kv_head_dim(raw: usize) -> usize {
    let clamped = if raw < 2 { 2 } else { raw };
    if clamped % 2 == 0 {
        clamped
    } else {
        clamped - 1
    }
}

/// Classifies layers `0..num_layers` into compact [`HybridLayerKind`] execution slots by inspecting
/// GGUF naming across `blk.{i}.attn_q.weight` / `blk.{i}.attn_k.weight`
/// ([`HybridLayerKind::GqaAttention`]), `blk.{i}.shortconv.*` ([`HybridLayerKind::Lfm2ShortConv`]),
/// and `blk.{i}.ssm_*` ([`HybridLayerKind::Mamba2Ssd`]). Layers lacking distinguishing tensors
/// default to [`HybridLayerKind::GqaAttention`] with monotonically assigned compact slot indices.
pub(crate) fn resolve_hybrid_schedule_by_probe(
    num_layers: usize,
    mut contains: impl FnMut(&str) -> bool,
) -> (Vec<HybridLayerKind>, bool) {
    let mut schedule = Vec::with_capacity(num_layers);
    let mut next_kv_slot = 0_usize;
    let mut next_recurrent_slot = 0_usize;
    let mut saw_known_tensor = false;

    for layer in 0..num_layers {
        let is_attn = contains(&format!("blk.{layer}.attn_q.weight"))
            || contains(&format!("blk.{layer}.attn_k.weight"))
            || contains(&format!("blk.{layer}.attn_qkv.weight"));
        if is_attn {
            saw_known_tensor = true;
            schedule.push(HybridLayerKind::GqaAttention {
                kv_layer_slot: next_kv_slot,
            });
            next_kv_slot += 1;
            continue;
        }

        let is_shortconv = contains(&format!("blk.{layer}.shortconv.conv.weight"))
            || contains(&format!("blk.{layer}.shortconv.in_proj.weight"))
            || contains(&format!("blk.{layer}.shortconv.out_proj.weight"))
            || contains(&format!("blk.{layer}.shortconv_conv.weight"));
        if is_shortconv {
            saw_known_tensor = true;
            schedule.push(HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot: next_recurrent_slot,
            });
            next_recurrent_slot += 1;
            continue;
        }

        let is_ssm = contains(&format!("blk.{layer}.ssm_in.weight"))
            || contains(&format!("blk.{layer}.ssm_out.weight"))
            || contains(&format!("blk.{layer}.ssm_conv1d.weight"));
        if is_ssm {
            saw_known_tensor = true;
            schedule.push(HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: next_recurrent_slot,
            });
            next_recurrent_slot += 1;
            continue;
        }

        schedule.push(HybridLayerKind::GqaAttention {
            kv_layer_slot: next_kv_slot,
        });
        next_kv_slot += 1;
    }

    (schedule, saw_known_tensor)
}

#[must_use]
pub(crate) fn default_hybrid_layer_schedule(arch: &str, num_layers: usize) -> Vec<HybridLayerKind> {
    let mut schedule = Vec::with_capacity(num_layers);
    let mut kv_slot = 0_usize;
    let mut rec_slot = 0_usize;
    for idx in 0..num_layers {
        let is_attn = match arch {
            "jamba" | "zamba2" => idx % 8 == 4,
            "granitehybrid" | "nemotron_h" | "nemotron_h_moe" | "plamo2" => idx % 8 == 7,
            "zaya1" | "qwen3next" | "kimi_linear" | "kimi_k3" | "bailingmoe3" => idx % 4 == 3,
            "metis16" => idx % 6 == 5,
            "lfm2" | "lfm2moe" | "lfm3" => matches!(idx % 16, 2 | 5 | 8 | 10 | 12 | 14),
            _ => true,
        };
        if is_attn {
            schedule.push(HybridLayerKind::GqaAttention {
                kv_layer_slot: kv_slot,
            });
            kv_slot += 1;
        } else {
            let kind = if matches!(arch, "lfm2" | "lfm2moe" | "lfm3") {
                HybridLayerKind::Lfm2ShortConv {
                    recurrent_layer_slot: rec_slot,
                }
            } else {
                HybridLayerKind::Mamba2Ssd {
                    recurrent_layer_slot: rec_slot,
                }
            };
            schedule.push(kind);
            rec_slot += 1;
        }
    }
    schedule
}

/// Resolves a hybrid layer schedule purely from [`ModelMetadata`] (inspecting tensor descriptors,
/// `head_count_kv_per_layer`, and canonical per-architecture layer templates).
#[must_use]
pub fn resolve_hybrid_layer_schedule_for_metadata(
    arch: &str,
    num_layers: usize,
    metadata: Option<&ModelMetadata>,
) -> Vec<HybridLayerKind> {
    if let Some(meta) = metadata {
        if !meta.tensors().is_empty() {
            let (by_meta_tensors, saw_known) =
                resolve_hybrid_schedule_by_probe(num_layers, |name| {
                    meta.find_tensor(name).is_some()
                });
            if saw_known
                && by_meta_tensors
                    .iter()
                    .any(|k| !matches!(k, HybridLayerKind::GqaAttention { .. }))
            {
                return by_meta_tensors;
            }
        }

        let per_layer_kv = meta.head_count_kv_per_layer();
        if !per_layer_kv.is_empty() {
            let mut schedule = Vec::with_capacity(num_layers);
            let mut next_kv_slot = 0_usize;
            let mut next_recurrent_slot = 0_usize;
            let use_shortconv = matches!(arch, "lfm2" | "lfm2moe" | "lfm3");
            for idx in 0..num_layers {
                let kv_heads = per_layer_kv.get(idx).copied().unwrap_or(0);
                if kv_heads > 0 {
                    schedule.push(HybridLayerKind::GqaAttention {
                        kv_layer_slot: next_kv_slot,
                    });
                    next_kv_slot += 1;
                } else {
                    let kind = if use_shortconv {
                        HybridLayerKind::Lfm2ShortConv {
                            recurrent_layer_slot: next_recurrent_slot,
                        }
                    } else {
                        HybridLayerKind::Mamba2Ssd {
                            recurrent_layer_slot: next_recurrent_slot,
                        }
                    };
                    schedule.push(kind);
                    next_recurrent_slot += 1;
                }
            }
            return schedule;
        }
    }

    default_hybrid_layer_schedule(arch, num_layers)
}

pub(crate) fn count_hybrid_schedule_layers(metadata: &ModelMetadata) -> (usize, usize) {
    let total_layers = metadata.layer_count().max(1);
    let schedule = resolve_hybrid_layer_schedule_for_metadata(
        metadata.architecture(),
        total_layers,
        Some(metadata),
    );
    let attn = schedule
        .iter()
        .filter(|k| matches!(k, HybridLayerKind::GqaAttention { .. }))
        .count();
    let rec = schedule.len().saturating_sub(attn);
    (attn, rec)
}

/// Computes the per-layer O(1) recurrent state element count (`f32` elements) shared by
/// pre-flight arena sizing ([`estimate_hybrid_recurrent_bytes_per_layer`]) and hybrid recipe
/// execution (`crate::ssm::HybridSsmTransformerRecipe`).
pub(crate) fn hybrid_recurrent_slot_floats(
    arch: &str,
    hidden_dim: usize,
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
    l_cache: usize,
) -> Option<usize> {
    if matches!(arch, "lfm2" | "lfm2moe" | "lfm3") {
        let dim = hidden_dim.max(2);
        let conv_hist = l_cache.max(2) - 1;
        dim.checked_mul(conv_hist)
    } else {
        let inner = d_inner.max(2);
        let conv_hist = d_conv.max(2) - 1;
        let state = d_state.max(1);
        inner.checked_mul(conv_hist.checked_add(state)?)
    }
}

/// Estimates raw per-layer recurrent state bytes for a hybrid model's SSM or shortconv layers.
pub(crate) fn estimate_hybrid_recurrent_bytes_per_layer(
    metadata: &ModelMetadata,
) -> Result<usize, K3Error> {
    let overflow = |reason: &str| K3Error::TensorBoundsError {
        tensor_name: "hybrid_recurrent_state".to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: usize::MAX,
        reason: reason.to_owned(),
    };
    let arch = metadata.architecture();
    let default_d_state = if arch == "granitehybrid" { 128 } else { 16 };
    let hidden_dim = metadata.embedding_dim().max(2);
    let d_inner = metadata
        .ssm_inner_size()
        .unwrap_or_else(|| metadata.embedding_dim().saturating_mul(2))
        .max(2);
    let d_conv = metadata.ssm_conv_kernel().unwrap_or(4).max(2);
    let d_state = metadata.ssm_state_size().unwrap_or(default_d_state).max(1);
    let l_cache = metadata.shortconv_l_cache().unwrap_or(3).max(2);
    let err_msg = if matches!(arch, "lfm2" | "lfm2moe" | "lfm3") {
        "lfm2 shortconv state bytes overflowed usize"
    } else {
        "hybrid ssm state bytes overflowed usize"
    };
    hybrid_recurrent_slot_floats(arch, hidden_dim, d_inner, d_conv, d_state, l_cache)
        .and_then(|floats| floats.checked_mul(size_of::<f32>()))
        .ok_or_else(|| overflow(err_msg))
}

/// Resolves effective `(head_count_kv, head_dim)` for standard/hybrid KV arena sizing.
#[must_use]
pub(crate) fn infer_kv_head_geom(metadata: &ModelMetadata) -> (usize, usize) {
    let head_count_kv = metadata
        .head_count_kv_per_layer()
        .iter()
        .copied()
        .filter(|&v| v > 0)
        .max()
        .unwrap_or_else(|| metadata.head_count_kv().max(1));
    let raw_head_dim = metadata
        .key_length()
        .unwrap_or_else(|| {
            if metadata.head_count() > 0 {
                metadata.embedding_dim() / metadata.head_count()
            } else {
                metadata.embedding_dim()
            }
        })
        .max(1);
    let head_dim = even_kv_head_dim(raw_head_dim);
    (head_count_kv, head_dim)
}

/// Estimates raw KV/MLA + O(1) recurrent arena bytes for a single slot of a hybrid SSM/attention model.
#[expect(
    clippy::too_many_lines,
    reason = "routes hybrid SSM, Falcon-H1, Zaya1/Metis16/PLaMo2, Kimi KDA+MLA, and standard hybrid KV+recurrent sizing"
)]
pub(crate) fn estimate_hybrid_raw_bytes_per_slot(
    metadata: &ModelMetadata,
    n_ctx: usize,
    blocks_per_slot: usize,
) -> Result<usize, K3Error> {
    let arch = metadata.architecture();
    #[cfg(feature = "jero-arch-ssm")]
    match arch {
        "falcon-h1" => {
            let recipe = jero_arch_ssm::FalconH1Recipe::from_metadata(metadata);
            return jero_arch_ssm::estimate_falcon_h1_state_bytes(&recipe, n_ctx);
        }
        "zaya1" => {
            let recipe = jero_arch_ssm::Zaya1Recipe::from_metadata(metadata);
            return jero_arch_ssm::estimate_variant_state_bytes(&recipe.config, n_ctx);
        }
        "metis16" => {
            let recipe = jero_arch_ssm::Metis16Recipe::from_metadata(metadata);
            return jero_arch_ssm::estimate_variant_state_bytes(&recipe.config, n_ctx);
        }
        "plamo2" => {
            let recipe = jero_arch_ssm::Plamo2Recipe::from_metadata(metadata);
            return jero_arch_ssm::estimate_variant_state_bytes(&recipe.config, n_ctx);
        }
        _ => {}
    }

    let (attn_layers, rec_layers) = count_hybrid_schedule_layers(metadata);
    let (head_count_kv, head_dim) = infer_kv_head_geom(metadata);
    let kv_tokens =
        blocks_per_slot
            .checked_mul(KV_BLOCK_SIZE)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "hybrid kv tokens overflowed usize".to_owned(),
            })?;

    if matches!(arch, "kimi_linear" | "kimi_k3") {
        let kv_lora_rank = metadata.kv_lora_rank().unwrap_or(512).max(1);
        let qk_rope_head_dim = metadata.qk_rope_head_dim().unwrap_or(64).max(1);
        let kv_latent_dim = kv_lora_rank.saturating_add(qk_rope_head_dim);
        let kv_bytes_per_attn_layer = kv_latent_dim
            .checked_mul(kv_tokens)
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "kimi MLA hybrid kv per-layer bytes overflowed usize".to_owned(),
            })?;
        let n_heads = metadata.head_count().max(1);
        let k_dim = metadata.qk_nope_head_dim().unwrap_or(128).max(1);
        let v_dim = metadata.v_head_dim().unwrap_or(128).max(1);
        let conv_k = metadata.ssm_conv_kernel().unwrap_or(4).max(2);
        let kda_conv_floats = n_heads
            .saturating_mul(conv_k - 1)
            .saturating_mul(2 * k_dim + v_dim);
        let kda_state_floats = n_heads.saturating_mul(k_dim).saturating_mul(v_dim);
        let state_bytes_per_kda = kda_conv_floats
            .checked_add(kda_state_floats)
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "kimi KDA per-layer state bytes overflowed usize".to_owned(),
            })?;
        let mut schedule = Vec::with_capacity(attn_layers + rec_layers);
        for slot in 0..attn_layers {
            schedule.push(HybridLayerKind::GqaAttention {
                kv_layer_slot: slot,
            });
        }
        for slot in 0..rec_layers {
            schedule.push(HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: slot,
            });
        }
        return estimate_hybrid_ssm_arena_bytes(
            &schedule,
            n_ctx,
            kv_bytes_per_attn_layer,
            state_bytes_per_kda,
        );
    }

    let kv_bytes_per_attn_layer = 2_usize
        .checked_mul(head_count_kv)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(kv_tokens))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "hybrid kv per-layer bytes overflowed usize".to_owned(),
        })?;
    let state_bytes_per_ssm = if rec_layers == 0 {
        0
    } else {
        estimate_hybrid_recurrent_bytes_per_layer(metadata)?
    };
    let mut synthetic_schedule = Vec::with_capacity(attn_layers + rec_layers);
    for slot in 0..attn_layers {
        synthetic_schedule.push(HybridLayerKind::GqaAttention {
            kv_layer_slot: slot,
        });
    }
    for slot in 0..rec_layers {
        if matches!(metadata.architecture(), "lfm2" | "lfm2moe") {
            synthetic_schedule.push(HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot: slot,
            });
        } else {
            synthetic_schedule.push(HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: slot,
            });
        }
    }
    estimate_hybrid_ssm_arena_bytes(
        &synthetic_schedule,
        n_ctx,
        kv_bytes_per_attn_layer,
        state_bytes_per_ssm,
    )
}

/// Estimates exact raw KV cache byte requirements across heterogeneous [`LayerKvPolicy`] layers,
/// bounding each local sliding-window layer to `min(n_ctx, window_tokens)` tokens.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx == 0`, `head_count_kv == 0`, `head_dim == 0`,
/// `policies` is empty, or any `SlidingWindow { window_tokens }` has zero window capacity.
/// Returns [`K3Error::TensorBoundsError`] on `usize` overflow.
pub fn estimate_hybrid_kv_cache_bytes(
    n_ctx: usize,
    head_count_kv: usize,
    head_dim: usize,
    policies: &[LayerKvPolicy],
) -> Result<usize, K3Error> {
    if n_ctx == 0 || head_count_kv == 0 || head_dim == 0 || policies.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "gemma".to_owned(),
            reason: format!(
                "invalid hybrid KV geometry: n_ctx={n_ctx}, head_count_kv={head_count_kv}, head_dim={head_dim}, layers={}",
                policies.len()
            ),
        });
    }

    let kv_bytes_per_token_per_layer = 2usize
        .checked_mul(head_count_kv)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "hybrid KV per-layer token byte stride overflowed usize".to_owned(),
        })?;

    let mut total_bytes = 0usize;
    for policy in policies {
        let cap_tokens = match *policy {
            LayerKvPolicy::GlobalFullContext => n_ctx,
            LayerKvPolicy::SlidingWindow { window_tokens } => {
                if window_tokens == 0 {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: "gemma".to_owned(),
                        reason: "sliding-window layer policy must specify window_tokens > 0"
                            .to_owned(),
                    });
                }
                n_ctx.min(window_tokens)
            }
        };
        let layer_bytes = cap_tokens
            .checked_mul(kv_bytes_per_token_per_layer)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "hybrid KV layer byte capacity overflowed usize".to_owned(),
            })?;
        total_bytes =
            total_bytes
                .checked_add(layer_bytes)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: "kv_cache".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: usize::MAX,
                    reason: "hybrid KV total byte capacity overflowed usize".to_owned(),
                })?;
    }

    Ok(total_bytes)
}

/// Default system page size fallback in bytes if `sysconf` query fails.
pub const DEFAULT_PAGE_SIZE: usize = 4096;

/// Tokens per KV block in the paged KV cache arena (ADR-004, `kv-allocator.md`).
pub const KV_BLOCK_SIZE: usize = 16;

/// Returns the system memory page size in bytes.
#[must_use]
pub fn system_page_size() -> usize {
    // SAFETY: sysconf(_SC_PAGESIZE) is a standard POSIX query with no side effects.
    let val = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if val > 0 {
        usize::try_from(val).unwrap_or(DEFAULT_PAGE_SIZE)
    } else {
        DEFAULT_PAGE_SIZE
    }
}

/// Structured page-aligned memory footprint for a model placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryFootprint {
    /// Exact page-aligned bytes required for mapped model weights.
    pub weight_bytes: u64,
    /// Exact page-aligned bytes required for the single-slot KV cache arena.
    pub kv_bytes: u64,
    /// Total base page-aligned bytes required for weights and KV cache (`weight_bytes + kv_bytes`).
    pub total_required_bytes: u64,
    /// Number of 16-token blocks allocated for the KV cache.
    pub kv_block_count: usize,
    /// Total token capacity allocated for the KV cache (`kv_block_count * 16`).
    pub kv_allocated_tokens: usize,
    /// Estimated page-aligned bytes required for the load-time repacked weight arena.
    /// Downgraded to `0` when base footprint fits but optional repack arena exceeds memory limits.
    pub repack_arena_bytes: usize,
    /// Estimated page-aligned bytes required for bounded chunked prefill scratch buffers.
    pub prefill_scratch_bytes: usize,
    /// Whether eager load-time weight repacking is permitted within active memory/memlock headroom.
    pub eager_repack_enabled: bool,
}

impl MemoryFootprint {
    /// Returns the non-optional locked base footprint (`weight_bytes + kv_bytes + prefill_scratch_bytes`).
    #[must_use]
    pub const fn base_required_bytes(&self) -> u64 {
        self.weight_bytes
            .saturating_add(self.kv_bytes)
            .saturating_add(self.prefill_scratch_bytes as u64)
    }

    /// Returns the total resident footprint including the optional eager repack arena.
    #[must_use]
    pub const fn total_with_repack_bytes(&self) -> u64 {
        self.base_required_bytes()
            .saturating_add(self.repack_arena_bytes as u64)
    }
}

/// Computes the exact page-aligned memory footprint required for model weights, KV cache,
/// prefill scratch, and optional repack working-set arena sized to `n_ctx` tokens.
///
/// # Errors
///
/// Returns [`K3Error::ContextLengthExceeded`] if `n_ctx` exceeds the model's trained context limit.
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx` is zero or if required architecture dimensions are zero.
pub fn estimate_footprint(
    metadata: &ModelMetadata,
    n_ctx: usize,
) -> Result<MemoryFootprint, K3Error> {
    calculate_footprint(metadata, n_ctx)
}

/// Computes the exact page-aligned memory footprint required for model weights
/// and a standalone single-slot KV cache arena sized to `n_ctx` tokens (ADR-027, ADR-037).
///
/// # Errors
///
/// Returns [`K3Error::ContextLengthExceeded`] if `n_ctx` exceeds the model's trained context limit.
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx` is zero or if required architecture dimensions are zero.
pub fn calculate_footprint(
    metadata: &ModelMetadata,
    n_ctx: usize,
) -> Result<MemoryFootprint, K3Error> {
    calculate_footprint_with_slots(metadata, n_ctx, 1)
}

/// Returns `true` if `arch` requires an autoregressive KV cache allocation (`false` for
/// single-pass encoders/rerankers such as `modernbert`, `bert`, `deberta-v3`, `nomic-bert`,
/// `bge`, `jina-bert`, `qwen3-embedding`, `cross-encoder`, vision encoders `clip`/`siglip`,
/// and non-autoregressive machine models such as `ttm`, `ft-transformer`, and `tabpfn-v2`).
#[must_use]
pub const fn architecture_requires_kv_cache(arch: &str) -> bool {
    !matches!(
        arch.as_bytes(),
        b"modernbert"
            | b"bert"
            | b"deberta-v3"
            | b"nomic-bert"
            | b"bge"
            | b"jina-bert"
            | b"cross-encoder"
            | b"reranker"
            | b"bge-reranker"
            | b"jina-reranker"
            | b"modernbert-reranker"
            | b"qwen3-embedding"
            | b"clip"
            | b"siglip"
            | b"ttm"
            | b"tinytimemixer"
            | b"ft-transformer"
            | b"tabpfn-v2"
            | b"molmo3"
            | b"tiny-voca"
    )
}

/// Computes the raw unaligned KV cache size in bytes across `slots` concurrency slots.
fn estimate_gemma_raw_kv_bytes(
    metadata: &ModelMetadata,
    blocks_per_slot: usize,
    slots: usize,
) -> Result<usize, K3Error> {
    let per_slot_tokens =
        blocks_per_slot
            .checked_mul(KV_BLOCK_SIZE)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "per-slot kv allocated tokens overflow usize".to_owned(),
            })?;
    let layer_count = metadata.layer_count().max(1);
    let head_count_kv = metadata.head_count_kv().max(1);
    let head_dim = metadata
        .key_length()
        .unwrap_or_else(|| {
            if metadata.head_count() > 0 {
                metadata.embedding_dim() / metadata.head_count()
            } else {
                metadata.embedding_dim()
            }
        })
        .max(1);

    #[cfg(feature = "jero-arch-gemma")]
    let single_slot_gemma_bytes = if metadata.architecture() == "gemma4" {
        let g4 = crate::gemma::Gemma4Recipe::from_metadata(metadata)?;
        let g4_layers = g4.num_layers.max(1);
        let max_kv_dim = (0..g4_layers)
            .map(|l| g4.layer_n_heads_kv(l).max(1) * g4.layer_head_dim(l).max(1))
            .max()
            .unwrap_or_else(|| head_count_kv.saturating_mul(head_dim));
        g4_layers
            .checked_mul(per_slot_tokens)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(max_kv_dim))
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "gemma4 single-slot kv bytes calculation overflowed usize".to_owned(),
            })?
    } else {
        let policy_arch = if metadata.architecture() == "functiongemma" {
            "gemma3"
        } else {
            metadata.architecture()
        };
        let policies = gemma_layer_kv_policies(policy_arch, layer_count, None);
        estimate_hybrid_kv_cache_bytes(per_slot_tokens, head_count_kv, head_dim, &policies)?
    };

    #[cfg(not(feature = "jero-arch-gemma"))]
    let single_slot_gemma_bytes = {
        let policy_arch = if metadata.architecture() == "functiongemma" {
            "gemma3"
        } else {
            metadata.architecture()
        };
        let policies = gemma_layer_kv_policies(policy_arch, layer_count, None);
        estimate_hybrid_kv_cache_bytes(per_slot_tokens, head_count_kv, head_dim, &policies)?
    };
    single_slot_gemma_bytes
        .checked_mul(slots)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "gemma multi-slot kv bytes calculation overflowed usize".to_owned(),
        })
}

fn estimate_mla_raw_kv_bytes(
    metadata: &ModelMetadata,
    blocks_per_slot: usize,
    slots: usize,
) -> Result<usize, K3Error> {
    let kv_allocated_tokens = blocks_per_slot
        .checked_mul(slots)
        .and_then(|blocks| blocks.checked_mul(KV_BLOCK_SIZE))
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "mla kv allocated tokens calculation overflowed usize".to_owned(),
        })?;
    let layer_count = metadata.layer_count().max(1);
    let kv_lora_rank = metadata.kv_lora_rank().unwrap_or(512).max(1);
    let qk_rope_head_dim = metadata.qk_rope_head_dim().unwrap_or(64).max(1);
    let kv_latent_dim =
        kv_lora_rank
            .checked_add(qk_rope_head_dim)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "mla kv_latent_dim calculation overflowed usize".to_owned(),
            })?;
    let total_elements = kv_allocated_tokens
        .checked_mul(layer_count)
        .and_then(|v| v.checked_mul(kv_latent_dim))
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "mla total kv elements calculation overflowed usize".to_owned(),
        })?;
    total_elements
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "mla raw kv bytes calculation overflowed usize".to_owned(),
        })
}

#[cfg(feature = "jero-arch-dory")]
fn estimate_inkling2_raw_kv_bytes(
    metadata: &ModelMetadata,
    n_ctx: usize,
    slots: usize,
) -> Result<usize, K3Error> {
    let recipe = jero_arch_dory::Inkling2Recipe::from_metadata(metadata);
    let geom = recipe.kv_geometry(n_ctx)?;
    let single_slot_bytes = geom
        .required_f32_len()?
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "inkling2 single-slot kv bytes calculation overflowed usize".to_owned(),
        })?;
    single_slot_bytes
        .checked_mul(slots)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "inkling2 multi-slot kv bytes calculation overflowed usize".to_owned(),
        })
}

#[cfg(feature = "jero-arch-whisper")]
pub(crate) fn estimate_audio_recipe_raw_bytes(
    metadata: &ModelMetadata,
    n_ctx: usize,
) -> Option<Result<usize, K3Error>> {
    let arch = metadata.architecture();
    let res = match arch {
        "qwen3tts" => jero_arch_whisper::Qwen3TtsRecipe::from_metadata(metadata)
            .and_then(|r| r.kv_geometry(n_ctx))
            .and_then(|g| g.required_f32_len())
            .and_then(|elems| {
                elems
                    .checked_mul(size_of::<f32>())
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: "kv_cache".to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: usize::MAX,
                        reason: "qwen3tts kv bytes overflowed usize".to_owned(),
                    })
            }),
        "pockettts" => jero_arch_whisper::PocketTtsRecipe::from_metadata(metadata)
            .and_then(|r| r.kv_geometry(n_ctx))
            .and_then(|g| g.required_f32_len())
            .and_then(|elems| {
                elems
                    .checked_mul(size_of::<f32>())
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: "kv_cache".to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: usize::MAX,
                        reason: "pockettts kv bytes overflowed usize".to_owned(),
                    })
            }),
        "moshi" => jero_arch_whisper::MoshiRecipe::from_metadata(metadata).and_then(|r| {
            let temp = r.temporal_kv_geometry(n_ctx)?.required_f32_len()?;
            let depth = r.depth_kv_geometry()?.required_f32_len()?;
            temp.checked_add(depth)
                .and_then(|elems| elems.checked_mul(size_of::<f32>()))
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: "kv_cache".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: usize::MAX,
                    reason: "moshi temporal+depth kv bytes overflowed usize".to_owned(),
                })
        }),
        "zonos3" => jero_arch_whisper::Zonos3Recipe::from_metadata(metadata)
            .and_then(|r| r.kv_geometry(n_ctx))
            .and_then(|g| g.required_f32_len())
            .and_then(|elems| {
                elems
                    .checked_mul(size_of::<f32>())
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: "kv_cache".to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: usize::MAX,
                        reason: "zonos3 kv bytes overflowed usize".to_owned(),
                    })
            }),
        "cohere_asr_v2" => jero_arch_whisper::CohereAsrV2Recipe::from_metadata(metadata)
            .and_then(|r| r.kv_geometry(n_ctx))
            .and_then(|g| g.required_f32_len())
            .and_then(|elems| {
                elems
                    .checked_mul(size_of::<f32>())
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: "kv_cache".to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: usize::MAX,
                        reason: "cohere_asr_v2 kv bytes overflowed usize".to_owned(),
                    })
            }),
        "clef" | "clef_omni" => jero_arch_whisper::ClefRecipe::from_metadata(metadata)
            .and_then(|r| r.kv_geometry(n_ctx))
            .and_then(|g| g.required_f32_len())
            .and_then(|elems| {
                elems
                    .checked_mul(size_of::<f32>())
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: "kv_cache".to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: usize::MAX,
                        reason: "clef kv bytes overflowed usize".to_owned(),
                    })
            }),
        _ => return None,
    };
    Some(res)
}

#[expect(
    clippy::too_many_lines,
    reason = "dispatches raw single-slot KV/state sizing across looped, MLA, hybrid, Gemma, audio, and dense architectures"
)]
fn estimate_raw_kv_bytes_for_slots(
    metadata: &ModelMetadata,
    n_ctx: usize,
    blocks_per_slot: usize,
    slots: usize,
) -> Result<usize, K3Error> {
    if metadata.architecture() == "dory" {
        let single_slot_dory_bytes = estimate_dory_kv_cache_bytes(metadata, n_ctx, None, None)?;
        return single_slot_dory_bytes.checked_mul(slots).ok_or_else(|| {
            K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "dory multi-slot kv bytes calculation overflowed usize".to_owned(),
            }
        });
    }

    if metadata.architecture() == "dory2" {
        let single_slot_dory2_bytes = estimate_dory2_kv_cache_bytes(metadata, n_ctx, None, None)?;
        return single_slot_dory2_bytes.checked_mul(slots).ok_or_else(|| {
            K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "dory2 multi-slot kv+gdp bytes calculation overflowed usize".to_owned(),
            }
        });
    }

    #[cfg(feature = "jero-arch-dory")]
    if metadata.architecture() == "ricursive" {
        let recipe = jero_arch_dory::RicursiveRecipe::from_metadata(metadata)?;
        let single_slot_bytes = recipe
            .kv_geometry(n_ctx)?
            .required_f32_len()?
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "ricursive kv bytes overflowed usize".to_owned(),
            })?;
        return single_slot_bytes
            .checked_mul(slots)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "ricursive multi-slot kv bytes overflowed usize".to_owned(),
            });
    }

    #[cfg(feature = "jero-arch-dory")]
    if metadata.architecture() == "domynedge" {
        let recipe = jero_arch_dory::DomynEdgeRecipe::from_metadata(metadata)?;
        let single_slot_bytes = recipe
            .kv_geometry(n_ctx)?
            .required_f32_len()?
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "domynedge kv bytes overflowed usize".to_owned(),
            })?;
        return single_slot_bytes
            .checked_mul(slots)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "domynedge multi-slot kv bytes overflowed usize".to_owned(),
            });
    }

    #[cfg(feature = "jero-arch-dory")]
    if matches!(metadata.architecture(), "inkling2" | "inkling2_loop") {
        return estimate_inkling2_raw_kv_bytes(metadata, n_ctx, slots);
    }

    #[cfg(feature = "jero-arch-whisper")]
    if let Some(res) = estimate_audio_recipe_raw_bytes(metadata, n_ctx) {
        let single_slot = res?;
        return single_slot
            .checked_mul(slots)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "audio multi-slot kv bytes overflowed usize".to_owned(),
            });
    }

    if matches!(
        metadata.architecture(),
        "gemma2" | "gemma3" | "gemma3n" | "gemma4" | "functiongemma"
    ) {
        return estimate_gemma_raw_kv_bytes(metadata, blocks_per_slot, slots);
    }

    if metadata.architecture() == "deepseek2" || metadata.kv_lora_rank().is_some() {
        return estimate_mla_raw_kv_bytes(metadata, blocks_per_slot, slots);
    }

    if is_pure_recurrent_arch(metadata.architecture()) {
        let single_slot = estimate_pure_recurrent_raw_bytes_per_slot(metadata)?;
        return single_slot
            .checked_mul(slots)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "recurrent_state_arena".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "pure recurrent multi-slot bytes overflowed usize".to_owned(),
            });
    }

    if is_hybrid_ssm_arch(metadata.architecture()) {
        let single_slot = estimate_hybrid_raw_bytes_per_slot(metadata, n_ctx, blocks_per_slot)?;
        return single_slot
            .checked_mul(slots)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "hybrid_ssm_arena".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "hybrid multi-slot bytes overflowed usize".to_owned(),
            });
    }

    let kv_allocated_tokens = blocks_per_slot
        .checked_mul(slots)
        .and_then(|blocks| blocks.checked_mul(KV_BLOCK_SIZE))
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "kv allocated tokens calculation overflowed usize".to_owned(),
        })?;
    let layer_count = metadata.layer_count().max(1);
    let head_count_kv = metadata.head_count_kv().max(1);
    let head_dim = metadata
        .key_length()
        .unwrap_or_else(|| {
            if metadata.head_count() > 0 {
                metadata.embedding_dim() / metadata.head_count()
            } else {
                metadata.embedding_dim()
            }
        })
        .max(1);

    let elements_per_token = 2usize
        .checked_mul(layer_count)
        .and_then(|v| v.checked_mul(head_count_kv))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "kv elements per token calculation overflowed usize".to_owned(),
        })?;

    let total_elements = kv_allocated_tokens
        .checked_mul(elements_per_token)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "total kv elements calculation overflowed usize".to_owned(),
        })?;

    total_elements
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "raw kv bytes calculation overflowed usize".to_owned(),
        })
}

/// Estimates page-aligned single-slot `Multi-Head Latent Attention` (`MLA`) KV cache bytes
/// for `deepseek2` checkpoints caching compressed latent vectors (`kv_lora_rank + qk_rope_head_dim`)
/// per token per layer (Decision 1).
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if any dimension argument is zero, or
/// [`K3Error::TensorBoundsError`] if the byte calculation overflows `usize`.
pub fn estimate_mla_kv_cache_bytes(
    n_ctx: usize,
    num_layers: usize,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
) -> Result<usize, K3Error> {
    if n_ctx == 0 || num_layers == 0 || kv_lora_rank == 0 || qk_rope_head_dim == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "deepseek2".to_owned(),
            reason: format!(
                "MLA KV cache dimensions must all be > 0 (got n_ctx={n_ctx}, num_layers={num_layers}, kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim})"
            ),
        });
    }
    let allocated_tokens = n_ctx
        .div_ceil(KV_BLOCK_SIZE)
        .checked_mul(KV_BLOCK_SIZE)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "mla kv allocated tokens overflowed usize".to_owned(),
        })?;
    let kv_latent_dim =
        kv_lora_rank
            .checked_add(qk_rope_head_dim)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "mla kv_latent_dim overflowed usize".to_owned(),
            })?;
    let raw_bytes = allocated_tokens
        .checked_mul(num_layers)
        .and_then(|v| v.checked_mul(kv_latent_dim))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: usize::MAX,
            reason: "mla raw kv bytes overflowed usize".to_owned(),
        })?;
    Ok(align_up(raw_bytes, system_page_size()))
}

/// Estimates page-aligned single-slot KV cache bytes for `metadata` and `n_ctx`.
///
/// Returns `Ok(0)` without reserving KV cache pages when `requires_kv_cache` is `false`
/// or when `metadata.architecture()` is a zero-KV encoder (`modernbert`, `bert`, `deberta-v3`).
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx == 0`, [`K3Error::ContextLengthExceeded`]
/// if `n_ctx > metadata.context_length()`, or [`K3Error::TensorBoundsError`] on size overflow.
pub fn estimate_kv_cache_bytes(
    metadata: &ModelMetadata,
    n_ctx: usize,
    requires_kv_cache: bool,
) -> Result<usize, K3Error> {
    if n_ctx == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: metadata.architecture().to_owned(),
            reason: "requested context length n_ctx must be greater than zero".to_owned(),
        });
    }
    if metadata.context_length() > 0 && n_ctx > metadata.context_length() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: n_ctx,
            max_context_tokens: metadata.context_length(),
        });
    }
    if !requires_kv_cache || !architecture_requires_kv_cache(metadata.architecture()) {
        return Ok(0);
    }
    let blocks_per_slot = n_ctx.div_ceil(KV_BLOCK_SIZE);
    let raw_bytes = estimate_raw_kv_bytes_for_slots(metadata, n_ctx, blocks_per_slot, 1)?;
    Ok(align_up(raw_bytes, system_page_size()))
}

/// Computes the exact page-aligned memory footprint required for model weights
/// and a standalone KV cache arena sized to `n_ctx` tokens across `active_slots` concurrency slots (ADR-027, ADR-037, ADR-043).
///
/// # Errors
///
/// Returns [`K3Error::ContextLengthExceeded`] if `n_ctx` exceeds the model's trained context limit.
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx` is zero or if required architecture dimensions are zero.
pub fn calculate_footprint_with_slots(
    metadata: &ModelMetadata,
    n_ctx: usize,
    active_slots: usize,
) -> Result<MemoryFootprint, K3Error> {
    calculate_footprint_inner(metadata, metadata.total_weight_bytes(), n_ctx, active_slots)
}

fn estimate_tensor_repack_bytes(quant: QuantType, padded_elems: usize) -> usize {
    match quant {
        // Compact 4-bit nibble layout (`smt.vpack.vv` / `PackedNibbleMatrix`):
        // 0.5 bytes/padded-element + f16 scales (or Q4_K_M 16B headers) per 32 weights.
        QuantType::Q4_0 | QuantType::IQ4_NL | QuantType::Q4_K_M => {
            align_up(padded_elems / 2 + padded_elems.div_ceil(32) * 2, 64)
        }
        // Compact 4-bit nibble layout (`PackedNibbleMeta::Q4_1`):
        // stores both `scales_f16` and `mins_f16` per 32 padded elements.
        QuantType::Q4_1 => align_up(padded_elems / 2 + padded_elems.div_ceil(32) * 4, 64),
        // Expanded i8 block-scaled tile layout (`RepackedWeight`):
        // 1 byte/padded-element + f32 scale (16B-group for K2/K3/K6, 32B-group otherwise) + optional f32 mins.
        QuantType::Q8_0
        | QuantType::Q5_0
        | QuantType::Q5_1
        | QuantType::Q2_K
        | QuantType::Q3_K
        | QuantType::Q5_K
        | QuantType::Q6_K
        | QuantType::TQ1_0
        | QuantType::TQ2_0
        | QuantType::I2_S => {
            let group = if matches!(quant, QuantType::Q6_K | QuantType::Q3_K | QuantType::Q2_K) {
                16
            } else {
                32
            };
            let scale_bytes = padded_elems.div_ceil(group) * size_of::<f32>();
            let min_bytes = if crate::weights::block_scaled_quant_has_mins(quant) {
                scale_bytes
            } else {
                0
            };
            align_up(padded_elems + scale_bytes + min_bytes, 64)
        }
        QuantType::F32
        | QuantType::F16
        | QuantType::BF16
        | QuantType::Q8_1
        | QuantType::MXFP4
        | QuantType::NVFP4
        | QuantType::MXFP8
        | QuantType::IQ2_XXS
        | QuantType::IQ2_XS
        | QuantType::IQ2_S
        | QuantType::IQ1_S
        | QuantType::IQ1_M
        | QuantType::IQ3_XXS
        | QuantType::IQ3_S
        | QuantType::IQ4_XS => 0,
    }
}

fn estimate_repack_and_scratch_bytes(
    metadata: &ModelMetadata,
    n_ctx: usize,
    page_size: usize,
) -> Result<(usize, usize), K3Error> {
    let mut raw_repack_bytes = 0_usize;
    let mut max_proj_dim = 0_usize;

    for tensor in metadata.tensors() {
        let dims = tensor.shape();
        if dims.len() != 2 {
            continue;
        }

        let name = tensor.name();
        if name.contains("token_embd")
            || name.contains("position_embd")
            || is_gemma3n_ple_tensor_name(name)
            || name.ends_with("norm.weight")
        {
            continue;
        }

        let Some((rows, cols)) = crate::weights::matrix_dims_for_repack(dims, tensor.quant())
        else {
            continue;
        };
        let padded_rows = rows.div_ceil(8).saturating_mul(8);
        let k_padded = cols.next_multiple_of(32);
        let Some(padded_elems) = padded_rows.checked_mul(k_padded) else {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: usize::MAX,
                buffer_len: usize::MAX,
                reason: "padded repack element count overflowed usize".to_owned(),
            });
        };
        let tensor_repack = estimate_tensor_repack_bytes(tensor.quant(), padded_elems);
        if tensor_repack > 0 {
            for &d in dims {
                max_proj_dim = max_proj_dim.max(d);
            }
        }
        raw_repack_bytes = raw_repack_bytes.checked_add(tensor_repack).ok_or_else(|| {
            K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: tensor_repack,
                buffer_len: usize::MAX,
                reason: "repack arena size overflowed usize".to_owned(),
            }
        })?;
    }

    let repack_arena_bytes = if raw_repack_bytes == 0 {
        0
    } else {
        align_up(raw_repack_bytes, page_size)
    };

    let prefill_scratch_bytes = if raw_repack_bytes > 0 {
        // Bounded chunked prefill activation + accumulator buffers (capped at 32-token tile chunks).
        let chunk_tokens = n_ctx.clamp(1, 32);
        let hidden = metadata.embedding_dim().max(1);
        let proj = max_proj_dim
            .min(hidden.saturating_mul(8).max(hidden))
            .max(hidden);
        let raw_scratch = chunk_tokens * (hidden + proj) * size_of::<f32>() + chunk_tokens * hidden;
        align_up(raw_scratch, page_size)
    } else {
        0
    };

    Ok((repack_arena_bytes, prefill_scratch_bytes))
}

fn calculate_footprint_inner(
    metadata: &ModelMetadata,
    weight_bytes_raw: usize,
    n_ctx: usize,
    active_slots: usize,
) -> Result<MemoryFootprint, K3Error> {
    if n_ctx == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: metadata.architecture().to_owned(),
            reason: "requested context length n_ctx must be greater than zero".to_owned(),
        });
    }

    if metadata.context_length() > 0 && n_ctx > metadata.context_length() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: n_ctx,
            max_context_tokens: metadata.context_length(),
        });
    }

    let page_size = system_page_size();
    let (repack_arena_bytes, prefill_scratch_bytes) =
        estimate_repack_and_scratch_bytes(metadata, n_ctx, page_size)?;
    let eager_repack_enabled = repack_arena_bytes > 0;

    // 1. Model weights footprint (page-aligned)
    let weight_bytes_aligned = align_up(weight_bytes_raw, page_size);
    let weight_bytes =
        u64::try_from(weight_bytes_aligned).map_err(|_| K3Error::TensorBoundsError {
            tensor_name: "weights".to_owned(),
            offset: 0,
            byte_len: weight_bytes_aligned,
            buffer_len: usize::MAX,
            reason: "aligned weight bytes overflow u64".to_owned(),
        })?;

    if !architecture_requires_kv_cache(metadata.architecture()) {
        return Ok(MemoryFootprint {
            weight_bytes,
            kv_bytes: 0,
            total_required_bytes: weight_bytes,
            kv_block_count: 0,
            kv_allocated_tokens: 0,
            repack_arena_bytes,
            prefill_scratch_bytes,
            eager_repack_enabled,
        });
    }

    // 2. Standalone KV cache / O(1) recurrent state footprint
    let blocks_per_slot = n_ctx.div_ceil(KV_BLOCK_SIZE);
    let slots = active_slots.max(1);
    let (kv_block_count, kv_allocated_tokens) = if is_pure_recurrent_arch(metadata.architecture()) {
        (0, 0)
    } else {
        let kv_block_count =
            blocks_per_slot
                .checked_mul(slots)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: "kv_cache".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: usize::MAX,
                    reason: "kv block count calculation overflowed usize".to_owned(),
                })?;
        let kv_allocated_tokens = kv_block_count.checked_mul(KV_BLOCK_SIZE).ok_or_else(|| {
            K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "kv allocated tokens overflow usize".to_owned(),
            }
        })?;
        (kv_block_count, kv_allocated_tokens)
    };

    let raw_kv_bytes = estimate_raw_kv_bytes_for_slots(metadata, n_ctx, blocks_per_slot, slots)?;

    let kv_bytes_aligned = align_up(raw_kv_bytes, page_size);
    let kv_bytes = u64::try_from(kv_bytes_aligned).map_err(|_| K3Error::TensorBoundsError {
        tensor_name: "kv_cache".to_owned(),
        offset: 0,
        byte_len: kv_bytes_aligned,
        buffer_len: usize::MAX,
        reason: "aligned kv bytes overflow u64".to_owned(),
    })?;

    let total_required_bytes =
        weight_bytes
            .checked_add(kv_bytes)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "memory_footprint".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: usize::MAX,
                reason: "total required bytes overflowed u64".to_owned(),
            })?;

    Ok(MemoryFootprint {
        weight_bytes,
        kv_bytes,
        total_required_bytes,
        kv_block_count,
        kv_allocated_tokens,
        repack_arena_bytes,
        prefill_scratch_bytes,
        eager_repack_enabled,
    })
}

/// Trait abstracting system physical RAM and lockable memory limits inspection.
pub trait MemoryInspector {
    /// Returns currently available physical memory in bytes (from `/proc/meminfo` `MemAvailable`).
    ///
    /// # Errors
    /// Returns [`K3Error::InsufficientLockableMemory`] if inspection fails.
    fn available_memory_bytes(&self) -> Result<u64, K3Error>;

    /// Returns the process lockable memory limit (`RLIMIT_MEMLOCK`) in bytes.
    /// Returns `u64::MAX` if unlimited.
    ///
    /// # Errors
    /// Returns [`K3Error::InsufficientLockableMemory`] if the limit query fails.
    fn rlimit_memlock_bytes(&self) -> Result<u64, K3Error>;
}

/// Memory residency policy controlling `mlock()` enforcement vs. zero-copy demand-paged `mmap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryResidencyMode {
    /// Fail closed (`InsufficientLockableMemory`, exit 11) when total footprint exceeds
    /// `min(available_ram, rlimit_memlock)` or `DEFAULT_LIMIT_MEMLOCK_BYTES`, or when `mlock()` fails.
    #[default]
    StrictMlock,
    /// Adaptive daemon residency: `mlock()` weights and KV arena when the full footprint fits
    /// within lockable and available memory; automatically unlock into zero-copy `MAP_SHARED`
    /// demand-paged `mmap` + `MmapPagingPlan` + unlocked lazy `SingleSlotKvArena` when the model
    /// exceeds available memory, `LimitMEMLOCK`, or `mlock()` capacity (still failing closed if
    /// anonymous KV + scratch alone exceeds available RAM).
    AutoMmap,
    /// Unconditional zero-copy demand-paged `mmap` (`--no-mlock` / `--mmap`).
    ForceMmap,
}

impl MemoryResidencyMode {
    /// Parses a residency mode string case-insensitively.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mlock" | "strict" | "locked" => Some(Self::StrictMlock),
            "auto" | "adaptive" | "auto-mmap" | "daemon" => Some(Self::AutoMmap),
            "mmap" | "no-mlock" | "no_mlock" | "unlocked" | "demand-paged" => Some(Self::ForceMmap),
            _ => None,
        }
    }

    /// Returns the canonical string identifier for this residency mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrictMlock => "mlock",
            Self::AutoMmap => "auto",
            Self::ForceMmap => "mmap",
        }
    }
}

/// Extracts the relative cgroup v2 path following `0::` from `/proc/self/cgroup` contents.
///
/// Leading slashes are stripped (`0::/` returns `Some("")`). Paths containing `..` segments are
/// rejected (`None`).
#[must_use]
pub fn parse_cgroup_v2_rel_path(proc_self_cgroup: &str) -> Option<&str> {
    for line in proc_self_cgroup.lines() {
        if let Some(raw_rel) = line.strip_prefix("0::") {
            let rel = raw_rel.trim().trim_start_matches('/');
            if rel.is_empty() {
                return Some("");
            }
            if rel.split('/').any(|seg| seg.is_empty() || seg == "..") {
                return None;
            }
            return Some(rel);
        }
    }
    None
}

/// Parses a cgroup v2 `memory.max` file value, returning `None` for `"max"` or empty strings.
#[must_use]
pub fn parse_cgroup_memory_max(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "max" {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Extracts reclaimable page-cache bytes from cgroup v2 `memory.stat` (`file` or `inactive_file`).
#[must_use]
pub fn parse_cgroup_reclaimable_file_bytes(memory_stat: &str) -> u64 {
    let mut inactive_file: Option<u64> = None;
    for line in memory_stat.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val_str) = parts.next() else {
            continue;
        };
        if key == "file" {
            if let Ok(bytes) = val_str.parse::<u64>() {
                return bytes;
            }
        } else if key == "inactive_file"
            && let Ok(bytes) = val_str.parse::<u64>()
        {
            inactive_file = Some(bytes);
        }
    }
    inactive_file.unwrap_or(0)
}

/// Computes the minimum effective available memory across the process's cgroup v2 path and every
/// ancestor directory up to `cgroup_root`.
///
/// Reclaimable page-cache bytes (`file` / `inactive_file` in `memory.stat`) are subtracted from
/// `memory.current` so clean cached model weight pages do not artificially shrink available RAM.
#[must_use]
pub fn effective_cgroup_v2_available_bytes_with<F>(
    proc_self_cgroup: &str,
    cgroup_root: &Path,
    read_to_string: F,
) -> Option<u64>
where
    F: Fn(&Path) -> Option<String>,
{
    let rel = parse_cgroup_v2_rel_path(proc_self_cgroup)?;
    let mut current_dir = if rel.is_empty() {
        cgroup_root.to_path_buf()
    } else {
        cgroup_root.join(rel)
    };
    let mut min_avail: Option<u64> = None;

    loop {
        if let Some(raw_max) = read_to_string(&current_dir.join("memory.max"))
            && let Some(max_bytes) = parse_cgroup_memory_max(&raw_max)
        {
            let current_bytes = read_to_string(&current_dir.join("memory.current"))
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            let stat_text = read_to_string(&current_dir.join("memory.stat")).unwrap_or_default();
            let reclaimable = parse_cgroup_reclaimable_file_bytes(&stat_text);
            let non_reclaimable = current_bytes.saturating_sub(reclaimable);
            let avail = max_bytes.saturating_sub(non_reclaimable);
            min_avail = Some(min_avail.map_or(avail, |prev| prev.min(avail)));
        }

        if current_dir == cgroup_root {
            break;
        }
        let Some(parent) = current_dir.parent() else {
            break;
        };
        if !parent.starts_with(cgroup_root) {
            break;
        }
        current_dir = parent.to_path_buf();
    }

    min_avail
}

/// Standard system memory inspector reading from Linux `/proc/meminfo` and `libc::getrlimit`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemMemoryInspector;

impl SystemMemoryInspector {
    /// Creates a new system memory inspector.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl MemoryInspector for SystemMemoryInspector {
    fn available_memory_bytes(&self) -> Result<u64, K3Error> {
        if let Ok(val) = std::env::var("K3_AVAILABLE_RAM_BYTES")
            && let Ok(parsed) = val.trim().parse::<u64>()
        {
            return Ok(parsed);
        }

        #[cfg(all(target_os = "macos", not(miri)))]
        {
            if let Some(avail) = query_macos_available_memory_bytes() {
                return Ok(avail);
            }
        }

        let mut host_avail: Option<u64> = None;
        if let Ok(file) = fs::File::open("/proc/meminfo") {
            let reader = BufReader::new(file);
            for line in reader.lines() {
                let Ok(entry) = line else { continue };
                if let Some(rest) = entry.strip_prefix("MemAvailable:") {
                    let parts: Vec<&str> = rest.split_whitespace().collect();
                    if let Some(kb_str) = parts.first()
                        && let Ok(kb) = kb_str.parse::<u64>()
                    {
                        host_avail = Some(kb.checked_mul(1024).ok_or(
                            K3Error::InsufficientLockableMemory {
                                required_bytes: 0,
                                weight_bytes: 0,
                                kv_bytes: 0,
                                available_bytes: 0,
                                rlimit_memlock_bytes: 0,
                            },
                        )?);
                        break;
                    }
                }
            }
        }

        let host_avail = if let Some(avail) = host_avail {
            avail
        } else {
            // Fallback: query sysconf if /proc/meminfo parsing did not find MemAvailable
            // SAFETY: sysconf is a POSIX query with no side effects.
            #[cfg(target_os = "linux")]
            let pages = unsafe { libc::sysconf(libc::_SC_AVPHYS_PAGES) };
            // SAFETY: sysconf is a POSIX query with no side effects.
            #[cfg(not(target_os = "linux"))]
            let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
            // SAFETY: sysconf(_SC_PAGESIZE) is a POSIX query with no side effects.
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if pages > 0 && page_size > 0 {
                if let (Ok(p), Ok(ps)) = (u64::try_from(pages), u64::try_from(page_size)) {
                    p.saturating_mul(ps)
                } else {
                    return Err(K3Error::InsufficientLockableMemory {
                        required_bytes: 0,
                        weight_bytes: 0,
                        kv_bytes: 0,
                        available_bytes: 0,
                        rlimit_memlock_bytes: 0,
                    });
                }
            } else {
                return Err(K3Error::InsufficientLockableMemory {
                    required_bytes: 0,
                    weight_bytes: 0,
                    kv_bytes: 0,
                    available_bytes: 0,
                    rlimit_memlock_bytes: 0,
                });
            }
        };

        #[cfg(target_os = "linux")]
        if let Ok(cg_text) = fs::read_to_string("/proc/self/cgroup")
            && let Some(cg_avail) = effective_cgroup_v2_available_bytes_with(
                &cg_text,
                Path::new("/sys/fs/cgroup"),
                |p| fs::read_to_string(p).ok(),
            )
        {
            return Ok(host_avail.min(cg_avail));
        }

        Ok(host_avail)
    }

    fn rlimit_memlock_bytes(&self) -> Result<u64, K3Error> {
        if let Ok(val) = std::env::var("K3_RLIMIT_MEMLOCK_BYTES")
            && let Ok(parsed) = val.trim().parse::<u64>()
        {
            return Ok(parsed);
        }

        let mut rlim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };

        // SAFETY: getrlimit with RLIMIT_MEMLOCK passes a valid pointer to libc::rlimit.
        let ret = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut rlim) };
        if ret != 0 {
            return Err(K3Error::InsufficientLockableMemory {
                required_bytes: 0,
                weight_bytes: 0,
                kv_bytes: 0,
                available_bytes: 0,
                rlimit_memlock_bytes: 0,
            });
        }

        #[allow(clippy::useless_conversion)]
        if rlim.rlim_cur == libc::RLIM_INFINITY {
            #[cfg(all(target_os = "macos", not(miri)))]
            {
                let total = query_macos_total_memory_bytes().unwrap_or(0);
                if total > 0 {
                    let headroom = (total / 5).min(4_u64 * 1024 * 1024 * 1024);
                    let safe = total
                        .saturating_sub(headroom)
                        .min(jero_core::ipc::shm::DEFAULT_LIMIT_MEMLOCK_BYTES);
                    return Ok(safe);
                }
            }
            Ok(u64::MAX)
        } else {
            Ok(rlim.rlim_cur)
        }
    }
}

#[cfg(all(target_os = "macos", not(miri)))]
fn query_macos_total_memory_bytes() -> Option<u64> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const core::ffi::c_char,
            oldp: *mut core::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const core::ffi::c_void,
            newlen: usize,
        ) -> core::ffi::c_int;
    }
    let mut mem = 0_u64;
    let mut len = size_of::<u64>();
    // SAFETY: Valid CStr and writable stack storage matching `u64`.
    let rc = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut mem).cast::<core::ffi::c_void>(),
            &raw mut len,
            core::ptr::null(),
            0,
        )
    };
    (rc == 0 && len == size_of::<u64>() && mem > 0).then_some(mem)
}

#[cfg(all(target_os = "macos", not(miri)))]
fn query_macos_available_memory_bytes() -> Option<u64> {
    const HOST_VM_INFO64: core::ffi::c_int = 4;
    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    unsafe extern "C" {
        fn mach_host_self() -> u32;
        fn host_statistics64(
            host_priv: u32,
            flavor: core::ffi::c_int,
            host_info_out: *mut core::ffi::c_int,
            host_info_out_cnt: *mut u32,
        ) -> core::ffi::c_int;
    }

    let mut stats = VmStatistics64::default();
    let mut count = u32::try_from(size_of::<VmStatistics64>() / size_of::<u32>()).ok()?;
    // SAFETY: `stats` is zero-initialized repr(C) storage matching `HOST_VM_INFO64_COUNT`.
    let rc = unsafe {
        host_statistics64(
            mach_host_self(),
            HOST_VM_INFO64,
            (&raw mut stats).cast::<core::ffi::c_int>(),
            &raw mut count,
        )
    };
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a POSIX read-only query.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let ps = u64::try_from(page_size).ok().filter(|&v| v > 0)?;
    if rc == 0 {
        let reclaimable = u64::from(stats.free_count)
            .saturating_add(u64::from(stats.inactive_count))
            .saturating_add(u64::from(stats.speculative_count));
        if reclaimable > 0 {
            return Some(reclaimable.saturating_mul(ps));
        }
    }
    query_macos_total_memory_bytes().map(|total| total / 4 * 3)
}

/// Deterministic mock memory inspector for testing admission boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MockMemoryInspector {
    /// Mocked available RAM in bytes.
    pub available_bytes: u64,
    /// Mocked process `RLIMIT_MEMLOCK` in bytes.
    pub rlimit_memlock_bytes: u64,
}

impl MockMemoryInspector {
    /// Creates a mock memory inspector with explicit available and lockable memory bounds.
    #[must_use]
    pub const fn new(available_bytes: u64, rlimit_memlock_bytes: u64) -> Self {
        Self {
            available_bytes,
            rlimit_memlock_bytes,
        }
    }
}

impl MemoryInspector for MockMemoryInspector {
    fn available_memory_bytes(&self) -> Result<u64, K3Error> {
        Ok(self.available_bytes)
    }

    fn rlimit_memlock_bytes(&self) -> Result<u64, K3Error> {
        Ok(self.rlimit_memlock_bytes)
    }
}

/// Verifies that required model weights and the single-slot KV cache arena do not exceed
/// currently available physical memory or the process lockable limit (`RLIMIT_MEMLOCK`).
///
/// # Errors
///
/// Returns [`K3Error::InsufficientLockableMemory`] if total required bytes exceed available RAM
/// or `RLIMIT_MEMLOCK` (ADR-037, US-01 Scenario 3).
pub fn check_memory_admission(
    metadata: &ModelMetadata,
    n_ctx: usize,
) -> Result<MemoryFootprint, K3Error> {
    check_memory_admission_with(metadata, n_ctx, &SystemMemoryInspector::new())
}

/// Verifies pre-flight memory admission using a customized or mocked memory inspector.
///
/// # Errors
///
/// Returns [`K3Error::InsufficientLockableMemory`] if required footprint exceeds lockable limits.
pub fn check_memory_admission_with<I: MemoryInspector>(
    metadata: &ModelMetadata,
    n_ctx: usize,
    inspector: &I,
) -> Result<MemoryFootprint, K3Error> {
    check_memory_admission_with_slots(metadata, n_ctx, 1, inspector)
}

fn check_footprint_against_inspector<I: MemoryInspector>(
    mut footprint: MemoryFootprint,
    inspector: &I,
) -> Result<MemoryFootprint, K3Error> {
    let available_bytes = inspector.available_memory_bytes()?;
    let rlimit_memlock_bytes = inspector.rlimit_memlock_bytes()?;
    let budget = available_bytes.min(rlimit_memlock_bytes);

    let base_required_bytes = footprint.base_required_bytes();
    if base_required_bytes > budget {
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes: if footprint.prefill_scratch_bytes == 0 {
                footprint.total_required_bytes
            } else {
                base_required_bytes
            },
            weight_bytes: footprint.weight_bytes,
            kv_bytes: footprint.kv_bytes,
            available_bytes,
            rlimit_memlock_bytes,
        });
    }

    if footprint.total_with_repack_bytes() > budget && footprint.repack_arena_bytes > 0 {
        footprint.repack_arena_bytes = 0;
        footprint.eager_repack_enabled = false;
    }

    Ok(footprint)
}

/// Verifies pre-flight memory admission accounting for active concurrency slots using a customized inspector.
///
/// # Errors
///
/// Returns [`K3Error::InsufficientLockableMemory`] if required footprint exceeds lockable limits.
pub fn check_memory_admission_with_slots<I: MemoryInspector>(
    metadata: &ModelMetadata,
    n_ctx: usize,
    active_slots: usize,
    inspector: &I,
) -> Result<MemoryFootprint, K3Error> {
    let footprint = calculate_footprint_with_slots(metadata, n_ctx, active_slots)?;
    check_footprint_against_inspector(footprint, inspector)
}

/// Verifies pre-flight single-slot memory admission using an explicit raw weight size override
/// (for checking large production profiles such as `Qwen3-30B-A3B` without materializing multi-GiB
/// files in constrained test environments).
///
/// # Errors
///
/// Returns [`K3Error::InsufficientLockableMemory`] if the footprint exceeds lockable limits, or
/// [`K3Error::ContextLengthExceeded`] / [`K3Error::CapabilityMismatch`] on invalid context bounds.
pub fn check_memory_admission_for_weight_bytes<I: MemoryInspector>(
    metadata: &ModelMetadata,
    weight_bytes_raw: usize,
    n_ctx: usize,
    inspector: &I,
) -> Result<MemoryFootprint, K3Error> {
    let footprint = calculate_footprint_inner(metadata, weight_bytes_raw, n_ctx, 1)?;
    check_footprint_against_inspector(footprint, inspector)
}

fn check_demand_paged_footprint_against_inspector<I: MemoryInspector>(
    mut footprint: MemoryFootprint,
    inspector: &I,
) -> Result<MemoryFootprint, K3Error> {
    let available_bytes = inspector.available_memory_bytes().unwrap_or(0);
    let rlimit_memlock_bytes = inspector.rlimit_memlock_bytes().unwrap_or(0);

    // File-backed read-only mmap weights page directly from storage and are never checked
    // against RLIMIT_MEMLOCK or available RAM for admission refusal. Only anonymous RAM
    // (KV cache + bounded prefill scratch) must fit when available_bytes is known (> 0).
    let anon_required_bytes = footprint
        .kv_bytes
        .saturating_add(footprint.prefill_scratch_bytes as u64);
    if available_bytes > 0 && anon_required_bytes > available_bytes {
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes: anon_required_bytes,
            weight_bytes: footprint.weight_bytes,
            kv_bytes: footprint.kv_bytes,
            available_bytes,
            rlimit_memlock_bytes,
        });
    }

    // Downgrade optional eager heap weight repacking whenever memory telemetry is absent
    // or the total resident footprint including the repack arena exceeds available RAM.
    if (available_bytes == 0 || footprint.total_with_repack_bytes() > available_bytes)
        && footprint.repack_arena_bytes > 0
    {
        footprint.repack_arena_bytes = 0;
        footprint.eager_repack_enabled = false;
    }

    Ok(footprint)
}

/// Verifies pre-flight demand-paged (`mmap`, unlocked) admission using [`SystemMemoryInspector`].
///
/// File-backed model weight bytes are excluded from `RLIMIT_MEMLOCK` and available-RAM refusal
/// so models larger than available free memory may execute via zero-copy `mmap`, while anonymous
/// KV cache and bounded prefill scratch must fit within `MemAvailable` when known (`> 0`).
///
/// # Errors
///
/// Returns [`K3Error::InsufficientLockableMemory`] if required anonymous KV/scratch memory exceeds
/// available RAM, or [`K3Error::ContextLengthExceeded`] / [`K3Error::CapabilityMismatch`] on
/// invalid context bounds.
pub fn check_demand_paged_admission(
    metadata: &ModelMetadata,
    n_ctx: usize,
) -> Result<MemoryFootprint, K3Error> {
    check_demand_paged_admission_with(metadata, n_ctx, &SystemMemoryInspector::new())
}

/// Verifies pre-flight demand-paged (`mmap`, unlocked) admission using a custom [`MemoryInspector`].
///
/// # Errors
///
/// Same as [`check_demand_paged_admission`].
pub fn check_demand_paged_admission_with<I: MemoryInspector>(
    metadata: &ModelMetadata,
    n_ctx: usize,
    inspector: &I,
) -> Result<MemoryFootprint, K3Error> {
    check_demand_paged_admission_with_slots(metadata, n_ctx, 1, inspector)
}

/// Verifies pre-flight demand-paged (`mmap`, unlocked) admission across `active_slots` concurrency slots.
///
/// # Errors
///
/// Same as [`check_demand_paged_admission`].
pub fn check_demand_paged_admission_with_slots<I: MemoryInspector>(
    metadata: &ModelMetadata,
    n_ctx: usize,
    active_slots: usize,
    inspector: &I,
) -> Result<MemoryFootprint, K3Error> {
    let footprint = calculate_footprint_with_slots(metadata, n_ctx, active_slots)?;
    check_demand_paged_footprint_against_inspector(footprint, inspector)
}

/// Verifies pre-flight demand-paged (`mmap`, unlocked) admission using an explicit raw weight size
/// override (for validating oversized model profiles without materializing multi-GiB files).
///
/// # Errors
///
/// Same as [`check_demand_paged_admission`].
pub fn check_demand_paged_admission_for_weight_bytes<I: MemoryInspector>(
    metadata: &ModelMetadata,
    weight_bytes_raw: usize,
    n_ctx: usize,
    inspector: &I,
) -> Result<MemoryFootprint, K3Error> {
    let footprint = calculate_footprint_inner(metadata, weight_bytes_raw, n_ctx, 1)?;
    check_demand_paged_footprint_against_inspector(footprint, inspector)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::GgufFile;
    use jero_core::QuantType;
    use jero_core::test_helpers::create_synthetic_gguf_v3;

    #[test]
    fn test_footprint_calculation_page_aligned() {
        let tensor_specs = [
            ("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 2][..]),
            ("output_norm.weight", QuantType::F32, &[16][..]),
        ];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let model = GgufFile::parse(&bytes).expect("parse model");
        let meta = model.metadata();

        // 32 tokens requested -> 2 blocks of 16 tokens -> 32 allocated tokens
        let footprint = calculate_footprint(meta, 32).expect("footprint calculation succeeds");
        let page = system_page_size();

        assert_eq!(footprint.kv_block_count, 2);
        assert_eq!(footprint.kv_allocated_tokens, 32);
        assert_eq!(footprint.weight_bytes % page as u64, 0);
        assert_eq!(footprint.kv_bytes % page as u64, 0);
        assert_eq!(
            footprint.total_required_bytes,
            footprint.weight_bytes + footprint.kv_bytes
        );
    }

    #[test]
    fn test_memory_admission_succeeds_when_capacity_sufficient() {
        let tensor_specs = [("weight", QuantType::F32, &[16][..])];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let model = GgufFile::parse(&bytes).expect("parse model");
        let meta = model.metadata();

        let inspector = MockMemoryInspector::new(100_000_000, 100_000_000);
        let admission = check_memory_admission_with(meta, 32, &inspector);
        assert!(admission.is_ok());
    }

    #[test]
    fn test_memory_admission_refuses_when_exceeding_available_ram() {
        let tensor_specs = [("weight", QuantType::F32, &[16][..])];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let model = GgufFile::parse(&bytes).expect("parse model");
        let meta = model.metadata();

        // Available RAM is only 100 bytes (far less than page-aligned footprint)
        let inspector = MockMemoryInspector::new(100, 100_000_000);
        let err = check_memory_admission_with(meta, 32, &inspector)
            .expect_err("must refuse upfront when available RAM is insufficient");

        match err {
            K3Error::InsufficientLockableMemory {
                required_bytes,
                weight_bytes,
                kv_bytes,
                available_bytes,
                rlimit_memlock_bytes,
            } => {
                assert!(required_bytes > available_bytes);
                assert_eq!(available_bytes, 100);
                assert_eq!(rlimit_memlock_bytes, 100_000_000);
                assert_eq!(required_bytes, weight_bytes + kv_bytes);
            }
            other => panic!("expected InsufficientLockableMemory, got: {other:?}"),
        }
    }

    #[test]
    fn test_memory_admission_refuses_when_exceeding_rlimit_memlock() {
        let tensor_specs = [("weight", QuantType::F32, &[16][..])];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let model = GgufFile::parse(&bytes).expect("parse model");
        let meta = model.metadata();

        // RLIMIT_MEMLOCK is only 500 bytes
        let inspector = MockMemoryInspector::new(100_000_000, 500);
        let err = check_memory_admission_with(meta, 32, &inspector)
            .expect_err("must refuse upfront when RLIMIT_MEMLOCK is exceeded");

        match err {
            K3Error::InsufficientLockableMemory {
                required_bytes,
                available_bytes,
                rlimit_memlock_bytes,
                ..
            } => {
                assert!(required_bytes > rlimit_memlock_bytes);
                assert_eq!(available_bytes, 100_000_000);
                assert_eq!(rlimit_memlock_bytes, 500);
            }
            other => panic!("expected InsufficientLockableMemory, got: {other:?}"),
        }
    }

    #[test]
    fn test_calculate_footprint_rejects_zero_n_ctx() {
        let tensor_specs = [("weight", QuantType::F32, &[16][..])];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let model = GgufFile::parse(&bytes).expect("parse model");
        let meta = model.metadata();

        let err = calculate_footprint(meta, 0).expect_err("must reject zero n_ctx");
        assert!(matches!(err, K3Error::CapabilityMismatch { .. }));
    }

    #[test]
    fn test_calculate_footprint_rejects_n_ctx_exceeding_trained_limit() {
        let tensor_specs = [("weight", QuantType::F32, &[16][..])];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let model = GgufFile::parse(&bytes).expect("parse model");
        let meta = model.metadata();

        // synthetic model trained context length in test helper is 2048
        let err = calculate_footprint(meta, 4096).expect_err("must reject n_ctx > 2048");
        assert_eq!(
            err,
            K3Error::ContextLengthExceeded {
                requested_tokens: 4096,
                max_context_tokens: 2048,
            }
        );
    }

    #[test]
    fn test_calculate_footprint_scales_with_active_slots() {
        let tensor_specs = [("weight", QuantType::F32, &[16][..])];
        let bytes = create_synthetic_gguf_v3("synthetic", 32, &tensor_specs);
        let model = GgufFile::parse(&bytes).expect("parse model");
        let meta = model.metadata();

        // 32 tokens = 2 blocks of 16
        let fp1 = calculate_footprint_with_slots(meta, 32, 1).expect("footprint 1 slot");
        assert_eq!(fp1.kv_block_count, 2);
        assert_eq!(fp1.kv_allocated_tokens, 32);

        // 4 slots: 2 * 4 = 8 blocks = 128 tokens
        let fp4 = calculate_footprint_with_slots(meta, 32, 4).expect("footprint 4 slots");
        assert_eq!(fp4.kv_block_count, 8);
        assert_eq!(fp4.kv_allocated_tokens, 128);
        assert!(fp4.kv_bytes > fp1.kv_bytes);
        assert_eq!(fp4.weight_bytes, fp1.weight_bytes);
    }

    #[test]
    fn test_dory_kv_admission_per_loop_and_last_loop() {
        use jero_core::GgufValue;
        use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

        let canonical_pattern =
            "S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-";
        let extra_kvs = [
            ("dory.block_count", GgufValue::Uint32(0)),
            ("dory.input_layer_count", GgufValue::Uint32(16)),
            ("dory.recurrent_layer_count", GgufValue::Uint32(40)),
            ("dory.output_layer_count", GgufValue::Uint32(16)),
            ("dory.num_loops", GgufValue::Uint32(2)),
            (
                "dory.recurrent_kv_cache_mode",
                GgufValue::String("per_loop"),
            ),
            ("dory.layer_pattern", GgufValue::String(canonical_pattern)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs("dory", 32, &extra_kvs, &[]);
        let model = GgufFile::parse(&bytes).expect("parse synthetic dory gguf");
        let meta = model.metadata();

        // At n_ctx = 2048 (> sliding_window = 1024):
        // 'S' sub-layers cap at 1024 tokens, '*' sub-layers use 2048 tokens, '-' MLP sub-layers allocate 0 bytes.
        let per_loop_k1 =
            estimate_dory_kv_cache_bytes(meta, 2048, Some(1), Some("per_loop")).unwrap();
        let per_loop_k2 =
            estimate_dory_kv_cache_bytes(meta, 2048, Some(2), Some("per_loop")).unwrap();
        let per_loop_k4 =
            estimate_dory_kv_cache_bytes(meta, 2048, Some(4), Some("per_loop")).unwrap();

        let last_loop_k1 =
            estimate_dory_kv_cache_bytes(meta, 2048, Some(1), Some("last_loop")).unwrap();
        let last_loop_k2 =
            estimate_dory_kv_cache_bytes(meta, 2048, Some(2), Some("last_loop")).unwrap();
        let last_loop_k4 =
            estimate_dory_kv_cache_bytes(meta, 2048, Some(4), Some("last_loop")).unwrap();

        // In last_loop mode, KV bytes remain strictly invariant across K=1, 2, 4 and equal K=1 per_loop
        assert_eq!(last_loop_k1, per_loop_k1);
        assert_eq!(last_loop_k2, last_loop_k1);
        assert_eq!(last_loop_k4, last_loop_k1);

        // In per_loop mode, KV bytes grow monotonically with K
        assert!(per_loop_k2 > per_loop_k1);
        assert!(per_loop_k4 > per_loop_k2);

        // Default from GGUF metadata (num_loops=2, per_loop) matches per_loop_k2
        let default_bytes = estimate_dory_kv_cache_bytes(meta, 2048, None, None).unwrap();
        assert_eq!(default_bytes, per_loop_k2);

        // Verify pure MLP ('-') sub-layers allocate 0 KV bytes
        let mlp_only_kvs = [
            ("dory.block_count", GgufValue::Uint32(0)),
            ("dory.input_layer_count", GgufValue::Uint32(2)),
            ("dory.recurrent_layer_count", GgufValue::Uint32(2)),
            ("dory.output_layer_count", GgufValue::Uint32(2)),
            ("dory.num_loops", GgufValue::Uint32(2)),
            (
                "dory.recurrent_kv_cache_mode",
                GgufValue::String("per_loop"),
            ),
            ("dory.layer_pattern", GgufValue::String("------")),
        ];
        let mlp_bytes = create_synthetic_gguf_v3_with_kvs("dory", 32, &mlp_only_kvs, &[]);
        let mlp_model = GgufFile::parse(&mlp_bytes).expect("parse mlp-only dory gguf");
        assert_eq!(
            estimate_dory_kv_cache_bytes(mlp_model.metadata(), 512, None, None).unwrap(),
            0
        );
    }

    #[test]
    fn test_tied_embedding_footprint_admission() {
        use jero_core::GgufValue;
        use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

        let qwen3_kvs = [
            ("qwen3.block_count", GgufValue::Uint32(4)),
            ("qwen3.embedding_length", GgufValue::Uint32(64)),
            ("qwen3.attention.head_count", GgufValue::Uint32(4)),
            ("qwen3.attention.head_count_kv", GgufValue::Uint32(2)),
        ];
        // Tied checkpoint omits output.weight and carries only token_embd.weight.
        let tied_specs = [("token_embd.weight", QuantType::F32, &[64, 16][..])];
        let tied_bytes = create_synthetic_gguf_v3_with_kvs("qwen3", 64, &qwen3_kvs, &tied_specs);
        let tied_model = GgufFile::parse(&tied_bytes).expect("parse tied qwen3 gguf");
        assert!(tied_model.metadata().has_tied_embeddings());

        // Untied checkpoint duplicates output.weight with the same shape.
        let untied_specs = [
            ("token_embd.weight", QuantType::F32, &[64, 16][..]),
            ("output.weight", QuantType::F32, &[64, 16][..]),
        ];
        let untied_bytes =
            create_synthetic_gguf_v3_with_kvs("qwen3", 64, &qwen3_kvs, &untied_specs);
        let untied_model = GgufFile::parse(&untied_bytes).expect("parse untied qwen3 gguf");
        assert!(!untied_model.metadata().has_tied_embeddings());

        let page_size = system_page_size();
        let expected_tied_weights = u64::try_from(align_up(64 * 16 * 4, page_size)).unwrap();
        let tied_fp = calculate_footprint(tied_model.metadata(), 32).expect("tied footprint");
        let untied_fp = calculate_footprint(untied_model.metadata(), 32).expect("untied footprint");

        assert_eq!(tied_fp.weight_bytes, expected_tied_weights);
        assert_eq!(
            tied_model.metadata().total_weight_bytes(),
            64 * 16 * size_of::<f32>()
        );
        assert_eq!(
            untied_model.metadata().total_weight_bytes(),
            2 * 64 * 16 * size_of::<f32>()
        );
        assert_eq!(tied_fp.kv_bytes, untied_fp.kv_bytes);
        assert!(tied_fp.total_required_bytes <= untied_fp.total_required_bytes);
    }

    #[test]
    fn test_deepseek2_mla_kv_admission_reduction() {
        use jero_core::GgufValue;
        use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

        // DeepSeek-V2-Lite profile: 27 layers, 16 heads, head_dim=128 uncompressed vs
        // MLA latent dim = kv_lora_rank(512) + qk_rope_head_dim(64) = 576 floats/token/layer.
        let mla_bytes = estimate_mla_kv_cache_bytes(4096, 27, 512, 64).expect("mla kv bytes");

        let ds_kvs = [
            ("deepseek2.block_count", GgufValue::Uint32(27)),
            ("deepseek2.embedding_length", GgufValue::Uint32(2048)),
            ("deepseek2.attention.head_count", GgufValue::Uint32(16)),
            ("deepseek2.attention.head_count_kv", GgufValue::Uint32(16)),
            ("deepseek2.attention.kv_lora_rank", GgufValue::Uint32(512)),
            ("deepseek2.rope.dimension_count", GgufValue::Uint32(64)),
            ("deepseek2.context_length", GgufValue::Uint32(4096)),
        ];
        let ds_bytes = create_synthetic_gguf_v3_with_kvs("deepseek2", 4096, &ds_kvs, &[]);
        let ds_model = GgufFile::parse(&ds_bytes).expect("parse deepseek2 gguf");

        let meta_kv_bytes =
            estimate_kv_cache_bytes(ds_model.metadata(), 4096, true).expect("meta mla kv bytes");
        assert_eq!(meta_kv_bytes, mla_bytes);

        let gqa_kvs = [
            ("llama.block_count", GgufValue::Uint32(27)),
            ("llama.embedding_length", GgufValue::Uint32(2048)),
            ("llama.attention.head_count", GgufValue::Uint32(16)),
            ("llama.attention.head_count_kv", GgufValue::Uint32(16)),
            ("llama.attention.key_length", GgufValue::Uint32(128)),
            ("llama.context_length", GgufValue::Uint32(4096)),
        ];
        let gqa_bytes = create_synthetic_gguf_v3_with_kvs("llama", 4096, &gqa_kvs, &[]);
        let gqa_model = GgufFile::parse(&gqa_bytes).expect("parse uncompressed baseline");
        let uncompressed_bytes =
            estimate_kv_cache_bytes(gqa_model.metadata(), 4096, true).expect("gqa kv bytes");

        // 576 / (2 * 16 * 128 = 4096) = 14.0625%, i.e., ~85.9% reduction (>85% saved).
        assert!(mla_bytes * 100 <= uncompressed_bytes * 15);
        assert!(
            estimate_mla_kv_cache_bytes(0, 27, 512, 64).is_err(),
            "zero n_ctx must fail closed"
        );
    }

    #[test]
    fn test_hybrid_ssm_arena_footprint() {
        use jero_core::GgufValue;
        use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

        // 1:7 hybrid model (32 layers: 4 GqaAttention + 28 Mamba2Ssd => ~87.5% KV reduction).
        let mut schedule_hybrid = Vec::with_capacity(32);
        let mut kv_slot = 0_usize;
        let mut ssm_slot = 0_usize;
        for layer in 0..32_usize {
            if layer % 8 == 0 {
                schedule_hybrid.push(HybridLayerKind::GqaAttention {
                    kv_layer_slot: kv_slot,
                });
                kv_slot += 1;
            } else {
                schedule_hybrid.push(HybridLayerKind::Mamba2Ssd {
                    recurrent_layer_slot: ssm_slot,
                });
                ssm_slot += 1;
            }
        }
        let schedule_dense: Vec<HybridLayerKind> = (0..32)
            .map(|slot| HybridLayerKind::GqaAttention {
                kv_layer_slot: slot,
            })
            .collect();

        let kv_bytes_per_attn = 4 * 1024 * 1024;
        let state_bytes_per_ssm = 8 * 1024;
        let hybrid_bytes = estimate_hybrid_ssm_arena_bytes(
            &schedule_hybrid,
            4096,
            kv_bytes_per_attn,
            state_bytes_per_ssm,
        )
        .expect("hybrid arena bytes");
        let dense_bytes = estimate_hybrid_ssm_arena_bytes(
            &schedule_dense,
            4096,
            kv_bytes_per_attn,
            state_bytes_per_ssm,
        )
        .expect("dense arena bytes");

        // Hybrid uses ~12.5-15% of all-attention KV footprint (>=85% saved).
        assert!(
            hybrid_bytes * 100 <= dense_bytes * 15,
            "expected ~85% KV reduction on 1:8 hybrid, got hybrid={hybrid_bytes} dense={dense_bytes}"
        );
        assert!(
            estimate_hybrid_ssm_arena_bytes(
                &schedule_hybrid,
                0,
                kv_bytes_per_attn,
                state_bytes_per_ssm
            )
            .is_err(),
            "zero n_ctx must fail closed"
        );

        // Verify pure Mamba-2 & RWKV-7 footprints remain strictly O(1) independent of n_ctx.
        for (arch, extra_kvs) in [
            (
                "mamba2",
                vec![
                    ("mamba2.block_count", GgufValue::Uint32(4)),
                    ("mamba2.embedding_length", GgufValue::Uint32(64)),
                    ("mamba2.ssm.inner_size", GgufValue::Uint32(128)),
                    ("mamba2.ssm.conv_kernel", GgufValue::Uint32(4)),
                    ("mamba2.ssm.state_size", GgufValue::Uint32(16)),
                    ("mamba2.context_length", GgufValue::Uint32(32768)),
                ],
            ),
            (
                "rwkv7",
                vec![
                    ("rwkv7.block_count", GgufValue::Uint32(4)),
                    ("rwkv7.embedding_length", GgufValue::Uint32(64)),
                    ("rwkv7.wkv.head_size", GgufValue::Uint32(16)),
                    ("rwkv7.context_length", GgufValue::Uint32(32768)),
                ],
            ),
        ] {
            let bytes = create_synthetic_gguf_v3_with_kvs(arch, 32, &extra_kvs, &[]);
            let gguf = GgufFile::parse(&bytes).expect("parse pure recurrent gguf");
            let fp_small = calculate_footprint(gguf.metadata(), 64).expect("footprint n_ctx=64");
            let fp_large =
                calculate_footprint(gguf.metadata(), 16_384).expect("footprint n_ctx=16384");
            assert_eq!(fp_small.kv_block_count, 0);
            assert_eq!(fp_small.kv_bytes, fp_large.kv_bytes);
            assert_eq!(fp_small.total_required_bytes, fp_large.total_required_bytes);
            assert!(fp_small.kv_bytes > 0);
        }
    }

    #[test]
    fn test_estimate_footprint_compact_nibble_vs_i8_and_budget_downgrade() {
        let q4_specs = [
            ("blk.0.attn_q.weight", QuantType::Q4_K_M, &[64, 64][..]),
            ("blk.0.attn_k.weight", QuantType::Q4_K_M, &[64, 64][..]),
            ("output_norm.weight", QuantType::F32, &[64][..]),
        ];
        let q8_specs = [
            ("blk.0.attn_q.weight", QuantType::Q8_0, &[64, 64][..]),
            ("blk.0.attn_k.weight", QuantType::Q8_0, &[64, 64][..]),
            ("output_norm.weight", QuantType::F32, &[64][..]),
        ];
        let q4_bytes = create_synthetic_gguf_v3("llama", 32, &q4_specs);
        let q8_bytes = create_synthetic_gguf_v3("llama", 32, &q8_specs);
        let q4_gguf = GgufFile::parse(&q4_bytes).expect("parse q4 gguf");
        let q8_gguf = GgufFile::parse(&q8_bytes).expect("parse q8 gguf");

        let q4_fp = estimate_footprint(q4_gguf.metadata(), 64).expect("q4 footprint");
        let q8_fp = estimate_footprint(q8_gguf.metadata(), 64).expect("q8 footprint");
        assert!(q4_fp.repack_arena_bytes > 0);
        assert!(q8_fp.repack_arena_bytes > 0);
        assert!(
            q4_fp.repack_arena_bytes <= q8_fp.repack_arena_bytes,
            "compact 4-bit nibble arena ({}) must not exceed i8 arena ({})",
            q4_fp.repack_arena_bytes,
            q8_fp.repack_arena_bytes
        );
        assert!(q4_fp.prefill_scratch_bytes > 0);
        assert!(q4_fp.eager_repack_enabled);
        assert_eq!(
            q4_fp.total_required_bytes,
            q4_fp.weight_bytes + q4_fp.kv_bytes
        );

        // Path A: weight_bytes + kv_bytes + prefill_scratch_bytes > budget -> hard Err(InsufficientLockableMemory)
        let too_small_for_base = q4_fp.base_required_bytes().saturating_sub(1);
        let err_inspector = MockMemoryInspector::new(too_small_for_base, too_small_for_base);
        let err = check_memory_admission_with(q4_gguf.metadata(), 64, &err_inspector)
            .expect_err("must refuse when base + prefill_scratch exceeds budget");
        assert!(matches!(err, K3Error::InsufficientLockableMemory { .. }));

        // Path B: base fits, optional repack_arena_bytes exceeds budget -> clean downgrade without abort
        // Use a larger Q8 matrix whose repack arena spans multiple pages (> page_size).
        let big_specs = [
            ("blk.0.attn_q.weight", QuantType::Q8_0, &[256, 256][..]),
            ("blk.0.attn_k.weight", QuantType::Q8_0, &[256, 256][..]),
            ("output_norm.weight", QuantType::F32, &[256][..]),
        ];
        let big_bytes = create_synthetic_gguf_v3("llama", 32, &big_specs);
        let big_gguf = GgufFile::parse(&big_bytes).expect("parse big gguf");
        let big_fp = estimate_footprint(big_gguf.metadata(), 64).expect("big footprint");
        assert!(big_fp.repack_arena_bytes > 0);
        let exact_base_budget = big_fp.base_required_bytes();
        assert!(exact_base_budget < big_fp.total_with_repack_bytes());

        let downgrade_inspector = MockMemoryInspector::new(exact_base_budget, exact_base_budget);
        let admitted = check_memory_admission_with(big_gguf.metadata(), 64, &downgrade_inspector)
            .expect("must admit base footprint and downgrade optional repack arena");
        assert!(!admitted.eager_repack_enabled);
        assert_eq!(admitted.repack_arena_bytes, 0);

        // Path C: generous budget keeps eager repacking enabled with full arena size
        let ample = MockMemoryInspector::new(
            big_fp.total_with_repack_bytes() + 4096,
            big_fp.total_with_repack_bytes() + 4096,
        );
        let full = check_memory_admission_with(big_gguf.metadata(), 64, &ample)
            .expect("must admit eager repack with ample budget");
        assert!(full.eager_repack_enabled);
        assert_eq!(full.repack_arena_bytes, big_fp.repack_arena_bytes);
    }

    #[test]
    fn test_m11_memory_new_archs_gemma4_key_length_and_iq_repack() {
        use jero_core::GgufValue;
        use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

        assert!(!architecture_requires_kv_cache("tinytimemixer"));
        assert!(is_hybrid_ssm_arch("lfm3"));
        assert!(is_hybrid_ssm_arch("nemotron_h"));
        assert!(is_hybrid_ssm_arch("nemotron_h_moe"));

        // Gemma4 explicit key_length governs KV size rather than embedding_dim / head_count.
        let g4_bytes = create_synthetic_gguf_v3_with_kvs(
            "gemma4",
            32,
            &[
                ("gemma4.block_count", GgufValue::Uint32(4)),
                ("gemma4.embedding_length", GgufValue::Uint32(64)),
                ("gemma4.attention.head_count", GgufValue::Uint32(4)),
                ("gemma4.attention.head_count_kv", GgufValue::Uint32(2)),
                ("gemma4.attention.key_length", GgufValue::Uint32(32)),
                ("gemma4.context_length", GgufValue::Uint32(128)),
            ],
            &[(
                "blk.0.attn_q.weight",
                QuantType::IQ4_XS,
                &[256_usize, 64][..],
            )],
        );
        let g4_gguf = GgufFile::parse(&g4_bytes).expect("parse gemma4 gguf");
        let fp = estimate_footprint(g4_gguf.metadata(), 64).expect("gemma4 footprint");
        // IQ4_XS keeps repack_arena_bytes = 0 and key_length=32 doubles KV over hidden/head=16.
        assert_eq!(fp.repack_arena_bytes, 0);
        assert!(fp.kv_bytes >= u64::try_from(4 * 64 * 2 * 2 * 32 * size_of::<f32>()).unwrap());

        // Inkling2 looped passes expand cache slots cleanly.
        let ink_bytes = create_synthetic_gguf_v3_with_kvs(
            "inkling2_loop",
            32,
            &[
                ("inkling2_loop.block_count", GgufValue::Uint32(4)),
                ("inkling2_loop.embedding_length", GgufValue::Uint32(64)),
                ("inkling2_loop.attention.head_count", GgufValue::Uint32(4)),
                (
                    "inkling2_loop.attention.head_count_kv",
                    GgufValue::Uint32(2),
                ),
                ("inkling2_loop.attention.key_length", GgufValue::Uint32(16)),
                ("inkling2_loop.loop.start", GgufValue::Uint32(1)),
                ("inkling2_loop.loop.end", GgufValue::Uint32(3)),
                ("inkling2_loop.loop.count", GgufValue::Uint32(3)),
                ("inkling2_loop.context_length", GgufValue::Uint32(128)),
            ],
            &[],
        );
        let ink_gguf = GgufFile::parse(&ink_bytes).expect("parse inkling2_loop gguf");
        let ink_fp = estimate_footprint(ink_gguf.metadata(), 64).expect("inkling2_loop footprint");
        // 4 physical + 2 extra passes * 2 core = 8 slots -> page-aligned >= 8 * 64 * 2 * 2 * 16 * 4 bytes.
        assert!(ink_fp.kv_bytes >= u64::try_from(8 * 64 * 2 * 2 * 16 * size_of::<f32>()).unwrap());
    }

    #[test]
    fn test_demand_paged_admission_oversized_weights_and_kv_bounds() {
        let tensor_specs = [
            ("blk.0.attn_q.weight", QuantType::Q8_0, &[256, 256][..]),
            ("blk.0.attn_k.weight", QuantType::Q8_0, &[256, 256][..]),
            ("output_norm.weight", QuantType::F32, &[256][..]),
        ];
        let bytes = create_synthetic_gguf_v3("llama", 32, &tensor_specs);
        let gguf = GgufFile::parse(&bytes).expect("parse llama gguf");
        let meta = gguf.metadata();
        let base_fp = calculate_footprint(meta, 64).expect("base footprint");
        let anon_needed = base_fp
            .kv_bytes
            .saturating_add(base_fp.prefill_scratch_bytes as u64);

        // 1. Oversized weight override (> 28 GiB) admitted when anonymous KV + scratch fits in available RAM.
        let Ok(oversized_weight_bytes) = usize::try_from(36_u64 * 1024 * 1024 * 1024) else {
            return;
        };
        let constrained_ram = anon_needed.saturating_add(4 * 1024 * 1024);
        let small_rlimit = 64 * 1024_u64;
        let inspector = MockMemoryInspector::new(constrained_ram, small_rlimit);
        let admitted = check_demand_paged_admission_for_weight_bytes(
            meta,
            oversized_weight_bytes,
            64,
            &inspector,
        )
        .expect("demand-paged mode must admit weights exceeding RAM and 28 GiB RLIMIT_MEMLOCK");
        assert!(!admitted.eager_repack_enabled);
        assert_eq!(admitted.repack_arena_bytes, 0);
        assert_eq!(admitted.weight_bytes, oversized_weight_bytes as u64);

        // 2. Default locked admission still refuses the same oversized profile (ADR-037).
        let locked_err =
            check_memory_admission_for_weight_bytes(meta, oversized_weight_bytes, 64, &inspector)
                .expect_err("locked admission must still reject oversized weights");
        assert!(matches!(
            locked_err,
            K3Error::InsufficientLockableMemory { .. }
        ));

        // 3. Demand-paged admission fails closed when anonymous KV + scratch exceeds known available RAM.
        let too_small = MockMemoryInspector::new(anon_needed.saturating_sub(1), small_rlimit);
        let kv_err = check_demand_paged_admission_with(meta, 64, &too_small)
            .expect_err("demand-paged admission must reject KV + scratch exceeding available RAM");
        assert!(matches!(kv_err, K3Error::InsufficientLockableMemory { .. }));

        // 4. Zero available_bytes (unknown/synthetic telemetry) passes while disabling eager repack.
        let zero_insp = MockMemoryInspector::new(0, 0);
        let unknown_admitted = check_demand_paged_admission_with(meta, 64, &zero_insp)
            .expect("available_bytes == 0 must not refuse demand-paged admission");
        assert!(!unknown_admitted.eager_repack_enabled);
        assert_eq!(unknown_admitted.repack_arena_bytes, 0);
    }

    #[test]
    fn test_memory_residency_mode_parse_and_display() {
        for raw in ["mlock", "STRICT", " locked "] {
            assert_eq!(
                MemoryResidencyMode::parse(raw),
                Some(MemoryResidencyMode::StrictMlock)
            );
        }
        for raw in ["auto", "Adaptive", "auto-mmap", "daemon"] {
            assert_eq!(
                MemoryResidencyMode::parse(raw),
                Some(MemoryResidencyMode::AutoMmap)
            );
        }
        for raw in ["mmap", "no-mlock", "no_mlock", "unlocked", "demand-paged"] {
            assert_eq!(
                MemoryResidencyMode::parse(raw),
                Some(MemoryResidencyMode::ForceMmap)
            );
        }
        assert_eq!(MemoryResidencyMode::parse("invalid"), None);
        assert_eq!(MemoryResidencyMode::StrictMlock.as_str(), "mlock");
        assert_eq!(MemoryResidencyMode::AutoMmap.as_str(), "auto");
        assert_eq!(MemoryResidencyMode::ForceMmap.as_str(), "mmap");
    }

    #[test]
    fn test_cgroup_v2_available_memory_discovery() {
        let root = Path::new("/sys/fs/cgroup");

        // Reject traversal segments and missing 0:: lines.
        assert_eq!(parse_cgroup_v2_rel_path("1:name=systemd:/foo"), None);
        assert_eq!(
            parse_cgroup_v2_rel_path("0::/jero-runner.slice/../secret"),
            None
        );
        assert_eq!(parse_cgroup_v2_rel_path("0::/"), Some(""));

        // Unlimited "max" returns None.
        let unlimited = effective_cgroup_v2_available_bytes_with(
            "0::/jero-runner.slice/jero-engine.service\n",
            root,
            |p| {
                if p.ends_with("memory.max") {
                    Some("max\n".to_owned())
                } else {
                    None
                }
            },
        );
        assert_eq!(unlimited, None);

        // Direct memory.max subtracts non-reclaimable usage (current - file).
        let direct = effective_cgroup_v2_available_bytes_with(
            "0::/jero-runner.slice/jero-engine.service\n",
            root,
            |p| match p.to_str()? {
                "/sys/fs/cgroup/jero-runner.slice/jero-engine.service/memory.max" => {
                    Some("2000\n".to_owned())
                }
                "/sys/fs/cgroup/jero-runner.slice/jero-engine.service/memory.current" => {
                    Some("1500\n".to_owned())
                }
                "/sys/fs/cgroup/jero-runner.slice/jero-engine.service/memory.stat" => {
                    Some("anon 500\nfile 1000\ninactive_file 900\n".to_owned())
                }
                _ => None,
            },
        );
        assert_eq!(direct, Some(1500));

        // Child leaf inherits tighter ancestor memory.max and falls back to inactive_file.
        let inherited = effective_cgroup_v2_available_bytes_with(
            "0::/jero-runner.slice/engines/model-a\n",
            root,
            |p| match p.to_str()? {
                "/sys/fs/cgroup/jero-runner.slice/engines/model-a/memory.max" => {
                    Some("max\n".to_owned())
                }
                "/sys/fs/cgroup/jero-runner.slice/memory.max" => Some("4000\n".to_owned()),
                "/sys/fs/cgroup/jero-runner.slice/memory.current" => Some("1600\n".to_owned()),
                "/sys/fs/cgroup/jero-runner.slice/memory.stat" => {
                    Some("anon 600\ninactive_file 1000\n".to_owned())
                }
                _ => None,
            },
        );
        assert_eq!(inherited, Some(3400));

        // Tighter leaf limit overrides looser parent limit.
        let leaf_tighter = effective_cgroup_v2_available_bytes_with(
            "0::/jero-runner.slice/engines/model-a\n",
            root,
            |p| match p.to_str()? {
                "/sys/fs/cgroup/jero-runner.slice/engines/model-a/memory.max" => {
                    Some("1000\n".to_owned())
                }
                "/sys/fs/cgroup/jero-runner.slice/engines/model-a/memory.current" => {
                    Some("400\n".to_owned())
                }
                "/sys/fs/cgroup/jero-runner.slice/memory.max" => Some("4000\n".to_owned()),
                "/sys/fs/cgroup/jero-runner.slice/memory.current" => Some("1000\n".to_owned()),
                _ => None,
            },
        );
        assert_eq!(leaf_tighter, Some(600));
    }

    #[test]
    fn test_m13_nvfp4_mxfp8_zero_copy_no_repack() {
        assert_eq!(estimate_tensor_repack_bytes(QuantType::NVFP4, 256 * 256), 0);
        assert_eq!(estimate_tensor_repack_bytes(QuantType::MXFP8, 256 * 256), 0);
    }

    #[test]
    fn test_m11_dory2_hybrid_kv_and_gdp_sizing() {
        use jero_core::GgufValue;
        use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

        let kvs = [
            ("dory2.block_count", GgufValue::Uint32(4)),
            ("dory2.input_layer_count", GgufValue::Uint32(1)),
            ("dory2.recurrent_layer_count", GgufValue::Uint32(2)),
            ("dory2.output_layer_count", GgufValue::Uint32(1)),
            ("dory2.num_loops", GgufValue::Uint32(2)),
            (
                "dory2.recurrent_kv_cache_mode",
                GgufValue::String("per_loop"),
            ),
            ("dory2.layer_pattern", GgufValue::String("MM**")),
            ("dory2.embedding_length", GgufValue::Uint32(64)),
            ("dory2.feed_forward_length", GgufValue::Uint32(128)),
            ("dory2.attention.head_count", GgufValue::Uint32(4)),
            ("dory2.attention.head_count_kv", GgufValue::Uint32(2)),
            ("dory2.attention.key_length", GgufValue::Uint32(16)),
            ("dory2.attention.value_length", GgufValue::Uint32(16)),
            ("dory2.ssm.conv_kernel", GgufValue::Uint32(4)),
            ("dory2.ssm.inner_size", GgufValue::Uint32(64)),
            ("dory2.ssm.state_size", GgufValue::Uint32(8)),
            ("dory2.ssm.time_step_rank", GgufValue::Uint32(8)),
            ("dory2.ssm.group_count", GgufValue::Uint32(2)),
            ("dory2.ssm.householder_count", GgufValue::Uint32(2)),
            ("dory2.loop_conditioning.hidden_size", GgufValue::Uint32(16)),
            ("dory2.loop_adapter_rank", GgufValue::Uint32(16)),
            ("dory2.context_length", GgufValue::Uint32(256)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs("dory2", 32, &kvs, &[]);
        let gguf = GgufFile::parse(&bytes).expect("parse dory2 gguf");
        let meta = gguf.metadata();

        // Metadata-level sizing uses canonical defaults + overrides cleanly.
        let per_k1 = estimate_dory2_kv_cache_bytes(meta, 64, Some(1), Some("per_loop")).unwrap();
        let per_k2 = estimate_dory2_kv_cache_bytes(meta, 64, Some(2), Some("per_loop")).unwrap();
        let per_k4 = estimate_dory2_kv_cache_bytes(meta, 64, Some(4), Some("per_loop")).unwrap();
        let last_k1 = estimate_dory2_kv_cache_bytes(meta, 64, Some(1), Some("last_loop")).unwrap();
        let last_k2 = estimate_dory2_kv_cache_bytes(meta, 64, Some(2), Some("last_loop")).unwrap();
        let last_k4 = estimate_dory2_kv_cache_bytes(meta, 64, Some(4), Some("last_loop")).unwrap();

        assert_eq!(last_k1, per_k1);
        assert!(per_k2 > per_k1 && per_k4 > per_k2);
        // GDP recurrent state remains isolated per virtual 'M' pass even under last_loop!
        assert!(last_k2 > last_k1 && last_k4 > last_k2);
        // last_loop shares recurrent '*' attention KV slots, so last_k4 <= per_k4.
        assert!(last_k4 <= per_k4);

        // Reject invalid loop override and invalid mode override.
        assert!(estimate_dory2_kv_cache_bytes(meta, 64, Some(0), None).is_err());
        assert!(estimate_dory2_kv_cache_bytes(meta, 64, Some(5), None).is_err());
        assert!(estimate_dory2_kv_cache_bytes(meta, 64, Some(2), Some("bogus")).is_err());

        #[cfg(feature = "jero-arch-dory")]
        {
            let g_per_k2 =
                estimate_dory2_kv_cache_bytes_from_gguf(&gguf, 64, Some(2), Some("per_loop"))
                    .unwrap();
            let g_last_k2 =
                estimate_dory2_kv_cache_bytes_from_gguf(&gguf, 64, Some(2), Some("last_loop"))
                    .unwrap();
            let g_last_k1 =
                estimate_dory2_kv_cache_bytes_from_gguf(&gguf, 64, Some(1), Some("last_loop"))
                    .unwrap();
            // Layer pattern "MM**" has recurrent '*' at layer 2 -> per_loop > last_loop.
            assert!(g_per_k2 > g_last_k2);
            // Layer pattern "MM**" has recurrent 'M' at layer 1 -> GDP state grows even in last_loop.
            assert!(g_last_k2 > g_last_k1);
        }
    }

    #[test]
    fn test_m13_zero_kv_and_hybrid_arena_sizing() {
        use jero_core::GgufValue;
        use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

        for arch in ["molmo3", "tiny-voca"] {
            assert!(!architecture_requires_kv_cache(arch));
            let bytes = create_synthetic_gguf_v3_with_kvs(arch, 32, &[], &[]);
            let gguf = GgufFile::parse(&bytes).expect("parse zero-kv gguf");
            assert_eq!(
                estimate_kv_cache_bytes(gguf.metadata(), 32, true).unwrap(),
                0
            );
            assert_eq!(
                calculate_footprint(gguf.metadata(), 32).unwrap().kv_bytes,
                0
            );
        }

        for arch in [
            "falcon-h1",
            "zaya1",
            "metis16",
            "plamo2",
            "qwen3next",
            "kimi_linear",
            "kimi_k3",
            "bailingmoe3",
        ] {
            assert!(is_hybrid_ssm_arch(arch), "{arch} must be hybrid");
            let mut kvs = vec![
                (format!("{arch}.block_count"), GgufValue::Uint32(4)),
                (format!("{arch}.embedding_length"), GgufValue::Uint32(64)),
                (format!("{arch}.attention.head_count"), GgufValue::Uint32(4)),
                (
                    format!("{arch}.attention.head_count_kv"),
                    GgufValue::Uint32(2),
                ),
                (
                    format!("{arch}.attention.key_length"),
                    GgufValue::Uint32(16),
                ),
                (format!("{arch}.context_length"), GgufValue::Uint32(128)),
            ];
            if arch == "falcon-h1" {
                kvs.push((format!("{arch}.ssm.inner_size"), GgufValue::Uint32(128)));
                kvs.push((format!("{arch}.ssm.state_size"), GgufValue::Uint32(16)));
                kvs.push((format!("{arch}.ssm.time_step_rank"), GgufValue::Uint32(4)));
                kvs.push((format!("{arch}.ssm.group_count"), GgufValue::Uint32(2)));
            }
            let kv_refs: Vec<(&str, GgufValue<'_>)> =
                kvs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
            let bytes = create_synthetic_gguf_v3_with_kvs(arch, 32, &kv_refs, &[]);
            let gguf = GgufFile::parse(&bytes).expect("parse hybrid gguf");
            let kv_bytes = estimate_kv_cache_bytes(gguf.metadata(), 32, true)
                .unwrap_or_else(|e| panic!("{arch} sizing failed: {e}"));
            assert!(kv_bytes > 0, "{arch} arena must be > 0 bytes");
        }
    }

    #[test]
    fn test_m13_gemma3n_ple_and_audio_arena_sizing() {
        use jero_core::GgufValue;
        use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;

        assert!(is_gemma3n_ple_tensor_name("per_layer_token_embd.weight"));
        assert!(is_gemma3n_ple_tensor_name(
            "model.embed_tokens_per_layer.weight"
        ));
        assert!(is_gemma3n_ple_tensor_name("per_layer_embed_tokens.weight"));
        let g3n_bytes = create_synthetic_gguf_v3_with_kvs(
            "gemma3n",
            32,
            &[
                ("gemma3n.block_count", GgufValue::Uint32(2)),
                ("gemma3n.embedding_length", GgufValue::Uint32(32)),
                ("gemma3n.attention.head_count", GgufValue::Uint32(2)),
                ("gemma3n.attention.head_count_kv", GgufValue::Uint32(1)),
                ("gemma3n.attention.key_length", GgufValue::Uint32(16)),
                ("gemma3n.context_length", GgufValue::Uint32(64)),
            ],
            &[(
                "per_layer_token_embd.weight",
                QuantType::Q4_0,
                &[32_usize, 16][..],
            )],
        );
        let g3n_gguf = GgufFile::parse(&g3n_bytes).expect("parse gemma3n gguf");
        assert_eq!(
            calculate_footprint(g3n_gguf.metadata(), 32)
                .expect("gemma3n fp")
                .repack_arena_bytes,
            0
        );
        let insp = MockMemoryInspector::new(16 * 1024 * 1024, 1024);
        assert!(
            check_demand_paged_admission_for_weight_bytes(
                g3n_gguf.metadata(),
                1024 * 1024 * 1024,
                32,
                &insp
            )
            .is_ok()
        );

        #[cfg(feature = "jero-arch-whisper")]
        for arch in [
            "qwen3tts",
            "pockettts",
            "moshi",
            "zonos3",
            "cohere_asr_v2",
            "clef",
            "clef_omni",
        ] {
            let kvs = [
                (format!("{arch}.block_count"), GgufValue::Uint32(2)),
                (format!("{arch}.embedding_length"), GgufValue::Uint32(32)),
                (format!("{arch}.attention.head_count"), GgufValue::Uint32(2)),
                (format!("{arch}.context_length"), GgufValue::Uint32(64)),
            ];
            let kv_refs: Vec<(&str, GgufValue<'_>)> =
                kvs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
            let bytes = create_synthetic_gguf_v3_with_kvs(arch, 32, &kv_refs, &[]);
            let gguf = GgufFile::parse(&bytes).expect("parse audio gguf");
            let kv_bytes = estimate_kv_cache_bytes(gguf.metadata(), 16, true)
                .unwrap_or_else(|e| panic!("{arch} audio arena sizing failed: {e}"));
            assert!(kv_bytes > 0, "{arch} audio arena must be > 0 bytes");
        }
    }
}
