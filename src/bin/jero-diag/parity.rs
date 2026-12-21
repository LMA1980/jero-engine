//! Differential logit and greedy-token parity exporter (`jero-diag --dump-parity`, ADR-045).
//!
//! Executes an isolated forward pass on a real or fixture GGUF checkpoint via [`LockedModelWeights`],
//! [`GgufTokenizer`], and [`jero_core::ArchRecipe`], writing a machine-readable [`ParityDumpReport`] JSON file
//! for differential comparison against `llama.cpp` (`llama-cli`) or git-tracked golden fixtures.

use std::io::Write;
use std::path::Path;

use jero_core::{CoordinationProfile, K3Error, QuantizationInfo};
use jero_engine::{
    ClusterPhasePolicy, DEFAULT_PARITY_TOP_K, LockedModelWeights, ParityDumpReport,
    SingleSlotKvArena, StreamAction, SystemMemoryInspector, WorkerPool, evaluate_parity_snapshot,
    resolve_affinity,
};
use jero_tokenizer::DetokenizeStep;

use crate::container::load_diag_tokenizer;
use crate::{DiagConfig, is_abort_requested};

/// Executes a single deterministic greedy ($T = 0$) forward pass and writes a [`ParityDumpReport`]
/// JSON snapshot to `--dump-parity <path>`.
pub fn run_parity_dump<W: Write>(
    config: &DiagConfig,
    mut out: W,
) -> Result<ParityDumpReport, K3Error> {
    let model_path = config
        .model_path
        .as_deref()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "cli".to_owned(),
            reason: "missing required --model <path>".to_owned(),
        })?;
    let dump_path = config
        .dump_parity
        .as_deref()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "cli".to_owned(),
            reason: "missing required --dump-parity <path>".to_owned(),
        })?;

    let _ime_guard = crate::bench::ImeOverrideGuard::apply(config.ime);
    let prompt_text = config.prompt.as_deref().unwrap_or("hello world");
    let n_ctx = config.n_ctx.unwrap_or(64);
    let max_tokens = config.max_tokens.unwrap_or(16);
    let profile = config.coord.unwrap_or(CoordinationProfile::Rayon);

    let inspector = SystemMemoryInspector::new();
    let (worker_pool, locked_weights, recipe, resolved_policy) = if let Some(policy) =
        config.phase_policy
    {
        let (locked_weights, recipe, _footprint) =
            LockedModelWeights::open_with_options(model_path, n_ctx, &inspector, config.no_mlock)?;
        let tokenizer_probe = load_diag_tokenizer(Path::new(model_path), &locked_weights)?;
        let probe_tokens = tokenizer_probe.tokenize_prompt(prompt_text, false, n_ctx)?;
        let worker_pool = WorkerPool::for_phase_policy(
            policy,
            locked_weights.metadata(),
            probe_tokens.len(),
            config.core_mask,
            config.threads,
            profile,
        )?;
        worker_pool.verify_live_affinities()?;
        let effective = worker_pool.phase_policy().unwrap_or(policy);
        (worker_pool, locked_weights, recipe, effective)
    } else {
        let resolved_affinity =
            resolve_affinity(config.cluster.as_deref(), config.core_mask, config.threads)?;
        let worker_pool = WorkerPool::with_coordination(resolved_affinity, profile)?;
        worker_pool.verify_live_affinities()?;
        let (locked_weights, recipe, _footprint) =
            LockedModelWeights::open_with_options(model_path, n_ctx, &inspector, config.no_mlock)?;
        (
            worker_pool,
            locked_weights,
            recipe,
            ClusterPhasePolicy::Auto,
        )
    };

    let mut kv_arena = SingleSlotKvArena::new_with_mlock(
        locked_weights.metadata(),
        n_ctx,
        locked_weights.is_locked(),
    )?;
    let tokenizer = load_diag_tokenizer(Path::new(model_path), &locked_weights)?;
    let prompt_tokens = tokenizer.tokenize_prompt(prompt_text, false, n_ctx)?;
    let quant_str = QuantizationInfo::from_descriptors(locked_weights.metadata().tensors()).primary;

    let mut detokenizer = tokenizer.streaming_detokenizer();
    let bounded_max = max_tokens.min(n_ctx.saturating_sub(prompt_tokens.len()));
    let (mut report, _) = evaluate_parity_snapshot(
        recipe.as_ref(),
        &locked_weights,
        &mut kv_arena,
        Some(&worker_pool),
        resolved_policy,
        prompt_text,
        &prompt_tokens,
        tokenizer.vocab_size(),
        bounded_max,
        DEFAULT_PARITY_TOP_K,
        &quant_str,
        |token_id, text_acc| {
            if is_abort_requested() {
                return Ok(StreamAction::Stop);
            }
            match detokenizer.push_token(token_id)? {
                DetokenizeStep::Emit(piece) => {
                    text_acc.push_str(&piece);
                    Ok(StreamAction::Continue)
                }
                DetokenizeStep::Hold => Ok(StreamAction::Continue),
                DetokenizeStep::Stop(prefix) => {
                    text_acc.push_str(&prefix);
                    Ok(StreamAction::Stop)
                }
            }
        },
    )?;

    if !detokenizer.is_stopped() && !is_abort_requested() {
        let trailing = detokenizer.finish();
        if !trailing.is_empty() {
            report.generated_text.push_str(&trailing);
        }
    }

    worker_pool.verify_live_affinities()?;

    let serialized =
        serde_json::to_string_pretty(&report).map_err(|e| K3Error::CapabilityMismatch {
            architecture: "dump_parity".to_owned(),
            reason: e.to_string(),
        })?;

    if dump_path != "-" {
        if let Some(parent) = Path::new(dump_path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| K3Error::CapabilityMismatch {
                architecture: "dump_parity".to_owned(),
                reason: format!("failed to create parent directory for '{dump_path}': {e}"),
            })?;
        }
        std::fs::write(dump_path, format!("{serialized}\n")).map_err(|e| {
            K3Error::CapabilityMismatch {
                architecture: "dump_parity".to_owned(),
                reason: format!("failed to write --dump-parity '{dump_path}': {e}"),
            }
        })?;
    }

    if config.json || dump_path == "-" {
        let _ = writeln!(out, "{serialized}");
    } else {
        let _ = writeln!(
            out,
            "[parity] exported {} ({}) top-{} logits and {} greedy tokens -> {}",
            report.architecture,
            report.quantization_format,
            report.first_token_top_k.len(),
            report.greedy_token_ids.len(),
            dump_path
        );
    }
    let _ = out.flush();

    Ok(report)
}

/// Runs deterministic fixed-seed media synthesis parity checks and exports a
/// [`jero_engine::MediaParityReport`] JSON payload (`--dump-media-parity <path>`).
pub fn run_media_parity_dump<W: Write>(
    config: &DiagConfig,
    mut out: W,
) -> Result<jero_engine::MediaParityReport, K3Error> {
    let dump_path =
        config
            .dump_media_parity
            .as_deref()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "cli".to_owned(),
                reason: "missing required --dump-media-parity <path>".to_owned(),
            })?;
    let kind = config.media_kind.as_deref().unwrap_or("audio");
    let seed = config.seed.unwrap_or(42);
    let report = match kind {
        "audio" | "kokoro" => {
            #[cfg(feature = "jero-arch-speech")]
            {
                let pcm = jero_engine::KokoroStyleTtsRecipe::new().synthesize(
                    &[1, 4, 7, 12],
                    &jero_engine::TtsSynthesisConfig {
                        seed,
                        ..jero_engine::TtsSynthesisConfig::default()
                    },
                )?;
                jero_engine::evaluate_media_parity_pcm("kokoro", seed, &pcm, None)?
            }
            #[cfg(not(feature = "jero-arch-speech"))]
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "kokoro".to_owned(),
                    reason: "jero-arch-speech feature not compiled".to_owned(),
                });
            }
        }
        "music" | "stable-audio" => {
            #[cfg(feature = "jero-arch-audio")]
            {
                let pcm = jero_engine::StableAudioFlowRecipe::new().synthesize(
                    &[2, 5, 8],
                    &jero_engine::StableAudioConfig {
                        duration_seconds: 0.05,
                        sample_rate_hz: 1600,
                        steps: 2,
                        seed,
                        ..jero_engine::StableAudioConfig::default()
                    },
                )?;
                jero_engine::evaluate_media_parity_pcm("stable-audio", seed, &pcm, None)?
            }
            #[cfg(not(feature = "jero-arch-audio"))]
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "stable-audio".to_owned(),
                    reason: "jero-arch-audio feature not compiled".to_owned(),
                });
            }
        }
        "image" | "sana" => {
            #[cfg(feature = "jero-arch-graphic")]
            {
                let rgb =
                    jero_engine::Latent2dDiffusionEngine::new(jero_engine::GraphicBackbone::Sana)
                        .generate_with_progress(
                        &[1, 3, 5],
                        &jero_engine::GraphicSynthesisConfig {
                            width: 16,
                            height: 16,
                            vae_tile_size: 8,
                            vae_tile_overlap: 2,
                            steps: 2,
                            seed,
                            ..jero_engine::GraphicSynthesisConfig::default()
                        },
                        |_, _| true,
                    )?;
                jero_engine::evaluate_media_parity_rgb("sana", seed, &rgb, None)?
            }
            #[cfg(not(feature = "jero-arch-graphic"))]
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "sana".to_owned(),
                    reason: "jero-arch-graphic feature not compiled".to_owned(),
                });
            }
        }
        "svg" => {
            #[cfg(feature = "jero-arch-graphic")]
            {
                let svg =
                    jero_engine::VectorSvgRecipe::new().synthesize_svg(&[1, 2, 3], 64, 64, seed)?;
                jero_engine::evaluate_media_parity_bytes("svg", seed, svg.as_bytes(), None)?
            }
            #[cfg(not(feature = "jero-arch-graphic"))]
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "svg".to_owned(),
                    reason: "jero-arch-graphic feature not compiled".to_owned(),
                });
            }
        }
        "video" | "wan2.1" => {
            #[cfg(feature = "jero-arch-video")]
            {
                let clip = jero_engine::Wan21VideoRecipe::new().generate(
                    &[1, 2, 3],
                    &jero_engine::VideoSynthesisConfig {
                        frames: 2,
                        width: 4,
                        height: 4,
                        steps: 2,
                        seed,
                        ..jero_engine::VideoSynthesisConfig::default()
                    },
                    |_, _| {},
                )?;
                let mut flat = Vec::new();
                for f in &clip.rgb_frames {
                    flat.extend_from_slice(f);
                }
                jero_engine::evaluate_media_parity_rgb("wan2.1", seed, &flat, None)?
            }
            #[cfg(not(feature = "jero-arch-video"))]
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "wan2.1".to_owned(),
                    reason: "jero-arch-video feature not compiled".to_owned(),
                });
            }
        }
        "glb" | "triposr" => {
            #[cfg(feature = "jero-arch-3d")]
            {
                let (_, glb) = jero_engine::TripoSr3dRecipe::new().generate_glb(seed, 0.9)?;
                jero_engine::evaluate_media_parity_bytes("triposr", seed, &glb, None)?
            }
            #[cfg(not(feature = "jero-arch-3d"))]
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "triposr".to_owned(),
                    reason: "jero-arch-3d feature not compiled".to_owned(),
                });
            }
        }
        other => {
            return Err(K3Error::CapabilityMismatch {
                architecture: other.to_owned(),
                reason: format!("unsupported --media-kind '{other}'"),
            });
        }
    };

    let serialized =
        serde_json::to_string_pretty(&report).map_err(|e| K3Error::CapabilityMismatch {
            architecture: "dump_media_parity".to_owned(),
            reason: e.to_string(),
        })?;
    if dump_path != "-" {
        if let Some(parent) = Path::new(dump_path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| K3Error::CapabilityMismatch {
                architecture: "dump_media_parity".to_owned(),
                reason: format!("failed to create parent directory for '{dump_path}': {e}"),
            })?;
        }
        std::fs::write(dump_path, format!("{serialized}\n")).map_err(|e| {
            K3Error::CapabilityMismatch {
                architecture: "dump_media_parity".to_owned(),
                reason: format!("failed to write --dump-media-parity '{dump_path}': {e}"),
            }
        })?;
    }
    if config.json || dump_path == "-" {
        let _ = writeln!(out, "{serialized}");
    } else {
        let _ = writeln!(
            out,
            "[media-parity] kind={} seed={} sha256={} snr_db={:.2} psnr_db={:.2} -> {}",
            report.media_kind, report.seed, report.sha256, report.snr_db, report.psnr_db, dump_path
        );
    }
    let _ = out.flush();
    Ok(report)
}
