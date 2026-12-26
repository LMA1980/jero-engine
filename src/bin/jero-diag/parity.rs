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

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    (s2 << 16) | s1
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap_or(0);
    out.extend_from_slice(&len.to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Encodes an RGB8 pixel buffer (`width * height * 3`) into a valid standard PNG using
/// uncompressed zlib stored deflate blocks (zero external codec dependencies).
fn encode_rgb8_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w.saturating_mul(3);
    let mut scanlines = Vec::with_capacity(h.saturating_mul(row_bytes + 1));
    for y in 0..h {
        scanlines.push(0_u8); // filter type 0 (None)
        let start = y.saturating_mul(row_bytes);
        let end = start.saturating_add(row_bytes).min(rgb.len());
        scanlines.extend_from_slice(&rgb[start..end]);
        while scanlines.len() < (y + 1) * (row_bytes + 1) {
            scanlines.push(0);
        }
    }

    let mut zlib = Vec::with_capacity(scanlines.len() + 64);
    zlib.extend_from_slice(&[0x78, 0x01]); // CMF=8/32K, FLG=no-dict/fastest
    let chunks: Vec<&[u8]> = scanlines.chunks(65_535).collect();
    let total = chunks.len().max(1);
    for (idx, chunk) in chunks.into_iter().enumerate() {
        let is_final = u8::from(idx + 1 == total);
        zlib.push(is_final);
        let len = u16::try_from(chunk.len()).unwrap_or(0);
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(chunk);
    }
    zlib.extend_from_slice(&adler32(&scanlines).to_be_bytes());

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, non-interlaced

    let mut png = Vec::with_capacity(8 + 25 + zlib.len() + 24);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    push_png_chunk(&mut png, b"IDAT", &zlib);
    push_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_exported_media_file(dir: &Path, filename: &str, bytes: &[u8]) -> Result<(), K3Error> {
    std::fs::create_dir_all(dir).map_err(|e| K3Error::CapabilityMismatch {
        architecture: "export_media_dir".to_owned(),
        reason: format!("failed to create '{}': {e}", dir.display()),
    })?;
    let target = dir.join(filename);
    std::fs::write(&target, bytes).map_err(|e| K3Error::CapabilityMismatch {
        architecture: "export_media_dir".to_owned(),
        reason: format!("failed to write '{}': {e}", target.display()),
    })
}

/// Runs deterministic fixed-seed media synthesis parity checks and exports a
/// [`jero_engine::MediaParityReport`] JSON payload (`--dump-media-parity <path>`).
///
/// When `--export-media-dir <dir>` is supplied, also writes the synthesized artifact bytes
/// (`sample.wav`, `sample.png`, `sample.svg`, `sample.glb`, or `sample_frame0.png`) into `<dir>`.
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
    let export_dir = config.export_media_dir.as_deref().map(Path::new);
    let profile = config.coord.unwrap_or(CoordinationProfile::Rayon);
    let media_pool = resolve_affinity(config.cluster.as_deref(), config.core_mask, config.threads)
        .ok()
        .and_then(|aff| WorkerPool::with_coordination(aff, profile).ok());
    let run_report = || -> Result<jero_engine::MediaParityReport, K3Error> {
        let mut report = match kind {
            "audio" | "kokoro" => {
                #[cfg(feature = "jero-arch-speech")]
                {
                    let recipe = jero_engine::KokoroStyleTtsRecipe::new();
                    let cfg = jero_engine::TtsSynthesisConfig {
                        seed,
                        ..jero_engine::TtsSynthesisConfig::default()
                    };
                    let _ = recipe.synthesize(&[1, 4, 7, 12], &cfg)?;
                    let t0 = std::time::Instant::now();
                    let pcm = recipe.synthesize(&[1, 4, 7, 12], &cfg)?;
                    let synthesis_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(dir) = export_dir {
                        let wav =
                            jero_engine::encode_wav_pcm16(&pcm, jero_engine::SPEECH_SAMPLE_RATE_HZ);
                        write_exported_media_file(dir, "sample.wav", &wav)?;
                    }
                    let mut rep =
                        jero_engine::evaluate_media_parity_pcm("kokoro", seed, &pcm, None)?;
                    rep.synthesis_ms = Some(synthesis_ms);
                    rep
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
                    let sample_rate_hz = 1600_u32;
                    let recipe = jero_engine::StableAudioFlowRecipe::new();
                    let cfg = jero_engine::StableAudioConfig {
                        duration_seconds: 0.05,
                        sample_rate_hz,
                        steps: 2,
                        seed,
                        ..jero_engine::StableAudioConfig::default()
                    };
                    let _ = recipe.synthesize(&[2, 5, 8], &cfg)?;
                    let t0 = std::time::Instant::now();
                    let pcm = recipe.synthesize(&[2, 5, 8], &cfg)?;
                    let synthesis_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(dir) = export_dir {
                        let wav = jero_engine::encode_wav_pcm16(&pcm, sample_rate_hz);
                        write_exported_media_file(dir, "sample.wav", &wav)?;
                    }
                    let mut rep =
                        jero_engine::evaluate_media_parity_pcm("stable-audio", seed, &pcm, None)?;
                    rep.synthesis_ms = Some(synthesis_ms);
                    rep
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
                    let width = 16_u32;
                    let height = 16_u32;
                    let recipe = jero_engine::Latent2dDiffusionEngine::new(
                        jero_engine::GraphicBackbone::Sana,
                    );
                    let cfg = jero_engine::GraphicSynthesisConfig {
                        width,
                        height,
                        vae_tile_size: 8,
                        vae_tile_overlap: 2,
                        steps: 2,
                        seed,
                        ..jero_engine::GraphicSynthesisConfig::default()
                    };
                    let _ = recipe.generate_with_progress(&[1, 3, 5], &cfg, |_, _| true)?;
                    let t0 = std::time::Instant::now();
                    let rgb = recipe.generate_with_progress(&[1, 3, 5], &cfg, |_, _| true)?;
                    let synthesis_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(dir) = export_dir {
                        let png = encode_rgb8_png(width, height, &rgb);
                        write_exported_media_file(dir, "sample.png", &png)?;
                    }
                    let mut rep = jero_engine::evaluate_media_parity_rgb("sana", seed, &rgb, None)?;
                    rep.synthesis_ms = Some(synthesis_ms);
                    rep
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
                    let recipe = jero_engine::VectorSvgRecipe::new();
                    let _ = recipe.synthesize_svg(&[1, 2, 3], 64, 64, seed)?;
                    let t0 = std::time::Instant::now();
                    let svg = recipe.synthesize_svg(&[1, 2, 3], 64, 64, seed)?;
                    let synthesis_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(dir) = export_dir {
                        write_exported_media_file(dir, "sample.svg", svg.as_bytes())?;
                    }
                    let mut rep = jero_engine::evaluate_media_parity_bytes(
                        "svg",
                        seed,
                        svg.as_bytes(),
                        None,
                    )?;
                    rep.synthesis_ms = Some(synthesis_ms);
                    rep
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
                    let width = 4_u32;
                    let height = 4_u32;
                    let recipe = jero_engine::Wan21VideoRecipe::new();
                    let cfg = jero_engine::VideoSynthesisConfig {
                        frames: 2,
                        width,
                        height,
                        steps: 2,
                        seed,
                        ..jero_engine::VideoSynthesisConfig::default()
                    };
                    let _ = recipe.generate(&[1, 2, 3], &cfg, |_, _| {})?;
                    let t0 = std::time::Instant::now();
                    let clip = recipe.generate(&[1, 2, 3], &cfg, |_, _| {})?;
                    let synthesis_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(dir) = export_dir
                        && let Some(frame0) = clip.rgb_frames.first()
                    {
                        let png = encode_rgb8_png(width, height, frame0);
                        write_exported_media_file(dir, "sample_frame0.png", &png)?;
                    }
                    let mut flat = Vec::new();
                    for f in &clip.rgb_frames {
                        flat.extend_from_slice(f);
                    }
                    let mut rep =
                        jero_engine::evaluate_media_parity_rgb("wan2.1", seed, &flat, None)?;
                    rep.synthesis_ms = Some(synthesis_ms);
                    rep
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
                    let recipe = jero_engine::TripoSr3dRecipe::new();
                    let _ = recipe.generate_glb(seed, 0.9)?;
                    let t0 = std::time::Instant::now();
                    let (_, glb) = recipe.generate_glb(seed, 0.9)?;
                    let synthesis_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(dir) = export_dir {
                        write_exported_media_file(dir, "sample.glb", &glb)?;
                    }
                    let mut rep =
                        jero_engine::evaluate_media_parity_bytes("triposr", seed, &glb, None)?;
                    rep.synthesis_ms = Some(synthesis_ms);
                    rep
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
        if report.synthesis_ms.is_some_and(|ms| !ms.is_finite()) {
            report.synthesis_ms = None;
        }
        Ok(report)
    };
    let report = if let Some(pool) = media_pool {
        pool.install(run_report)?
    } else {
        run_report()?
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
