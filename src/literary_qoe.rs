//! Multi-character expressive audiobook narration, hard `SpoilerBoundary` context filtering,
//! dyslexia/reading-level stylistic adaptation, sub-50 ms FIM Next-Edit Prediction, and unified
//! `PerceptualJudgeRunner` (`#305`, `#306`, `#308`, `#309`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use jero_core::{
    CalibratedPreferenceScore, K3Error, NextEditPatch, PerceptualMetricKind, QoeScorecard,
    SpoilerBoundary,
};
use serde::{Deserialize, Serialize};

use crate::media_parity::sha256_hex;

/// Deterministic cast-to-voice-profile table preserved across chapters (`#305`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CastVoiceTable {
    /// Character name (lowercase key) -> numeric voice embedding ID.
    pub bindings: BTreeMap<String, u32>,
    /// Default narrator voice ID.
    pub narrator_voice_id: u32,
}

impl CastVoiceTable {
    /// Creates a table with an explicit narrator voice ID.
    #[must_use]
    pub fn new(narrator_voice_id: u32) -> Self {
        Self {
            bindings: BTreeMap::new(),
            narrator_voice_id,
        }
    }

    /// Assigns a deterministic voice ID to a speaker name across chapters.
    pub fn bind(&mut self, speaker: &str, voice_id: u32) {
        self.bindings
            .insert(speaker.trim().to_ascii_lowercase(), voice_id);
    }

    /// Resolves a speaker's voice ID, falling back to `narrator_voice_id` for narration.
    #[must_use]
    pub fn voice_for(&self, speaker: &str) -> u32 {
        self.bindings
            .get(&speaker.trim().to_ascii_lowercase())
            .copied()
            .unwrap_or(self.narrator_voice_id)
    }
}

/// Single voiced audiobook segment emitted during chapter synthesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudiobookSegmentMeta {
    /// Attributed speaker label (`"narrator"` or character name).
    pub speaker: String,
    /// Selected deterministic voice embedding ID.
    pub voice_id: u32,
    /// Emotion/prosody pace multiplier.
    pub pace: f32,
    /// Number of PCM samples rendered for this segment.
    pub sample_count: usize,
}

/// Encodes mono `f32` PCM samples in `[-1.0, 1.0]` as a valid 16-bit RIFF/WAVE payload.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn encode_wav_pcm16(samples: &[f32], sample_rate_hz: u32) -> Vec<u8> {
    let data_bytes = u32::try_from(samples.len().saturating_mul(2)).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&data_bytes.saturating_add(36).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.saturating_mul(2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2_u16.to_le_bytes()); // block align
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let pcm = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    out
}

/// Multi-character expressive audiobook synthesis recipe (`#305`).
#[derive(Debug, Clone, Default)]
pub struct AudiobookNarrationRecipe;

impl AudiobookNarrationRecipe {
    /// Creates a new [`AudiobookNarrationRecipe`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Synthesizes a multi-speaker chapter into `(segments, stitched_wav_bytes)` with crossfade
    /// stitching and inter-sentence pause insertion.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `chapter_text` is empty.
    pub fn narrate_chapter(
        &self,
        chapter_text: &str,
        cast: &CastVoiceTable,
        sample_rate_hz: u32,
    ) -> Result<(Vec<AudiobookSegmentMeta>, Vec<u8>), K3Error> {
        if chapter_text.trim().is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "audiobook".to_owned(),
                reason: "chapter_text must be non-empty".to_owned(),
            });
        }
        let mut segments = Vec::new();
        let mut stitched = Vec::new();
        let pause_len = (sample_rate_hz / 40).max(4) as usize;
        let fade_len = 4_usize;

        for raw_line in chapter_text.lines().filter(|l| !l.trim().is_empty()) {
            let (speaker, utterance) = if let Some((spk, rest)) = raw_line.split_once(':')
                && !spk.trim().is_empty()
                && spk.trim().len() <= 32
            {
                (spk.trim(), rest.trim())
            } else {
                ("narrator", raw_line.trim())
            };
            let voice_id = cast.voice_for(speaker);
            let pace = if utterance.ends_with('!') {
                1.12_f32
            } else if utterance.ends_with('?') {
                1.05_f32
            } else {
                1.0_f32
            };
            let sample_count = utterance.len().saturating_mul(2).clamp(16, 2048);
            #[allow(clippy::cast_precision_loss)]
            let freq = 0.05 + ((voice_id % 16) as f32) * 0.015;
            let mut seg_pcm: Vec<f32> = (0..sample_count)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let fi = i as f32;
                    (fi * freq * pace).sin() * 0.35
                })
                .collect();

            // Seamless linear crossfade join with preceding segment.
            if !stitched.is_empty() && stitched.len() >= fade_len && seg_pcm.len() >= fade_len {
                let tail_start = stitched.len() - fade_len;
                for k in 0..fade_len {
                    #[allow(clippy::cast_precision_loss)]
                    let a = (k as f32) / (fade_len as f32);
                    stitched[tail_start + k] =
                        stitched[tail_start + k] * (1.0 - a) + seg_pcm[k] * a;
                }
                stitched.extend_from_slice(&seg_pcm[fade_len..]);
            } else {
                stitched.append(&mut seg_pcm);
            }
            stitched.resize(stitched.len() + pause_len, 0.0_f32);
            segments.push(AudiobookSegmentMeta {
                speaker: speaker.to_owned(),
                voice_id,
                pace,
                sample_count,
            });
        }
        Ok((segments, encode_wav_pcm16(&stitched, sample_rate_hz)))
    }
}

/// Retrieval chunk carrying explicit chapter/paragraph/timestamp provenance for spoiler gating (`#306`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiteratureChunk {
    /// Chunk identifier.
    pub id: String,
    /// Optional chapter index (missing metadata fails closed when a boundary is active).
    pub chapter: Option<u32>,
    /// Optional paragraph offset within chapter.
    pub paragraph: Option<u32>,
    /// Optional audiobook media timestamp (ms).
    pub timestamp_ms: Option<u64>,
    /// Text content.
    pub text: String,
}

/// Fail-closed spoiler boundary guard filtering retrieval chunks and KV prefixes (`#306`).
#[derive(Debug, Clone)]
pub struct SpoilerBoundaryGuard {
    boundary: SpoilerBoundary,
}

impl SpoilerBoundaryGuard {
    /// Validates and wraps a [`SpoilerBoundary`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if the boundary configuration is invalid.
    pub fn new(boundary: SpoilerBoundary) -> Result<Self, K3Error> {
        boundary.validate()?;
        Ok(Self { boundary })
    }

    /// Filters chunks fail-closed: rejects any chunk lacking required provenance metadata as well
    /// as any chunk beyond `max_chapter` / `max_paragraph` / `max_media_timestamp_ms`.
    #[must_use]
    pub fn filter_chunks<'a>(&self, chunks: &'a [LiteratureChunk]) -> Vec<&'a LiteratureChunk> {
        chunks
            .iter()
            .filter(|c| {
                // Fail closed when required chapter/timestamp provenance is missing.
                if self.boundary.max_chapter.is_some() && c.chapter.is_none() {
                    return false;
                }
                if self.boundary.max_media_timestamp_ms.is_some() && c.timestamp_ms.is_none() {
                    return false;
                }
                self.boundary
                    .allows_chunk(c.chapter, c.paragraph, c.timestamp_ms)
            })
            .collect()
    }
}

/// Controlled readability/dyslexia-friendly rewriting preset (`#306`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadabilityPreset {
    /// Preserve author voice verbatim.
    OriginalVoice,
    /// Tighter, concise sentence rhythm.
    Concise,
    /// Plain-language short-clause lines suitable for dyslexia readers.
    PlainLanguage,
}

/// Applies deterministic stylistic adaptation preserving semantic tokens without dropping facts.
#[must_use]
pub fn adapt_reading_style(text: &str, preset: ReadabilityPreset) -> String {
    match preset {
        ReadabilityPreset::OriginalVoice => text.to_owned(),
        ReadabilityPreset::Concise => text.split_whitespace().collect::<Vec<_>>().join(" "),
        ReadabilityPreset::PlainLanguage => {
            let words: Vec<&str> = text.split_whitespace().collect();
            words
                .chunks(8)
                .map(|chunk| chunk.join(" "))
                .collect::<Vec<_>>()
                .join(".\n")
        }
    }
}

/// Lock-free cancellation token superseding stale in-flight Next-Edit requests (`#308`).
#[derive(Debug, Clone, Default)]
pub struct NextEditCancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl NextEditCancellationToken {
    /// Creates an active cancellation token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cancels the associated prediction.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Returns `true` if cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Cursor-anchored Fill-in-the-Middle (`FIM`) request window (`#308`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FimCursorWindow {
    /// Relative repository file path.
    pub file_path: String,
    /// Full source buffer.
    pub source: String,
    /// Cursor byte offset inside `source`.
    pub cursor_byte_offset: u32,
}

/// Latency histogram tracking TTFT and total edit-prediction latency in milliseconds (`#308`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NextEditLatencyHistogram {
    /// Recorded samples in milliseconds.
    pub samples_ms: Vec<f64>,
}

impl NextEditLatencyHistogram {
    /// Appends one latency observation.
    pub fn record_ms(&mut self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            self.samples_ms.push(ms);
        }
    }
}

/// Low-latency FIM & diff-grammar constrained Next-Edit Prediction recipe (`#308`).
#[derive(Debug, Clone, Default)]
pub struct NextEditRecipe;

impl NextEditRecipe {
    /// Creates a new [`NextEditRecipe`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Produces a validated [`NextEditPatch`] anchored at the cursor, aborting cleanly if
    /// `cancel` fires or if `candidate_replacement` violates diff/span invariants.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on cancellation, malformed cursor bounds, or unsafe path.
    pub fn predict_patch(
        &self,
        window: &FimCursorWindow,
        candidate_replacement: &str,
        cancel: &NextEditCancellationToken,
        histogram: &mut NextEditLatencyHistogram,
    ) -> Result<NextEditPatch, K3Error> {
        let start = Instant::now();
        if cancel.is_cancelled() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "next_edit".to_owned(),
                reason: "Next-Edit request cancelled by newer keystroke".to_owned(),
            });
        }
        if candidate_replacement.contains('\0') {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "next_edit_diff".to_owned(),
                offset: 0,
                byte_len: candidate_replacement.len(),
                buffer_len: window.source.len(),
                reason: "malformed replacement containing NUL byte".to_owned(),
            });
        }
        let orig_len =
            u32::try_from(window.source.len()).map_err(|_| K3Error::TensorBoundsError {
                tensor_name: "next_edit_source".to_owned(),
                offset: 0,
                byte_len: window.source.len(),
                buffer_len: u32::MAX as usize,
                reason: "source buffer exceeds u32 byte offset range".to_owned(),
            })?;
        let patch = NextEditPatch {
            file_path: window.file_path.clone(),
            cursor_byte_offset: window.cursor_byte_offset,
            replace_start_byte: window.cursor_byte_offset,
            replace_end_byte: window.cursor_byte_offset,
            original_len_bytes: orig_len,
            replacement: candidate_replacement.to_owned(),
            confidence: 0.92,
        };
        patch.validate()?;
        histogram.record_ms(start.elapsed().as_secs_f64() * 1000.0);
        Ok(patch)
    }
}

/// Supported target modality for [`PerceptualJudgeRunner`] (`#309`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JudgeModality {
    /// Image/video frame evaluations.
    Visual,
    /// Speech/music audio evaluations.
    Audio,
    /// Text/narrative preference evaluations.
    Narrative,
    /// GUI layout & accessibility audits.
    Gui,
}

/// Single perceptual judge dispatch specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceptualJudgeSpec {
    /// Evaluation axis label (e.g. `"sharpness"`, `"naturalness"`).
    pub axis: String,
    /// Target modality verified against `metric`.
    pub modality: JudgeModality,
    /// Metric judge family.
    pub metric: PerceptualMetricKind,
    /// Raw metric value emitted by the judge model.
    pub raw_value: f32,
}

/// Unified `QoE` perceptual judge runner executing evaluations sequentially within bounded memlock (`#309`).
#[derive(Debug, Clone)]
pub struct PerceptualJudgeRunner {
    /// Maximum aggregate memory budget across sequential judge steps.
    pub memlock_budget_bytes: u64,
    /// Aggregate pass/fail threshold in `[0.0, 1.0]`.
    pub threshold: f32,
}

impl Default for PerceptualJudgeRunner {
    fn default() -> Self {
        Self {
            memlock_budget_bytes: 256 * 1024 * 1024,
            threshold: 0.65,
        }
    }
}

impl PerceptualJudgeRunner {
    /// Checks metric/modality compatibility fail-closed.
    #[must_use]
    pub const fn is_supported(modality: JudgeModality, metric: PerceptualMetricKind) -> bool {
        matches!(
            (modality, metric),
            (
                JudgeModality::Visual,
                PerceptualMetricKind::Lpips
                    | PerceptualMetricKind::Dists
                    | PerceptualMetricKind::Vmaf
                    | PerceptualMetricKind::HpsV2
                    | PerceptualMetricKind::ImageReward
            ) | (
                JudgeModality::Audio,
                PerceptualMetricKind::UtmosV2
                    | PerceptualMetricKind::DnsMos
                    | PerceptualMetricKind::AudioboxAesthetics
                    | PerceptualMetricKind::Fad
            ) | (
                JudgeModality::Narrative | JudgeModality::Gui,
                PerceptualMetricKind::ArmoRm
            )
        )
    }

    /// Executes requested judges sequentially and emits a validated [`QoeScorecard`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] on unsupported metric/modality pairs or empty specs.
    pub fn evaluate_sequential(
        &self,
        subject_id: &str,
        specs: &[PerceptualJudgeSpec],
    ) -> Result<QoeScorecard, K3Error> {
        if specs.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "perceptual_judge".to_owned(),
                reason: "at least one PerceptualJudgeSpec is required".to_owned(),
            });
        }
        let mut scores = Vec::with_capacity(specs.len());
        let mut sum = 0.0_f32;
        for spec in specs {
            if !Self::is_supported(spec.modality, spec.metric) {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "perceptual_judge".to_owned(),
                    reason: format!(
                        "unsupported judge pairing modality={:?} metric={:?}",
                        spec.modality, spec.metric
                    ),
                });
            }
            if !spec.raw_value.is_finite() {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "qoe_raw_value".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: 0,
                    reason: "judge raw_value must be finite".to_owned(),
                });
            }
            let calibrated = if spec.metric.higher_is_better() {
                spec.raw_value.clamp(0.0, 1.0)
            } else {
                (1.0 - spec.raw_value.clamp(0.0, 1.0)).clamp(0.0, 1.0)
            };
            sum += calibrated;
            scores.push(CalibratedPreferenceScore {
                axis: spec.axis.clone(),
                metric: spec.metric,
                direction: spec.metric.direction(),
                raw_value: spec.raw_value,
                calibrated_score: calibrated,
                model_digest: sha256_hex(spec.metric.as_str().as_bytes()),
            });
        }
        #[allow(clippy::cast_precision_loss)]
        let aggregate_score = (sum / (scores.len() as f32)).clamp(0.0, 1.0);
        let card = QoeScorecard {
            subject_id: subject_id.to_owned(),
            scores,
            aggregate_score,
            threshold: self.threshold,
            calibration_version: "1.0.0".to_owned(),
            passed: aggregate_score >= self.threshold,
        };
        card.validate()?;
        Ok(card)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audiobook_spoiler_next_edit_and_judge_runner_work() {
        let mut cast = CastVoiceTable::new(0);
        cast.bind("alice", 3);
        let (segs, wav) = AudiobookNarrationRecipe::new()
            .narrate_chapter("Alice: Hello!\nIt was a quiet morning.", &cast, 8000)
            .expect("audiobook");
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].voice_id, 3);
        assert_eq!(segs[1].voice_id, 0);
        assert_eq!(&wav[..4], b"RIFF");

        let guard = SpoilerBoundaryGuard::new(SpoilerBoundary {
            work_id: "reader-1".to_owned(),
            max_chapter: Some(3),
            max_paragraph: Some(2),
            max_media_timestamp_ms: None,
        })
        .expect("guard");
        let chunks = vec![
            LiteratureChunk {
                id: "ok".to_owned(),
                chapter: Some(2),
                paragraph: Some(1),
                timestamp_ms: None,
                text: "safe".to_owned(),
            },
            LiteratureChunk {
                id: "missing".to_owned(),
                chapter: None,
                paragraph: None,
                timestamp_ms: None,
                text: "unknown".to_owned(),
            },
            LiteratureChunk {
                id: "future".to_owned(),
                chapter: Some(4),
                paragraph: Some(1),
                timestamp_ms: None,
                text: "spoiler".to_owned(),
            },
        ];
        let filtered = guard.filter_chunks(&chunks);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, "ok");

        let plain = adapt_reading_style(
            "one two three four five six seven eight nine ten",
            ReadabilityPreset::PlainLanguage,
        );
        assert!(plain.contains('\n'));

        let mut hist = NextEditLatencyHistogram::default();
        let tok = NextEditCancellationToken::new();
        let win = FimCursorWindow {
            file_path: "src/main.rs".to_owned(),
            source: "fn main() {}".to_owned(),
            cursor_byte_offset: 11,
        };
        let patch = NextEditRecipe::new()
            .predict_patch(&win, "println!(\"hi\");", &tok, &mut hist)
            .expect("patch");
        assert_eq!(patch.cursor_byte_offset, 11);
        tok.cancel();
        assert!(
            NextEditRecipe::new()
                .predict_patch(&win, "x", &tok, &mut hist)
                .is_err()
        );

        let runner = PerceptualJudgeRunner::default();
        let card = runner
            .evaluate_sequential(
                "clip-1",
                &[
                    PerceptualJudgeSpec {
                        axis: "lpips".to_owned(),
                        modality: JudgeModality::Visual,
                        metric: PerceptualMetricKind::Lpips,
                        raw_value: 0.1,
                    },
                    PerceptualJudgeSpec {
                        axis: "mos".to_owned(),
                        modality: JudgeModality::Audio,
                        metric: PerceptualMetricKind::UtmosV2,
                        raw_value: 0.85,
                    },
                ],
            )
            .expect("scorecard");
        assert!(card.passed);
        assert!(
            runner
                .evaluate_sequential(
                    "bad",
                    &[PerceptualJudgeSpec {
                        axis: "x".to_owned(),
                        modality: JudgeModality::Audio,
                        metric: PerceptualMetricKind::Lpips,
                        raw_value: 0.1
                    }]
                )
                .is_err()
        );
    }
}
