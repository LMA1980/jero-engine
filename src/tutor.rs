//! Adaptive Socratic tutoring engine coupling Attentive Knowledge Tracing (`AKT`) mastery
//! probabilities, `FSRS` spaced-repetition schedules, and anti-giveaway hint guardrails (`#338`).

use jero_core::K3Error;
use serde::{Deserialize, Serialize};

/// Scaffolded hint depth emitted before revealing a full solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HintLevel {
    /// Conceptual question prompting recall.
    Nudge,
    /// Targeted intermediate strategy hint.
    Scaffold,
    /// Worked partial step without final answer.
    PartialStep,
    /// Full explanation unlocked only after repeated mastery/attempts.
    FullExplanation,
}

impl HintLevel {
    /// Escalates hint level monotonically up to [`HintLevel::FullExplanation`].
    #[must_use]
    pub const fn escalate(self) -> Self {
        match self {
            Self::Nudge => Self::Scaffold,
            Self::Scaffold => Self::PartialStep,
            Self::PartialStep | Self::FullExplanation => Self::FullExplanation,
        }
    }
}

/// Local learner mastery and FSRS memory state (zero external telemetry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearnerState {
    /// Estimated probability of mastery in `[0.0, 1.0]` (`AKT` posterior).
    pub mastery_prob: f32,
    /// FSRS memory stability in days (`>= 0.1`).
    pub stability_days: f32,
    /// Consecutive unsuccessful attempts on the active concept.
    pub failed_attempts: u32,
    /// Recommended next review interval in days.
    pub next_review_days: f32,
}

impl Default for LearnerState {
    fn default() -> Self {
        Self {
            mastery_prob: 0.25,
            stability_days: 1.0,
            failed_attempts: 0,
            next_review_days: 1.0,
        }
    }
}

/// Result of a single Socratic tutoring turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TutorTurnResult {
    /// Updated local learner state.
    pub updated_state: LearnerState,
    /// Enforced hint level preventing premature full-solution giveaway.
    pub hint_level: HintLevel,
    /// `true` if a candidate response was blocked by the anti-giveaway guardrail.
    pub giveaway_blocked: bool,
    /// Safe tutoring guidance emitted to the learner.
    pub response_text: String,
}

/// Adaptive Socratic tutoring recipe combining `AKT` mastery tracking, `FSRS` spacing, and
/// anti-giveaway guardrails (`#338`).
#[derive(Debug, Clone, PartialEq)]
pub struct SocraticTutorRecipe {
    /// Target retention probability for FSRS review interval scheduling (`(0.5, 0.99)`).
    pub target_retention: f32,
    /// Minimum failed attempts required before full solution explanation is allowed.
    pub attempts_before_solution: u32,
}

impl Default for SocraticTutorRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl SocraticTutorRecipe {
    /// Creates a new [`SocraticTutorRecipe`] with `0.90` target retention.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            target_retention: 0.90,
            attempts_before_solution: 3,
        }
    }

    /// Updates learner `AKT` mastery probability and `FSRS` memory-decay review interval.
    ///
    /// Correct answers strictly increase `mastery_prob` and `next_review_days` monotonically.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `elapsed_days` is negative or non-finite.
    pub fn update_state(
        &self,
        current: &LearnerState,
        correct: bool,
        elapsed_days: f32,
    ) -> Result<LearnerState, K3Error> {
        if !elapsed_days.is_finite() || elapsed_days < 0.0 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "tutor_elapsed_days".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "elapsed_days must be finite and >= 0".to_owned(),
            });
        }
        let s = current.stability_days.max(0.1);
        #[cfg(feature = "jero-arch-encoder")]
        let retrievability = jero_arch_encoder::fsrs_retrievability(elapsed_days, s).unwrap_or(0.9);
        #[cfg(not(feature = "jero-arch-encoder"))]
        let retrievability = (1.0_f32 + elapsed_days / (9.0_f32 * s)).powf(-1.0);

        let (new_mastery, new_stability, new_fails) = if correct {
            let m = (current.mastery_prob + 0.25 * (1.0 - current.mastery_prob)).clamp(0.0, 1.0);
            let growth = 1.0 + 1.2 * (1.0 - retrievability).max(0.25);
            (m, (s * growth).min(3650.0), 0)
        } else {
            let m = (current.mastery_prob * 0.72).clamp(0.0, 1.0);
            (
                m,
                (s * 0.6).max(0.25),
                current.failed_attempts.saturating_add(1),
            )
        };

        // Compute FSRS interval solving R(t, S) = target_retention.
        let r = self.target_retention.clamp(0.55, 0.99);
        let next_days = (9.0 * new_stability * (1.0 / r - 1.0)).max(0.25);
        Ok(LearnerState {
            mastery_prob: new_mastery,
            stability_days: new_stability,
            failed_attempts: new_fails,
            next_review_days: next_days,
        })
    }

    /// Evaluates a tutoring turn and blocks premature full-solution giveaways fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid elapsed days.
    pub fn evaluate_turn(
        &self,
        state: &LearnerState,
        correct: bool,
        elapsed_days: f32,
        candidate_reply: &str,
        forbidden_answer: &str,
    ) -> Result<TutorTurnResult, K3Error> {
        let updated = self.update_state(state, correct, elapsed_days)?;
        let hint_level = if updated.failed_attempts >= self.attempts_before_solution {
            HintLevel::FullExplanation
        } else if updated.failed_attempts == 2 {
            HintLevel::PartialStep
        } else if updated.failed_attempts == 1 {
            HintLevel::Scaffold
        } else {
            HintLevel::Nudge
        };

        let leaks_answer = !forbidden_answer.trim().is_empty()
            && candidate_reply
                .to_ascii_lowercase()
                .contains(&forbidden_answer.trim().to_ascii_lowercase());
        let giveaway_blocked = leaks_answer && hint_level < HintLevel::FullExplanation;
        let response_text = if giveaway_blocked {
            match hint_level {
                HintLevel::Nudge => {
                    "Consider the core invariant governing this step before computing the value."
                        .to_owned()
                }
                HintLevel::Scaffold => {
                    "Try breaking the problem into two smaller sub-expressions and checking units."
                        .to_owned()
                }
                HintLevel::PartialStep | HintLevel::FullExplanation => {
                    "Set up the first substitution step explicitly, then verify the remaining term."
                        .to_owned()
                }
            }
        } else {
            candidate_reply.to_owned()
        };

        Ok(TutorTurnResult {
            updated_state: updated,
            hint_level,
            giveaway_blocked,
            response_text,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn socratic_tutor_tracks_mastery_fsrs_and_blocks_premature_giveaway() {
        let tutor = SocraticTutorRecipe::new();
        let initial = LearnerState::default();

        // Correct answer increases mastery and review interval monotonically.
        let s1 = tutor.update_state(&initial, true, 1.0).expect("update 1");
        let s2 = tutor
            .update_state(&s1, true, s1.next_review_days)
            .expect("update 2");
        assert!(s1.mastery_prob > initial.mastery_prob);
        assert!(s2.next_review_days > s1.next_review_days);

        // Premature giveaway blocked on first failed attempt.
        let blocked = tutor
            .evaluate_turn(&initial, false, 0.5, "The answer is 42.", "42")
            .expect("blocked turn");
        assert!(blocked.giveaway_blocked);
        assert_eq!(blocked.hint_level, HintLevel::Scaffold);
        assert!(!blocked.response_text.contains("42"));

        // After 3 failed attempts, full explanation is unlocked.
        let late = LearnerState {
            failed_attempts: 2,
            ..initial
        };
        let allowed = tutor
            .evaluate_turn(&late, false, 0.5, "The answer is 42.", "42")
            .expect("unlocked turn");
        assert!(!allowed.giveaway_blocked);
        assert_eq!(allowed.hint_level, HintLevel::FullExplanation);
    }
}
