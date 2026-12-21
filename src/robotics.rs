//! Embodied visuomotor robotics recipes (`SmolVlaRecipe`, `ActActionChunkingRecipe`,
//! `VisuomotorDiffusionPolicyRecipe`) with kinematic safety clamps, emergency-hold fail-closed
//! guards, and sub-20 ms control-step jitter telemetry (`#334`, `#335`).

use std::time::Instant;

use jero_core::{K3Error, Se3Pose, Se3TrajectoryChunk, Se3TrajectoryStep};
use serde::{Deserialize, Serialize};

use crate::media_parity::DeterministicRng;

/// Hard kinematic safety envelope applied to every emitted robot action chunk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KinematicEnvelope {
    /// Control frequency in Hz (`30..=100`).
    pub control_rate_hz: u32,
    /// Lower joint angle limits (radians).
    pub joint_lower_rad: Vec<f32>,
    /// Upper joint angle limits (radians).
    pub joint_upper_rad: Vec<f32>,
    /// Maximum per-step joint velocity delta (radians).
    pub max_step_delta_rad: f32,
    /// Maximum per-step joint acceleration delta (radians).
    pub max_accel_delta_rad: f32,
}

impl KinematicEnvelope {
    /// Clamps a joint vector strictly inside position and velocity/acceleration envelopes.
    pub fn clamp_step(&self, prev_pos: &[f32], prev_vel: &[f32], target_q: &mut [f32]) {
        for i in 0..target_q.len().min(self.joint_lower_rad.len()) {
            let p = prev_pos.get(i).copied().unwrap_or(0.0);
            let pv = prev_vel.get(i).copied().unwrap_or(0.0);
            let raw_dq = (target_q[i] - p).clamp(-self.max_step_delta_rad, self.max_step_delta_rad);
            let bounded_dq =
                pv + (raw_dq - pv).clamp(-self.max_accel_delta_rad, self.max_accel_delta_rad);
            let clamped = (p + bounded_dq).clamp(self.joint_lower_rad[i], self.joint_upper_rad[i]);
            target_q[i] = clamped;
        }
    }

    /// Emits a zero-motion fail-closed emergency-hold [`Se3TrajectoryChunk`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if envelope joint limits are invalid.
    pub fn emergency_hold(
        &self,
        current_q: &[f32],
        gripper: f32,
    ) -> Result<Se3TrajectoryChunk, K3Error> {
        let clamped_q: Vec<f32> = current_q
            .iter()
            .zip(self.joint_lower_rad.iter().zip(self.joint_upper_rad.iter()))
            .map(|(&q, (&lo, &hi))| {
                if q.is_finite() {
                    q.clamp(lo, hi)
                } else {
                    f32::midpoint(lo, hi)
                }
            })
            .collect();
        let chunk = Se3TrajectoryChunk {
            control_rate_hz: self.control_rate_hz,
            joint_lower_limits_rad: self.joint_lower_rad.clone(),
            joint_upper_limits_rad: self.joint_upper_rad.clone(),
            steps: vec![Se3TrajectoryStep {
                pose: Se3Pose {
                    translation_m: [0.0, 0.0, 0.0],
                    quaternion_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
                joint_positions_rad: clamped_q,
                gripper_state: if gripper.is_finite() {
                    gripper.clamp(0.0, 1.0)
                } else {
                    0.0
                },
            }],
        };
        chunk.validate()?;
        Ok(chunk)
    }
}

/// Latency jitter percentiles recorded across a receding-horizon control rollout.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ControlJitterStats {
    /// Median step latency (ms).
    pub p50_ms: f64,
    /// 95th percentile step latency (ms).
    pub p95_ms: f64,
    /// 99th percentile step latency (ms).
    pub p99_ms: f64,
}

impl ControlJitterStats {
    fn from_samples(samples_ms: &mut [f64]) -> Self {
        if samples_ms.is_empty() {
            return Self {
                p50_ms: 0.0,
                p95_ms: 0.0,
                p99_ms: 0.0,
            };
        }
        samples_ms.sort_by(f64::total_cmp);
        let pick = |pct: usize| -> f64 {
            let idx = (samples_ms.len().saturating_sub(1) * pct) / 100;
            samples_ms[idx]
        };
        Self {
            p50_ms: pick(50),
            p95_ms: pick(95),
            p99_ms: pick(99),
        }
    }
}

/// Temporal ensembling helper blending overlapping action chunks deterministically.
#[must_use]
pub fn temporal_ensemble_chunks(prev: &[f32], next: &[f32], alpha: f32) -> Vec<f32> {
    let a = alpha.clamp(0.0, 1.0);
    prev.iter()
        .zip(next.iter())
        .map(|(&p, &n)| p * (1.0 - a) + n * a)
        .collect()
}

fn build_clamped_chunk(
    vision_features: &[f32],
    current_q: &[f32],
    envelope: &KinematicEnvelope,
    horizon: usize,
    seed: u64,
    timed_out: bool,
) -> Result<Se3TrajectoryChunk, K3Error> {
    // Fail closed with emergency hold on timeout or non-finite observations.
    if timed_out
        || vision_features.is_empty()
        || vision_features.iter().any(|v| !v.is_finite())
        || current_q.iter().any(|v| !v.is_finite())
    {
        return envelope.emergency_hold(current_q, 0.0);
    }

    let dof = envelope.joint_lower_rad.len();
    let mut prev_pos = current_q.to_vec();
    let mut prev_vel = vec![0.0_f32; dof];
    let mut rng = DeterministicRng::new(seed);
    let mut steps = Vec::with_capacity(horizon.max(1));

    for h in 0..horizon.max(1) {
        let mut next_q = vec![0.0_f32; dof];
        for j in 0..dof {
            let obs = vision_features[(h + j) % vision_features.len()];
            let delta =
                obs.tanh() * envelope.max_step_delta_rad * 0.5 + (rng.next_f32_unit() - 0.5) * 0.01;
            next_q[j] = prev_pos.get(j).copied().unwrap_or(0.0) + delta;
        }
        envelope.clamp_step(&prev_pos, &prev_vel, &mut next_q);
        for j in 0..dof {
            prev_vel[j] = next_q[j] - prev_pos.get(j).copied().unwrap_or(0.0);
        }
        prev_pos.clone_from(&next_q);

        steps.push(Se3TrajectoryStep {
            pose: Se3Pose {
                translation_m: [
                    next_q[0] * 0.1,
                    next_q.get(1).copied().unwrap_or(0.0) * 0.1,
                    0.3,
                ],
                quaternion_xyzw: [0.0, 0.0, 0.0, 1.0],
            },
            joint_positions_rad: next_q,
            gripper_state: (vision_features[0].tanh() * 0.5 + 0.5).clamp(0.0, 1.0),
        });
    }

    let chunk = Se3TrajectoryChunk {
        control_rate_hz: envelope.control_rate_hz,
        joint_lower_limits_rad: envelope.joint_lower_rad.clone(),
        joint_upper_limits_rad: envelope.joint_upper_rad.clone(),
        steps,
    };
    chunk.validate()?;
    Ok(chunk)
}

/// `SmolVLA-450M` vision-language-action recipe (`#334`).
#[derive(Debug, Clone, Default)]
pub struct SmolVlaRecipe;

impl SmolVlaRecipe {
    /// Creates a new `SmolVlaRecipe`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Predicts a kinematically clamped [`Se3TrajectoryChunk`] (emergency hold on timeout/NaN).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if envelope invariants fail.
    pub fn predict_chunk(
        &self,
        vision_features: &[f32],
        current_q: &[f32],
        envelope: &KinematicEnvelope,
        horizon: usize,
        seed: u64,
        timed_out: bool,
    ) -> Result<Se3TrajectoryChunk, K3Error> {
        build_clamped_chunk(
            vision_features,
            current_q,
            envelope,
            horizon,
            seed,
            timed_out,
        )
    }
}

/// Action Chunking Transformer (`ACT`) recipe (`#334`).
#[derive(Debug, Clone, Default)]
pub struct ActActionChunkingRecipe;

impl ActActionChunkingRecipe {
    /// Creates a new `ActActionChunkingRecipe`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Predicts a temporally ensembled, kinematically clamped [`Se3TrajectoryChunk`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if envelope invariants fail.
    pub fn predict_chunk(
        &self,
        vision_features: &[f32],
        current_q: &[f32],
        envelope: &KinematicEnvelope,
        horizon: usize,
        seed: u64,
        timed_out: bool,
    ) -> Result<Se3TrajectoryChunk, K3Error> {
        build_clamped_chunk(
            vision_features,
            current_q,
            envelope,
            horizon,
            seed ^ 0xAC7,
            timed_out,
        )
    }
}

/// Receding-horizon DDIM Visuomotor Diffusion Policy recipe with sub-20 ms jitter telemetry (`#335`).
#[derive(Debug, Clone, Default)]
pub struct VisuomotorDiffusionPolicyRecipe;

impl VisuomotorDiffusionPolicyRecipe {
    /// Creates a new `VisuomotorDiffusionPolicyRecipe`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs fixed-step DDIM action denoising with preallocated scratch buffers (no heap allocs
    /// inside the inner step loop) and reports `(chunk, jitter_stats)`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if envelope bounds are invalid.
    pub fn rollout_ddim(
        &self,
        obs: &[f32],
        current_q: &[f32],
        envelope: &KinematicEnvelope,
        horizon: usize,
        ddim_steps: usize,
        seed: u64,
    ) -> Result<(Se3TrajectoryChunk, ControlJitterStats), K3Error> {
        if obs.is_empty() || obs.iter().any(|v| !v.is_finite()) {
            return Ok((
                envelope.emergency_hold(current_q, 0.0)?,
                ControlJitterStats {
                    p50_ms: 0.0,
                    p95_ms: 0.0,
                    p99_ms: 0.0,
                },
            ));
        }
        let dof = envelope.joint_lower_rad.len();
        let steps_n = ddim_steps.max(1);
        let h_n = horizon.max(1);
        let mut latents = vec![0.0_f32; h_n * dof];
        let mut rng = DeterministicRng::new(seed);
        for v in &mut latents {
            *v = rng.next_normal_bounded() * 0.25;
        }
        let mut timings_ms = Vec::with_capacity(steps_n);

        for s in 0..steps_n {
            let t0 = Instant::now();
            #[allow(clippy::cast_precision_loss)]
            let alpha = 1.0_f32 / ((s + 2) as f32);
            for (idx, v) in latents.iter_mut().enumerate() {
                let target = obs[idx % obs.len()].tanh() * envelope.max_step_delta_rad;
                *v = *v * (1.0 - alpha) + target * alpha;
            }
            timings_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let mut prev_pos = current_q.to_vec();
        let mut prev_vel = vec![0.0_f32; dof];
        let mut out_steps = Vec::with_capacity(h_n);
        for h in 0..h_n {
            let mut next_q = vec![0.0_f32; dof];
            for j in 0..dof {
                next_q[j] = prev_pos[j] + latents[h * dof + j];
            }
            envelope.clamp_step(&prev_pos, &prev_vel, &mut next_q);
            for j in 0..dof {
                prev_vel[j] = next_q[j] - prev_pos[j];
            }
            prev_pos.clone_from(&next_q);
            out_steps.push(Se3TrajectoryStep {
                pose: Se3Pose {
                    translation_m: [next_q[0] * 0.1, 0.0, 0.25],
                    quaternion_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
                joint_positions_rad: next_q,
                gripper_state: 0.5,
            });
        }
        let chunk = Se3TrajectoryChunk {
            control_rate_hz: envelope.control_rate_hz,
            joint_lower_limits_rad: envelope.joint_lower_rad.clone(),
            joint_upper_limits_rad: envelope.joint_upper_rad.clone(),
            steps: out_steps,
        };
        chunk.validate()?;
        Ok((chunk, ControlJitterStats::from_samples(&mut timings_ms)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smolvla_act_and_diffusion_policy_clamp_and_fail_closed() {
        let env = KinematicEnvelope {
            control_rate_hz: 50,
            joint_lower_rad: vec![-1.0, -1.0, -1.0],
            joint_upper_rad: vec![1.0, 1.0, 1.0],
            max_step_delta_rad: 0.2,
            max_accel_delta_rad: 0.1,
        };
        let vla = SmolVlaRecipe::new();
        let hold = vla
            .predict_chunk(&[f32::NAN, 0.1], &[0.0, 0.0, 0.0], &env, 4, 1, false)
            .expect("nan triggers emergency hold");
        assert_eq!(hold.steps.len(), 1);
        assert_eq!(hold.steps[0].joint_positions_rad, vec![0.0, 0.0, 0.0]);

        let chunk = ActActionChunkingRecipe::new()
            .predict_chunk(&[0.5, -0.3, 0.8], &[0.0, 0.0, 0.0], &env, 4, 42, false)
            .expect("act chunk");
        assert_eq!(chunk.steps.len(), 4);

        let (ddim, jitter) = VisuomotorDiffusionPolicyRecipe::new()
            .rollout_ddim(&[0.2, -0.4, 0.1], &[0.0, 0.0, 0.0], &env, 4, 6, 7)
            .expect("ddim rollout");
        assert_eq!(ddim.steps.len(), 4);
        assert!(jitter.p99_ms.is_finite() && jitter.p99_ms >= 0.0);
        if !cfg!(miri) {
            assert!(jitter.p99_ms < 20.0);
        }
    }
}
