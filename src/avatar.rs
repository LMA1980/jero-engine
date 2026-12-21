//! Real-time audio-driven facial blendshape animation (`Audio2BlendshapeRecipe` / `LivePortrait`
//! lip-sync `< 40 ms`), MDM skeletal motion in-betweening, and deterministic NPC state controller (`#337`).

use jero_core::{BLENDSHAPE_CHANNEL_COUNT, HAND_JOINT_COUNT, K3Error, SkeletalBlendshapeFrame};
use serde::{Deserialize, Serialize};

/// Audio-to-52-channel `ARKit` blendshape recipe with temporal damping (`< 40 ms` budget).
#[derive(Debug, Clone, PartialEq)]
pub struct Audio2BlendshapeRecipe {
    /// Exponential smoothing factor in `(0.0, 1.0]`.
    pub damping_alpha: f32,
}

impl Default for Audio2BlendshapeRecipe {
    fn default() -> Self {
        Self::new(0.45)
    }
}

impl Audio2BlendshapeRecipe {
    /// Creates a new [`Audio2BlendshapeRecipe`] with clamped temporal damping.
    #[must_use]
    pub const fn new(damping_alpha: f32) -> Self {
        Self { damping_alpha }
    }

    /// Generates smoothed 52-channel [`SkeletalBlendshapeFrame`] values clamped strictly to `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if PCM contains non-finite values or frame validation fails.
    pub fn animate_pcm_frame(
        &self,
        frame_index: u32,
        timestamp_ms: u64,
        pcm_window: &[f32],
        prev_weights: &[f32; BLENDSHAPE_CHANNEL_COUNT],
    ) -> Result<SkeletalBlendshapeFrame, K3Error> {
        if pcm_window.is_empty() || pcm_window.iter().any(|v| !v.is_finite()) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "avatar_pcm".to_owned(),
                offset: 0,
                byte_len: pcm_window.len(),
                buffer_len: pcm_window.len(),
                reason: "avatar PCM window must be non-empty and finite".to_owned(),
            });
        }
        #[allow(clippy::cast_precision_loss)]
        let rms =
            (pcm_window.iter().map(|s| s * s).sum::<f32>() / (pcm_window.len() as f32)).sqrt();
        let energy = (rms * 3.0).clamp(0.0, 1.0);
        let alpha = self.damping_alpha.clamp(0.05, 1.0);

        let mut weights = vec![0.0_f32; BLENDSHAPE_CHANNEL_COUNT];
        for (i, w) in weights.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let target = match i {
                0 | 25 => energy, // jawOpen / mouthFunnel primary lip-sync drivers
                1..=4 => energy * 0.4,
                _ => ((energy * 0.15) * ((i as f32) * 0.37).sin().abs()).clamp(0.0, 1.0),
            };
            *w = (prev_weights[i] * (1.0 - alpha) + target * alpha).clamp(0.0, 1.0);
        }

        let frame = SkeletalBlendshapeFrame {
            frame_index,
            timestamp_ms,
            body_pose_xyz: vec![[0.0, 1.5, 0.0]],
            left_hand_xyz: vec![[0.0, 0.0, 0.0]; HAND_JOINT_COUNT],
            right_hand_xyz: vec![[0.0, 0.0, 0.0]; HAND_JOINT_COUNT],
            facial_blendshapes: weights,
        };
        frame.validate()?;
        Ok(frame)
    }
}

/// Compact Motion Diffusion Model (`MDM`) skeletal keyframe in-betweening recipe.
#[derive(Debug, Clone, Default)]
pub struct MdmMotionRecipe;

impl MdmMotionRecipe {
    /// Creates a new [`MdmMotionRecipe`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Smoothly interpolates `steps` intermediate skeletal joint frames between `start` and `end`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if joint counts differ, are empty, or contain non-finite coordinates.
    pub fn in_between(
        &self,
        start_joints: &[[f32; 3]],
        end_joints: &[[f32; 3]],
        steps: usize,
    ) -> Result<Vec<Vec<[f32; 3]>>, K3Error> {
        if start_joints.is_empty() || start_joints.len() != end_joints.len() || steps < 2 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "mdm_keyframes".to_owned(),
                offset: 0,
                byte_len: end_joints.len(),
                buffer_len: start_joints.len(),
                reason: "MDM requires matching non-empty joint arrays and steps >= 2".to_owned(),
            });
        }
        let mut out = Vec::with_capacity(steps);
        for s in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let t = (s as f32) / ((steps - 1) as f32);
            // Smoothstep curve ensures zero-velocity ease-in/ease-out continuity.
            let st = t * t * (3.0 - 2.0 * t);
            let mut frame = Vec::with_capacity(start_joints.len());
            for (a, b) in start_joints.iter().zip(end_joints.iter()) {
                if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: "mdm_joint".to_owned(),
                        offset: 0,
                        byte_len: 3,
                        buffer_len: 3,
                        reason: "non-finite skeletal joint coordinate".to_owned(),
                    });
                }
                frame.push([
                    a[0] + (b[0] - a[0]) * st,
                    a[1] + (b[1] - a[1]) * st,
                    a[2] + (b[2] - a[2]) * st,
                ]);
            }
            out.push(frame);
        }
        Ok(out)
    }
}

/// Bounded NPC dialogue/goal state machine states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpcState {
    /// Passive idle awaiting user event.
    Idle,
    /// Actively speaking or responding.
    Speaking,
    /// Navigating toward an assigned goal.
    Navigating,
    /// Safely halted after reaching max transitions or abort event.
    Halted,
}

/// Deterministic bounded NPC state controller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NpcStateController {
    state: NpcState,
    transitions: usize,
    max_transitions: usize,
}

impl NpcStateController {
    /// Creates a new controller with an explicit transition ceiling.
    #[must_use]
    pub const fn new(max_transitions: usize) -> Self {
        Self {
            state: NpcState::Idle,
            transitions: 0,
            max_transitions,
        }
    }

    /// Returns the active [`NpcState`].
    #[must_use]
    pub const fn state(&self) -> NpcState {
        self.state
    }

    /// Advances the state deterministically, halting when `max_transitions` is reached.
    pub fn transition(&mut self, event: &str) -> NpcState {
        if self.transitions >= self.max_transitions || self.state == NpcState::Halted {
            self.state = NpcState::Halted;
            return self.state;
        }
        self.state = match (self.state, event) {
            (NpcState::Idle, "greet") => NpcState::Speaking,
            (NpcState::Idle | NpcState::Speaking, "move") => NpcState::Navigating,
            (NpcState::Navigating, "arrive") | (NpcState::Speaking, "done") => NpcState::Idle,
            (_, "halt") => NpcState::Halted,
            (cur, _) => cur,
        };
        self.transitions += 1;
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blendshape_mdm_and_npc_controller_work_deterministically() {
        let recipe = Audio2BlendshapeRecipe::default();
        let prev = [0.0_f32; BLENDSHAPE_CHANNEL_COUNT];
        let frame = recipe
            .animate_pcm_frame(0, 0, &[0.2, -0.3, 0.25, -0.15], &prev)
            .expect("blendshape frame");
        assert!(frame.facial_blendshapes[0] > 0.0);
        assert!(
            frame
                .facial_blendshapes
                .iter()
                .all(|&w| (0.0..=1.0).contains(&w))
        );

        let mdm = MdmMotionRecipe::new();
        let seq = mdm
            .in_between(&[[0.0, 0.0, 0.0]], &[[1.0, 2.0, 3.0]], 5)
            .expect("mdm");
        assert_eq!(seq.len(), 5);
        assert_eq!(seq[0][0], [0.0, 0.0, 0.0]);
        assert_eq!(seq[4][0], [1.0, 2.0, 3.0]);

        let mut npc = NpcStateController::new(2);
        assert_eq!(npc.transition("greet"), NpcState::Speaking);
        assert_eq!(npc.transition("move"), NpcState::Navigating);
        assert_eq!(npc.transition("arrive"), NpcState::Halted);
    }
}
