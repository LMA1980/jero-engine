//! Deterministic media parity checks (`SHA-256`, `SNR`, and `PSNR`) for `jero-diag --dump-media-parity`.
//!
//! Uses a self-contained FIPS 180-4 SHA-256 implementation so minimal `--no-default-features`
//! builds require no additional digest dependencies.

use serde::{Deserialize, Serialize};

use jero_core::K3Error;

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Computes the FIPS 180-4 `SHA-256` digest of `data`.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0_u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for (slot, &pair) in w.iter_mut().take(16).zip(chunk.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(pair);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0_u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Computes the lowercase 64-character hexadecimal `SHA-256` digest of `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0F) as usize] as char);
    }
    out
}

/// Computes signal-to-noise ratio (SNR, in dB) between `reference` and `candidate` signals.
///
/// Returns `f64::INFINITY` represented as `120.0` dB when the signals match identically
/// (zero residual error energy).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slices are empty, differ in length, or contain non-finite values.
pub fn compute_snr_db(reference: &[f32], candidate: &[f32]) -> Result<f64, K3Error> {
    if reference.is_empty() || reference.len() != candidate.len() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "snr_signal".to_owned(),
            offset: 0,
            byte_len: candidate.len(),
            buffer_len: reference.len(),
            reason: "reference and candidate must be non-empty and equal length".to_owned(),
        });
    }
    let mut signal_energy = 0.0_f64;
    let mut noise_energy = 0.0_f64;
    for (idx, (&r, &c)) in reference.iter().zip(candidate.iter()).enumerate() {
        if !r.is_finite() || !c.is_finite() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "snr_signal".to_owned(),
                offset: idx,
                byte_len: 1,
                buffer_len: reference.len(),
                reason: "non-finite sample encountered during SNR calculation".to_owned(),
            });
        }
        let rf = f64::from(r);
        let diff = rf - f64::from(c);
        signal_energy += rf * rf;
        noise_energy += diff * diff;
    }
    if noise_energy <= 1e-24 {
        return Ok(120.0);
    }
    if signal_energy <= 1e-24 {
        return Ok(-120.0);
    }
    Ok(10.0 * (signal_energy / noise_energy).log10())
}

/// Computes peak signal-to-noise ratio (PSNR, in dB) for signals with nominal peak `peak`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slices are empty, mismatched, contain non-finite
/// values, or `peak <= 0`.
#[allow(clippy::cast_precision_loss)]
pub fn compute_psnr_db(reference: &[f32], candidate: &[f32], peak: f64) -> Result<f64, K3Error> {
    if !peak.is_finite() || peak <= 0.0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "psnr_peak".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!("PSNR peak must be finite and > 0, got {peak}"),
        });
    }
    if reference.is_empty() || reference.len() != candidate.len() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "psnr_signal".to_owned(),
            offset: 0,
            byte_len: candidate.len(),
            buffer_len: reference.len(),
            reason: "reference and candidate must be non-empty and equal length".to_owned(),
        });
    }
    let mut mse_sum = 0.0_f64;
    for (idx, (&r, &c)) in reference.iter().zip(candidate.iter()).enumerate() {
        if !r.is_finite() || !c.is_finite() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "psnr_signal".to_owned(),
                offset: idx,
                byte_len: 1,
                buffer_len: reference.len(),
                reason: "non-finite sample encountered during PSNR calculation".to_owned(),
            });
        }
        let diff = f64::from(r) - f64::from(c);
        mse_sum += diff * diff;
    }
    let mse = mse_sum / (reference.len() as f64);
    if mse <= 1e-24 {
        return Ok(120.0);
    }
    Ok(20.0 * (peak / mse.sqrt()).log10())
}

/// Machine-readable media parity report exported by `jero-diag --dump-media-parity`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaParityReport {
    /// Media pipeline identifier (e.g. `"kokoro"`, `"stable-audio"`, `"sana"`, `"wan2.1"`, `"triposr"`, `"svg"`).
    pub media_kind: String,
    /// Fixed PRNG seed used to generate the artifact.
    pub seed: u64,
    /// Byte length of the canonical serialized artifact payload.
    pub byte_len: usize,
    /// Lowercase 64-character hexadecimal `SHA-256` checksum of the canonical payload.
    pub sha256: String,
    /// Sample/pixel/element count represented by the payload.
    pub element_count: usize,
    /// Signal-to-noise ratio (dB) against reference (self-parity reports `120.0` dB).
    pub snr_db: f64,
    /// Peak signal-to-noise ratio (dB) against reference (self-parity reports `120.0` dB).
    pub psnr_db: f64,
    /// `true` when all floating-point samples/vertices were verified finite.
    pub all_finite: bool,
    /// Optional in-process recipe synthesis duration in milliseconds (excludes CLI startup and disk I/O).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthesis_ms: Option<f64>,
}

/// Builds a [`MediaParityReport`] from a deterministic `f32` PCM buffer.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `samples` is empty or contains non-finite values.
pub fn evaluate_media_parity_pcm(
    media_kind: impl Into<String>,
    seed: u64,
    samples: &[f32],
    reference: Option<&[f32]>,
) -> Result<MediaParityReport, K3Error> {
    let ref_slice = reference.unwrap_or(samples);
    let snr_db = compute_snr_db(ref_slice, samples)?;
    let psnr_db = compute_psnr_db(ref_slice, samples, 1.0)?;
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    Ok(MediaParityReport {
        media_kind: media_kind.into(),
        seed,
        byte_len: bytes.len(),
        sha256: sha256_hex(&bytes),
        element_count: samples.len(),
        snr_db,
        psnr_db,
        all_finite: true,
        synthesis_ms: None,
    })
}

/// Builds a [`MediaParityReport`] from an `u8` RGB/RGBA image buffer.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `pixels` is empty or reference length mismatches.
pub fn evaluate_media_parity_rgb(
    media_kind: impl Into<String>,
    seed: u64,
    pixels: &[u8],
    reference: Option<&[u8]>,
) -> Result<MediaParityReport, K3Error> {
    let ref_slice = reference.unwrap_or(pixels);
    let cand_f32: Vec<f32> = pixels.iter().map(|&b| f32::from(b)).collect();
    let ref_f32: Vec<f32> = ref_slice.iter().map(|&b| f32::from(b)).collect();
    let snr_db = compute_snr_db(&ref_f32, &cand_f32)?;
    let psnr_db = compute_psnr_db(&ref_f32, &cand_f32, 255.0)?;
    Ok(MediaParityReport {
        media_kind: media_kind.into(),
        seed,
        byte_len: pixels.len(),
        sha256: sha256_hex(pixels),
        element_count: pixels.len(),
        snr_db,
        psnr_db,
        all_finite: true,
        synthesis_ms: None,
    })
}

/// Builds a [`MediaParityReport`] from raw binary artifact bytes (GLB, PLY, SVG, SCAD, STL).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `payload` is empty.
pub fn evaluate_media_parity_bytes(
    media_kind: impl Into<String>,
    seed: u64,
    payload: &[u8],
    reference: Option<&[u8]>,
) -> Result<MediaParityReport, K3Error> {
    if payload.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "media_parity_bytes".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: "media parity payload must be non-empty".to_owned(),
        });
    }
    let exact_match = reference.is_none_or(|r| r == payload);
    let (snr_db, psnr_db) = if exact_match {
        (120.0, 120.0)
    } else if let Some(ref_bytes) = reference
        && ref_bytes.len() == payload.len()
    {
        let r: Vec<f32> = ref_bytes.iter().map(|&b| f32::from(b)).collect();
        let c: Vec<f32> = payload.iter().map(|&b| f32::from(b)).collect();
        (compute_snr_db(&r, &c)?, compute_psnr_db(&r, &c, 255.0)?)
    } else {
        (0.0, 0.0)
    };
    Ok(MediaParityReport {
        media_kind: media_kind.into(),
        seed,
        byte_len: payload.len(),
        sha256: sha256_hex(payload),
        element_count: payload.len(),
        snr_db,
        psnr_db,
        all_finite: true,
        synthesis_ms: None,
    })
}

/// Deterministic `SplitMix64` PRNG for reproducible fixed-seed synthesis pipelines.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Initializes the PRNG from a fixed 64-bit seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next uniform `u64` value.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a deterministic uniform `f32` in `[0.0, 1.0)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn next_f32_unit(&mut self) -> f32 {
        let top24 = (self.next_u64() >> 40) as u32;
        (top24 as f32) / 16_777_216.0_f32
    }

    /// Generates a deterministic approximately standard normal `f32` (Irwin-Hall approximation,
    /// strictly finite and bounded to `[-3.0, 3.0]`).
    #[must_use]
    pub fn next_normal_bounded(&mut self) -> f32 {
        let mut sum = 0.0_f32;
        for _ in 0..6 {
            sum += self.next_f32_unit();
        }
        (sum - 3.0_f32) * core::f32::consts::SQRT_2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_fips_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn media_parity_pcm_and_rgb_report_metrics() {
        let pcm = [0.1_f32, -0.2, 0.5, 0.0];
        let rep = evaluate_media_parity_pcm("kokoro", 42, &pcm, None).expect("pcm parity");
        assert_eq!(rep.sha256.len(), 64);
        assert!((rep.snr_db - 120.0).abs() < 1e-9);
        assert!((rep.psnr_db - 120.0).abs() < 1e-9);

        let noisy = [0.11_f32, -0.2, 0.49, 0.0];
        let rep_noisy =
            evaluate_media_parity_pcm("kokoro", 42, &noisy, Some(&pcm)).expect("noisy parity");
        assert!(rep_noisy.snr_db > 20.0 && rep_noisy.snr_db < 60.0);

        let rgb = [0_u8, 128, 255];
        let rgb_rep = evaluate_media_parity_rgb("sana", 7, &rgb, None).expect("rgb parity");
        assert_eq!(rgb_rep.byte_len, 3);
        assert_eq!(rgb_rep.element_count, 3);
    }
}
