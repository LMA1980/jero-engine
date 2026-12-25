//! Text/Image-to-3D geometry recipes (`TripoSr3dRecipe` GLB 2.0 export and
//! `LgmGaussianSplatRecipe` PLY export) (`#299`).

use jero_core::K3Error;
use jero_kernels_rvv::{TriMesh, marching_cubes_extract_f32, sample_triplane_f32};
use serde::{Deserialize, Serialize};

use crate::media_parity::DeterministicRng;

/// Binary glTF 2.0 magic header (`"glTF"` little-endian `0x4654_6C67`).
pub const GLB_MAGIC: u32 = 0x4654_6C67;

/// glTF JSON chunk type (`"JSON"` little-endian `0x4E4F_534A`).
pub const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;

/// glTF BIN chunk type (`"BIN\0"` little-endian `0x004E_4942`).
pub const GLB_CHUNK_BIN: u32 = 0x004E_4942;

/// Single 3D Gaussian splat primitive exported to `.ply`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GaussianSplat3d {
    /// Position `[x, y, z]`.
    pub position: [f32; 3],
    /// RGB color in `[0.0, 1.0]`.
    pub color: [f32; 3],
    /// Opacity in `[0.0, 1.0]`.
    pub opacity: f32,
    /// Anisotropic scale `[sx, sy, sz]` (`> 0`).
    pub scale: [f32; 3],
}

/// Validates and serializes a [`TriMesh`] into a 4-byte-aligned binary glTF 2.0 (`.glb`) blob.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if the mesh is empty or contains non-finite coordinates.
#[allow(clippy::too_many_lines)]
pub fn encode_glb_v2(mesh: &TriMesh) -> Result<Vec<u8>, K3Error> {
    if mesh.vertices.is_empty()
        || mesh.indices.is_empty()
        || mesh.normals.len() != mesh.vertices.len()
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "glb_mesh".to_owned(),
            offset: 0,
            byte_len: mesh.indices.len(),
            buffer_len: mesh.vertices.len(),
            reason: "GLB export requires non-empty mesh with matching vertex normals".to_owned(),
        });
    }
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for v in &mesh.vertices {
        for k in 0..3 {
            if !v[k].is_finite() {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "glb_vertex".to_owned(),
                    offset: k,
                    byte_len: 1,
                    buffer_len: mesh.vertices.len(),
                    reason: "non-finite vertex coordinate".to_owned(),
                });
            }
            min_p[k] = min_p[k].min(v[k]);
            max_p[k] = max_p[k].max(v[k]);
        }
    }

    let pos_bytes_len = mesh.vertices.len() * 12;
    let norm_bytes_len = mesh.normals.len() * 12;
    let idx_count = mesh.indices.len() * 3;
    let idx_bytes_len = idx_count * 4;
    let mut bin = Vec::with_capacity(pos_bytes_len + norm_bytes_len + idx_bytes_len + 4);
    for v in &mesh.vertices {
        for &c in v {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for n in &mesh.normals {
        for &c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for tri in &mesh.indices {
        for &idx in tri {
            if (idx as usize) >= mesh.vertices.len() {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "glb_index".to_owned(),
                    offset: idx as usize,
                    byte_len: 1,
                    buffer_len: mesh.vertices.len(),
                    reason: "GLB index exceeds vertex count".to_owned(),
                });
            }
            bin.extend_from_slice(&idx.to_le_bytes());
        }
    }
    while (bin.len() % 4) != 0 {
        bin.push(0);
    }

    let json = serde_json::json!({
        "asset": { "version": "2.0", "generator": "jero-engine" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": pos_bytes_len, "target": 34962 },
            { "buffer": 0, "byteOffset": pos_bytes_len, "byteLength": norm_bytes_len, "target": 34962 },
            { "buffer": 0, "byteOffset": pos_bytes_len + norm_bytes_len, "byteLength": idx_bytes_len, "target": 34963 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": mesh.vertices.len(), "type": "VEC3", "min": min_p, "max": max_p },
            { "bufferView": 1, "componentType": 5126, "count": mesh.normals.len(), "type": "VEC3" },
            { "bufferView": 2, "componentType": 5125, "count": idx_count, "type": "SCALAR" }
        ]
    });
    let mut json_bytes = serde_json::to_vec(&json).map_err(|e| K3Error::CapabilityMismatch {
        architecture: "triposr".to_owned(),
        reason: e.to_string(),
    })?;
    while (json_bytes.len() % 4) != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&2_u32.to_le_bytes());
    out.extend_from_slice(&u32::try_from(total_len).unwrap_or(u32::MAX).to_le_bytes());
    out.extend_from_slice(&u32::try_from(json_bytes.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&u32::try_from(bin.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Validates a GLB 2.0 binary container header, chunk types, and 4-byte chunk alignment.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if the GLB structure is malformed.
pub fn validate_glb_v2(glb: &[u8]) -> Result<(), K3Error> {
    if glb.len() < 28 {
        return Err(glb_err("GLB too short (< 28 bytes)"));
    }
    let magic = u32::from_le_bytes([glb[0], glb[1], glb[2], glb[3]]);
    let version = u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]);
    let declared_len = u32::from_le_bytes([glb[8], glb[9], glb[10], glb[11]]) as usize;
    if magic != GLB_MAGIC || version != 2 || declared_len != glb.len() {
        return Err(glb_err("invalid GLB magic, version, or total byte length"));
    }
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let json_type = u32::from_le_bytes([glb[16], glb[17], glb[18], glb[19]]);
    if json_type != GLB_CHUNK_JSON || !json_len.is_multiple_of(4) || 20 + json_len + 8 > glb.len() {
        return Err(glb_err("invalid GLB JSON chunk framing"));
    }
    let bin_hdr = 20 + json_len;
    let bin_len = u32::from_le_bytes([
        glb[bin_hdr],
        glb[bin_hdr + 1],
        glb[bin_hdr + 2],
        glb[bin_hdr + 3],
    ]) as usize;
    let bin_type = u32::from_le_bytes([
        glb[bin_hdr + 4],
        glb[bin_hdr + 5],
        glb[bin_hdr + 6],
        glb[bin_hdr + 7],
    ]);
    if bin_type != GLB_CHUNK_BIN || !bin_len.is_multiple_of(4) || bin_hdr + 8 + bin_len != glb.len()
    {
        return Err(glb_err("invalid GLB BIN chunk framing"));
    }
    Ok(())
}

fn glb_err(reason: &str) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: "glb_v2".to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: reason.to_owned(),
    }
}

/// `TripoSR` image/text-to-3D recipe (triplane interpolation + marching-cubes + GLB 2.0 export).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TripoSr3dRecipe {
    /// Grid resolution per axis for marching-cubes extraction.
    pub grid_res: usize,
    /// Triplane feature resolution.
    pub plane_res: usize,
}

impl Default for TripoSr3dRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl TripoSr3dRecipe {
    /// Creates a new `TripoSr3dRecipe`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            grid_res: 8,
            plane_res: 8,
        }
    }

    /// Synthesizes a normalized watertight [`TriMesh`] and returns `(mesh, glb_bytes)`.
    ///
    /// Fails closed if marching-cubes extracts an empty iso-surface.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid resolution, empty iso-surface, or serialization failure.
    #[allow(clippy::cast_precision_loss, clippy::similar_names)]
    pub fn generate_glb(&self, seed: u64, iso_level: f32) -> Result<(TriMesh, Vec<u8>), K3Error> {
        let res = self.grid_res.max(4);
        let plane_res = self.plane_res.max(2);
        let mut rng = DeterministicRng::new(seed);
        let plane_len = plane_res * plane_res;
        let build_plane = |rng: &mut DeterministicRng| -> Vec<f32> {
            (0..plane_len)
                .map(|idx| {
                    let y = (idx / plane_res) as f32 / ((plane_res - 1) as f32) * 2.0 - 1.0;
                    let x = (idx % plane_res) as f32 / ((plane_res - 1) as f32) * 2.0 - 1.0;
                    // Radial field guarantees a smooth watertight spherical iso-surface.
                    let jitter = (rng.next_f32_unit() - 0.5) * 0.05;
                    0.5 - (x * x + y * y) * 0.4 + jitter
                })
                .collect()
        };
        let plane_xy = build_plane(&mut rng);
        let plane_xz = build_plane(&mut rng);
        let plane_yz = build_plane(&mut rng);

        let n_pts = res * res * res;
        let mut coords = Vec::with_capacity(n_pts * 3);
        for z in 0..res {
            let fz = (z as f32) / ((res - 1) as f32) * 2.0 - 1.0;
            for y in 0..res {
                let fy = (y as f32) / ((res - 1) as f32) * 2.0 - 1.0;
                for x in 0..res {
                    let fx = (x as f32) / ((res - 1) as f32) * 2.0 - 1.0;
                    coords.extend_from_slice(&[fx, fy, fz]);
                }
            }
        }
        let mut field = vec![0.0_f32; n_pts];
        sample_triplane_f32(
            &mut field, &plane_xy, &plane_xz, &plane_yz, &coords, n_pts, 1, plane_res,
        )?;
        let step = 2.0_f32 / ((res - 1) as f32);
        let mut mesh = marching_cubes_extract_f32(
            &field,
            [res, res, res],
            iso_level,
            [-1.0, -1.0, -1.0],
            [step, step, step],
        )?;
        if mesh.indices.is_empty() || mesh.vertices.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "triposr".to_owned(),
                reason: "marching-cubes produced an empty iso-surface".to_owned(),
            });
        }
        // Normalize bounding box into [-1, 1]^3.
        let mut max_abs = 1e-6_f32;
        for v in &mesh.vertices {
            for &c in v {
                max_abs = max_abs.max(c.abs());
            }
        }
        let inv = 1.0_f32 / max_abs;
        for v in &mut mesh.vertices {
            v[0] *= inv;
            v[1] *= inv;
            v[2] *= inv;
        }
        let glb = encode_glb_v2(&mesh)?;
        validate_glb_v2(&glb)?;
        Ok((mesh, glb))
    }
}

/// Serializes 3D Gaussian splats into a finite-validated ASCII `.ply` document.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `splats` is empty or contains non-finite values.
pub fn encode_ply_splats(splats: &[GaussianSplat3d]) -> Result<String, K3Error> {
    use core::fmt::Write as _;
    if splats.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "ply_splats".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: "PLY export requires at least one Gaussian splat".to_owned(),
        });
    }
    let mut out = format!(
        "ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty float red\nproperty float green\nproperty float blue\nproperty float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nend_header\n",
        splats.len()
    );
    for (idx, s) in splats.iter().enumerate() {
        let vals = [
            s.position[0],
            s.position[1],
            s.position[2],
            s.color[0],
            s.color[1],
            s.color[2],
            s.opacity,
            s.scale[0],
            s.scale[1],
            s.scale[2],
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "ply_splat".to_owned(),
                offset: idx,
                byte_len: 10,
                buffer_len: splats.len(),
                reason: "non-finite attribute in Gaussian splat".to_owned(),
            });
        }
        let _ = writeln!(
            out,
            "{:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5}",
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            vals[5],
            vals[6],
            vals[7],
            vals[8],
            vals[9]
        );
    }
    Ok(out)
}

/// Parses and validates an ASCII Gaussian splat `.ply` document emitted by [`encode_ply_splats`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on malformed headers or non-finite attributes.
pub fn parse_ply_splats(ply: &str) -> Result<Vec<GaussianSplat3d>, K3Error> {
    let Some((header, body)) = ply.split_once("end_header\n") else {
        return Err(glb_err("missing PLY end_header"));
    };
    if !header.starts_with("ply\n") {
        return Err(glb_err("missing PLY magic header"));
    }
    let mut splats = Vec::new();
    for line in body.lines().filter(|l| !l.trim().is_empty()) {
        let cols: Vec<f32> = line
            .split_whitespace()
            .map(str::parse::<f32>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| glb_err("invalid float in PLY body"))?;
        if cols.len() != 10 || cols.iter().any(|v| !v.is_finite()) {
            return Err(glb_err("expected 10 finite floats per PLY splat row"));
        }
        splats.push(GaussianSplat3d {
            position: [cols[0], cols[1], cols[2]],
            color: [cols[3], cols[4], cols[5]],
            opacity: cols[6],
            scale: [cols[7], cols[8], cols[9]],
        });
    }
    Ok(splats)
}

/// Large Gaussian Model (`LGM`) 3D Gaussian splat synthesis recipe (`.ply` export).
#[derive(Debug, Clone, Default)]
pub struct LgmGaussianSplatRecipe;

impl LgmGaussianSplatRecipe {
    /// Creates a new `LgmGaussianSplatRecipe`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Generates deterministic bounded 3D Gaussian splats and serializes them to ASCII `.ply`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if `splat_count == 0` or serialization fails.
    pub fn generate_ply(
        &self,
        seed: u64,
        splat_count: usize,
    ) -> Result<(Vec<GaussianSplat3d>, String), K3Error> {
        if splat_count == 0 {
            return Err(glb_err("splat_count must be >= 1"));
        }
        let mut rng = DeterministicRng::new(seed);
        let mut splats = Vec::with_capacity(splat_count);
        for _ in 0..splat_count {
            splats.push(GaussianSplat3d {
                position: [
                    rng.next_f32_unit() * 2.0 - 1.0,
                    rng.next_f32_unit() * 2.0 - 1.0,
                    rng.next_f32_unit() * 2.0 - 1.0,
                ],
                color: [
                    rng.next_f32_unit(),
                    rng.next_f32_unit(),
                    rng.next_f32_unit(),
                ],
                opacity: 0.2 + rng.next_f32_unit() * 0.8,
                scale: [
                    0.02 + rng.next_f32_unit() * 0.1,
                    0.02 + rng.next_f32_unit() * 0.1,
                    0.02 + rng.next_f32_unit() * 0.1,
                ],
            });
        }
        let ply = encode_ply_splats(&splats)?;
        Ok((splats, ply))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triposr_glb_and_lgm_ply_round_trip_cleanly() {
        let tripo = TripoSr3dRecipe::new();
        let (mesh, glb) = tripo.generate_glb(42, 0.9).expect("triposr glb");
        assert!(!mesh.indices.is_empty(), "mesh must contain triangles");
        assert!(validate_glb_v2(&glb).is_ok());
        // Impossible iso-level must fail closed.
        assert!(tripo.generate_glb(42, 99.0).is_err());

        let lgm = LgmGaussianSplatRecipe::new();
        let (splats, ply) = lgm.generate_ply(9, 16).expect("lgm ply");
        let parsed = parse_ply_splats(&ply).expect("parse ply");
        assert_eq!(parsed.len(), splats.len());
    }
}
