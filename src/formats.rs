//! CRC-32-verified, zero-dependency binary formats for the Rosetta Hub ecosystem:
//!   - `WHUB` v1 (`.whub`): Frozen multi-slice Universal Concept Hub (`consensus_z` per depth slice)
//!   - `WMAP` v1 (`.wmap`): Model Map translating a model onto a Hub (`mean`, `rms`, BF16 `encoder [d, k]`)
//!   - `WSKL` v1 (`.wskl`): Portable cross-model Skill (`b_hub [k]`, `W_hub [k, k]`)
//!   - `WACT` v1 (`.wact`): Internal temporary residual-stream snapshot (`[N, L, d]`)

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::crc32::{bf16_to_f32, crc32, f32_to_bf16};

pub const WACT_MAGIC: &[u8; 4] = b"WACT";
pub const WACT_VERSION: u32 = 1;

pub const WHUB_MAGIC: &[u8; 4] = b"WHUB";
pub const WHUB_VERSION: u32 = 1;

pub const WMAP_MAGIC: &[u8; 4] = b"WMAP";
pub const WMAP_VERSION: u32 = 1;

pub const WSKL_MAGIC: &[u8; 4] = b"WSKL";
pub const WSKL_VERSION: u32 = 1;

/// Hard deserialization safety ceilings preventing OOM or overflow on untrusted inputs.
pub const MAX_ARCHIVE_FILE_BYTES: u64 = 128 * 1024 * 1024; // 128 MiB (.whub/.wmap/.wskl)
pub const MAX_WACT_FILE_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB (local .wact snapshots)
pub const MAX_STR_LEN: usize = 1024 * 1024; // 1 MiB
pub const MAX_SLICES: usize = 1024;
pub const MAX_RANK_K: usize = 4096;
pub const MAX_HIDDEN_DIM: usize = 1_048_576;
pub const MAX_N_ANCHORS: usize = 1_048_576;
pub const MAX_N_LAYERS: usize = 4096;
pub const MAX_N_PROMPTS: usize = 1_048_576;

/// Canonical CRC-32 fingerprint of an anchor prompt file (line-ending normalized, trimmed, non-empty).
pub fn anchors_fingerprint(raw_text: &str) -> (u32, usize) {
    let mut canonical = String::new();
    let mut count = 0usize;
    for line in raw_text.lines() {
        let t = line.trim();
        if !t.is_empty() {
            canonical.push_str(t);
            canonical.push('\n');
            count += 1;
        }
    }
    (crc32(canonical.as_bytes()), count)
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
    buf.extend_from_slice(b);
}

fn ensure_remaining(body: &[u8], pos: usize, needed: usize, tag: &str) -> Result<(), String> {
    if body.len().saturating_sub(pos) < needed {
        return Err(format!("{tag} payload truncated"));
    }
    Ok(())
}

fn read_u32(body: &[u8], pos: &mut usize, tag: &str) -> Result<u32, String> {
    ensure_remaining(body, *pos, 4, tag)?;
    let v = u32::from_le_bytes(body[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn read_finite_f32(body: &[u8], pos: &mut usize, tag: &str) -> Result<f32, String> {
    let v = f32::from_bits(read_u32(body, pos, tag)?);
    if !v.is_finite() {
        return Err(format!("{tag} contains non-finite float (NaN/Inf)"));
    }
    Ok(v)
}

fn read_finite_bf16(body: &[u8], pos: &mut usize, tag: &str) -> Result<u16, String> {
    ensure_remaining(body, *pos, 2, tag)?;
    let bits = u16::from_le_bytes([body[*pos], body[*pos + 1]]);
    if (bits & 0x7f80) == 0x7f80 {
        return Err(format!("{tag} contains non-finite BF16 value (NaN/Inf)"));
    }
    *pos += 2;
    Ok(bits)
}

fn read_str(body: &[u8], pos: &mut usize, tag: &str) -> Result<String, String> {
    let len = read_u32(body, pos, tag)? as usize;
    if len > MAX_STR_LEN {
        return Err(format!("{tag} string length {len} exceeds cap {MAX_STR_LEN}"));
    }
    ensure_remaining(body, *pos, len, tag)?;
    let s = String::from_utf8(body[*pos..*pos + len].to_vec())
        .map_err(|e| format!("{tag} invalid UTF-8: {e}"))?;
    *pos += len;
    Ok(s)
}

fn verify_crc<'a>(bytes: &'a [u8], magic: &[u8; 4], tag: &str) -> Result<&'a [u8], String> {
    if bytes.len() < 12 {
        return Err(format!("{tag} file truncated (< 12 bytes)"));
    }
    let body = &bytes[..bytes.len() - 4];
    let want = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
    let got = crc32(body);
    if got != want {
        return Err(format!(
            "{tag} CRC-32 mismatch: got 0x{got:08x}, expected 0x{want:08x}"
        ));
    }
    if &body[0..4] != magic {
        return Err(format!("Invalid {tag} magic header"));
    }
    Ok(body)
}

fn write_all_checked(path: &Path, bytes: &[u8]) -> Result<usize, String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {e}", parent))?;
    }
    let f = File::create(path).map_err(|e| format!("create {:?}: {e}", path))?;
    let mut w = BufWriter::new(f);
    w.write_all(bytes)
        .map_err(|e| format!("write {:?}: {e}", path))?;
    w.flush().map_err(|e| format!("flush {:?}: {e}", path))?;
    Ok(bytes.len())
}

/// Read a file with a strict byte ceiling enforced before and during reading.
pub fn read_file_capped(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let f = File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
    if let Ok(meta) = f.metadata()
        && meta.len() > max_bytes
    {
        return Err(format!(
            "File {:?} ({} bytes) exceeds maximum allowed size ({max_bytes} bytes)",
            path,
            meta.len()
        ));
    }
    let mut r = BufReader::new(f).take(max_bytes.saturating_add(1));
    let mut bytes = Vec::new();
    r.read_to_end(&mut bytes)
        .map_err(|e| format!("read {:?}: {e}", path))?;
    if (bytes.len() as u64) > max_bytes {
        return Err(format!(
            "File {:?} exceeds maximum allowed size ({max_bytes} bytes)",
            path
        ));
    }
    Ok(bytes)
}

// =============================================================================
// 1. WACT v1 (`.wact`): Residual-Stream Activation Archive
// =============================================================================

#[derive(Debug, Clone)]
pub struct WactArchive {
    pub model_name: String,
    pub n_prompts: usize,
    pub n_layers: usize,
    pub hidden_dim: usize,
    /// Row-major `f32` tensor `[n_prompts, n_layers, hidden_dim]`.
    pub data: Vec<f32>,
}

impl WactArchive {
    pub fn new(
        model_name: impl Into<String>,
        n_prompts: usize,
        n_layers: usize,
        hidden_dim: usize,
        data: Vec<f32>,
    ) -> Self {
        assert_eq!(data.len(), n_prompts * n_layers * hidden_dim);
        Self {
            model_name: model_name.into(),
            n_prompts,
            n_layers,
            hidden_dim,
            data,
        }
    }

    #[inline]
    pub fn slice(&self, prompt: usize, layer: usize) -> &[f32] {
        let off = (prompt * self.n_layers + layer) * self.hidden_dim;
        &self.data[off..off + self.hidden_dim]
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(32 + self.model_name.len() + self.data.len() * 4);
        buf.extend_from_slice(WACT_MAGIC);
        buf.extend_from_slice(&WACT_VERSION.to_le_bytes());
        push_str(&mut buf, &self.model_name);
        buf.extend_from_slice(&(self.n_prompts as u32).to_le_bytes());
        buf.extend_from_slice(&(self.n_layers as u32).to_le_bytes());
        buf.extend_from_slice(&(self.hidden_dim as u32).to_le_bytes());
        for &v in &self.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let csum = crc32(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let body = verify_crc(bytes, WACT_MAGIC, "WACT")?;
        let mut pos = 4usize;
        let ver = read_u32(body, &mut pos, "WACT")?;
        if ver != WACT_VERSION {
            return Err(format!("Unsupported WACT version {ver}"));
        }
        let model_name = read_str(body, &mut pos, "WACT")?;
        let n_prompts = read_u32(body, &mut pos, "WACT")? as usize;
        let n_layers = read_u32(body, &mut pos, "WACT")? as usize;
        let hidden_dim = read_u32(body, &mut pos, "WACT")? as usize;
        if n_prompts == 0 || n_prompts > MAX_N_PROMPTS {
            return Err(format!("WACT invalid n_prompts {n_prompts}"));
        }
        if n_layers == 0 || n_layers > MAX_N_LAYERS {
            return Err(format!("WACT invalid n_layers {n_layers}"));
        }
        if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
            return Err(format!("WACT invalid hidden_dim {hidden_dim}"));
        }
        let n_elems = n_prompts
            .checked_mul(n_layers)
            .and_then(|x| x.checked_mul(hidden_dim))
            .ok_or("WACT dimension overflow")?;
        let n_bytes = n_elems.checked_mul(4).ok_or("WACT byte-size overflow")?;
        ensure_remaining(body, pos, n_bytes, "WACT")?;
        if body.len().saturating_sub(pos) != n_bytes {
            return Err("WACT unexpected trailing bytes".to_string());
        }
        let mut data = Vec::with_capacity(n_elems);
        for _ in 0..n_elems {
            data.push(read_finite_f32(body, &mut pos, "WACT")?);
        }
        Ok(Self {
            model_name,
            n_prompts,
            n_layers,
            hidden_dim,
            data,
        })
    }

    pub fn write_to_file(&self, path: &Path) -> Result<usize, String> {
        write_all_checked(path, &self.to_bytes())
    }

    pub fn read_from_file(path: &Path) -> Result<Self, String> {
        Self::from_bytes(&read_file_capped(path, MAX_WACT_FILE_BYTES)?)
    }
}

// =============================================================================
// 2. WHUB v1 (`.whub`): Frozen Multi-Slice Universal Concept Hub
// =============================================================================

#[derive(Debug, Clone)]
pub struct WhubSlice {
    /// Canonical relative network depth (e.g. `0.60`, `0.65`, `0.70`, `0.75`, `0.80`).
    pub depth_frac: f32,
    /// Row-major frozen consensus coordinates `[n_anchors, rank_k]`.
    pub consensus_z: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct WhubArchive {
    pub hub_id: String,
    pub anchors_crc32: u32,
    pub n_anchors: usize,
    pub rank_k: usize,
    pub ref_models: String,
    pub slices: Vec<WhubSlice>,
}

impl WhubArchive {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(
            64 + self.hub_id.len()
                + self.ref_models.len()
                + self.slices.len() * (4 + self.n_anchors * self.rank_k * 4),
        );
        buf.extend_from_slice(WHUB_MAGIC);
        buf.extend_from_slice(&WHUB_VERSION.to_le_bytes());
        push_str(&mut buf, &self.hub_id);
        buf.extend_from_slice(&self.anchors_crc32.to_le_bytes());
        buf.extend_from_slice(&(self.n_anchors as u32).to_le_bytes());
        buf.extend_from_slice(&(self.rank_k as u32).to_le_bytes());
        push_str(&mut buf, &self.ref_models);
        buf.extend_from_slice(&(self.slices.len() as u32).to_le_bytes());
        for sl in &self.slices {
            assert_eq!(sl.consensus_z.len(), self.n_anchors * self.rank_k);
            buf.extend_from_slice(&sl.depth_frac.to_le_bytes());
            for &v in &sl.consensus_z {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        let csum = crc32(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let body = verify_crc(bytes, WHUB_MAGIC, "WHUB")?;
        let mut pos = 4usize;
        let ver = read_u32(body, &mut pos, "WHUB")?;
        if ver != WHUB_VERSION {
            return Err(format!("Unsupported WHUB version {ver}"));
        }
        let hub_id = read_str(body, &mut pos, "WHUB")?;
        let anchors_crc32 = read_u32(body, &mut pos, "WHUB")?;
        let n_anchors = read_u32(body, &mut pos, "WHUB")? as usize;
        let rank_k = read_u32(body, &mut pos, "WHUB")? as usize;
        let ref_models = read_str(body, &mut pos, "WHUB")?;
        let n_slices = read_u32(body, &mut pos, "WHUB")? as usize;
        if n_anchors == 0 || n_anchors > MAX_N_ANCHORS {
            return Err(format!("WHUB invalid n_anchors {n_anchors}"));
        }
        if rank_k == 0 || rank_k > MAX_RANK_K {
            return Err(format!("WHUB invalid rank_k {rank_k}"));
        }
        if n_slices == 0 || n_slices > MAX_SLICES {
            return Err(format!("WHUB invalid n_slices {n_slices}"));
        }
        let elems = n_anchors
            .checked_mul(rank_k)
            .ok_or("WHUB dimension overflow")?;
        let slice_bytes = elems
            .checked_mul(4)
            .and_then(|b| b.checked_add(4))
            .ok_or("WHUB slice byte-size overflow")?;
        let total_bytes = n_slices
            .checked_mul(slice_bytes)
            .ok_or("WHUB payload byte-size overflow")?;
        ensure_remaining(body, pos, total_bytes, "WHUB")?;
        if body.len().saturating_sub(pos) != total_bytes {
            return Err("WHUB unexpected trailing bytes".to_string());
        }
        let mut slices = Vec::with_capacity(n_slices);
        for _ in 0..n_slices {
            let depth_frac = read_finite_f32(body, &mut pos, "WHUB")?;
            let mut consensus_z = Vec::with_capacity(elems);
            for _ in 0..elems {
                consensus_z.push(read_finite_f32(body, &mut pos, "WHUB")?);
            }
            slices.push(WhubSlice {
                depth_frac,
                consensus_z,
            });
        }
        Ok(Self {
            hub_id,
            anchors_crc32,
            n_anchors,
            rank_k,
            ref_models,
            slices,
        })
    }

    pub fn write_to_file(&self, path: &Path) -> Result<usize, String> {
        write_all_checked(path, &self.to_bytes())
    }

    pub fn read_from_file(path: &Path) -> Result<Self, String> {
        Self::from_bytes(&read_file_capped(path, MAX_ARCHIVE_FILE_BYTES)?)
    }
}

// =============================================================================
// 3. WMAP v1 (`.wmap`): Portable Model Map
// =============================================================================

#[derive(Debug, Clone)]
pub struct WmapSlice {
    pub depth_frac: f32,
    pub layer_idx: usize,
    pub rms: f32,
    pub cka_score: f32,
    pub heldout_top1_pct: f32,
    pub heldout_top5_pct: f32,
    pub mean: Vec<f32>,
    /// Row-major BF16 orthonormal encoder `E ∈ R^{hidden_dim x rank_k}` (`E^T E = I_k`).
    pub encoder_bf16: Vec<u16>,
}

impl WmapSlice {
    pub fn encoder_f64(&self, hidden_dim: usize, rank_k: usize) -> Vec<f64> {
        assert_eq!(self.encoder_bf16.len(), hidden_dim * rank_k);
        self.encoder_bf16
            .iter()
            .map(|&b| f64::from(bf16_to_f32(b)))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_f64_encoder(
        depth_frac: f32,
        layer_idx: usize,
        rms: f64,
        cka_score: f64,
        heldout_top1_pct: f64,
        heldout_top5_pct: f64,
        mean: &[f64],
        encoder_data: &[f64],
    ) -> Self {
        Self {
            depth_frac,
            layer_idx,
            rms: rms as f32,
            cka_score: cka_score as f32,
            heldout_top1_pct: heldout_top1_pct as f32,
            heldout_top5_pct: heldout_top5_pct as f32,
            mean: mean.iter().map(|&v| v as f32).collect(),
            encoder_bf16: encoder_data.iter().map(|&v| f32_to_bf16(v as f32)).collect(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WmapArchive {
    pub hub_id: String,
    pub anchors_crc32: u32,
    pub model_name: String,
    pub n_layers_model: usize,
    pub hidden_dim: usize,
    pub rank_k: usize,
    pub slices: Vec<WmapSlice>,
}

impl WmapArchive {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(
            64 + self.hub_id.len()
                + self.model_name.len()
                + self.slices.len() * (24 + self.hidden_dim * 4 + self.hidden_dim * self.rank_k * 2),
        );
        buf.extend_from_slice(WMAP_MAGIC);
        buf.extend_from_slice(&WMAP_VERSION.to_le_bytes());
        push_str(&mut buf, &self.hub_id);
        buf.extend_from_slice(&self.anchors_crc32.to_le_bytes());
        push_str(&mut buf, &self.model_name);
        buf.extend_from_slice(&(self.n_layers_model as u32).to_le_bytes());
        buf.extend_from_slice(&(self.hidden_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(self.rank_k as u32).to_le_bytes());
        buf.extend_from_slice(&(self.slices.len() as u32).to_le_bytes());
        for sl in &self.slices {
            assert_eq!(sl.mean.len(), self.hidden_dim);
            assert_eq!(sl.encoder_bf16.len(), self.hidden_dim * self.rank_k);
            buf.extend_from_slice(&sl.depth_frac.to_le_bytes());
            buf.extend_from_slice(&(sl.layer_idx as u32).to_le_bytes());
            buf.extend_from_slice(&sl.rms.to_le_bytes());
            buf.extend_from_slice(&sl.cka_score.to_le_bytes());
            buf.extend_from_slice(&sl.heldout_top1_pct.to_le_bytes());
            buf.extend_from_slice(&sl.heldout_top5_pct.to_le_bytes());
            for &m in &sl.mean {
                buf.extend_from_slice(&m.to_le_bytes());
            }
            for &b in &sl.encoder_bf16 {
                buf.extend_from_slice(&b.to_le_bytes());
            }
        }
        let csum = crc32(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let body = verify_crc(bytes, WMAP_MAGIC, "WMAP")?;
        let mut pos = 4usize;
        let ver = read_u32(body, &mut pos, "WMAP")?;
        if ver != WMAP_VERSION {
            return Err(format!("Unsupported WMAP version {ver}"));
        }
        let hub_id = read_str(body, &mut pos, "WMAP")?;
        let anchors_crc32 = read_u32(body, &mut pos, "WMAP")?;
        let model_name = read_str(body, &mut pos, "WMAP")?;
        let n_layers_model = read_u32(body, &mut pos, "WMAP")? as usize;
        let hidden_dim = read_u32(body, &mut pos, "WMAP")? as usize;
        let rank_k = read_u32(body, &mut pos, "WMAP")? as usize;
        let n_slices = read_u32(body, &mut pos, "WMAP")? as usize;
        if n_layers_model == 0 || n_layers_model > MAX_N_LAYERS {
            return Err(format!("WMAP invalid n_layers_model {n_layers_model}"));
        }
        if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
            return Err(format!("WMAP invalid hidden_dim {hidden_dim}"));
        }
        if rank_k == 0 || rank_k > MAX_RANK_K {
            return Err(format!("WMAP invalid rank_k {rank_k}"));
        }
        if n_slices == 0 || n_slices > MAX_SLICES {
            return Err(format!("WMAP invalid n_slices {n_slices}"));
        }
        let enc_len = hidden_dim
            .checked_mul(rank_k)
            .ok_or("WMAP encoder overflow")?;
        let mean_bytes = hidden_dim.checked_mul(4).ok_or("WMAP mean size overflow")?;
        let enc_bytes = enc_len.checked_mul(2).ok_or("WMAP encoder size overflow")?;
        let slice_bytes = 24usize
            .checked_add(mean_bytes)
            .and_then(|b| b.checked_add(enc_bytes))
            .ok_or("WMAP slice size overflow")?;
        let total_bytes = n_slices
            .checked_mul(slice_bytes)
            .ok_or("WMAP payload size overflow")?;
        ensure_remaining(body, pos, total_bytes, "WMAP")?;
        if body.len().saturating_sub(pos) != total_bytes {
            return Err("WMAP unexpected trailing bytes".to_string());
        }
        let mut slices = Vec::with_capacity(n_slices);
        for _ in 0..n_slices {
            let depth_frac = read_finite_f32(body, &mut pos, "WMAP")?;
            let layer_idx = read_u32(body, &mut pos, "WMAP")? as usize;
            if layer_idx >= n_layers_model {
                return Err(format!(
                    "WMAP layer_idx {layer_idx} out of bounds for n_layers_model {n_layers_model}"
                ));
            }
            let rms = read_finite_f32(body, &mut pos, "WMAP")?;
            if rms <= 0.0 {
                return Err(format!("WMAP invalid non-positive rms {rms}"));
            }
            let cka_score = read_finite_f32(body, &mut pos, "WMAP")?;
            let heldout_top1_pct = read_finite_f32(body, &mut pos, "WMAP")?;
            let heldout_top5_pct = read_finite_f32(body, &mut pos, "WMAP")?;
            let mut mean = Vec::with_capacity(hidden_dim);
            for _ in 0..hidden_dim {
                mean.push(read_finite_f32(body, &mut pos, "WMAP")?);
            }
            let mut encoder_bf16 = Vec::with_capacity(enc_len);
            for _ in 0..enc_len {
                encoder_bf16.push(read_finite_bf16(body, &mut pos, "WMAP")?);
            }
            slices.push(WmapSlice {
                depth_frac,
                layer_idx,
                rms,
                cka_score,
                heldout_top1_pct,
                heldout_top5_pct,
                mean,
                encoder_bf16,
            });
        }
        Ok(Self {
            hub_id,
            anchors_crc32,
            model_name,
            n_layers_model,
            hidden_dim,
            rank_k,
            slices,
        })
    }

    pub fn write_to_file(&self, path: &Path) -> Result<usize, String> {
        write_all_checked(path, &self.to_bytes())
    }

    pub fn read_from_file(path: &Path) -> Result<Self, String> {
        Self::from_bytes(&read_file_capped(path, MAX_ARCHIVE_FILE_BYTES)?)
    }
}

// =============================================================================
// 4. WSKL v1 (`.wskl`): Portable Cross-Model Skill (~47 KB!)
// =============================================================================

#[derive(Debug, Clone)]
pub struct WsklSlice {
    pub depth_frac: f32,
    pub rel_bias_strength: f32,
    /// Mean behavioral shift in Hub coordinates (`[rank_k]`).
    pub b_hub: Vec<f32>,
    /// Regularized state-dependent Ridge operator in Hub coordinates (`[rank_k * rank_k]`).
    pub w_hub: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct WsklArchive {
    pub hub_id: String,
    pub anchors_crc32: u32,
    pub skill_name: String,
    pub description: String,
    pub source_model: String,
    pub rank_k: usize,
    pub op_rank: usize,
    pub safe_alpha_min: f32,
    pub safe_alpha_max: f32,
    pub default_alpha: f32,
    pub slices: Vec<WsklSlice>,
}

impl WsklArchive {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(
            128 + self.hub_id.len()
                + self.skill_name.len()
                + self.description.len()
                + self.source_model.len()
                + self.slices.len() * (8 + (self.rank_k + self.rank_k * self.rank_k) * 4),
        );
        buf.extend_from_slice(WSKL_MAGIC);
        buf.extend_from_slice(&WSKL_VERSION.to_le_bytes());
        push_str(&mut buf, &self.hub_id);
        buf.extend_from_slice(&self.anchors_crc32.to_le_bytes());
        push_str(&mut buf, &self.skill_name);
        push_str(&mut buf, &self.description);
        push_str(&mut buf, &self.source_model);
        buf.extend_from_slice(&(self.rank_k as u32).to_le_bytes());
        buf.extend_from_slice(&(self.op_rank as u32).to_le_bytes());
        buf.extend_from_slice(&self.safe_alpha_min.to_le_bytes());
        buf.extend_from_slice(&self.safe_alpha_max.to_le_bytes());
        buf.extend_from_slice(&self.default_alpha.to_le_bytes());
        buf.extend_from_slice(&(self.slices.len() as u32).to_le_bytes());
        for sl in &self.slices {
            assert_eq!(sl.b_hub.len(), self.rank_k);
            assert_eq!(sl.w_hub.len(), self.rank_k * self.rank_k);
            buf.extend_from_slice(&sl.depth_frac.to_le_bytes());
            buf.extend_from_slice(&sl.rel_bias_strength.to_le_bytes());
            for &v in &sl.b_hub {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &sl.w_hub {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        let csum = crc32(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let body = verify_crc(bytes, WSKL_MAGIC, "WSKL")?;
        let mut pos = 4usize;
        let ver = read_u32(body, &mut pos, "WSKL")?;
        if ver != WSKL_VERSION {
            return Err(format!("Unsupported WSKL version {ver}"));
        }
        let hub_id = read_str(body, &mut pos, "WSKL")?;
        let anchors_crc32 = read_u32(body, &mut pos, "WSKL")?;
        let skill_name = read_str(body, &mut pos, "WSKL")?;
        let description = read_str(body, &mut pos, "WSKL")?;
        let source_model = read_str(body, &mut pos, "WSKL")?;
        let rank_k = read_u32(body, &mut pos, "WSKL")? as usize;
        let op_rank = read_u32(body, &mut pos, "WSKL")? as usize;
        let safe_alpha_min = read_finite_f32(body, &mut pos, "WSKL")?;
        let safe_alpha_max = read_finite_f32(body, &mut pos, "WSKL")?;
        let default_alpha = read_finite_f32(body, &mut pos, "WSKL")?;
        let n_slices = read_u32(body, &mut pos, "WSKL")? as usize;
        if rank_k == 0 || rank_k > MAX_RANK_K {
            return Err(format!("WSKL invalid rank_k {rank_k}"));
        }
        if op_rank == 0 || op_rank > rank_k {
            return Err(format!("WSKL invalid op_rank {op_rank} for rank_k {rank_k}"));
        }
        if n_slices == 0 || n_slices > MAX_SLICES {
            return Err(format!("WSKL invalid n_slices {n_slices}"));
        }
        if safe_alpha_min > safe_alpha_max {
            return Err("WSKL safe_alpha_min > safe_alpha_max".to_string());
        }
        let w_len = rank_k.checked_mul(rank_k).ok_or("WSKL rank overflow")?;
        let slice_floats = rank_k
            .checked_add(w_len)
            .ok_or("WSKL slice float overflow")?;
        let slice_bytes = slice_floats
            .checked_mul(4)
            .and_then(|b| b.checked_add(8))
            .ok_or("WSKL slice byte-size overflow")?;
        let total_bytes = n_slices
            .checked_mul(slice_bytes)
            .ok_or("WSKL payload byte-size overflow")?;
        ensure_remaining(body, pos, total_bytes, "WSKL")?;
        if body.len().saturating_sub(pos) != total_bytes {
            return Err("WSKL unexpected trailing bytes".to_string());
        }
        let mut slices = Vec::with_capacity(n_slices);
        for _ in 0..n_slices {
            let depth_frac = read_finite_f32(body, &mut pos, "WSKL")?;
            let rel_bias_strength = read_finite_f32(body, &mut pos, "WSKL")?;
            let mut b_hub = Vec::with_capacity(rank_k);
            for _ in 0..rank_k {
                b_hub.push(read_finite_f32(body, &mut pos, "WSKL")?);
            }
            let mut w_hub = Vec::with_capacity(w_len);
            for _ in 0..w_len {
                w_hub.push(read_finite_f32(body, &mut pos, "WSKL")?);
            }
            slices.push(WsklSlice {
                depth_frac,
                rel_bias_strength,
                b_hub,
                w_hub,
            });
        }
        Ok(Self {
            hub_id,
            anchors_crc32,
            skill_name,
            description,
            source_model,
            rank_k,
            op_rank,
            safe_alpha_min,
            safe_alpha_max,
            default_alpha,
            slices,
        })
    }

    pub fn write_to_file(&self, path: &Path) -> Result<usize, String> {
        write_all_checked(path, &self.to_bytes())
    }

    pub fn read_from_file(path: &Path) -> Result<Self, String> {
        Self::from_bytes(&read_file_capped(path, MAX_ARCHIVE_FILE_BYTES)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_four_formats_roundtrip_and_detect_bitflips() {
        let wact = WactArchive::new("demo", 2, 2, 4, vec![1.0; 16]);
        let mut b = wact.to_bytes();
        assert_eq!(WactArchive::from_bytes(&b).unwrap().hidden_dim, 4);
        b[12] ^= 0x01;
        assert!(WactArchive::from_bytes(&b).is_err());

        let hub = WhubArchive {
            hub_id: "rosetta-hub-v1".to_string(),
            anchors_crc32: 0x1234_5678,
            n_anchors: 4,
            rank_k: 2,
            ref_models: "A,B".to_string(),
            slices: vec![WhubSlice {
                depth_frac: 0.70,
                consensus_z: vec![0.25; 8],
            }],
        };
        let mut hb = hub.to_bytes();
        let hub2 = WhubArchive::from_bytes(&hb).unwrap();
        assert_eq!(hub2.hub_id, "rosetta-hub-v1");
        assert_eq!(hub2.slices.len(), 1);
        hb[10] ^= 0x80;
        assert!(WhubArchive::from_bytes(&hb).is_err());

        let map = WmapArchive {
            hub_id: "rosetta-hub-v1".to_string(),
            anchors_crc32: 0x1234_5678,
            model_name: "TinyLLM".to_string(),
            n_layers_model: 16,
            hidden_dim: 4,
            rank_k: 2,
            slices: vec![WmapSlice::from_f64_encoder(
                0.70,
                11,
                5.0,
                0.93,
                80.0,
                100.0,
                &[0.1, 0.2, 0.3, 0.4],
                &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            )],
        };
        let mut ab = map.to_bytes();
        assert_eq!(WmapArchive::from_bytes(&ab).unwrap().model_name, "TinyLLM");
        ab[15] ^= 0x04;
        assert!(WmapArchive::from_bytes(&ab).is_err());

        let skl = WsklArchive {
            hub_id: "rosetta-hub-v1".to_string(),
            anchors_crc32: 0x1234_5678,
            skill_name: "step_by_step".to_string(),
            description: "Structured reasoning".to_string(),
            source_model: "Teacher".to_string(),
            rank_k: 2,
            op_rank: 2,
            safe_alpha_min: 0.5,
            safe_alpha_max: 1.5,
            default_alpha: 1.0,
            slices: vec![WsklSlice {
                depth_frac: 0.70,
                rel_bias_strength: 0.25,
                b_hub: vec![0.5, -0.5],
                w_hub: vec![0.1, 0.2, -0.2, 0.1],
            }],
        };
        let mut cb = skl.to_bytes();
        assert_eq!(WsklArchive::from_bytes(&cb).unwrap().skill_name, "step_by_step");
        cb[18] ^= 0x02;
        assert!(WsklArchive::from_bytes(&cb).is_err());
    }

    #[test]
    fn rejects_oom_bombs_nan_inf_trailing_bytes_and_zero_dims() {
        // 1. Crafted ~60-byte WSKL claiming n_slices = 0xFFFFFFFF with VALID CRC-32!
        let mut bomb = Vec::new();
        bomb.extend_from_slice(WSKL_MAGIC);
        bomb.extend_from_slice(&WSKL_VERSION.to_le_bytes());
        push_str(&mut bomb, "h");
        bomb.extend_from_slice(&0u32.to_le_bytes());
        push_str(&mut bomb, "s");
        push_str(&mut bomb, "d");
        push_str(&mut bomb, "m");
        bomb.extend_from_slice(&48u32.to_le_bytes()); // rank_k
        bomb.extend_from_slice(&8u32.to_le_bytes()); // op_rank
        bomb.extend_from_slice(&0.4f32.to_le_bytes());
        bomb.extend_from_slice(&1.2f32.to_le_bytes());
        bomb.extend_from_slice(&0.8f32.to_le_bytes());
        bomb.extend_from_slice(&u32::MAX.to_le_bytes()); // n_slices = 0xFFFFFFFF!
        let csum = crc32(&bomb);
        bomb.extend_from_slice(&csum.to_le_bytes());
        assert!(WsklArchive::from_bytes(&bomb).is_err());

        // 2. Trailing garbage bytes with VALID CRC-32 rejected
        let wact = WactArchive::new("demo", 1, 1, 2, vec![1.0, 2.0]);
        let raw = wact.to_bytes();
        let mut with_trail = raw[..raw.len() - 4].to_vec();
        with_trail.push(0xAA);
        let csum2 = crc32(&with_trail);
        with_trail.extend_from_slice(&csum2.to_le_bytes());
        assert!(WactArchive::from_bytes(&with_trail).is_err());

        // 3. NaN float in WSKL rejected
        let nan_skl = WsklArchive {
            hub_id: "h".to_string(),
            anchors_crc32: 1,
            skill_name: "s".to_string(),
            description: "d".to_string(),
            source_model: "m".to_string(),
            rank_k: 2,
            op_rank: 1,
            safe_alpha_min: 0.4,
            safe_alpha_max: 1.2,
            default_alpha: 0.8,
            slices: vec![WsklSlice {
                depth_frac: 0.7,
                rel_bias_strength: 1.0,
                b_hub: vec![f32::NAN, 0.0],
                w_hub: vec![0.0; 4],
            }],
        };
        assert!(WsklArchive::from_bytes(&nan_skl.to_bytes()).is_err());

        // 4. Non-finite BF16 (0x7fc0 = qNaN) in WMAP encoder rejected
        let bad_map = WmapArchive {
            hub_id: "h".to_string(),
            anchors_crc32: 1,
            model_name: "m".to_string(),
            n_layers_model: 4,
            hidden_dim: 2,
            rank_k: 1,
            slices: vec![WmapSlice {
                depth_frac: 0.7,
                layer_idx: 2,
                rms: 1.0,
                cka_score: 0.9,
                heldout_top1_pct: 90.0,
                heldout_top5_pct: 100.0,
                mean: vec![0.0, 0.0],
                encoder_bf16: vec![0x7fc0, 0x3f80],
            }],
        };
        assert!(WmapArchive::from_bytes(&bad_map.to_bytes()).is_err());

        // 5. Out-of-bounds layer_idx in WMAP rejected
        let oob_map = WmapArchive {
            hub_id: "h".to_string(),
            anchors_crc32: 1,
            model_name: "m".to_string(),
            n_layers_model: 4,
            hidden_dim: 2,
            rank_k: 1,
            slices: vec![WmapSlice {
                depth_frac: 0.7,
                layer_idx: 4, // >= n_layers_model!
                rms: 1.0,
                cka_score: 0.9,
                heldout_top1_pct: 90.0,
                heldout_top5_pct: 100.0,
                mean: vec![0.0, 0.0],
                encoder_bf16: vec![0x3f80, 0x0000],
            }],
        };
        assert!(WmapArchive::from_bytes(&oob_map.to_bytes()).is_err());
    }
}
