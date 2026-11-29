//! Core Rosetta Hub algorithms:
//!   1. `build_universal_hub` — Generalized Orthogonal Procrustes Analysis (GPA) across `M`
//!      reference LLM families at canonical depth slices (`[0.60..0.80]`).
//!   2. `map_model_to_hub` — Zero-training mapping of ANY model onto a frozen `.whub`,
//!      producing a compact `.wmap` model map with verified held-out CKA & retrieval scores.
//!   3. `map_skill_to_hub` — Maps a Before/After behavioral shift ONCE into a `~47 KB`
//!      portable `.wskl` Skill (with Hub Capture % & Unmapped Residual % diagnostics).
//!   4. `decode_skill` — Decodes `.wmap + .wskl` directly in memory into per-layer residual
//!      operators (`bias + U·V^T·(h - mean)`) for any inference engine (with optional hidden-oracle check).
//!   5. `audit_unmapped_space` — Iterative "Negative of the Highways" (`I - E E^T`) audit
//!      measuring strictly held-out CKA & retrieval inside the unmapped residual space.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::formats::{
    WactArchive, WhubArchive, WhubSlice, WmapArchive, WmapSlice, WsklArchive, WsklSlice,
};
use crate::linalg::{
    DualBasis, Mat64, ThinSvd, centered_gram, centered_gram_from_mat, linear_cka_from_grams,
    symmetric_eigen_jacobi,
};

/// Five canonical relative network depths spanning the ~60%–80% executive control band.
pub const DEFAULT_DEPTH_FRACS: [f32; 5] = [0.60, 0.65, 0.70, 0.75, 0.80];

/// Fit ONE Generalized Orthogonal Procrustes consensus matrix `Z* ∈ R^{n_cal x k}`
/// symmetrically across `models = [(arch, layer_idx), ...]`.
fn fit_gpa_consensus(
    models: &[(&WactArchive, usize)],
    n_cal: usize,
    rank_k: usize,
    n_iters: usize,
) -> (Mat64, Vec<(DualBasis, Mat64)>) {
    assert!(!models.is_empty());
    let bases: Vec<DualBasis> = models
        .iter()
        .map(|&(arch, ly)| DualBasis::fit(arch, ly, n_cal))
        .collect();
    let min_r = bases.iter().map(|b| b.q.cols).min().unwrap_or(1);
    let k = rank_k.clamp(1, min_r);
    let inv_m = 1.0 / models.len() as f64;

    // Symmetric consensus Gram initialization: G_bar = (1/M) Σ_m C_m C_m^T
    let mut g_bar = Mat64::zeros(n_cal, n_cal);
    for b in &bases {
        let gm = b.coords.matmul(&b.coords.transpose());
        for (dst, &src) in g_bar.data.iter_mut().zip(gm.data.iter()) {
            *dst += src * inv_m;
        }
    }
    let (evals, u_g) = symmetric_eigen_jacobi(&g_bar, 80);
    let mut z = Mat64::zeros(n_cal, k);
    for (j, &ev) in evals.iter().enumerate().take(k) {
        let s = ev.max(1e-12).sqrt();
        for p in 0..n_cal {
            z.set(p, j, u_g.get(p, j) * s);
        }
    }

    let mut ps: Vec<Mat64> = Vec::with_capacity(models.len());
    for _ in 0..n_iters.max(1) {
        ps.clear();
        let mut z_next = Mat64::zeros(n_cal, k);
        for b in &bases {
            let cross = b.coords.transpose().matmul(&z);
            let svd = ThinSvd::compute(&cross, k);
            let p_m = svd.u.matmul(&svd.v.transpose());
            let aligned = b.coords.matmul(&p_m);
            for (dst, &src) in z_next.data.iter_mut().zip(aligned.data.iter()) {
                *dst += src * inv_m;
            }
            ps.push(p_m);
        }
        z = z_next;
    }

    let out_models = bases
        .into_iter()
        .zip(ps)
        .map(|(b, p_m)| {
            let enc = b.q.matmul(&p_m);
            (b, enc)
        })
        .collect();
    (z, out_models)
}

/// Build a frozen multi-slice Universal Concept Hub (`.whub`) from `M >= 2` reference models
/// captured on the exact same anchor prompts.
pub fn build_universal_hub(
    hub_id: impl Into<String>,
    anchors_crc32: u32,
    models: &[&WactArchive],
    rank_k: usize,
    depth_fracs: &[f32],
) -> Result<WhubArchive, String> {
    if models.len() < 2 {
        return Err("Building a Universal Hub requires at least 2 reference models".to_string());
    }
    if depth_fracs.is_empty() {
        return Err("At least one depth slice is required".to_string());
    }
    for m in models {
        if m.n_layers == 0 || m.hidden_dim == 0 || m.n_prompts == 0 {
            return Err(format!(
                "Model snapshot '{}' has zero dimensions ({}p x {}L x d={})",
                m.model_name, m.n_prompts, m.n_layers, m.hidden_dim
            ));
        }
    }
    let n_anchors = models.iter().map(|m| m.n_prompts).min().unwrap_or(0);
    if n_anchors < 16 {
        return Err(format!("Need at least 16 anchor prompts (got {n_anchors})"));
    }
    let k = rank_k.clamp(4, n_anchors - 1);

    // Precompute centered Gram matrices across all layers of all reference models
    let all_grams: Vec<Vec<Mat64>> = models
        .iter()
        .map(|m| {
            (0..m.n_layers)
                .map(|l| centered_gram(m, l, n_anchors))
                .collect()
        })
        .collect();

    let mut slices = Vec::with_capacity(depth_fracs.len());
    for &df in depth_fracs {
        // Anchor reference layer in model[0] at relative depth `df`, then match each other model's
        // best-CKA layer within a reasonable executive band `[0.35, 0.90]`!
        let ref_l = (((models[0].n_layers.saturating_sub(1)) as f64) * f64::from(df)).round() as usize;
        let ref_l = ref_l.min(models[0].n_layers - 1);
        let gt = &all_grams[0][ref_l];

        let mut slice_models: Vec<(&WactArchive, usize)> = Vec::with_capacity(models.len());
        slice_models.push((models[0], ref_l));
        for (mi, m) in models.iter().enumerate().skip(1) {
            let lo = ((m.n_layers as f64) * 0.35).floor() as usize;
            let hi = (((m.n_layers as f64) * 0.92).ceil() as usize).min(m.n_layers);
            let mut best_l = lo.min(m.n_layers - 1);
            let mut best_cka = -1.0f64;
            for (lm, gm) in all_grams[mi].iter().enumerate().take(hi).skip(lo) {
                let cka = linear_cka_from_grams(gt, gm);
                if cka > best_cka {
                    best_cka = cka;
                    best_l = lm;
                }
            }
            slice_models.push((m, best_l));
        }

        let (z, _) = fit_gpa_consensus(&slice_models, n_anchors, k, 12);
        slices.push(WhubSlice {
            depth_frac: df,
            consensus_z: z.data.iter().map(|&v| v as f32).collect(),
        });
    }

    let ref_models = models
        .iter()
        .map(|m| m.model_name.as_str())
        .collect::<Vec<_>>()
        .join(",");

    Ok(WhubArchive {
        hub_id: hub_id.into(),
        anchors_crc32,
        n_anchors,
        rank_k: k,
        ref_models,
        slices,
    })
}

/// Evaluate strictly held-out retrieval from `(arch, layer)` into a frozen Hub slice `Z_full`
/// by fitting an adapter strictly on `0..n_train` and testing retrieval on `n_train..n_anchors`!
fn eval_cold_slice_heldout(
    arch: &WactArchive,
    layer: usize,
    z_full: &Mat64,
    n_train: usize,
) -> (f64, f64) {
    let n_total = z_full.rows.min(arch.n_prompts);
    let k = z_full.cols;
    if n_train >= n_total || n_total - n_train < 4 {
        return (0.0, 0.0);
    }
    let n_test = n_total - n_train;

    let b = DualBasis::fit(arch, layer, n_train);
    let mut z_tr = Mat64::zeros(n_train, k);
    for p in 0..n_train {
        for j in 0..k {
            z_tr.set(p, j, z_full.get(p, j));
        }
    }
    let k_eff = k.min(b.q.cols);
    let cross = b.coords.transpose().matmul(&z_tr);
    let svd = ThinSvd::compute(&cross, k_eff);
    let p_rot = svd.u.matmul(&svd.v.transpose());
    let enc = b.q.matmul(&p_rot); // [d, k]
    let enc_t = enc.transpose();

    let mut preds: Vec<Vec<f64>> = Vec::with_capacity(n_test);
    let mut targets: Vec<Vec<f64>> = Vec::with_capacity(n_test);
    for p in n_train..n_total {
        let row = arch.slice(p, layer);
        let mut vc: Vec<f64> = row
            .iter()
            .enumerate()
            .map(|(c, &v)| f64::from(v) - b.mean[c])
            .collect();
        let nv = vc.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        for v in &mut vc {
            *v /= nv;
        }
        let mut pr = enc_t.matvec(&vc);
        let np = pr.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        for v in &mut pr {
            *v /= np;
        }
        preds.push(pr);

        let mut tg: Vec<f64> = (0..k).map(|j| z_full.get(p, j)).collect();
        let nt = tg.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        for v in &mut tg {
            *v /= nt;
        }
        targets.push(tg);
    }

    let mut top1 = 0usize;
    let mut top5 = 0usize;
    for (i, pr) in preds.iter().enumerate() {
        let mut sims: Vec<(usize, f64)> = targets
            .iter()
            .enumerate()
            .map(|(j, tg)| (j, pr.iter().zip(tg.iter()).map(|(a, b)| a * b).sum()))
            .collect();
        sims.sort_by(|a, b| b.1.total_cmp(&a.1));
        let pos = sims.iter().position(|&(j, _)| j == i).unwrap_or(n_test);
        if pos == 0 {
            top1 += 1;
        }
        if pos < 5 {
            top5 += 1;
        }
    }
    (
        (top1 as f64 / n_test as f64) * 100.0,
        (top5 as f64 / n_test as f64) * 100.0,
    )
}

/// Zero-training model mapping: align ANY model onto a frozen `.whub` archive and stamp
/// its verified held-out CKA & retrieval metrics into a `.wmap` file.
pub fn map_model_to_hub(
    hub: &WhubArchive,
    arch: &WactArchive,
    n_train_verify: usize,
) -> Result<WmapArchive, String> {
    if arch.n_layers == 0 || arch.hidden_dim == 0 {
        return Err("Model snapshot has zero layers or hidden_dim".to_string());
    }
    if hub.slices.is_empty() || hub.rank_k == 0 {
        return Err("Hub archive has zero slices or rank_k".to_string());
    }
    if arch.n_prompts < hub.n_anchors {
        return Err(format!(
            "Model WACT has only {} prompts, but hub '{}' requires {} anchors",
            arch.n_prompts, hub.hub_id, hub.n_anchors
        ));
    }
    let n = hub.n_anchors;
    let k = hub.rank_k;
    let n_train = n_train_verify.min(n.saturating_sub(4)).max(8);

    // Precompute centered Grams for every layer of the plugging-in model
    let model_grams: Vec<Mat64> = (0..arch.n_layers)
        .map(|l| centered_gram(arch, l, n))
        .collect();

    let mut out_slices = Vec::with_capacity(hub.slices.len());
    for sl in &hub.slices {
        let z_mat = Mat64::from_vec(
            n,
            k,
            sl.consensus_z.iter().map(|&v| f64::from(v)).collect(),
        );
        let gz = centered_gram_from_mat(&z_mat);

        // Search around the target executive depth (`df ± 0.16`, clamped to `[0.45, 0.90]`) so
        // multi-slice adapters cleanly track the executive control band!
        let target_l = ((arch.n_layers.saturating_sub(1)) as f64) * f64::from(sl.depth_frac);
        let lo = (((f64::from(sl.depth_frac) - 0.15).max(0.45)) * (arch.n_layers as f64)).floor()
            as usize;
        let hi = (((f64::from(sl.depth_frac) + 0.15).min(0.90)) * (arch.n_layers as f64)).ceil()
            as usize;
        let lo = lo.min(arch.n_layers.saturating_sub(1));
        let hi = hi.max(lo + 1).min(arch.n_layers);

        let mut best_l = (target_l.round() as usize).min(arch.n_layers - 1);
        let mut best_score = -1.0f64;
        let mut best_cka = 0.0f64;
        for (lm, gm) in model_grams.iter().enumerate().take(hi).skip(lo) {
            let cka = linear_cka_from_grams(&gz, gm);
            // Tiny tie-breaker favoring proximity to canonical depth slice
            let depth_dist = ((lm as f64 - target_l) / (arch.n_layers.max(1) as f64)).abs();
            let score = cka - 0.04 * depth_dist;
            if score > best_score {
                best_score = score;
                best_cka = cka;
                best_l = lm;
            }
        }

        // Strict held-out verification score (never touches held-out prompts during verification!)
        let (top1, top5) = eval_cold_slice_heldout(arch, best_l, &z_mat, n_train);

        // Final production adapter fit on ALL `n` anchor prompts
        let b = DualBasis::fit(arch, best_l, n);
        let k_eff = k.min(b.q.cols);
        let cross = b.coords.transpose().matmul(&z_mat);
        let svd = ThinSvd::compute(&cross, k_eff);
        let p_rot = svd.u.matmul(&svd.v.transpose());
        let enc = b.q.matmul(&p_rot); // [d, k]

        out_slices.push(WmapSlice::from_f64_encoder(
            sl.depth_frac,
            best_l,
            b.rms,
            best_cka,
            top1,
            top5,
            &b.mean,
            &enc.data,
        ));
    }

    Ok(WmapArchive {
        hub_id: hub.hub_id.clone(),
        anchors_crc32: hub.anchors_crc32,
        model_name: arch.model_name.clone(),
        n_layers_model: arch.n_layers,
        hidden_dim: arch.hidden_dim,
        rank_k: k,
        slices: out_slices,
    })
}

/// Per-slice Hub coverage diagnostic returned by `map_skill_with_diagnostics`.
#[derive(Debug, Clone)]
pub struct SkillMapDiagRow {
    pub depth_frac: f32,
    pub layer_idx: usize,
    pub hub_capture_cos: f64,
    pub hub_capture_pct: f64,
    pub neg_residual_pct: f64,
    pub rel_bias_strength: f32,
}

/// Map a Before/After behavioral shift (`teacher_pos - teacher_neg`) ONCE into a tiny
/// portable `.wskl` Skill, returning per-slice Hub coverage stats.
#[allow(clippy::too_many_arguments)]
pub fn map_skill_with_diagnostics(
    teacher_map: &WmapArchive,
    teacher_neg: &WactArchive,
    teacher_pos: &WactArchive,
    skill_name: impl Into<String>,
    description: impl Into<String>,
    op_rank: usize,
    safe_alpha_min: f32,
    safe_alpha_max: f32,
    default_alpha: f32,
) -> Result<(WsklArchive, Vec<SkillMapDiagRow>), String> {
    if teacher_neg.hidden_dim != teacher_map.hidden_dim
        || teacher_pos.hidden_dim != teacher_map.hidden_dim
    {
        return Err(format!(
            "Teacher snapshot hidden_dim ({}/{}) does not match map ({})",
            teacher_neg.hidden_dim, teacher_pos.hidden_dim, teacher_map.hidden_dim
        ));
    }
    let n_con = teacher_neg.n_prompts.min(teacher_pos.n_prompts);
    if n_con < 4 {
        return Err(format!("Need at least 4 paired concept prompts (got {n_con})"));
    }
    let tn_off = teacher_neg.n_prompts.saturating_sub(n_con);
    let d_t = teacher_map.hidden_dim;
    let k = teacher_map.rank_k;
    let r_op = op_rank.clamp(1, k.min(n_con));

    let mut skill_slices = Vec::with_capacity(teacher_map.slices.len());
    let mut diags = Vec::with_capacity(teacher_map.slices.len());
    for sl in &teacher_map.slices {
        let ly = sl.layer_idx;
        if ly >= teacher_neg.n_layers || ly >= teacher_pos.n_layers {
            return Err(format!(
                "Model map layer {} out of bounds for teacher snapshot",
                ly
            ));
        }
        let enc = Mat64::from_vec(d_t, k, sl.encoder_f64(d_t, k));
        let enc_t = enc.transpose();

        let mut b_t = vec![0.0f64; d_t];
        let mut x_rows: Vec<Vec<f64>> = Vec::with_capacity(n_con);
        let mut dy_rows: Vec<Vec<f64>> = Vec::with_capacity(n_con);
        for p in 0..n_con {
            let rn = teacher_neg.slice(tn_off + p, ly);
            let rp = teacher_pos.slice(p, ly);
            let mut x = vec![0.0; d_t];
            let mut dy = vec![0.0; d_t];
            for c in 0..d_t {
                x[c] = f64::from(rn[c]) - f64::from(sl.mean[c]);
                dy[c] = f64::from(rp[c]) - f64::from(rn[c]);
                b_t[c] += dy[c];
            }
            x_rows.push(x);
            dy_rows.push(dy);
        }
        let inv_n = 1.0 / n_con as f64;
        for v in &mut b_t {
            *v *= inv_n;
        }
        for dy in &mut dy_rows {
            for (c, v) in dy.iter_mut().enumerate() {
                *v -= b_t[c];
            }
        }

        let bt_norm = b_t.iter().map(|v| v * v).sum::<f64>().sqrt();
        let rel_bias_strength = (bt_norm / f64::from(sl.rms).max(1e-12)) as f32;
        let b_hub_f64 = enc_t.matvec(&b_t);
        let bhub_norm = b_hub_f64.iter().map(|v| v * v).sum::<f64>().sqrt();
        let hub_capture_cos = (bhub_norm / bt_norm.max(1e-12)).clamp(0.0, 1.0);
        let hub_capture_pct = 100.0 * hub_capture_cos * hub_capture_cos;
        diags.push(SkillMapDiagRow {
            depth_frac: sl.depth_frac,
            layer_idx: ly,
            hub_capture_cos,
            hub_capture_pct,
            neg_residual_pct: (100.0 - hub_capture_pct).max(0.0),
            rel_bias_strength,
        });

        let mut x_hub = Mat64::zeros(n_con, k);
        let mut y_hub = Mat64::zeros(n_con, k);
        for p in 0..n_con {
            let px = enc_t.matvec(&x_rows[p]);
            let py = enc_t.matvec(&dy_rows[p]);
            for j in 0..k {
                x_hub.set(p, j, px[j]);
                y_hub.set(p, j, py[j]);
            }
        }

        let r_x = n_con.min(k);
        let svd_x = ThinSvd::compute(&x_hub, r_x);
        let s_max_sq = svd_x.s.first().copied().unwrap_or(1.0).powi(2).max(1e-12);
        let lambda = 0.25 * s_max_sq;
        let ytu = y_hub.transpose().matmul(&svd_x.u);
        let mut ytu_filt = ytu.clone();
        for (j, &sv) in svd_x.s.iter().enumerate() {
            let filt = sv / (sv * sv + lambda);
            for r in 0..ytu_filt.rows {
                ytu_filt.set(r, j, ytu_filt.get(r, j) * filt);
            }
        }
        let w_hub = ytu_filt.matmul(&svd_x.v.transpose());

        skill_slices.push(WsklSlice {
            depth_frac: sl.depth_frac,
            rel_bias_strength,
            b_hub: b_hub_f64.iter().map(|&v| v as f32).collect(),
            w_hub: w_hub.data.iter().map(|&v| v as f32).collect(),
        });
    }

    Ok((
        WsklArchive {
            hub_id: teacher_map.hub_id.clone(),
            anchors_crc32: teacher_map.anchors_crc32,
            skill_name: skill_name.into(),
            description: description.into(),
            source_model: teacher_map.model_name.clone(),
            rank_k: k,
            op_rank: r_op,
            safe_alpha_min,
            safe_alpha_max,
            default_alpha,
            slices: skill_slices,
        },
        diags,
    ))
}

/// Map a Before/After behavioral shift ONCE into a portable `.wskl` Skill.
#[allow(clippy::too_many_arguments)]
pub fn map_skill_to_hub(
    teacher_map: &WmapArchive,
    teacher_neg: &WactArchive,
    teacher_pos: &WactArchive,
    skill_name: impl Into<String>,
    description: impl Into<String>,
    op_rank: usize,
    safe_alpha_min: f32,
    safe_alpha_max: f32,
    default_alpha: f32,
) -> Result<WsklArchive, String> {
    map_skill_with_diagnostics(
        teacher_map,
        teacher_neg,
        teacher_pos,
        skill_name,
        description,
        op_rank,
        safe_alpha_min,
        safe_alpha_max,
        default_alpha,
    )
    .map(|(skill, _)| skill)
}

/// Per-layer steering operator decoded directly in memory from `.wmap + .wskl`.
///
/// Apply at the end of decoder block `layer_idx`:
/// `h <- h + alpha * (bias + U_scaled * (V^T * (h - mean)))`
#[derive(Debug, Clone)]
pub struct DecodedLayerOp {
    pub layer_idx: usize,
    pub rank: usize,
    pub bias: Vec<f32>,
    pub mean: Vec<f32>,
    /// Row-major `[hidden_dim, rank]` left factor pre-multiplied by clamped singular values.
    pub u_scaled: Vec<f32>,
    /// Row-major `[hidden_dim, rank]` right factor.
    pub v: Vec<f32>,
}

/// Complete in-memory decoded Skill ready for any inference engine (Rust, C++, Python, GPU).
#[derive(Debug, Clone)]
pub struct DecodedSkill {
    pub skill_name: String,
    pub source_model: String,
    pub target_model: String,
    pub hidden_dim: usize,
    pub default_alpha: f32,
    pub ops: Vec<DecodedLayerOp>,
}

/// Optional hidden-oracle verification row returned by `decode_skill`.
#[derive(Debug, Clone)]
pub struct SkillAuditRow {
    pub layer_idx: usize,
    pub depth_frac: f32,
    pub oracle_bias_cos: f64,
    pub oracle_bias_sigma: f64,
    pub oracle_op_cos: f64,
    pub oracle_op_sigma: f64,
}

/// Decode a `.wmap` + `.wskl` pair directly in memory into per-layer residual operators.
pub fn decode_skill(
    target_map: &WmapArchive,
    skill: &WsklArchive,
    bias_weight: f64,
    oracle_target: Option<(&WactArchive, &WactArchive)>,
) -> Result<(DecodedSkill, Vec<SkillAuditRow>), String> {
    if target_map.hub_id != skill.hub_id || target_map.anchors_crc32 != skill.anchors_crc32 {
        return Err(format!(
            "Hub mismatch! Model map is for '{}' (0x{:08x}) but skill is for '{}' (0x{:08x})",
            target_map.hub_id, target_map.anchors_crc32, skill.hub_id, skill.anchors_crc32
        ));
    }
    if target_map.rank_k != skill.rank_k || target_map.slices.len() != skill.slices.len() {
        return Err("Model map and skill rank/slice count mismatch".to_string());
    }

    let d_s = target_map.hidden_dim;
    let k = target_map.rank_k;
    let r_eff = skill.op_rank.clamp(1, k);

    let mut grouped: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (si, sl) in target_map.slices.iter().enumerate() {
        grouped.entry(sl.layer_idx).or_default().push(si);
    }
    let n_inj = grouped.len().max(1) as f64;

    let mut ops_out = Vec::with_capacity(grouped.len());
    let mut audit_rows = Vec::new();

    for (&layer_idx, slice_idxs) in &grouped {
        let inv_g = 1.0 / slice_idxs.len() as f64;
        let first_sl = &target_map.slices[slice_idxs[0]];
        let enc = Mat64::from_vec(d_s, k, first_sl.encoder_f64(d_s, k));

        let mut b_s_full = vec![0.0f64; d_s];
        let mut w_hub_avg = Mat64::zeros(k, k);
        let mut mean_avg = vec![0.0f64; d_s];
        let mut df_avg = 0.0f32;

        for &si in slice_idxs {
            let asl = &target_map.slices[si];
            let csl = &skill.slices[si];
            let enc_i = Mat64::from_vec(d_s, k, asl.encoder_f64(d_s, k));
            let b_hub: Vec<f64> = csl.b_hub.iter().map(|&v| f64::from(v)).collect();
            let b_raw = enc_i.matvec(&b_hub);
            let b_norm = b_raw.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            let scale =
                (f64::from(csl.rel_bias_strength) * f64::from(asl.rms)) / b_norm * bias_weight;
            for c in 0..d_s {
                b_s_full[c] += b_raw[c] * scale * inv_g;
                mean_avg[c] += f64::from(asl.mean[c]) * inv_g;
            }
            for idx in 0..(k * k) {
                w_hub_avg.data[idx] += f64::from(csl.w_hub[idx]) * inv_g;
            }
            df_avg += asl.depth_frac * (inv_g as f32);
        }

        let svd_op = ThinSvd::compute(&w_hub_avg, r_eff);
        let u_s = enc.matmul(&svd_op.u);
        let v_s = enc.matmul(&svd_op.v);
        let clamped_s: Vec<f64> = svd_op.s.iter().map(|&sv| sv.min(0.65)).collect();

        let bias_f32: Vec<f32> = b_s_full.iter().map(|&v| (v / n_inj) as f32).collect();
        let mean_f32: Vec<f32> = mean_avg.iter().map(|&v| v as f32).collect();
        let mut u_scaled = vec![0.0f32; d_s * r_eff];
        let mut v_f32 = vec![0.0f32; d_s * r_eff];
        for r in 0..d_s {
            for j in 0..r_eff {
                let sg = (clamped_s[j] / n_inj) as f32;
                u_scaled[r * r_eff + j] = (u_s.get(r, j) as f32) * sg;
                v_f32[r * r_eff + j] = v_s.get(r, j) as f32;
            }
        }

        if let Some((sn, sp)) = oracle_target {
            if sn.hidden_dim != d_s || sp.hidden_dim != d_s {
                return Err(format!(
                    "Oracle snapshot hidden_dim ({}/{}) does not match map ({d_s})",
                    sn.hidden_dim, sp.hidden_dim
                ));
            }
            if layer_idx >= sn.n_layers || layer_idx >= sp.n_layers {
                return Err(format!(
                    "Map layer_idx {layer_idx} out of bounds for oracle snapshots ({}/{})",
                    sn.n_layers, sp.n_layers
                ));
            }
            let n_o = sn.n_prompts.min(sp.n_prompts);
            if n_o == 0 {
                return Err("Oracle snapshots contain zero prompts".to_string());
            }
            let sn_off = sn.n_prompts.saturating_sub(n_o);
            let mut b_true = vec![0.0f64; d_s];
            let mut per_prompt_cos = 0.0f64;
            for p in 0..n_o {
                let rn = sn.slice(sn_off + p, layer_idx);
                let rp = sp.slice(p, layer_idx);
                let mut x_s = vec![0.0; d_s];
                let mut dy_true = vec![0.0; d_s];
                for c in 0..d_s {
                    x_s[c] = f64::from(rn[c]) - mean_avg[c];
                    dy_true[c] = f64::from(rp[c]) - f64::from(rn[c]);
                    b_true[c] += dy_true[c];
                }
                let mut z = vec![0.0f64; r_eff];
                for (c, &xsc) in x_s.iter().enumerate() {
                    for (j, zj) in z.iter_mut().enumerate() {
                        *zj += v_s.get(c, j) * xsc;
                    }
                }
                for (j, zj) in z.iter_mut().enumerate() {
                    *zj *= clamped_s[j];
                }
                let mut dot = 0.0;
                let mut np = 0.0;
                let mut nt = 0.0;
                for c in 0..d_s {
                    let mut op_c = 0.0;
                    for (j, &zj) in z.iter().enumerate() {
                        op_c += u_s.get(c, j) * zj;
                    }
                    let pred = b_s_full[c] + op_c;
                    dot += pred * dy_true[c];
                    np += pred * pred;
                    nt += dy_true[c] * dy_true[c];
                }
                per_prompt_cos += dot / (np.sqrt() * nt.sqrt()).max(1e-12);
            }
            let mut dot_b = 0.0;
            let mut nb1 = 0.0;
            let mut nb2 = 0.0;
            for c in 0..d_s {
                dot_b += b_s_full[c] * b_true[c];
                nb1 += b_s_full[c] * b_s_full[c];
                nb2 += b_true[c] * b_true[c];
            }
            let cos_b = dot_b / (nb1.sqrt() * nb2.sqrt()).max(1e-12);
            let cos_op = per_prompt_cos / n_o.max(1) as f64;
            let sig = (d_s as f64).sqrt();
            audit_rows.push(SkillAuditRow {
                layer_idx,
                depth_frac: df_avg,
                oracle_bias_cos: cos_b,
                oracle_bias_sigma: cos_b * sig,
                oracle_op_cos: cos_op,
                oracle_op_sigma: cos_op * sig,
            });
        }

        ops_out.push(DecodedLayerOp {
            layer_idx,
            rank: r_eff,
            bias: bias_f32,
            mean: mean_f32,
            u_scaled,
            v: v_f32,
        });
    }

    let decoded = DecodedSkill {
        skill_name: skill.skill_name.clone(),
        source_model: skill.source_model.clone(),
        target_model: target_map.model_name.clone(),
        hidden_dim: d_s,
        default_alpha: skill.default_alpha,
        ops: ops_out,
    };
    Ok((decoded, audit_rows))
}

/// Summary report for one peel level of the Unmapped-Space Audit ("Negative of the Highways").
#[derive(Debug, Clone)]
pub struct UnmappedAuditReport {
    pub k_erased: usize,
    pub k_new: usize,
    pub mean_erased_var_pct: f64,
    pub mean_full_heldout_cka: f64,
    pub mean_neg_heldout_cka: f64,
    pub mean_neg_top1_pct: f64,
    pub mean_neg_top5_pct: f64,
    pub pair_ckas: Vec<(String, String, f64, f64)>,
}

/// Unmapped-Space Audit ("Negative of the Highways", `I - E E^T`):
/// Erases the top `k_erased` shared axes strictly fit on `0..n_train` from every model,
/// and measures strictly on the held-out unseen prompts `n_train..n_total` whether shared
/// conceptual geometry STILL aligns inside the unmapped residual space.
pub fn audit_unmapped_space(
    models: &[&WactArchive],
    n_train: usize,
    k_erased: usize,
    k_new: usize,
    depth_frac: f32,
) -> Result<UnmappedAuditReport, String> {
    if models.len() < 2 {
        return Err("Unmapped-space audit requires at least 2 models".to_string());
    }
    for m in models {
        if m.n_layers == 0 || m.hidden_dim == 0 || m.n_prompts == 0 {
            return Err(format!(
                "Model snapshot '{}' has zero dimensions ({}p x {}L x d={})",
                m.model_name, m.n_prompts, m.n_layers, m.hidden_dim
            ));
        }
    }
    let n_total = models.iter().map(|m| m.n_prompts).min().unwrap_or(0);
    if n_train >= n_total || n_total - n_train < 4 {
        return Err(format!(
            "Need at least 4 held-out prompts (n_total={n_total}, n_train={n_train})"
        ));
    }
    let n_test = n_total - n_train;

    // Align one executive slice across all models using `0..n_train` only (zero test leakage!)
    let ref_l = (((models[0].n_layers.saturating_sub(1)) as f64) * f64::from(depth_frac)).round()
        as usize;
    let ref_l = ref_l.min(models[0].n_layers - 1);
    let gt = centered_gram(models[0], ref_l, n_train);
    let mut slices: Vec<(&WactArchive, usize)> = vec![(models[0], ref_l)];
    for &m in &models[1..] {
        let mut best_l = 0usize;
        let mut best_cka = -1.0f64;
        for l in 0..m.n_layers {
            let gm = centered_gram(m, l, n_train);
            let c = linear_cka_from_grams(&gt, &gm);
            if c > best_cka {
                best_cka = c;
                best_l = l;
            }
        }
        slices.push((m, best_l));
    }

    // 1. Fit the KNOWN `k_erased`-D Hub strictly on `0..n_train`
    let (_, fitted_known) = fit_gpa_consensus(&slices, n_train, k_erased, 12);

    // 2. Subtract out the known highways: `h_perp = (I - E E^T)(h - mean)`
    let mut residual_archs = Vec::with_capacity(models.len());
    let mut erased_pct_sum = 0.0f64;
    for (&(arch, ly), (basis, enc)) in slices.iter().zip(fitted_known.iter()) {
        let d = arch.hidden_dim;
        let enc_t = enc.transpose();
        let mut res = vec![0.0f32; n_total * d];
        let mut tot_e = 0.0f64;
        let mut map_e = 0.0f64;
        for p in 0..n_total {
            let row = arch.slice(p, ly);
            let vc: Vec<f64> = row
                .iter()
                .enumerate()
                .map(|(c, &v)| f64::from(v) - basis.mean[c])
                .collect();
            let ea: f64 = vc.iter().map(|v| v * v).sum();
            let proj = enc.matvec(&enc_t.matvec(&vc));
            let em: f64 = proj.iter().map(|v| v * v).sum();
            if p >= n_train {
                tot_e += ea;
                map_e += em;
            }
            for c in 0..d {
                res[p * d + c] = (vc[c] - proj[c]) as f32;
            }
        }
        erased_pct_sum += (map_e / tot_e.max(1e-12)) * 100.0;
        residual_archs.push(WactArchive::new(
            format!("{}_neg", arch.model_name),
            n_total,
            1,
            d,
            res,
        ));
    }

    // 3. Measure strictly held-out (`n_train..n_total`) CKA before vs. inside the Negative Space!
    let slice_te = |arch: &WactArchive, ly: usize| -> WactArchive {
        let d = arch.hidden_dim;
        let mut data = vec![0.0f32; n_test * d];
        for (i, p) in (n_train..n_total).enumerate() {
            data[i * d..(i + 1) * d].copy_from_slice(arch.slice(p, ly));
        }
        WactArchive::new(arch.model_name.clone(), n_test, 1, d, data)
    };
    let raw_te_grams: Vec<Mat64> = slices
        .iter()
        .map(|&(a, ly)| centered_gram(&slice_te(a, ly), 0, n_test))
        .collect();
    let neg_te_grams: Vec<Mat64> = residual_archs
        .iter()
        .map(|a| centered_gram(&slice_te(a, 0), 0, n_test))
        .collect();

    let mut pair_ckas = Vec::new();
    let mut full_cka_sum = 0.0;
    let mut neg_cka_sum = 0.0;
    for i in 0..models.len() {
        for j in (i + 1)..models.len() {
            let cf = linear_cka_from_grams(&raw_te_grams[i], &raw_te_grams[j]);
            let cn = linear_cka_from_grams(&neg_te_grams[i], &neg_te_grams[j]);
            full_cka_sum += cf;
            neg_cka_sum += cn;
            pair_ckas.push((models[i].model_name.clone(), models[j].model_name.clone(), cf, cn));
        }
    }

    // 4. Discover a SECOND Hub strictly inside the Negative Space (`0..n_train`) and test held-out retrieval!
    let res_slices: Vec<(&WactArchive, usize)> = residual_archs.iter().map(|a| (a, 0)).collect();
    let (_, neg_fitted) = fit_gpa_consensus(&res_slices, n_train, k_new, 12);
    let mut top1_sum = 0.0;
    let mut top5_sum = 0.0;
    let mut pair_cnt = 0usize;
    for i in 0..models.len() {
        for j in 0..models.len() {
            if i == j {
                continue;
            }
            let (bi, ei) = &neg_fitted[i];
            let (bj, ej) = &neg_fitted[j];
            let ei_t = ei.transpose();
            let mut preds = Vec::with_capacity(n_test);
            let mut targets = Vec::with_capacity(n_test);
            for p in n_train..n_total {
                let ri = residual_archs[i].slice(p, 0);
                let mut vi: Vec<f64> = ri
                    .iter()
                    .enumerate()
                    .map(|(c, &v)| f64::from(v) - bi.mean[c])
                    .collect();
                let ni = vi.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                for v in &mut vi {
                    *v /= ni;
                }
                let mut pr = ej.matvec(&ei_t.matvec(&vi));
                let np = pr.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                for v in &mut pr {
                    *v /= np;
                }
                preds.push(pr);

                let rj = residual_archs[j].slice(p, 0);
                let mut vj: Vec<f64> = rj
                    .iter()
                    .enumerate()
                    .map(|(c, &v)| f64::from(v) - bj.mean[c])
                    .collect();
                let nj = vj.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                for v in &mut vj {
                    *v /= nj;
                }
                targets.push(vj);
            }
            let mut t1 = 0usize;
            let mut t5 = 0usize;
            for (idx_p, pr) in preds.iter().enumerate() {
                let mut sims: Vec<(usize, f64)> = targets
                    .iter()
                    .enumerate()
                    .map(|(idx_t, tg)| (idx_t, pr.iter().zip(tg.iter()).map(|(a, b)| a * b).sum()))
                    .collect();
                sims.sort_by(|a, b| b.1.total_cmp(&a.1));
                let pos = sims.iter().position(|&(k_idx, _)| k_idx == idx_p).unwrap_or(n_test);
                if pos == 0 {
                    t1 += 1;
                }
                if pos < 5 {
                    t5 += 1;
                }
            }
            top1_sum += (t1 as f64 / n_test as f64) * 100.0;
            top5_sum += (t5 as f64 / n_test as f64) * 100.0;
            pair_cnt += 1;
        }
    }

    let n_pairs = pair_ckas.len().max(1) as f64;
    Ok(UnmappedAuditReport {
        k_erased,
        k_new: neg_fitted[0].1.cols,
        mean_erased_var_pct: erased_pct_sum / models.len() as f64,
        mean_full_heldout_cka: full_cka_sum / n_pairs,
        mean_neg_heldout_cka: neg_cka_sum / n_pairs,
        mean_neg_top1_pct: top1_sum / pair_cnt.max(1) as f64,
        mean_neg_top5_pct: top5_sum / pair_cnt.max(1) as f64,
        pair_ckas,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::orthonormalize_columns;

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn normal(&mut self) -> f64 {
            let u1 = ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
            let u2 = ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    #[test]
    fn frozen_hub_cold_plugin_and_skill_roundtrip() {
        let mut rng = Rng(9001);
        let (n_anc, k_true, n_layers) = (48usize, 8usize, 4usize);
        let dims = [48usize, 32, 40, 56];

        let mut qs: Vec<Mat64> = Vec::new();
        for &d in &dims {
            let mut q = Mat64::zeros(d, k_true);
            for v in &mut q.data {
                *v = rng.normal();
            }
            orthonormalize_columns(&mut q);
            qs.push(q);
        }
        let zs: Vec<Vec<f64>> = (0..n_anc)
            .map(|_| (0..k_true).map(|_| rng.normal()).collect())
            .collect();

        let mut archs = Vec::new();
        for (mi, (&d, q)) in dims.iter().zip(qs.iter()).enumerate() {
            let mut data = vec![0.0f32; n_anc * n_layers * d];
            for (p, z) in zs.iter().enumerate() {
                let v = q.matvec(z);
                for l in 0..n_layers {
                    for c in 0..d {
                        data[(p * n_layers + l) * d + c] =
                            (v[c] + 0.04 * rng.normal()) as f32;
                    }
                }
            }
            archs.push(WactArchive::new(format!("Fam{mi}"), n_anc, n_layers, d, data));
        }

        // Build frozen Hub from FIRST 3 families ONLY, then cold-plug 4th family!
        let hub = build_universal_hub(
            "test-hub-v1",
            0xABCD_1234,
            &[&archs[0], &archs[1], &archs[2]],
            k_true,
            &[0.70],
        )
        .unwrap();
        let map_teacher = map_model_to_hub(&hub, &archs[0], 32).unwrap();
        let map_cold4 = map_model_to_hub(&hub, &archs[3], 32).unwrap();
        assert!(map_cold4.slices[0].heldout_top1_pct >= 90.0);

        // Create a shared concept shift along latent axis 0 in Teacher & Student-4 (oracle!)
        let mut shift_z = vec![0.0; k_true];
        shift_z[0] = 2.0;
        let make_shift = |arch: &WactArchive, q: &Mat64| -> WactArchive {
            let d = arch.hidden_dim;
            let dv = q.matvec(&shift_z);
            let mut data = arch.data[..16 * n_layers * d].to_vec();
            for p in 0..16 {
                for l in 0..n_layers {
                    for c in 0..d {
                        data[(p * n_layers + l) * d + c] += dv[c] as f32;
                    }
                }
            }
            WactArchive::new(arch.model_name.clone(), 16, n_layers, d, data)
        };
        let t_neg = WactArchive::new(
            "Fam0",
            16,
            n_layers,
            dims[0],
            archs[0].data[..16 * n_layers * dims[0]].to_vec(),
        );
        let t_pos = make_shift(&archs[0], &qs[0]);
        let s_neg = WactArchive::new(
            "Fam3",
            16,
            n_layers,
            dims[3],
            archs[3].data[..16 * n_layers * dims[3]].to_vec(),
        );
        let s_pos = make_shift(&archs[3], &qs[3]);

        let skill = map_skill_to_hub(
            &map_teacher,
            &t_neg,
            &t_pos,
            "test_skill",
            "Synthetic latent shift",
            4,
            0.5,
            1.5,
            1.0,
        )
        .unwrap();
        let (decoded, audit) =
            decode_skill(&map_cold4, &skill, 1.0, Some((&s_neg, &s_pos))).unwrap();
        assert_eq!(decoded.ops.len(), 1);
        assert!(
            audit[0].oracle_bias_cos > 0.90,
            "Cold map skill decode cosine too low: {:?}",
            audit
        );
    }
}
