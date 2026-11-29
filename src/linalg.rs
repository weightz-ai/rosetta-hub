//! Pure-Rust, zero-dependency dense linear algebra for Universal Concept Hubs:
//!   - Row-major `Mat64`
//!   - Cyclic Jacobi symmetric eigensolver (`symmetric_eigen_jacobi`)
//!   - Exact Thin SVD (`ThinSvd`) via Gram eigendecomposition + Modified Gram-Schmidt
//!   - Exact Linear CKA (`centered_gram`, `linear_cka_from_grams`)
//!   - Dual-Space centered & L2-normalized basis (`DualBasis`)

#![forbid(unsafe_code)]

use crate::formats::WactArchive;

#[derive(Debug, Clone)]
pub struct Mat64 {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat64 {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len());
        Self { rows, cols, data }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] = v;
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            for (c, &val) in row.iter().enumerate() {
                out.data[c * self.rows + r] = val;
            }
        }
        out
    }

    pub fn matmul(&self, rhs: &Self) -> Self {
        assert_eq!(self.cols, rhs.rows);
        let m = self.rows;
        let k = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(m, n);
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            let o_row = &mut out.data[i * n..(i + 1) * n];
            for (p, &a_ip) in a_row.iter().enumerate() {
                if a_ip == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[p * n..(p + 1) * n];
                for j in 0..n {
                    o_row[j] += a_ip * b_row[j];
                }
            }
        }
        out
    }

    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.cols, x.len());
        let mut y = vec![0.0; self.rows];
        for (i, yi) in y.iter_mut().enumerate() {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            let mut acc = 0.0;
            for (&a, &b) in row.iter().zip(x.iter()) {
                acc += a * b;
            }
            *yi = acc;
        }
        y
    }
}

/// Cyclic Jacobi eigendecomposition for a real symmetric matrix `a` (`n x n`).
/// Returns `(eigenvalues_desc, eigenvectors_cols)` where `A ≈ V diag(λ) V^T`.
pub fn symmetric_eigen_jacobi(a: &Mat64, max_sweeps: usize) -> (Vec<f64>, Mat64) {
    assert_eq!(a.rows, a.cols);
    let n = a.rows;
    let mut d = a.clone();
    let mut v = Mat64::zeros(n, n);
    for i in 0..n {
        v.set(i, i, 1.0);
    }

    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d.get(p, q);
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-13 {
                    continue;
                }
                let app = d.get(p, p);
                let aqq = d.get(q, q);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                d.set(p, p, app - t * apq);
                d.set(q, q, aqq + t * apq);
                d.set(p, q, 0.0);
                d.set(q, p, 0.0);

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = d.get(r, p);
                    let arq = d.get(r, q);
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    d.set(r, p, nrp);
                    d.set(p, r, nrp);
                    d.set(r, q, nrq);
                    d.set(q, r, nrq);
                }
                for r in 0..n {
                    let vrp = v.get(r, p);
                    let vrq = v.get(r, q);
                    v.set(r, p, c * vrp - s * vrq);
                    v.set(r, q, s * vrp + c * vrq);
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (d.get(i, i), i)).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut evals = Vec::with_capacity(n);
    let mut evecs = Mat64::zeros(n, n);
    for (new_c, &(val, old_c)) in pairs.iter().enumerate() {
        evals.push(val);
        for r in 0..n {
            evecs.set(r, new_c, v.get(r, old_c));
        }
    }
    (evals, evecs)
}

/// Orthonormalize columns of `m` in place via double Modified Gram-Schmidt.
pub fn orthonormalize_columns(m: &mut Mat64) {
    let rows = m.rows;
    let cols = m.cols;
    for j in 0..cols {
        for _pass in 0..2 {
            for k in 0..j {
                let mut dot = 0.0;
                for r in 0..rows {
                    dot += m.get(r, k) * m.get(r, j);
                }
                for r in 0..rows {
                    let v = m.get(r, j) - dot * m.get(r, k);
                    m.set(r, j, v);
                }
            }
        }
        let mut nsq = 0.0;
        for r in 0..rows {
            let v = m.get(r, j);
            nsq += v * v;
        }
        let norm = nsq.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for r in 0..rows {
                m.set(r, j, m.get(r, j) * inv);
            }
        }
    }
}

/// Exact thin SVD `A ≈ U * diag(S) * V^T` (`U: [m, r]`, `S: [r]`, `V: [n, r]`).
#[derive(Debug, Clone)]
pub struct ThinSvd {
    pub u: Mat64,
    pub s: Vec<f64>,
    pub v: Mat64,
}

impl ThinSvd {
    pub fn compute(a: &Mat64, rank: usize) -> Self {
        let m = a.rows;
        let n = a.cols;
        let r = rank.clamp(1, m.min(n));
        if m >= n {
            let ata = a.transpose().matmul(a);
            let (evals, v_full) = symmetric_eigen_jacobi(&ata, 80);
            let mut v = Mat64::zeros(n, r);
            let mut u = Mat64::zeros(m, r);
            let mut s = Vec::with_capacity(r);
            for (k, &ev) in evals.iter().enumerate().take(r) {
                let sv = ev.max(0.0).sqrt();
                s.push(sv);
                for i in 0..n {
                    v.set(i, k, v_full.get(i, k));
                }
                if sv > 1e-12 {
                    let vk: Vec<f64> = (0..n).map(|i| v_full.get(i, k)).collect();
                    let av = a.matvec(&vk);
                    let inv = 1.0 / sv;
                    for (i, &val) in av.iter().enumerate().take(m) {
                        u.set(i, k, val * inv);
                    }
                }
            }
            orthonormalize_columns(&mut u);
            Self { u, s, v }
        } else {
            let aat = a.matmul(&a.transpose());
            let (evals, u_full) = symmetric_eigen_jacobi(&aat, 80);
            let mut u = Mat64::zeros(m, r);
            let mut v = Mat64::zeros(n, r);
            let mut s = Vec::with_capacity(r);
            let at = a.transpose();
            for (k, &ev) in evals.iter().enumerate().take(r) {
                let sv = ev.max(0.0).sqrt();
                s.push(sv);
                for i in 0..m {
                    u.set(i, k, u_full.get(i, k));
                }
                if sv > 1e-12 {
                    let uk: Vec<f64> = (0..m).map(|i| u_full.get(i, k)).collect();
                    let atu = at.matvec(&uk);
                    let inv = 1.0 / sv;
                    for (i, &val) in atu.iter().enumerate().take(n) {
                        v.set(i, k, val * inv);
                    }
                }
            }
            orthonormalize_columns(&mut v);
            Self { u, s, v }
        }
    }
}

/// Compute double-centered `[N, N]` Gram matrix `H (X X^T) H` from a `WactArchive` layer
/// over the first `n_use` prompts (using centered, unit-L2-normalized prompt rows).
pub fn centered_gram(arch: &WactArchive, layer: usize, n_use: usize) -> Mat64 {
    let n = n_use.min(arch.n_prompts);
    let d = arch.hidden_dim;
    let mut mean = vec![0.0f64; d];
    for p in 0..n {
        let row = arch.slice(p, layer);
        for (c, &v) in row.iter().enumerate() {
            mean[c] += f64::from(v);
        }
    }
    let inv = 1.0 / n.max(1) as f64;
    for v in &mut mean {
        *v *= inv;
    }

    let mut x = Mat64::zeros(n, d);
    for p in 0..n {
        let row = arch.slice(p, layer);
        let mut nsq = 0.0;
        for (c, &v) in row.iter().enumerate() {
            let cv = f64::from(v) - mean[c];
            nsq += cv * cv;
        }
        let inv_n = 1.0 / nsq.sqrt().max(1e-12);
        for (c, &v) in row.iter().enumerate() {
            x.set(p, c, (f64::from(v) - mean[c]) * inv_n);
        }
    }
    centered_gram_from_mat(&x)
}

/// Compute double-centered `[N, N]` Gram matrix directly from an `[N, k]` coordinate matrix.
pub fn centered_gram_from_mat(x: &Mat64) -> Mat64 {
    let n = x.rows;
    let d = x.cols;
    let mut k = Mat64::zeros(n, n);
    for i in 0..n {
        let ri = &x.data[i * d..(i + 1) * d];
        for j in i..n {
            let rj = &x.data[j * d..(j + 1) * d];
            let mut dot = 0.0;
            for c in 0..d {
                dot += ri[c] * rj[c];
            }
            k.set(i, j, dot);
            k.set(j, i, dot);
        }
    }
    let mut row_m = vec![0.0f64; n];
    let mut grand = 0.0f64;
    for (i, rm) in row_m.iter_mut().enumerate() {
        let mut s = 0.0;
        for j in 0..n {
            s += k.get(i, j);
        }
        *rm = s / n.max(1) as f64;
        grand += *rm;
    }
    grand /= n.max(1) as f64;
    for i in 0..n {
        for j in 0..n {
            k.set(i, j, k.get(i, j) - row_m[i] - row_m[j] + grand);
        }
    }
    k
}

/// Exact Linear CKA in `[0, 1]` from two double-centered `[N, N]` Gram matrices.
pub fn linear_cka_from_grams(ka: &Mat64, kb: &Mat64) -> f64 {
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for (&a, &b) in ka.data.iter().zip(kb.data.iter()) {
        num += a * b;
        da += a * a;
        db += b * b;
    }
    num / (da.sqrt() * db.sqrt()).max(1e-18)
}

/// Compact dual-space orthonormal basis `X_cal = C * Q^T` for a `(model, layer)` on `0..n_cal`.
pub struct DualBasis {
    pub q: Mat64,      // [d, r] orthonormal columns
    pub coords: Mat64, // [n_cal, r]
    pub mean: Vec<f64>,
    pub rms: f64,
}

impl DualBasis {
    pub fn fit(arch: &WactArchive, layer: usize, n_cal: usize) -> Self {
        let n = n_cal.min(arch.n_prompts);
        let d = arch.hidden_dim;
        let mut mean = vec![0.0f64; d];
        for p in 0..n {
            let row = arch.slice(p, layer);
            for (c, &v) in row.iter().enumerate() {
                mean[c] += f64::from(v);
            }
        }
        let inv = 1.0 / n.max(1) as f64;
        for v in &mut mean {
            *v *= inv;
        }

        let mut x_tr = Mat64::zeros(n, d);
        let mut rms_sq = 0.0f64;
        for p in 0..n {
            let row = arch.slice(p, layer);
            let mut nsq = 0.0;
            for (c, &v) in row.iter().enumerate() {
                let cv = f64::from(v) - mean[c];
                nsq += cv * cv;
            }
            rms_sq += nsq;
            let inv_n = 1.0 / nsq.sqrt().max(1e-12);
            for (c, &v) in row.iter().enumerate() {
                x_tr.set(p, c, (f64::from(v) - mean[c]) * inv_n);
            }
        }
        let rms = (rms_sq / n.max(1) as f64).sqrt().max(1e-12);

        let mut g = Mat64::zeros(n, n);
        for i in 0..n {
            let ri = &x_tr.data[i * d..(i + 1) * d];
            for j in i..n {
                let rj = &x_tr.data[j * d..(j + 1) * d];
                let mut dot = 0.0;
                for c in 0..d {
                    dot += ri[c] * rj[c];
                }
                g.set(i, j, dot);
                g.set(j, i, dot);
            }
        }
        let (evals, u_full) = symmetric_eigen_jacobi(&g, 80);
        let keep = evals.iter().filter(|&&ev| ev > 1e-8).count();
        let m = keep.clamp(1, n.min(d));

        let mut q = Mat64::zeros(d, m);
        let mut coords = Mat64::zeros(n, m);
        for (k, &ev) in evals.iter().enumerate().take(m) {
            let s = ev.max(1e-12).sqrt();
            let inv_s = 1.0 / s;
            for p in 0..n {
                coords.set(p, k, u_full.get(p, k) * s);
            }
            for c in 0..d {
                let mut acc = 0.0;
                for p in 0..n {
                    acc += x_tr.get(p, c) * u_full.get(p, k);
                }
                q.set(c, k, acc * inv_s);
            }
        }
        Self {
            q,
            coords,
            mean,
            rms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thin_svd_reconstructs_exact_matrix() {
        let a = Mat64::from_vec(
            4,
            3,
            vec![
                3.0, 2.0, 2.0, //
                2.0, 3.0, -2.0, //
                1.0, 0.5, -1.0, //
                -1.0, 2.0, 1.5,
            ],
        );
        let svd = ThinSvd::compute(&a, 3);
        let mut s_diag = Mat64::zeros(3, 3);
        for (i, &sv) in svd.s.iter().enumerate() {
            s_diag.set(i, i, sv);
        }
        let rec = svd.u.matmul(&s_diag).matmul(&svd.v.transpose());
        let max_err = a
            .data
            .iter()
            .zip(rec.data.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-9, "SVD reconstruction error too large: {max_err}");
    }
}
