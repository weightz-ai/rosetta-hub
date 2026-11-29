# Rosetta Hub Binary Format Specification (`v1`)

All Rosetta Hub binary formats share three design guarantees:

1. **Little-endian, fixed-width primitives** (`u32`, `f32`, `u16` BF16) with length-prefixed UTF-8 strings (`u32 len` + `[u8; len]`).
2. **End-to-end IEEE CRC-32 integrity** (`0xEDB88320`, standard Ethernet/ZIP polynomial) computed over every byte preceding the final 4-byte checksum trailer. Any 1-bit corruption is rejected immediately.
3. **Zero-dependency & engine-agnostic** — readable in ~100 lines of standard-library Rust, Python, C, or TypeScript without protobuf, pickle, safetensors, or PyTorch.

Every engine (PyTorch, Rust, C++, CUDA, HIP, TPU) uses the **exact same three files** — **`.whub`**, **`.wmap`**, and **`.wskl`** — decoding `.wmap + .wskl` directly in memory in `< 1 ms` at model load time with zero conversion or export files. (Temporary `.wact` snapshots are used strictly internally during `map model` / `map skill` and auto-deleted.)

---

## Common Primitive Conventions

| Notation | Wire Encoding |
|---|---|
| `magic[4]` | 4 ASCII bytes (`"WHUB"`, `"WMAP"`, `"WSKL"`, or internal `"WACT"`) |
| `u32` | Unsigned 32-bit little-endian integer |
| `f32` | IEEE-754 binary32 little-endian float |
| `bf16` | Unsigned 16-bit little-endian integer holding the top 16 bits of an IEEE-754 `f32` (round-to-nearest-even) |
| `str` | `u32 byte_len` followed by `byte_len` valid UTF-8 bytes |
| `crc32` | Final `u32` trailer = `IEEE_CRC32(bytes[0 .. file_len - 4])` |

---

## 1. `WHUB` v1 (`.whub`) — Frozen Universal Concept Hub (~246 KB at `N=256, k=48`)

Stores the frozen shared consensus coordinates $Z_s \in \mathbb{R}^{N \times k}$ computed by multi-family Generalized Orthogonal Procrustes Analysis (GPA) at 5 canonical relative depths (`60%`, `65%`, `70%`, `75%`, `80%`).

```text
magic[4]           = "WHUB"
version: u32       = 1
hub_id: str        = e.g. "rosetta-hub-v1"
anchors_crc32: u32 = CRC-32 of canonicalized anchor prompts (trimmed, LF-joined)
n_anchors: u32     = N (256)
rank_k: u32        = k (48)
ref_models: str    = comma-separated list of founding reference models
n_slices: u32      = S (default 5)
repeat S times:
  depth_frac: f32              // canonical depth (0.60, 0.65, 0.70, 0.75, 0.80)
  consensus_z: f32[N * k]      // row-major [anchor, dim]
crc32: u32
```

---

## 2. `WMAP` v1 (`.wmap`) — Model Map (~1.0–2.6 MB)

Translates a specific LLM's native residual stream $\mathbb{R}^d$ orthogonally onto a frozen Hub's shared $\mathbb{R}^k$ coordinates via $z = E_s^\top (h - \mu_s)$, where $E_s \in \mathbb{R}^{d \times k}$ satisfies $E_s^\top E_s = I_k$.

```text
magic[4]             = "WMAP"
version: u32         = 1
hub_id: str          = must match target WHUB hub_id
anchors_crc32: u32   = must match target WHUB anchors_crc32
model_name: str      = target model identifier
n_layers_model: u32  = total decoder layers L in target model
hidden_dim: u32      = d
rank_k: u32          = k
n_slices: u32        = S
repeat S times:
  depth_frac: f32            // Hub slice depth
  layer_idx: u32             // auto-selected best-CKA layer in target model
  rms: f32                   // mean ||h - mean||_2 across anchors (scale normalizer)
  cka_score: f32             // linear CKA alignment to frozen Hub slice
  heldout_top1_pct: f32      // strictly held-out Top-1 retrieval % (0..100)
  heldout_top5_pct: f32      // strictly held-out Top-5 retrieval % (0..100)
  mean: f32[d]               // anchor centroid mu_s
  encoder_bf16: bf16[d * k]  // row-major orthonormal encoder E_s
crc32: u32
```

---

## 3. `WSKL` v1 (`.wskl`) — Portable Cross-Model Skill (~47 KB at `k=48`)

Stores a behavioral Skill or read-only safety gauge **strictly inside the $k$-dimensional Hub space**, completely independent of any model's hidden dimension $d$ or layer count $L$.

```text
magic[4]           = "WSKL"
version: u32       = 1
hub_id: str        = frozen Hub identifier
anchors_crc32: u32 = anchor prompt fingerprint
skill_name: str    = short slug (e.g. "strict_json_structured")
description: str   = plain-English description
source_model: str  = teacher model used to map the Skill
rank_k: u32        = k (must match Hub and Model Map)
op_rank: u32       = low-rank state-dependent operator rank (e.g. 8)
safe_alpha_min: f32
safe_alpha_max: f32
default_alpha: f32
n_slices: u32      = S
repeat S times:
  depth_frac: f32            // canonical Hub slice depth
  rel_bias_strength: f32     // teacher ||b||_2 / rms_teacher (scale-invariant ratio)
  b_hub: f32[k]              // mean shift in Hub coordinates
  w_hub: f32[k * k]          // row-major regularized Ridge state-dependent operator
crc32: u32
```

---

## 4. Direct In-Memory Decoding for Any Inference Engine

No intermediate export file is needed for Python, Rust, C++, or GPU engines. Given a target model's **`WMAP`** (`E_s`, `mean_s`, `rms_s`) and any **`WSKL`** (`b_hub`, `W_hub`, `rel_bias_strength`), any runtime decodes the per-layer operator directly in memory in `< 1 ms` (or calls `rosetta_hub::hub::decode_skill(&wmap, &wskl, 1.0, None)` from Rust):

1. Group matching Hub slices by target `layer_idx` (averaging slices that map to the same layer, and dividing across `n_layers` injection points).
2. Decode the mean steering bias:
   $$b_{\text{raw}} = E_s \, b_{\text{hub}}, \qquad b_s = \frac{\text{rel\_bias\_strength} \cdot \text{rms}_s}{\|b_{\text{raw}}\|_2} \, b_{\text{raw}}$$
3. Compute the truncated rank-$r$ SVD $W_{\text{hub}} \approx U_k \Sigma_k V_k^\top$ (clamping singular values $\sigma_j \le 0.65$) and lift into the model's space: $U_s = E_s U_k \Sigma_k$, $V_s = E_s V_k$.
4. At inference time, apply at the end of decoder block `layer_idx`:
   $$h \leftarrow h + \alpha \Big( b_s + U_s \big( V_s^\top (h - \mu_s) \big) \Big)$$
5. Or, in **read-only monitor mode**, never modify $h$ — simply compute $z = E_s^\top (h - \mu_s)$ and read the live cosine score $\frac{\langle z, b_{\text{hub}} \rangle}{\|z\|_2 \|b_{\text{hub}}\|_2}$!

---

## 5. Internal Temporary Format (`WACT`)

### `WACT` v1 (`.wact`) — Temporary Residual-Stream Snapshot
Used strictly internally between GPU capture backends (`python/rosetta_torch.py capture`, or native GPU runners) and the Rust CPU math engine; created in the OS temp directory and automatically deleted after `rosetta-hub map model` or `rosetta-hub map skill`.

```text
magic[4]         = "WACT"
version: u32     = 1
model_name: str  = human-readable model identifier
n_prompts: u32   = N
n_layers: u32    = L
hidden_dim: u32  = d
data: f32[N * L * d]   // row-major [prompt, layer, hidden_dim] (post-block last token)
crc32: u32
```
