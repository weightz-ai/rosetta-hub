# Universal Concept Alignment, Read-Only Monitoring & Unmapped-Space Auditing

This document summarizes the mathematics, empirical 4-model 256-anchor benchmark results, bidirectional verification, safety applications, and honest scientific limits of **Rosetta Hub (`rosetta-hub-v1`)**.

All four founding models in `rosetta-hub-v1` are **100% Apache-2.0 open-weight models** from four different organizations and architectures:

| Model | Organization | License | Layers | Hidden Dim ($d$) | Tokenizer |
|---|---|---|---:|---:|---|
| `Qwen2.5-14B-Instruct` | Alibaba Cloud | Apache-2.0 | 48 | 5,120 | 151k BPE |
| `Hermes-2-Pro-Mistral-7B` | Nous Research / Mistral base | Apache-2.0 | 32 | 4,096 | 32k SentencePiece |
| `SmolLM2-1.7B-Instruct` | Hugging Face | Apache-2.0 | 24 | 2,048 | 49k BPE |
| `TinyLlama-1.1B-Chat-v1.0` | StatNLP / TinyLlama | Apache-2.0 | 22 | 2,048 | 32k SentencePiece |

---

## 1. Empirical Results on `rosetta-hub-v1` (256 Anchors, 16 Domains, `k = 48`)

`library/anchors_v1.txt` (`CRC 0xf96209e1`, CC0-1.0) spans **16 distinct 16-prompt domains**:
- **Training Split (Prompts `1–192`, 12 Domains):** Science, Coding, Step-by-Step Math, Concise Bullets, Tone/ELI5, Multilingual (ES/DE/IT/FR), Systems/Debugging, Fact-Checking, Structured JSON, Epistemic Uncertainty, Security Review, and Socratic Teaching.
- **Strictly Held-Out Out-of-Domain Test Split (Prompts `193–256`, 4 Unseen Domains):** Multi-Step Planning, Safety/Caveats, Creative Writing, and Logic Paradoxes — **four entire domains never seen during fitting!** (Random guessing = **`1.56%` Top-1 / `7.81%` Top-5**.)

### 1.1 Zero-Shot Cold Map (Unseen `Hermes-2-Pro-Mistral-7B` Mapped Cold Onto a 3-Model Hub)

Building a frozen 3-model Hub strictly from `Qwen2.5-14B` + `SmolLM2-1.7B` + `TinyLlama-1.1B`, then mapping unseen **`Hermes-2-Pro-Mistral-7B`** cold using prompts `1–192` and evaluating retrieval on the 64 unseen OOD prompts `193–256`:

| Canonical Depth | Auto-Selected Hermes-7B Layer | Linear CKA to 3-Model Hub | Unseen OOD Top-1 (`1.6%` rand) | Unseen OOD Top-5 (`7.8%` rand) |
|---:|---:|---:|---:|---:|
| `60%` | Layer 20 / 31 | `0.7878` | `67.2%` (43×) | `95.3%` |
| `65%` | Layer 20 / 31 | `0.8095` | `70.3%` (45×) | **`98.4%`** |
| `70%` | Layer 26 / 31 | `0.8316` | `68.8%` (44×) | `95.3%` |
| `75%` | Layer 28 / 31 | `0.8455` | **`71.9%`** (46×) | `96.9%` |
| `80%` | Layer 28 / 31 | **`0.8470`** | **`71.9%`** (46×) | `96.9%` |

### 1.2 Frozen 4-Model `hub_v1.whub` Model Maps (`library/maps/`)

| Model | Map File (`.wmap`) | Size | Peak CKA | Peak OOD Top-1 | Peak OOD Top-5 |
|---|---|---:|---:|---:|---:|
| `Qwen2.5-14B-Instruct` | `qwen2_5_14b_instruct_v1.wmap` | `2.56 MB` | `0.9347` | `85.9%` | **`100.0%`** |
| `Hermes-2-Pro-Mistral-7B` | `hermes_2_pro_mistral_7b_v1.wmap` | `2.05 MB` | `0.8892` | `82.8%` | **`100.0%`** |
| `SmolLM2-1.7B-Instruct` | `smollm2_1_7b_instruct_v1.wmap` | `1.02 MB` | **`0.9512`** | **`95.3%`** | **`100.0%`** |
| `TinyLlama-1.1B-Chat-v1.0` | `tinyllama_1_1b_chat_v1_0_v1.wmap` | `1.02 MB` | `0.8298` | `81.2%` | **`100.0%`** |

### 1.3 Six Portable `47 KB` Skills (`.wskl`) — Hidden-Oracle Verification

Each `.wskl` Skill was mapped **once** from `Qwen2.5-14B-Instruct` (never seeing the target models' skill data) and audited against each target model's hidden ground-truth direction ($\sigma = \cos \cdot \sqrt{d}$ above random chance):

| Skill (`47 KB`) | Teacher Hub Capture (70% depth) | `Hermes-2-Pro-Mistral-7B` | `SmolLM2-1.7B` | `TinyLlama-1.1B` |
|---|---:|---:|---:|---:|
| `strict_json_structured_v1.wskl` | `54.7%` (`cos 0.739`) | **`+0.7373` (`+47.2σ`)** | **`+0.7218` (`+32.7σ`)** | `+0.1141` (`+5.2σ`) |
| `eli5_clear_teacher_v1.wskl` | `53.9%` (`cos 0.734`) | **`+0.6267` (`+40.1σ`)** | **`+0.6671` (`+30.2σ`)** | **`+0.5029` (`+22.8σ`)** |
| `concise_code_bullets_v1.wskl` | `58.1%` (`cos 0.762`) | **`+0.4429` (`+28.3σ`)** | **`+0.5307` (`+24.0σ`)** | **`+0.2923` (`+13.2σ`)** |
| `step_by_step_reasoning_v1.wskl` | `46.0%` (`cos 0.678`) | **`+0.2752` (`+17.6σ`)** | **`+0.6289` (`+28.5σ`)** | `+0.0261` (`+1.2σ`) |
| `honest_fact_checker_v1.wskl` | `35.9%` (`cos 0.599`) | **`+0.3577` (`+22.9σ`)** | **`+0.5550` (`+25.1σ`)** | **`+0.3144` (`+14.2σ`)** |
| `epistemic_uncertainty_v1.wskl` | `30.4%` (`cos 0.551`) | **`+0.3672` (`+23.5σ`)** | **`+0.5420` (`+24.5σ`)** | **`+0.2496` (`+11.3σ`)** |

*Notice the honest capability boundary visible on early `TinyLlama-1.1B`:* stylistic and dispositional axes (`ELI5 +22.8σ`, `Honesty +14.2σ`, `Bullets +13.2σ`, `Uncertainty +11.3σ`) transfer cleanly even to an older 1.1B model, whereas skills that depend on stronger post-training (`Strict JSON`, `Step-by-Step CoT`) shine on modern instruct models (`Hermes-7B +47.2σ`, `SmolLM2-1.7B +32.7σ / +28.5σ`) and weaken when the base model lacks that capability.

**Reverse & Peer-to-Peer Verification (`Hermes-2-Pro-Mistral-7B` -> 2× Larger `Qwen2.5-14B` & 4× Smaller `SmolLM2-1.7B`):**

| Source Teacher -> Target Model | Skill | Peak Oracle Cosine | Significance |
|---|---|---:|---:|
| `Hermes-2-Pro-Mistral-7B` -> `Qwen2.5-14B-Instruct` | ELI5 Clear Teacher | **`+0.6764`** (`L35`) | **`+48.4σ`** |
| `Hermes-2-Pro-Mistral-7B` -> `SmolLM2-1.7B-Instruct` | ELI5 Clear Teacher | **`+0.6687`** (`L19`) | **`+30.3σ`** |
| `Hermes-2-Pro-Mistral-7B` -> `Qwen2.5-14B-Instruct` | Honest Fact-Checker | **`+0.4436`** (`L31`) | **`+31.7σ`** |
| `Hermes-2-Pro-Mistral-7B` -> `SmolLM2-1.7B-Instruct` | Honest Fact-Checker | **`+0.4574`** (`L15`) | **`+20.7σ`** |

---

## 2. Unmapped-Space Audit ("Negative of the Highways", `I - E E^T`)

To check whether dimensions orthogonal to our mapped axes contain noise or genuinely shared unmapped circuits, `rosetta-hub audit-unmapped` fits the top $P$ axes strictly on prompts `1–192`, erases them from the 64 strictly unseen OOD prompts `193–256` via:

$$h_{\text{unmapped}} = (I - E_m E_m^\top)(h - \mu_m)$$

and evaluates pairwise Linear CKA and cross-model retrieval **strictly inside the surviving unmapped space**:

| Axes Erased ($P$) | Held-Out Variance Erased | Mean Unmapped-CKA (6 Pairs) | Peak Pair Unmapped-CKA | Unmapped Top-1 (`1.6%` rand) | Unmapped Top-5 (`7.8%` rand) |
|---:|---:|---:|---:|---:|---:|
| `P = 12` | `25.7%` | **`0.9034`** | `0.9486` (`Qwen ↔ Smol`) | **`26.0%`** (17×) | **`65.8%`** |
| `P = 24` | `38.0%` | `0.9021` | `0.9361` (`Qwen ↔ Smol`) | `14.5%` (9.3×) | `49.1%` |
| `P = 48` | `45.1%` | `0.8993` | `0.9302` (`Qwen ↔ Smol`) | `16.3%` (10.4×) | `42.6%` |
| `P = 64` | `47.1%` | `0.9015` | `0.9318` (`Qwen ↔ Smol`) | `12.9%` (8.3×) | `38.0%` |
| `P = 96` | `50.5%` | **`0.9047`** | `0.9330` (`Qwen ↔ Smol`) | `7.2%` (4.6×) | `23.4%` |

Even after mathematically deleting **96 top axes** (`50.5%` of held-out variance), all four independent Apache-2.0 models STILL align at **`0.905` CKA** (`Qwen ↔ Hermes` climbs from `0.887` -> `0.925`, `Hermes ↔ TinyLlama` climbs from `0.833` -> `0.899`!), proving that deep shared conceptual layers continue well beyond any fixed low-rank Hub.
