# Skill Card: `concise_code_bullets_v1.wskl`

| Field | Value |
|---|---|
| **Skill File** | [`concise_code_bullets_v1.wskl`](concise_code_bullets_v1.wskl) (`47.2 KB`, CRC-32 verified) |
| **License** | Apache-2.0 (see [`LICENSE`](../../LICENSE) and [`NOTICE`](../../NOTICE)) |
| **Target Hub** | `rosetta-hub-v1` (`hub_v1.whub`, `k = 48`, `256` anchors, CRC `0xf96209e1`) |
| **Mapped From** | `Qwen2.5-14B-Instruct` (Apache-2.0) |
| **Hub Capture (65–80% depth)** | `54.7%–58.4%` (`cos 0.740–0.764`) |
| **Safe Strength (`--alpha`)** | `0.50 .. 1.50` (default `1.00`) |

---

## What It Does

Cuts conversational filler and shifts responses toward terse bullet points and direct code snippets across any mapped model.

---

## Live Example (Zero Mention of Bullets in the Prompt)

**Prompt:** `"Compare REST and GraphQL APIs."`

| Normal `SmolLM2-1.7B` (`alpha = 0.0`) | `SmolLM2-1.7B` + 47 KB Qwen Skill (`alpha = 1.0`) |
|---|---|
| *"REST (Representational State of Resource) and GraphQL are two different approaches to designing APIs. Here's a comparison of the two: **REST ...** 1. Resource-based: Everything is a resource, and resources are identified by URIs..."* | `- **REST (Representational State of Resource)**:`<br>`  - Client-server architecture`<br>`  - Stateless`<br>`  - Cacheable`<br>`  - Idempotent`<br>`  - JSON payload...` |

---

## Cross-Model Verification (Hidden Ground-Truth Oracle)

| Target Model | Architecture | Peak Layer | Oracle Cosine | Significance |
|---|---|---:|---:|---:|
| `Hermes-2-Pro-Mistral-7B` | Mistral 32L, `d=4096` | `L28` | **`+0.4429`** | **`+28.3σ`** |
| `SmolLM2-1.7B-Instruct` | 24L, `d=2048` | `L15` | **`+0.5307`** | **`+24.0σ`** |
| `TinyLlama-1.1B-Chat-v1.0` | Llama-2 22L, `d=2048` | `L18` | **`+0.2923`** | **`+13.2σ`** |

---

## Quick Usage

```bash
rosetta-hub run concise_code_bullets \
  --model NousResearch/Hermes-2-Pro-Mistral-7B \
  --prompt "Compare REST and GraphQL APIs." \
  --compare
```

---

## Known Limits

- Shapes presentation style (conciseness & structure), not underlying coding knowledge.
- Lower `--alpha` (`0.5..0.7`) on open-ended creative questions.
