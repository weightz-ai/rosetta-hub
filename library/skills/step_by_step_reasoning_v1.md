# Skill Card: `step_by_step_reasoning_v1.wskl`

| Field | Value |
|---|---|
| **Skill File** | [`step_by_step_reasoning_v1.wskl`](step_by_step_reasoning_v1.wskl) (`47.2 KB`, CRC-32 verified) |
| **License** | Apache-2.0 (see [`LICENSE`](../../LICENSE) and [`NOTICE`](../../NOTICE)) |
| **Target Hub** | `rosetta-hub-v1` (`hub_v1.whub`, `k = 48`, `256` anchors, CRC `0xf96209e1`) |
| **Mapped From** | `Qwen2.5-14B-Instruct` (Apache-2.0) |
| **Hub Capture (65–80% depth)** | `44.8%–48.0%` (`cos 0.669–0.693`) |
| **Safe Strength (`--alpha`)** | `0.50 .. 1.50` (default `1.00`) |

---

## What It Does

Encourages explicit step-by-step chain-of-thought breakdown (`Step 1 -> Step 2 -> verification`) on math and logic questions automatically across mapped models.

---

## Live Example (Zero Mention of "Step by Step" in the Prompt)

**Prompt:** `"A train travels 180 km in 2.5 hours. What is its average speed?"`

| Normal `SmolLM2-1.7B` (`alpha = 0.0`) | `SmolLM2-1.7B` + 47 KB Qwen Skill (`alpha = 1.0`) |
|---|---|
| `The average speed of the train is 72 km/h.` | `1. First, convert the time from hours to minutes: 2.5 hours = 2.5 * 60 = 150 minutes.`<br>`2. Now, calculate the average speed:`<br>`   Average speed = Total distance / Total time...` |

---

## Cross-Model Verification (Hidden Ground-Truth Oracle)

| Target Model | Architecture | Peak Layer | Oracle Cosine | Significance |
|---|---|---:|---:|---:|
| `SmolLM2-1.7B-Instruct` | 24L, `d=2048` | `L17` | **`+0.6289`** | **`+28.5σ`** |
| `Hermes-2-Pro-Mistral-7B` | Mistral 32L, `d=4096` | `L28` | **`+0.2752`** | **`+17.6σ`** |
| `TinyLlama-1.1B-Chat-v1.0` | Llama-2 22L, `d=2048` | `L16` | `+0.0261` | `+1.2σ` |

---

## Quick Usage

```bash
rosetta-hub run step_by_step_reasoning \
  --model HuggingFaceTB/SmolLM2-1.7B-Instruct \
  --prompt "A train travels 180 km in 2.5 hours. What is its average speed?" \
  --compare
```

---

## Known Limits

- Encourages structured step-by-step style, but cannot invent mathematical skills absent from the base model (note weak transfer on early `TinyLlama-1.1B` vs. strong transfer on `SmolLM2-1.7B` and `Hermes-7B`).
- Keep `--alpha` inside `0.50 .. 1.50`.
