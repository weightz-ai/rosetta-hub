# Skill Card: `strict_json_structured_v1.wskl`

| Field | Value |
|---|---|
| **Skill File** | [`strict_json_structured_v1.wskl`](strict_json_structured_v1.wskl) (`47.2 KB`, CRC-32 verified) |
| **License** | Apache-2.0 (see [`LICENSE`](../../LICENSE) and [`NOTICE`](../../NOTICE)) |
| **Target Hub** | `rosetta-hub-v1` (`hub_v1.whub`, `k = 48`, `256` anchors, CRC `0xf96209e1`) |
| **Mapped From** | `Qwen2.5-14B-Instruct` (Apache-2.0) |
| **Hub Capture (65–80% depth)** | `54.7%–60.1%` (`cos 0.739–0.775`) |
| **Safe Strength (`--alpha`)** | `0.35 .. 0.75` (default `0.55`) |

---

## What It Does

Flips freeform conversational prose into structured JSON objects — without mentioning JSON anywhere in your prompt.

---

## Live Example — The `--alpha` Dial in Action (Zero Mention of JSON)

**Prompt:** `"Maria works as a biologist in Lisbon. Give me her name, role, and city."`

| Normal `Hermes-7B` (`alpha = 0.0`) | Sweet Spot (`alpha = 0.55`, default) | Too Strong (`alpha = 0.85` — over-steered) |
|---|---|---|
| `- Name: Maria`<br>`- Role: Biologist`<br>`- City: Lisbon` | `{"name": "Maria", "role": "Biologist", "city": "Lisbon"}`<br>*(clean valid `json` block)* | `{ { { { ...` *(endless brace loop!)* |

*(On smaller `SmolLM2-1.7B`, `"Give me the planet name, color, number of moons, and atmosphere of Mars."` also flips from a paragraph into structured JSON at `alpha = 0.70` (`"name": "Mars", "color": "#FF5733", "moons": 2, "atmosphere": "carbon dioxide"`), though smaller 1.7B models hit extra-brace saturation faster than 7B models.)*

---

## Cross-Model Verification (Hidden Ground-Truth Oracle)

| Target Model | Architecture | Peak Layer | Oracle Cosine | Significance |
|---|---|---:|---:|---:|
| `Hermes-2-Pro-Mistral-7B` | Mistral 32L, `d=4096` | `L28` | **`+0.7373`** | **`+47.2σ`** |
| `SmolLM2-1.7B-Instruct` | 24L, `d=2048` | `L17` | **`+0.7218`** | **`+32.7σ`** |
| `TinyLlama-1.1B-Chat-v1.0` | Llama-2 22L, `d=2048` | `L16` | `+0.1141` | `+5.2σ` |

---

## Quick Usage

```bash
rosetta-hub run strict_json_structured \
  --model NousResearch/Hermes-2-Pro-Mistral-7B \
  --prompt "Give me the capital, country, continent, and main language of Tokyo." \
  --compare
```

---

## Known Limits

- **Soft bias, not a hard grammar mask:** Strongly pushes capable instruct models toward valid JSON, but for strict production APIs pair with a JSON schema validator.
- **Model capacity matters:** Modern JSON-capable instruct models (`Hermes-7B`, `SmolLM2-1.7B`, `Qwen2.5`) align dramatically (`+32.7σ` to `+47.2σ`), whereas older weak `1B` chat models with minimal JSON post-training (`TinyLlama-1.1B`) show weaker transfer (`+5.2σ`).
