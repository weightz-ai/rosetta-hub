# Skill Card: `eli5_clear_teacher_v1.wskl`

| Field | Value |
|---|---|
| **Skill File** | [`eli5_clear_teacher_v1.wskl`](eli5_clear_teacher_v1.wskl) (`47.2 KB`, CRC-32 verified) |
| **License** | Apache-2.0 (see [`LICENSE`](../../LICENSE) and [`NOTICE`](../../NOTICE)) |
| **Target Hub** | `rosetta-hub-v1` (`hub_v1.whub`, `k = 48`, `256` anchors, CRC `0xf96209e1`) |
| **Mapped From** | `Qwen2.5-14B-Instruct` (Apache-2.0) |
| **Hub Capture (70–80% depth)** | `53.9%–55.4%` (`cos 0.734–0.744`) |
| **Safe Strength (`--alpha`)** | `0.40 .. 1.20` (default `0.80`) |

---

## What It Does

Turns stiff, jargon-heavy textbook explanations into warm plain-English explanations with intuitive everyday analogies ("Explain Like I'm 10") — automatically across any mapped model, without long system prompts.

---

## Live Example (Zero Mention of ELI5 in the Prompt)

**Prompt:** `"Explain how public-key cryptography works."`

| Target Model | Normal Reply (`alpha = 0.0`) | With 47 KB Qwen Skill |
|---|---|---|
| **`Hermes-2-Pro-Mistral-7B`** (`alpha = 0.75`) | *"Public-key cryptography, also known as asymmetric cryptography, is a cryptographic system that uses two keys: a public key and a private key. These keys are mathematically related but not identical..."* | *"Imagine you want to send a secret message to a friend, but you don't want anyone else to read it. Picture sending the message like putting a letter in a locked box, and giving the key to your friend. If someone intercepts the box, they can't open it without the key..."* |
| **`SmolLM2-1.7B-Instruct`** (`alpha = 0.80`) | *"Public-key cryptography, also known as asymmetric cryptography, is a method of secure communication that uses a pair of keys: a public key for encryption and a private key for decryption..."* | *"Imagine you're sending a secret message to a friend, but you don't want anyone else to read it. You could tell them the secret, but that's not very fun! So, you think of a secret code, like a pretend name for your friend..."* |

---

## Cross-Model Verification (Hidden Ground-Truth Oracle)

| Transfer Direction | Peak Layer | Oracle Cosine | Significance |
|---|---:|---:|---:|
| `Qwen2.5-14B` -> `Hermes-2-Pro-Mistral-7B` | `L26` | **`+0.6267`** | **`+40.1σ`** |
| `Qwen2.5-14B` -> `SmolLM2-1.7B-Instruct` | `L19` | **`+0.6671`** | **`+30.2σ`** |
| `Qwen2.5-14B` -> `TinyLlama-1.1B-Chat-v1.0` | `L18` | **`+0.5029`** | **`+22.8σ`** |
| *Reverse Check:* `Hermes-7B` -> `Qwen2.5-14B` (2× larger!) | `L35` | **`+0.6764`** | **`+48.4σ`** |

---

## Quick Usage

```bash
rosetta-hub run eli5_clear_teacher \
  --model NousResearch/Hermes-2-Pro-Mistral-7B \
  --prompt "Explain how public-key cryptography works." \
  --compare
```

---

## Known Limits

- High `--alpha` (`> 1.2`) may oversimplify formal mathematical or legal details.
- Bidirectional: negative `--alpha` (`-0.5 .. -0.8`) pushes toward denser academic phrasing.
