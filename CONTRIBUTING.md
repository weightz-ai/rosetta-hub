# Contributing to Rosetta Hub

Thank you for helping build an open, cross-model Universal Concept Hub for Large Language Models!

By contributing a **Model Map (`.wmap`)** to `library/maps/` or a **Portable Skill (`.wskl`)** to `library/skills/`, you automatically unlock the entire Skill library for one more model — or add a new behavior / read-only safety gauge for every mapped model at once.

---

## Licensing Policy (Important!)

To keep `rosetta-hub` 100% commercially safe and friction-free for everyone:

- **Code, CLI, Python bridge & specs:** Apache-2.0 ([`LICENSE`](LICENSE)).
- **Shared library files (`library/hubs/*.whub`, `library/maps/*.wmap`, `library/skills/*.wskl`):** Apache-2.0 ([`library/LICENSE`](library/LICENSE) and [`NOTICE`](NOTICE)).
- **Strict Permissive Source Requirement for PRs:** Only submit `.wmap` or `.wskl` files derived from **permissively licensed open-weight models (Apache-2.0, MIT, BSD, CC0)** that place no restrictions on cross-model use or redistribution. Please do **not** submit pre-built maps or skills derived from models with restrictive community terms (e.g., non-commercial or "no improving other LLMs" clauses) — users can always map those models locally on their own machines!
- **Anchor prompts (`library/anchors_v1.txt`):** Original public-domain prompts dedicated under **CC0-1.0**.

---

## 1. Mapping a New Open Model (`library/maps/`)

One unified command — zero training, temporary snapshots cleaned up automatically:

```bash
cargo build --release
./target/release/rosetta-hub map model <org/apache-or-mit-model>
```

Verify the saved `.wmap` and include its output + exact HuggingFace model ID & license in your pull request:

```bash
./target/release/rosetta-hub inspect library/maps/<model_slug>_v1.wmap
```

Reviewers check for:
- Confirmed Apache-2.0 / MIT / BSD source model license (and matching entry added to `NOTICE`)
- Matching `hub_id = rosetta-hub-v1` and `anchors CRC 0xf96209e1`
- Healthy linear CKA (`> 0.85`) and held-out Top-5 retrieval (`> 85%`)

---

## 2. Contributing a New Portable Skill (`library/skills/`)

Every Skill in `library/skills/` is tiny (`~47 KB`), works across every mapped model, and ships with a short Markdown Skill Card (`<skill_slug>_v1.md`).

```bash
./target/release/rosetta-hub map skill <skill_slug> \
  --model Qwen/Qwen2.5-14B-Instruct \
  --prompts my_24_prompts.txt \
  --instruction "How you want the model to respond" \
  --desc "Short plain-English description" \
  --alpha-range "0.4:1.2:0.8"
```

*(Pass optional `--baseline "..."` if you need an explicit opposite contrast instead of the model's normal default behavior, such as when building an honesty/lying monitor.)*

Please test the new `.wskl` live on at least **one different model family** with `rosetta-hub run <skill_slug> --model ... --compare` and include the Hub Capture `%`, safe `--alpha` range, and honest limits in `library/skills/<skill_slug>_v1.md`.

---

## 3. Expanding the Open Map (`hub_v2.whub` & Custom Domain Hubs)

`library/hubs/hub_v1.whub` stays permanently frozen so existing maps and skills never break.

If `rosetta-hub map skill` warns that a specialized concept sits mostly in unmapped space:
1. **Build a custom Hub right away:** Add your own anchor prompts (`my_anchors.txt`) and run `rosetta-hub build-hub --acts ... --anchors my_anchors.txt --rank 64 --out my_hub.whub`.
2. **Propose anchors for `hub_v2.whub`:** Open an issue or PR proposing new public-domain anchor categories (e.g., tool calling, multi-step coding agents, specialized domains) for the next-generation `hub_v2.whub` alongside `hub_v1.whub`.

---

## 4. Code Contributions

- Keep the Rust core (`src/`) **strictly zero-dependency** and `#![forbid(unsafe_code)]`.
- Ensure all checks pass:
  ```bash
  cargo test
  cargo clippy --all-targets -- -D warnings
  python -m py_compile python/rosetta_torch.py
  ```
