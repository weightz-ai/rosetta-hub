# Security Policy & Trust Model

## Trust Boundary for `.whub`, `.wmap`, and `.wskl` Files

1. **CRC-32 is an integrity check, NOT a cryptographic signature.**
   - Every Rosetta Hub binary file includes an IEEE CRC-32 trailer strictly to catch accidental corruption or truncation.
   - Always verify official starter files against [`library/SHA256SUMS.txt`](library/SHA256SUMS.txt) (or commit history/signed release tags) before deploying them in production.
2. **Treat third-party `.wskl` / `.wmap` files like untrusted LoRA adapters.**
   - Rosetta Hub files contain **zero executable code, zero pickle payloads, and zero model weights** — loading them cannot execute arbitrary code.
   - However, because behavioral steering axes are bidirectional, an untrusted `.wskl` file labeled `"honest_fact_checker"` could intentionally carry a negated or adversarial steering vector.
   - Before trusting a community Skill, review its reproducible `rosetta-hub map skill` recipe and run `rosetta-hub run <skill> --model ... --compare` on test prompts (or audit it in read-only `rosetta-hub monitor` mode first).

---

## Built-In Hardening Measures

- **Memory-safe, zero-dependency Rust core:** `#![forbid(unsafe_code)]` across every Rust source file with zero external crates in `Cargo.toml`.
- **Strict deserialization bounds:** Both Rust (`src/formats.rs`) and Python (`python/rosetta_torch.py`) enforce hard file-size and dimension caps, checked remaining-byte arithmetic prior to allocations, rejection of trailing bytes, zero-dimension rejection, and rejection of `NaN`/`Inf` (both `f32` and `bf16`).
- **Safe HuggingFace model loading:** `python/rosetta_torch.py` enforces `use_safetensors=True` and `trust_remote_code=False` explicitly to avoid pickle deserialization (`pytorch_model.bin`) and remote code execution from untrusted model repositories.
- **No shell interpolation or CWD code hijacking:** `rosetta-hub` invokes Python directly via `Command::new`, passes freeform user flags via `--flag=value`, resolves `python/rosetta_torch.py` and `.venv` strictly from `ROSETTA_HOME` or executable ancestors (never an arbitrary working directory), uses private per-run `0700` temp directories cleaned up automatically on drop, and strips terminal control / ANSI escape characters from untrusted file metadata.
- **Offline CSP-locked explorer:** `docs/explorer.html` runs 100% offline with a strict Content-Security-Policy and pure `textContent` DOM rendering (no `innerHTML` interpolation).

---

## Reporting a Vulnerability

If you discover a security bug (parser crash/OOM, path/flag handling issue, or unsafe loader behavior), please report it privately via GitHub Security Advisories on this repository rather than opening a public issue first. We will acknowledge reports promptly and credit reporters on resolution.
