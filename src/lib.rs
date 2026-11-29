//! `rosetta-hub`: An open, zero-dependency Universal Concept Hub for Large Language Models.
//!
//! Maps completely different LLM architectures (`Qwen`, `Mistral/Hermes`, `SmolLM2`, `TinyLlama`,
//! ...) onto one frozen shared coordinate Hub via Generalized Orthogonal Procrustes Analysis:
//!   - **Model Maps (`.wmap`)**: Map any Transformer model onto a frozen Hub in seconds (no training).
//!   - **Portable Skills (`.wskl`)**: Map a behavior or safety gauge ONCE (~47 KB) and apply or
//!     silently monitor it on any mapped model — decoded directly from `.wmap + .wskl` in memory.
//!   - **Unmapped-Space Audit ("Negative of the Highways")**: Iteratively erase mapped axes
//!     `(I - E E^T)` to detect unmapped shared concepts hiding in the orthogonal complement.

#![forbid(unsafe_code)]

pub mod cli;
pub mod crc32;
pub mod formats;
pub mod hub;
pub mod linalg;
