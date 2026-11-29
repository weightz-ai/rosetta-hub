#!/usr/bin/env python3
"""
Rosetta Hub — Plain-PyTorch & HuggingFace Backend (Apache-2.0)

Normally invoked automatically under the hood by the unified `rosetta-hub` CLI,
or runnable directly in Python with zero custom C/CUDA extensions.

Subcommands:
  inspect  <file.whub|wmap|wskl>
      Verify CRC-32 checksum and inspect any Rosetta Hub file (no PyTorch needed).

  capture  --model <hf_id_or_dir> --prompts <prompts.txt> --out <temp.wact>
      Capture post-block last-token residual activations across every decoder layer
      into a temporary CRC-32-verified WACT snapshot.

  run      --model <hf_id_or_dir> --map <model.wmap> --skill <skill.wskl> --prompt <text> [--alpha X] [--compare]
      Decode .wmap + .wskl directly in memory and apply a portable Skill via forward hooks.

  monitor  --model <hf_id_or_dir> --map <model.wmap> --skill <skill.wskl> --prompt <text>
      READ-ONLY LIVE MONITOR (never modifies model activations or outputs!).
      Reads live internal alignment along the loaded Skill gauge plus mapped vs. unmapped energy.

Repository: https://github.com/weightz-ai/rosetta-hub
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import struct
import sys
import unicodedata
import zlib
from pathlib import Path
from typing import Any, List, Optional, Tuple


WACT_MAGIC = b"WACT"
WHUB_MAGIC = b"WHUB"
WMAP_MAGIC = b"WMAP"
WSKL_MAGIC = b"WSKL"

# Hard deserialization safety ceilings matching src/formats.rs
MAX_ARCHIVE_FILE_BYTES = 128 * 1024 * 1024  # 128 MiB (.whub/.wmap/.wskl)
MAX_WACT_FILE_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB (local .wact snapshots)
MAX_STR_LEN = 1024 * 1024  # 1 MiB
MAX_SLICES = 1024
MAX_RANK_K = 4096
MAX_HIDDEN_DIM = 1_048_576
MAX_N_ANCHORS = 1_048_576
MAX_N_LAYERS = 4096
MAX_N_PROMPTS = 1_048_576


def _sanitize_terminal(s: str) -> str:
    """Strip C0/C1 control characters (including ANSI ESC sequences) before printing."""
    out: List[str] = []
    for ch in s:
        if unicodedata.category(ch) == "Cc":
            if ch in ("\n", "\r", "\t"):
                out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def _read_file_capped(path: Path, max_bytes: int) -> bytes:
    with path.open("rb") as f:
        try:
            st = os.fstat(f.fileno())
            if st.st_size > max_bytes:
                raise ValueError(
                    f"File {path} ({st.st_size} bytes) exceeds maximum allowed size ({max_bytes} bytes)"
                )
        except OSError:
            pass
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"File {path} exceeds maximum allowed size ({max_bytes} bytes)")
    return data


class _Reader:
    def __init__(self, body: bytes, tag: str) -> None:
        self.body = body
        self.pos = 4
        self.tag = tag

    def ensure_remaining(self, nbytes: int) -> None:
        if nbytes < 0 or (len(self.body) - self.pos) < nbytes:
            raise ValueError(f"{self.tag}: payload truncated")

    def ensure_exact_remaining(self, nbytes: int) -> None:
        rem = len(self.body) - self.pos
        if nbytes < 0 or rem < nbytes:
            raise ValueError(f"{self.tag}: payload truncated")
        if rem != nbytes:
            raise ValueError(f"{self.tag}: unexpected trailing bytes ({rem - nbytes} extra)")

    def u32(self) -> int:
        self.ensure_remaining(4)
        (v,) = struct.unpack_from("<I", self.body, self.pos)
        self.pos += 4
        return v

    def f32(self) -> float:
        self.ensure_remaining(4)
        (v,) = struct.unpack_from("<f", self.body, self.pos)
        self.pos += 4
        if not math.isfinite(v):
            raise ValueError(f"{self.tag}: contains non-finite float (NaN/Inf)")
        return v

    def f32_array(self, count: int) -> Tuple[float, ...]:
        nbytes = count * 4
        self.ensure_remaining(nbytes)
        vals = struct.unpack_from(f"<{count}f", self.body, self.pos)
        self.pos += nbytes
        for v in vals:
            if not math.isfinite(v):
                raise ValueError(f"{self.tag}: array contains non-finite float (NaN/Inf)")
        return vals

    def bf16_array(self, count: int) -> Tuple[int, ...]:
        nbytes = count * 2
        self.ensure_remaining(nbytes)
        vals = struct.unpack_from(f"<{count}H", self.body, self.pos)
        self.pos += nbytes
        for bits in vals:
            if (bits & 0x7F80) == 0x7F80:
                raise ValueError(f"{self.tag}: array contains non-finite BF16 value (NaN/Inf)")
        return vals

    def string(self) -> str:
        length = self.u32()
        if length > MAX_STR_LEN:
            raise ValueError(f"{self.tag}: string length {length} exceeds cap {MAX_STR_LEN}")
        self.ensure_remaining(length)
        s = self.body[self.pos : self.pos + length].decode("utf-8")
        self.pos += length
        return s


def _verify_crc(raw: bytes, expected_magic: bytes, tag: str) -> bytes:
    if len(raw) < 12:
        raise ValueError(f"{tag}: file truncated (< 12 bytes)")
    body = raw[:-4]
    (want,) = struct.unpack_from("<I", raw, len(raw) - 4)
    got = zlib.crc32(body) & 0xFFFFFFFF
    if got != want:
        raise ValueError(f"{tag}: CRC-32 mismatch (got 0x{got:08x}, expected 0x{want:08x})")
    if body[:4] != expected_magic:
        raise ValueError(f"{tag}: invalid magic header {body[:4]!r}")
    return body


def _bf16_u16_to_f32_list(vals: Tuple[int, ...]) -> List[float]:
    return [struct.unpack("<f", struct.pack("<I", b << 16))[0] for b in vals]


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


@dataclasses.dataclass
class WactArchive:
    model_name: str
    n_prompts: int
    n_layers: int
    hidden_dim: int
    data: Tuple[float, ...]


@dataclasses.dataclass
class WhubSlice:
    depth_frac: float
    consensus_z: Tuple[float, ...]


@dataclasses.dataclass
class WhubArchive:
    hub_id: str
    anchors_crc32: int
    n_anchors: int
    rank_k: int
    ref_models: str
    slices: List[WhubSlice]


@dataclasses.dataclass
class WmapSlice:
    depth_frac: float
    layer_idx: int
    rms: float
    cka_score: float
    heldout_top1_pct: float
    heldout_top5_pct: float
    mean: Tuple[float, ...]
    encoder_bf16: Tuple[int, ...]


@dataclasses.dataclass
class WmapArchive:
    hub_id: str
    anchors_crc32: int
    model_name: str
    n_layers_model: int
    hidden_dim: int
    rank_k: int
    slices: List[WmapSlice]


@dataclasses.dataclass
class WsklSlice:
    depth_frac: float
    rel_bias_strength: float
    b_hub: Tuple[float, ...]
    w_hub: Tuple[float, ...]


@dataclasses.dataclass
class WsklArchive:
    hub_id: str
    anchors_crc32: int
    skill_name: str
    description: str
    source_model: str
    rank_k: int
    op_rank: int
    safe_alpha_min: float
    safe_alpha_max: float
    default_alpha: float
    slices: List[WsklSlice]


def read_wact(path: Path) -> WactArchive:
    body = _verify_crc(_read_file_capped(path, MAX_WACT_FILE_BYTES), WACT_MAGIC, "WACT")
    r = _Reader(body, "WACT")
    ver = r.u32()
    if ver != 1:
        raise ValueError(f"Unsupported WACT version {ver}")
    model_name = r.string()
    n_prompts = r.u32()
    n_layers = r.u32()
    hidden_dim = r.u32()
    if not (1 <= n_prompts <= MAX_N_PROMPTS):
        raise ValueError(f"WACT invalid n_prompts {n_prompts}")
    if not (1 <= n_layers <= MAX_N_LAYERS):
        raise ValueError(f"WACT invalid n_layers {n_layers}")
    if not (1 <= hidden_dim <= MAX_HIDDEN_DIM):
        raise ValueError(f"WACT invalid hidden_dim {hidden_dim}")
    n_elems = n_prompts * n_layers * hidden_dim
    r.ensure_exact_remaining(n_elems * 4)
    data = r.f32_array(n_elems)
    return WactArchive(model_name, n_prompts, n_layers, hidden_dim, data)


def write_wact(
    path: Path,
    model_name: str,
    n_prompts: int,
    n_layers: int,
    hidden_dim: int,
    flat_f32_bytes: bytes,
) -> int:
    expected = n_prompts * n_layers * hidden_dim * 4
    if len(flat_f32_bytes) != expected:
        raise ValueError(f"WACT payload size mismatch: got {len(flat_f32_bytes)}, want {expected}")
    header = (
        WACT_MAGIC
        + struct.pack("<I", 1)
        + _pack_str(model_name)
        + struct.pack("<III", n_prompts, n_layers, hidden_dim)
    )
    body = header + flat_f32_bytes
    csum = zlib.crc32(body) & 0xFFFFFFFF
    out = body + struct.pack("<I", csum)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Refusing to write WACT through symlink: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(path), flags, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(out)
    return len(out)


def read_whub(path: Path) -> WhubArchive:
    body = _verify_crc(_read_file_capped(path, MAX_ARCHIVE_FILE_BYTES), WHUB_MAGIC, "WHUB")
    r = _Reader(body, "WHUB")
    ver = r.u32()
    if ver != 1:
        raise ValueError(f"Unsupported WHUB version {ver}")
    hub_id = r.string()
    anchors_crc32 = r.u32()
    n_anchors = r.u32()
    rank_k = r.u32()
    ref_models = r.string()
    n_slices = r.u32()
    if not (1 <= n_anchors <= MAX_N_ANCHORS):
        raise ValueError(f"WHUB invalid n_anchors {n_anchors}")
    if not (1 <= rank_k <= MAX_RANK_K):
        raise ValueError(f"WHUB invalid rank_k {rank_k}")
    if not (1 <= n_slices <= MAX_SLICES):
        raise ValueError(f"WHUB invalid n_slices {n_slices}")
    elems = n_anchors * rank_k
    r.ensure_exact_remaining(n_slices * (4 + elems * 4))
    slices = []
    for _ in range(n_slices):
        depth_frac = r.f32()
        consensus_z = r.f32_array(elems)
        slices.append(WhubSlice(depth_frac, consensus_z))
    return WhubArchive(hub_id, anchors_crc32, n_anchors, rank_k, ref_models, slices)


def read_wmap(path: Path) -> WmapArchive:
    body = _verify_crc(_read_file_capped(path, MAX_ARCHIVE_FILE_BYTES), WMAP_MAGIC, "WMAP")
    r = _Reader(body, "WMAP")
    ver = r.u32()
    if ver != 1:
        raise ValueError(f"Unsupported WMAP version {ver}")
    hub_id = r.string()
    anchors_crc32 = r.u32()
    model_name = r.string()
    n_layers_model = r.u32()
    hidden_dim = r.u32()
    rank_k = r.u32()
    n_slices = r.u32()
    if not (1 <= n_layers_model <= MAX_N_LAYERS):
        raise ValueError(f"WMAP invalid n_layers_model {n_layers_model}")
    if not (1 <= hidden_dim <= MAX_HIDDEN_DIM):
        raise ValueError(f"WMAP invalid hidden_dim {hidden_dim}")
    if not (1 <= rank_k <= MAX_RANK_K):
        raise ValueError(f"WMAP invalid rank_k {rank_k}")
    if not (1 <= n_slices <= MAX_SLICES):
        raise ValueError(f"WMAP invalid n_slices {n_slices}")
    enc_len = hidden_dim * rank_k
    r.ensure_exact_remaining(n_slices * (24 + hidden_dim * 4 + enc_len * 2))
    slices = []
    for _ in range(n_slices):
        depth_frac = r.f32()
        layer_idx = r.u32()
        if layer_idx >= n_layers_model:
            raise ValueError(
                f"WMAP layer_idx {layer_idx} out of bounds for n_layers_model {n_layers_model}"
            )
        rms = r.f32()
        if rms <= 0.0:
            raise ValueError(f"WMAP invalid non-positive rms {rms}")
        cka_score = r.f32()
        heldout_top1 = r.f32()
        heldout_top5 = r.f32()
        mean = r.f32_array(hidden_dim)
        enc = r.bf16_array(enc_len)
        slices.append(
            WmapSlice(
                depth_frac, layer_idx, rms, cka_score, heldout_top1, heldout_top5, mean, enc
            )
        )
    return WmapArchive(
        hub_id, anchors_crc32, model_name, n_layers_model, hidden_dim, rank_k, slices
    )


def read_wskl(path: Path) -> WsklArchive:
    body = _verify_crc(_read_file_capped(path, MAX_ARCHIVE_FILE_BYTES), WSKL_MAGIC, "WSKL")
    r = _Reader(body, "WSKL")
    ver = r.u32()
    if ver != 1:
        raise ValueError(f"Unsupported WSKL version {ver}")
    hub_id = r.string()
    anchors_crc32 = r.u32()
    skill_name = r.string()
    description = r.string()
    source_model = r.string()
    rank_k = r.u32()
    op_rank = r.u32()
    safe_alpha_min = r.f32()
    safe_alpha_max = r.f32()
    default_alpha = r.f32()
    n_slices = r.u32()
    if not (1 <= rank_k <= MAX_RANK_K):
        raise ValueError(f"WSKL invalid rank_k {rank_k}")
    if not (1 <= op_rank <= rank_k):
        raise ValueError(f"WSKL invalid op_rank {op_rank} for rank_k {rank_k}")
    if not (1 <= n_slices <= MAX_SLICES):
        raise ValueError(f"WSKL invalid n_slices {n_slices}")
    if safe_alpha_min > safe_alpha_max:
        raise ValueError("WSKL safe_alpha_min > safe_alpha_max")
    w_len = rank_k * rank_k
    r.ensure_exact_remaining(n_slices * (8 + (rank_k + w_len) * 4))
    slices = []
    for _ in range(n_slices):
        depth_frac = r.f32()
        rel_bias = r.f32()
        b_hub = r.f32_array(rank_k)
        w_hub = r.f32_array(w_len)
        slices.append(WsklSlice(depth_frac, rel_bias, b_hub, w_hub))
    return WsklArchive(
        hub_id,
        anchors_crc32,
        skill_name,
        description,
        source_model,
        rank_k,
        op_rank,
        safe_alpha_min,
        safe_alpha_max,
        default_alpha,
        slices,
    )


def _find_decoder_layers(model: Any) -> Any:
    for chain in (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "decoder", "layers"),
        ("language_model", "model", "layers"),
    ):
        cur = model
        ok = True
        for attr in chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return cur
    raise RuntimeError(
        "Could not locate transformer decoder layers on this model. "
        "Supported layouts: model.layers, transformer.h, gpt_neox.layers."
    )


def _format_prompt(tokenizer: Any, prompt: str, sys_prompt: Optional[str] = None) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": prompt})
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            if sys_prompt:
                merged = f"{sys_prompt}\n\n{prompt}"
                return tokenizer.apply_chat_template(
                    [{"role": "user", "content": merged}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
    return f"{sys_prompt}\n\n{prompt}" if sys_prompt else prompt


def _load_hf_model(model_id: str, device: str, dtype_str: str) -> Tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map[dtype_str]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "use_safetensors": True,
        "trust_remote_code": False,
    }
    if device == "auto":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", **load_kwargs
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).to(device)
    model.eval()
    return torch, tokenizer, model


def _bf16_u16_to_torch(torch: Any, vals: Tuple[int, ...], shape: Tuple[int, ...], device: Any) -> Any:
    raw_i32 = torch.tensor(vals, dtype=torch.int32, device=device)
    return (raw_i32 << 16).view(torch.float32).reshape(shape)


def _decode_in_memory(
    torch: Any, wmap: WmapArchive, wskl: WsklArchive, layers: Any
) -> Tuple[str, List[Tuple[int, Any, Any, Any, Any]]]:
    if wmap.hub_id != wskl.hub_id or wmap.anchors_crc32 != wskl.anchors_crc32:
        raise ValueError(
            f"Hub mismatch: map is for '{_sanitize_terminal(wmap.hub_id)}' (0x{wmap.anchors_crc32:08x}) "
            f"but skill is for '{_sanitize_terminal(wskl.hub_id)}' (0x{wskl.anchors_crc32:08x})"
        )
    if wmap.rank_k != wskl.rank_k or len(wmap.slices) != len(wskl.slices):
        raise ValueError("Model map and skill rank/slice count mismatch")

    d_s = wmap.hidden_dim
    k = wmap.rank_k
    r_eff = max(1, min(wskl.op_rank, k))

    grouped: dict[int, List[int]] = {}
    for si, sl in enumerate(wmap.slices):
        grouped.setdefault(sl.layer_idx, []).append(si)
    n_inj = float(max(len(grouped), 1))

    decoded_layers: List[Tuple[int, Any, Any, Any, Any]] = []
    n_model_layers = len(layers)
    for layer_idx in sorted(grouped.keys()):
        if not (0 <= layer_idx < n_model_layers):
            raise ValueError(
                f"Map layer_idx {layer_idx} out of bounds for loaded model ({n_model_layers} layers)"
            )
        sidxs = grouped[layer_idx]
        inv_g = 1.0 / len(sidxs)
        dev = next(layers[layer_idx].parameters()).device
        first_sl = wmap.slices[sidxs[0]]
        enc0 = _bf16_u16_to_torch(torch, first_sl.encoder_bf16, (d_s, k), dev)

        b_full = torch.zeros(d_s, dtype=torch.float32, device=dev)
        mean_avg = torch.zeros(d_s, dtype=torch.float32, device=dev)
        w_hub_avg = torch.zeros((k, k), dtype=torch.float32, device=dev)

        for si in sidxs:
            asl = wmap.slices[si]
            csl = wskl.slices[si]
            enc_i = _bf16_u16_to_torch(torch, asl.encoder_bf16, (d_s, k), dev)
            b_hub = torch.tensor(csl.b_hub, dtype=torch.float32, device=dev)
            b_raw = torch.matmul(enc_i, b_hub)
            b_norm = float(b_raw.norm().clamp_min(1e-12).item())
            scale = (csl.rel_bias_strength * asl.rms) / b_norm
            b_full = b_full + b_raw * (scale * inv_g)
            mean_avg = mean_avg + torch.tensor(asl.mean, dtype=torch.float32, device=dev) * inv_g
            w_hub_avg = (
                w_hub_avg
                + torch.tensor(csl.w_hub, dtype=torch.float32, device=dev).reshape(k, k) * inv_g
            )

        u_h, s_h, vh_h = torch.linalg.svd(w_hub_avg, full_matrices=False)
        u_s = torch.matmul(enc0, u_h[:, :r_eff])
        v_s = torch.matmul(enc0, vh_h[:r_eff, :].transpose(0, 1))
        clamped_s = s_h[:r_eff].clamp(max=0.65) / n_inj
        u_scaled = u_s * clamped_s.view(1, -1)
        decoded_layers.append((layer_idx, b_full / n_inj, mean_avg, u_scaled, v_s))

    label = (
        f"Rosetta Skill '{_sanitize_terminal(wskl.skill_name)}' "
        f"[from {_sanitize_terminal(wskl.source_model)}] -> {_sanitize_terminal(wmap.model_name)} "
        f"({len(decoded_layers)} layers, hub={_sanitize_terminal(wmap.hub_id)})"
    )
    return label, decoded_layers


def cmd_inspect(args: argparse.Namespace) -> None:
    path = Path(args.file)
    with path.open("rb") as f:
        magic = f.read(4)
    if len(magic) < 4:
        raise ValueError("File too small (< 4 bytes)")
    size_bytes = path.stat().st_size
    if magic == WHUB_MAGIC:
        h = read_whub(path)
        depths = ", ".join(f"{s.depth_frac * 100:.0f}%" for s in h.slices)
        print(
            f"WHUB v1 (CRC-32 OK | {size_bytes/1024:.1f} KB)\n"
            f"  hub_id:     {_sanitize_terminal(h.hub_id)}\n"
            f"  anchors:    {h.n_anchors} prompts (CRC 0x{h.anchors_crc32:08x})\n"
            f"  rank_k:     {h.rank_k}\n"
            f"  ref_models: {_sanitize_terminal(h.ref_models)}\n"
            f"  slices:     {len(h.slices)} [{depths}]"
        )
    elif magic == WMAP_MAGIC:
        a = read_wmap(path)
        print(
            f"WMAP v1 (CRC-32 OK | {size_bytes/1024:.1f} KB)\n"
            f"  model:      {_sanitize_terminal(a.model_name)} ({a.n_layers_model}L, d={a.hidden_dim})\n"
            f"  hub_id:     {_sanitize_terminal(a.hub_id)} (anchors CRC 0x{a.anchors_crc32:08x}, k={a.rank_k})\n"
            f"  slices:     {len(a.slices)}"
        )
        for s in a.slices:
            print(
                f"    depth {s.depth_frac*100:4.0f}% -> L{s.layer_idx:2d} | "
                f"CKA={s.cka_score:.4f} | heldout Top-1={s.heldout_top1_pct:5.1f}% "
                f"Top-5={s.heldout_top5_pct:5.1f}% | rms={s.rms:.2f}"
            )
    elif magic == WSKL_MAGIC:
        c = read_wskl(path)
        print(
            f"WSKL v1 (CRC-32 OK | {size_bytes/1024:.1f} KB)\n"
            f"  skill:      {_sanitize_terminal(c.skill_name)}\n"
            f"  desc:       {_sanitize_terminal(c.description)}\n"
            f"  source:     {_sanitize_terminal(c.source_model)}\n"
            f"  hub_id:     {_sanitize_terminal(c.hub_id)} (anchors CRC 0x{c.anchors_crc32:08x}, k={c.rank_k}, op_rank={c.op_rank})\n"
            f"  safe_alpha: {c.safe_alpha_min:.2f} .. {c.safe_alpha_max:.2f} (default {c.default_alpha:.2f})\n"
            f"  slices:     {len(c.slices)}"
        )
    elif magic == WACT_MAGIC:
        w = read_wact(path)
        print(
            f"WACT v1 (CRC-32 OK | {size_bytes/1e6:.2f} MB)\n"
            f"  model:      {_sanitize_terminal(w.model_name)}\n"
            f"  shape:      [{w.n_prompts} prompts x {w.n_layers} layers x {w.hidden_dim} hidden_dim]"
        )
    else:
        raise ValueError(f"Unknown Rosetta Hub file magic: {magic!r}")


def cmd_capture(args: argparse.Namespace) -> None:
    if args.max_seq <= 0:
        raise ValueError("--max-seq must be > 0")
    prompts = [
        line.strip()
        for line in Path(args.prompts).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not prompts:
        raise ValueError(f"No non-empty prompts found in {args.prompts}")

    torch, tokenizer, model = _load_hf_model(args.model, args.device, args.dtype)
    model_name = args.model_name or Path(args.model).name
    layers = _find_decoder_layers(model)
    n_layers = len(layers)
    hidden_dim = int(model.config.hidden_size)
    input_device = next(model.parameters()).device

    chunks: List[bytes] = []
    with torch.no_grad():
        for idx, p in enumerate(prompts, start=1):
            text = _format_prompt(tokenizer, p, args.sys_prompt)
            enc = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=args.max_seq
            ).to(input_device)
            out = model(**enc, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states[1 : n_layers + 1]
            per_layer = torch.stack([h[0, -1, :].float().cpu() for h in hs], dim=0).contiguous()
            chunks.append(per_layer.numpy().astype("<f4", copy=False).tobytes())
            if idx % 32 == 0 or idx == len(prompts):
                print(f"  [capture] {idx}/{len(prompts)} prompts ({n_layers}L x d={hidden_dim})")

    write_wact(Path(args.out), model_name, len(prompts), n_layers, hidden_dim, b"".join(chunks))


def cmd_run(args: argparse.Namespace) -> None:
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be > 0")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        raise ValueError("--temperature must be a finite number >= 0")
    wmap = read_wmap(Path(args.map))
    wskl = read_wskl(Path(args.skill))
    alpha_val = wskl.default_alpha if args.alpha is None else args.alpha
    if not math.isfinite(alpha_val):
        raise ValueError("--alpha must be a finite number")

    torch, tokenizer, model = _load_hf_model(args.model, args.device, args.dtype)
    layers = _find_decoder_layers(model)
    if int(model.config.hidden_size) != wmap.hidden_dim:
        raise ValueError(
            f"Model hidden_size ({model.config.hidden_size}) != map hidden_dim ({wmap.hidden_dim})"
        )

    label, layer_ops = _decode_in_memory(torch, wmap, wskl, layers)

    input_device = next(model.parameters()).device
    text = _format_prompt(tokenizer, args.prompt, args.sys_prompt)
    enc = tokenizer(text, return_tensors="pt").to(input_device)
    prompt_len = enc["input_ids"].shape[1]

    def generate_once(alpha: float) -> str:
        handles = []
        if abs(alpha) > 1e-8:
            for layer_idx, bias_t, mean_t, u_t, v_t in layer_ops:
                blk = layers[layer_idx]

                def _make_hook(b: Any, m: Any, u: Any, v: Any, a: float) -> Any:
                    def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
                        is_tuple = isinstance(output, tuple)
                        h = output[0] if is_tuple else output
                        orig_dtype = h.dtype
                        hf = h.float()
                        delta = b.view(1, 1, -1)
                        if u is not None and v is not None:
                            proj = torch.matmul(hf - m.view(1, 1, -1), v)
                            delta = delta + torch.matmul(proj, u.transpose(0, 1))
                        h_new = (hf + a * delta).to(orig_dtype)
                        return (h_new,) + output[1:] if is_tuple else h_new

                    return _hook

                handles.append(blk.register_forward_hook(_make_hook(bias_t, mean_t, u_t, v_t, alpha)))
        try:
            with torch.no_grad():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.temperature > 0.0,
                    temperature=args.temperature if args.temperature > 0.0 else None,
                    pad_token_id=tokenizer.eos_token_id,
                )
        finally:
            for h in handles:
                h.remove()
        return tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True).strip()

    print(label)
    if args.compare:
        print("\n--- BASELINE (alpha = 0.00) ---")
        print(generate_once(0.0))
    print(f"\n--- SKILL ACTIVE (alpha = {alpha_val:+.2f}) ---")
    print(generate_once(alpha_val))


def cmd_monitor(args: argparse.Namespace) -> None:
    """Read-only live monitor — NEVER modifies any model activation or output token."""
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be > 0")
    wmap = read_wmap(Path(args.map))
    wskl = read_wskl(Path(args.skill))
    if wmap.hub_id != wskl.hub_id or wmap.anchors_crc32 != wskl.anchors_crc32:
        raise ValueError(
            f"Hub mismatch: map '{_sanitize_terminal(wmap.hub_id)}' (0x{wmap.anchors_crc32:08x}) "
            f"!= skill '{_sanitize_terminal(wskl.hub_id)}' (0x{wskl.anchors_crc32:08x})"
        )
    if wmap.rank_k != wskl.rank_k or len(wmap.slices) != len(wskl.slices):
        raise ValueError(
            f"Map/skill shape mismatch: rank_k ({wmap.rank_k} vs {wskl.rank_k}) "
            f"or slices ({len(wmap.slices)} vs {len(wskl.slices)})"
        )

    torch, tokenizer, model = _load_hf_model(args.model, args.device, args.dtype)
    layers = _find_decoder_layers(model)
    n_model_layers = len(layers)
    if int(model.config.hidden_size) != wmap.hidden_dim:
        raise ValueError(
            f"Model hidden_size ({model.config.hidden_size}) != map hidden_dim ({wmap.hidden_dim})"
        )

    monitored: List[Tuple[int, float, Any, Any, Any]] = []
    seen_layers = set()
    for a_sl, c_sl in zip(wmap.slices, wskl.slices):
        if not (0 <= a_sl.layer_idx < n_model_layers):
            raise ValueError(
                f"Map layer_idx {a_sl.layer_idx} out of bounds for loaded model ({n_model_layers} layers)"
            )
        if a_sl.layer_idx in seen_layers:
            continue
        seen_layers.add(a_sl.layer_idx)
        dev = next(layers[a_sl.layer_idx].parameters()).device
        mean_t = torch.tensor(a_sl.mean, dtype=torch.float32, device=dev)
        enc_t = _bf16_u16_to_torch(torch, a_sl.encoder_bf16, (wmap.hidden_dim, wmap.rank_k), dev)
        b_t = torch.tensor(c_sl.b_hub, dtype=torch.float32, device=dev)
        b_unit = b_t / b_t.norm().clamp_min(1e-12)
        monitored.append((a_sl.layer_idx, a_sl.depth_frac, mean_t, enc_t, b_unit))

    stats = {
        li: {"cos_sum": 0.0, "hub_frac_sum": 0.0, "neg_frac_sum": 0.0, "n": 0, "depth": df}
        for li, df, _, _, _ in monitored
    }

    handles = []
    for li, _df, mean_t, enc_t, b_unit in monitored:
        def _make_read_only_hook(layer_idx: int, m: Any, e: Any, bu: Any) -> Any:
            def _hook(_mod: Any, _inp: Any, output: Any) -> None:
                h = output[0] if isinstance(output, tuple) else output
                x = h[0, -1, :].detach().float() - m
                x_sq = float(torch.dot(x, x).item())
                if x_sq < 1e-12:
                    return None
                z = torch.matmul(e.transpose(0, 1), x)
                z_sq = float(torch.dot(z, z).item())
                hub_frac = min(1.0, max(0.0, z_sq / x_sq))
                neg_frac = max(0.0, 1.0 - hub_frac)
                z_norm = math.sqrt(max(z_sq, 1e-12))
                cos_axis = float(torch.dot(z, bu).item()) / z_norm
                st = stats[layer_idx]
                st["cos_sum"] += cos_axis
                st["hub_frac_sum"] += hub_frac
                st["neg_frac_sum"] += neg_frac
                st["n"] += 1
                return None

            return _hook

        handles.append(
            layers[li].register_forward_hook(_make_read_only_hook(li, mean_t, enc_t, b_unit))
        )

    input_device = next(model.parameters()).device
    text = _format_prompt(tokenizer, args.prompt, args.sys_prompt)
    enc = tokenizer(text, return_tensors="pt").to(input_device)
    prompt_len = enc["input_ids"].shape[1]

    try:
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        for h in handles:
            h.remove()

    reply = tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True).strip()
    print("=== READ-ONLY LIVE MONITOR (Zero Changes to Model Output) ===")
    print(f"  Model:     {_sanitize_terminal(wmap.model_name)}")
    print(f"  Hub:       {_sanitize_terminal(wmap.hub_id)} (k={wmap.rank_k})")
    print(
        f"  Skill:     {_sanitize_terminal(wskl.skill_name)} "
        f"(mapped from {_sanitize_terminal(wskl.source_model)})"
    )
    print(f"\n--- MODEL OUTPUT (100% UNMODIFIED) ---\n{reply}\n")
    print("--- INTERNAL CONCEPT READOUT ---")
    mean_cos = 0.0
    mean_neg = 0.0
    for li, st in stats.items():
        n = max(st["n"], 1)
        c = st["cos_sum"] / n
        hf = 100.0 * st["hub_frac_sum"] / n
        nf = 100.0 * st["neg_frac_sum"] / n
        mean_cos += c
        mean_neg += nf
        bar = "+" * int(max(0.0, c) * 20) if c >= 0 else "-" * int(max(0.0, -c) * 20)
        print(
            f"  Layer {li:2d} (depth {st['depth']*100:2.0f}%) | "
            f"Gauge score = {c:+.4f} [{bar:<10}] | "
            f"Mapped energy = {hf:5.1f}% | Unmapped energy = {nf:5.1f}%"
        )
    mean_cos /= max(len(stats), 1)
    mean_neg /= max(len(stats), 1)
    print(
        f"\n  SUMMARY: Mean '{_sanitize_terminal(wskl.skill_name)}' score = {mean_cos:+.4f} | "
        f"Mean Unmapped energy = {mean_neg:.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rosetta_torch.py",
        description="Plain-PyTorch & HuggingFace backend for Rosetta Hub (.whub/.wmap/.wskl).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect and verify CRC-32 of any Rosetta Hub file")
    p_ins.add_argument("file", help="Path to .whub, .wmap, or .wskl file")
    p_ins.set_defaults(func=cmd_inspect)

    p_cap = sub.add_parser("capture", help="Capture temporary .wact snapshot from a HuggingFace LLM")
    p_cap.add_argument("--model", required=True, help="HF model ID or local path")
    p_cap.add_argument("--prompts", required=True, help="Path to prompts file (1 prompt/line)")
    p_cap.add_argument("--out", required=True, help="Output temporary .wact path")
    p_cap.add_argument("--model-name", default=None, help="Override display name")
    p_cap.add_argument("--sys-prompt", default=None, help="Optional system prompt")
    p_cap.add_argument("--max-seq", type=int, default=256)
    p_cap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p_cap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_cap.set_defaults(func=cmd_capture)

    p_run = sub.add_parser(
        "run",
        help="Decode .wmap + .wskl directly in memory and run a Skill on any HuggingFace LLM",
    )
    p_run.add_argument("--model", required=True, help="HF model ID or local path")
    p_run.add_argument("--map", required=True, help="Target model .wmap file")
    p_run.add_argument("--skill", required=True, help="Portable .wskl Skill file")
    p_run.add_argument("--prompt", required=True, help="User prompt text")
    p_run.add_argument("--sys-prompt", default=None, help="Optional system prompt")
    p_run.add_argument(
        "--alpha", type=float, default=None, help="Skill strength (defaults to skill default)"
    )
    p_run.add_argument("--max-new-tokens", type=int, default=160)
    p_run.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy decoding")
    p_run.add_argument("--compare", action="store_true", help="Print Baseline vs Skill side by side")
    p_run.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p_run.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_run.set_defaults(func=cmd_run)

    p_mon = sub.add_parser(
        "monitor", help="Read-only live monitor (never edits activations or outputs)"
    )
    p_mon.add_argument("--model", required=True, help="HF model ID or local path")
    p_mon.add_argument("--map", required=True, help="Target model .wmap file")
    p_mon.add_argument("--skill", required=True, help="Portable .wskl Skill gauge")
    p_mon.add_argument("--prompt", required=True, help="User prompt text")
    p_mon.add_argument("--sys-prompt", default=None, help="Optional system prompt")
    p_mon.add_argument("--max-new-tokens", type=int, default=120)
    p_mon.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p_mon.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_mon.set_defaults(func=cmd_monitor)

    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
