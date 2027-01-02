"""Fovea v1.0 single-bundle artifact format (`fovea_bundle_v1`) + zero-bnb pure-PyTorch NF4 packer.

Layout (compatible with HuggingFace Hub, 3B / Lite-1B, HF BF16 and Packed NF4):
  <bundle_dir>/
    fovea_manifest.json        # ~15-line pure-scalar single source of truth (schema_version=1)
    fovea_heads.safetensors    # flat `head.*` (+ optional `retriever.*`) real tensors
    config.json + tokenizer.*  # standard HF LlamaModel metadata
    [NF4] backbone_nf4.safetensors  # 1 shared quant_map + 1 shared nested_quant_map + __metadata__
    [NF4] embed_int8.safetensors    # standalone per-row INT8 embedding (zero-copy via safe_open.get_slice)
    [HF ] model.safetensors (+ index)
    SHA256SUMS                 # covers all bundle artifacts
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save

from fovea.v1 import ExpectileSafetyPolicy, FoveaV1Head, FoveaV1HeadConfig

# Authoritative 16-entry NormalFloat4 lookup table (Dettmers et al., QLoRA 2023)
NF4_QUANT_MAP: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

MANIFEST_FILENAME = "fovea_manifest.json"


def make_nested_quant_map() -> torch.Tensor:
    """Standard 256-entry symmetric linear lookup map on [-1, 1] for double quantization."""
    return torch.linspace(-1.0, 1.0, 256, dtype=torch.float32)


def quantize_nf4_pure_torch(
    w_fp: torch.Tensor,
    *,
    blocksize: int = 64,
    nested_blocksize: int = 256,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Zero-bitsandbytes pure-PyTorch NF4 double-quantization (runs on CPU or any GPU).

    Returns `(tensors, layer_meta)` where `tensors` contains ONLY the 3 per-layer packed tensors
    (`weight`, `absmax`, `nested_absmax`) — shared LUTs live once per file!
    """
    out_f, in_f = int(w_fp.shape[0]), int(w_fp.shape[1])
    wf = w_fp.detach().to(dtype=torch.float32)
    flat = wf.reshape(-1, blocksize)
    absmax = flat.abs().amax(dim=-1).clamp(min=1e-12)
    norm = (flat / absmax.unsqueeze(-1)).clamp(-1.0, 1.0)

    qmap = torch.tensor(NF4_QUANT_MAP, device=wf.device, dtype=torch.float32)
    mids = 0.5 * (qmap[:-1] + qmap[1:])
    idx = torch.bucketize(norm, mids).to(torch.uint8).reshape(-1, 2)
    packed = ((idx[:, 0] << 4) | idx[:, 1]).contiguous()

    # Double quantization of block absmax values (dynamically pick largest power-of-2 divisor <= nested_blocksize)
    nested_offset = float(absmax.mean().item())
    centered = absmax - nested_offset
    eff_nb = int(nested_blocksize)
    while eff_nb > 1 and (absmax.numel() % eff_nb != 0):
        eff_nb //= 2
    c_blocks = centered.reshape(-1, eff_nb)
    nested_absmax = c_blocks.abs().amax(dim=-1).clamp(min=1e-12)
    c_norm = (c_blocks / nested_absmax.unsqueeze(-1)).clamp(-1.0, 1.0)
    nqmap = make_nested_quant_map().to(wf.device)
    nmids = 0.5 * (nqmap[:-1] + nqmap[1:])
    absmax_q = torch.bucketize(c_norm, nmids).to(torch.uint8).reshape(-1).contiguous()

    tensors = {
        "weight": packed.cpu(),
        "absmax": absmax_q.cpu(),
        "nested_absmax": nested_absmax.to(torch.float32).cpu().contiguous(),
    }
    meta = {
        "shape": [out_f, in_f],
        "blocksize": int(blocksize),
        "nested_blocksize": eff_nb,
        "nested_offset": nested_offset,
    }
    return tensors, meta


def quantize_int8_per_row(w_fp: torch.Tensor) -> dict[str, torch.Tensor]:
    """Symmetric per-row INT8 quantization (`weight_int8 [out, in]` + FP32 `scales [out]`) for zero-QAT W8A8."""
    wf = w_fp.detach().to(torch.float32).cpu().contiguous()
    scales = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    w_i8 = torch.round(wf / scales.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()
    return {
        "weight_int8": w_i8,
        "scales": scales.to(torch.float32).contiguous(),
    }


def quantize_embed_int8(embed_weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-row symmetric INT8 quantization of `embed_tokens` for zero-copy CPU mmap."""
    ef = embed_weight.detach().to(torch.float32).cpu()
    scales = (ef.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    w_i8 = torch.round(ef / scales.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()
    return {
        "weight_int8": w_i8,
        "scales": scales.to(torch.float16).contiguous(),
    }


class SafeOpenInt8Embedding:
    """True zero-copy OS-mmap CPU INT8 embedding table over `embed_int8.safetensors` (~0 MB anon RSS)."""

    def __init__(self, embed_safetensors: Path) -> None:
        self.path = Path(embed_safetensors)
        with open(self.path, "rb") as fp:
            hdr_len = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hdr_len))
            data_off = 8 + hdr_len
        w_meta = hdr["weight_int8"]
        s_meta = hdr["scales"]
        if w_meta.get("dtype") != "I8":
            raise ValueError(f"Expected I8 weight_int8 in {self.path}, got {w_meta.get('dtype')}")
        s_dtype_map = {"F16": np.float16, "F32": np.float32}
        if s_meta.get("dtype") not in s_dtype_map:
            raise ValueError(f"Unsupported scales dtype in {self.path}: {s_meta.get('dtype')}")
        self._weight_i8: np.memmap = np.memmap(
            self.path,
            dtype=np.int8,
            mode="r",
            offset=data_off + int(w_meta["data_offsets"][0]),
            shape=tuple(int(d) for d in w_meta["shape"]),
        )
        scales_mm = np.memmap(
            self.path,
            dtype=s_dtype_map[s_meta["dtype"]],
            mode="r",
            offset=data_off + int(s_meta["data_offsets"][0]),
            shape=tuple(int(d) for d in s_meta["shape"]),
        )
        self.scales = np.array(scales_mm, dtype=np.float32, copy=True)
        self.vocab_size, self.hidden_size = int(self._weight_i8.shape[0]), int(self._weight_i8.shape[1])

    def embed_to_device(self, input_ids_cpu: torch.Tensor, device: str, dtype: torch.dtype) -> torch.Tensor:
        if input_ids_cpu.ndim == 1:
            bsz, seq_len = 1, int(input_ids_cpu.shape[0])
        else:
            bsz, seq_len = int(input_ids_cpu.shape[0]), int(input_ids_cpu.shape[1])
        flat = input_ids_cpu.reshape(-1).numpy()
        uniq, inv = np.unique(flat, return_inverse=True)
        q_u = torch.from_numpy(np.array(self._weight_i8[uniq], copy=True)).to(device=device)
        s_u = torch.from_numpy(np.array(self.scales[uniq], copy=True)).to(device=device)
        emb_u = q_u.to(dtype) * s_u.to(dtype).unsqueeze(-1)
        inv_dev = torch.from_numpy(inv).to(device=device, dtype=torch.long)
        return emb_u.index_select(0, inv_dev).view(bsz, seq_len, self.hidden_size)


class MmapInt8EmbeddingModule(torch.nn.Module):
    """Drop-in `nn.Module` adapter wrapping `SafeOpenInt8Embedding` for zero-VRAM `LlamaModel.embed_tokens`."""

    def __init__(self, embed_safetensors: Path, *, out_dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self._emb = SafeOpenInt8Embedding(embed_safetensors)
        self.out_dtype = out_dtype

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._emb.embed_to_device(input_ids.detach().cpu(), device=str(input_ids.device), dtype=self.out_dtype)


def is_fovea_bundle_v1(model_dir: str | Path) -> bool:
    p = Path(model_dir) / MANIFEST_FILENAME
    if not p.is_file():
        return False
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
        return m.get("format") == "fovea_bundle_v1" and int(m.get("schema_version", 0)) == 1
    except Exception:
        return False


def read_manifest_v1(model_dir: str | Path) -> dict[str, Any]:
    p = Path(model_dir) / MANIFEST_FILENAME
    return json.loads(p.read_text(encoding="utf-8"))


def save_v1_heads_safetensors(
    head: FoveaV1Head,
    out_path: str | Path,
    *,
    retriever_state: dict[str, torch.Tensor] | None = None,
) -> None:
    """Save flat `head.*` (+ optional `retriever.*`) FP32/BF16 tensors into a single `fovea_heads.safetensors`."""
    tensors: dict[str, torch.Tensor] = {}
    for k, v in head.state_dict().items():
        tensors[f"head.{k}"] = v.detach().cpu().contiguous()
    if retriever_state:
        for k, v in retriever_state.items():
            tensors[f"retriever.{k}"] = v.detach().cpu().contiguous()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    st_save(tensors, str(out_p))


def load_v1_head_from_bundle(model_dir: str | Path, device: str | torch.device = "cpu") -> tuple[FoveaV1Head, dict[str, Any]]:
    """Load pure-FP32 `FoveaV1Head` + manifest from a `fovea_bundle_v1` directory."""
    root = Path(model_dir)
    manifest = read_manifest_v1(root)
    cfg = FoveaV1HeadConfig.from_dict(manifest["head_config"])
    cal = manifest.get("calibration") or {}
    if "exists_temp" in cal:
        cfg.exists_temp = max(1.0, float(cal["exists_temp"]))
    if "exists_bias" in cal:
        cfg.exists_bias = float(cal["exists_bias"])
    cfg.bidir_from_layer = int(manifest.get("bidir_from_layer", cfg.bidir_from_layer))

    head = FoveaV1Head(cfg)
    raw = st_load(str(root / manifest.get("heads_file", "fovea_heads.safetensors")), device="cpu")
    h_state = {k[len("head.") :]: v for k, v in raw.items() if k.startswith("head.")}
    head.load_state_dict(h_state, strict=True)
    head.to(device).eval()
    return head, manifest


def load_policy_from_bundle(model_dir: str | Path) -> ExpectileSafetyPolicy | None:
    """Load optional pure-FP32 `ExpectileSafetyPolicy` (`fovea_policy.safetensors`) from bundle."""
    root = Path(model_dir)
    manifest = read_manifest_v1(root)
    pf = manifest.get("policy_file") or "fovea_policy.safetensors"
    p = root / pf
    if not p.is_file():
        return None
    return ExpectileSafetyPolicy.load(p)


def write_bundle_sha256sums(bundle_dir: Path) -> dict[str, str]:
    """Compute and write full-coverage SHA256SUMS for every artifact in a `fovea_bundle_v1` directory."""
    sums: dict[str, str] = {}
    lines: list[str] = []
    for p in sorted(bundle_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        dig = h.hexdigest()
        sums[p.name] = dig
        lines.append(f"{dig}  {p.name}")
    (bundle_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums


def pack_hf_model_to_bundle_v1(
    src_hf_dir: str | Path,
    out_dir: str | Path,
    *,
    head: FoveaV1Head,
    policy: ExpectileSafetyPolicy | None = None,
    model_id: str,
    bidir_from_layer: int,
    fp16_down_layers: list[int],
    calibration: dict[str, float] | None = None,
    max_native_tokens: int = 16384,
    retriever_state: dict[str, torch.Tensor] | None = None,
    retriever_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack any native LlamaModel HF dir + FoveaV1Head into a zero-bnb `fovea_bundle_v1` NF4 directory."""
    import shutil

    src = Path(src_hf_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cfg_j = json.loads((src / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg_j["num_hidden_layers"])

    # Index HF safetensor shards
    index_p = src / "model.safetensors.index.json"
    if index_p.is_file():
        wmap = json.loads(index_p.read_text(encoding="utf-8"))["weight_map"]
        shard_files = {k: src / v for k, v in wmap.items()}
    else:
        single = src / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as sf:
            shard_files = {k: single for k in sf.keys()}

    open_handles: dict[Path, Any] = {}

    def get_t(name: str) -> torch.Tensor:
        if name not in shard_files and f"model.{name}" in shard_files:
            name = f"model.{name}"
        fp = shard_files[name]
        if fp not in open_handles:
            open_handles[fp] = safe_open(str(fp), framework="pt", device="cpu")
        return open_handles[fp].get_tensor(name)

    try:
        # 1. Standalone INT8 embedding table
        embed_tensors = quantize_embed_int8(get_t("embed_tokens.weight"))
        st_save(embed_tensors, str(dst / "embed_int8.safetensors"))

        # 2. Backbone NF4 with 1 shared LUT + compact __metadata__ (eliminates 264 redundant tensors!)
        packed: dict[str, torch.Tensor] = {
            "nf4.quant_map": torch.tensor(NF4_QUANT_MAP, dtype=torch.float32),
            "nf4.nested_quant_map": make_nested_quant_map(),
            "norm.weight": get_t("norm.weight").to(torch.float16).contiguous(),
        }
        q_meta: dict[str, dict[str, Any]] = {}

        def _add_lin(w_t: torch.Tensor, name: str) -> None:
            ts, mt = quantize_nf4_pure_torch(w_t)
            for k, v in ts.items():
                packed[f"{name}.{k}"] = v
            q_meta[name] = mt

        for i in range(num_layers):
            pfx = f"layers.{i}"
            packed[f"{pfx}.input_layernorm.weight"] = get_t(f"{pfx}.input_layernorm.weight").to(torch.float16).contiguous()
            packed[f"{pfx}.post_attention_layernorm.weight"] = get_t(f"{pfx}.post_attention_layernorm.weight").to(torch.float16).contiguous()
            qkv_w = torch.cat(
                [
                    get_t(f"{pfx}.self_attn.q_proj.weight"),
                    get_t(f"{pfx}.self_attn.k_proj.weight"),
                    get_t(f"{pfx}.self_attn.v_proj.weight"),
                ],
                dim=0,
            )
            _add_lin(qkv_w, f"{pfx}.self_attn.qkv_proj")
            _add_lin(get_t(f"{pfx}.self_attn.o_proj.weight"), f"{pfx}.self_attn.o_proj")
            gu_w = torch.cat(
                [get_t(f"{pfx}.mlp.gate_proj.weight"), get_t(f"{pfx}.mlp.up_proj.weight")],
                dim=0,
            )
            _add_lin(gu_w, f"{pfx}.mlp.gate_up_proj")
            _add_lin(get_t(f"{pfx}.mlp.down_proj.weight"), f"{pfx}.mlp.down_proj")

        st_save(packed, str(dst / "backbone_nf4.safetensors"), metadata={"nf4_layers": json.dumps(q_meta, separators=(",", ":"))})
    finally:
        open_handles.clear()

    # 3. Single flat heads safetensors (+ optional Expectile policy)
    save_v1_heads_safetensors(head, dst / "fovea_heads.safetensors", retriever_state=retriever_state)
    has_policy = policy is not None
    if policy is not None:
        policy.save(dst / "fovea_policy.safetensors")

    # 4. Copy standard HF config & all tokenizer files (including SentencePiece / BPE vocab files)
    for fname in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        sp = src / fname
        if sp.is_file():
            shutil.copy2(sp, dst / fname)

    # 5. ~15-line pure-scalar fovea_manifest.json
    cal = dict(calibration or {})
    cal.setdefault("exists_temp", float(head.cfg.exists_temp))
    cal.setdefault("exists_bias", float(getattr(head.cfg, "exists_bias", 0.0)))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "format": "fovea_bundle_v1",
        "model_id": model_id,
        "backbone_format": "nf4_packed",
        "backbone_file": "backbone_nf4.safetensors",
        "embed_file": "embed_int8.safetensors",
        "heads_file": "fovea_heads.safetensors",
        "bidir_from_layer": int(bidir_from_layer),
        "fp16_down_layers": [int(x) for x in fp16_down_layers],
        "max_native_tokens": int(max_native_tokens),
        "head_config": head.cfg.to_dict(),
        "calibration": cal,
    }
    if has_policy:
        manifest["policy_file"] = "fovea_policy.safetensors"
    if retriever_meta:
        manifest["retriever"] = retriever_meta
    src_th = _read_src_train_hparams(src)
    if src_th:
        manifest["train_hparams"] = src_th
    (dst / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_bundle_sha256sums(dst)
    return manifest


def pack_hf_model_to_bundle_w8a8(
    src_hf_dir: str | Path,
    out_dir: str | Path,
    *,
    head: FoveaV1Head,
    model_id: str,
    bidir_from_layer: int = 0,
    fp16_down_layers: list[int] | None = None,
    calibration: dict[str, float] | None = None,
    policy: ExpectileSafetyPolicy | None = None,
    max_native_tokens: int = 16384,
) -> dict[str, Any]:
    """Pack any native LlamaModel HF dir + pure-FP32 head into a zero-QAT per-row INT8 (`int8_w8a8`) bundle.

    For `MiniCPM5-1B` (679.5M non-embed params), produces a ~680 MB `backbone_int8.safetensors` that runs
    direct `torch._int_mm` W8A8 on CUDA SM>=7.5 with ZERO NF4 unpack kernels and near-lossless BF16 parity.
    """
    import shutil

    src = Path(src_hf_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cfg_j = json.loads((src / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg_j["num_hidden_layers"])

    index_p = src / "model.safetensors.index.json"
    if index_p.is_file():
        wmap = json.loads(index_p.read_text(encoding="utf-8"))["weight_map"]
        shard_files = {k: src / v for k, v in wmap.items()}
    else:
        single = src / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as sf:
            shard_files = {k: single for k in sf.keys()}

    open_handles: dict[Path, Any] = {}

    def get_t(name: str) -> torch.Tensor:
        if name not in shard_files and f"model.{name}" in shard_files:
            name = f"model.{name}"
        fp = shard_files[name]
        if fp not in open_handles:
            open_handles[fp] = safe_open(str(fp), framework="pt", device="cpu")
        return open_handles[fp].get_tensor(name)

    try:
        # 1. Standalone CPU-mmap INT8 embedding table
        st_save(quantize_embed_int8(get_t("embed_tokens.weight")), str(dst / "embed_int8.safetensors"))

        # 2. Pure per-row symmetric INT8 backbone weights + FP32 scales
        packed: dict[str, torch.Tensor] = {
            "norm.weight": get_t("norm.weight").to(torch.float16).contiguous(),
        }

        def _add_i8(w_t: torch.Tensor, name: str) -> None:
            q = quantize_int8_per_row(w_t)
            packed[f"{name}.weight_int8"] = q["weight_int8"]
            packed[f"{name}.scales"] = q["scales"]

        for i in range(num_layers):
            pfx = f"layers.{i}"
            packed[f"{pfx}.input_layernorm.weight"] = get_t(f"{pfx}.input_layernorm.weight").to(torch.float16).contiguous()
            packed[f"{pfx}.post_attention_layernorm.weight"] = get_t(f"{pfx}.post_attention_layernorm.weight").to(torch.float16).contiguous()
            qkv_w = torch.cat(
                [
                    get_t(f"{pfx}.self_attn.q_proj.weight"),
                    get_t(f"{pfx}.self_attn.k_proj.weight"),
                    get_t(f"{pfx}.self_attn.v_proj.weight"),
                ],
                dim=0,
            )
            _add_i8(qkv_w, f"{pfx}.self_attn.qkv_proj")
            _add_i8(get_t(f"{pfx}.self_attn.o_proj.weight"), f"{pfx}.self_attn.o_proj")
            gu_w = torch.cat(
                [get_t(f"{pfx}.mlp.gate_proj.weight"), get_t(f"{pfx}.mlp.up_proj.weight")],
                dim=0,
            )
            _add_i8(gu_w, f"{pfx}.mlp.gate_up_proj")
            _add_i8(get_t(f"{pfx}.mlp.down_proj.weight"), f"{pfx}.mlp.down_proj")

        st_save(packed, str(dst / "backbone_int8.safetensors"))
    finally:
        open_handles.clear()

    # 3. Unquantized pure-FP32 head (+ optional pure-FP32 Expectile safety policy)
    save_v1_heads_safetensors(head, dst / "fovea_heads.safetensors")
    has_policy = policy is not None
    if policy is not None:
        policy.save(dst / "fovea_policy.safetensors")

    # 4. Copy HF config & tokenizer files
    for fname in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        sp = src / fname
        if sp.is_file():
            shutil.copy2(sp, dst / fname)

    cal = dict(calibration or {})
    cal.setdefault("exists_temp", float(head.cfg.exists_temp))
    cal.setdefault("exists_bias", float(getattr(head.cfg, "exists_bias", 0.0)))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "format": "fovea_bundle_v1",
        "model_id": model_id,
        "backbone_format": "int8_w8a8",
        "backbone_file": "backbone_int8.safetensors",
        "embed_file": "embed_int8.safetensors",
        "heads_file": "fovea_heads.safetensors",
        "bidir_from_layer": int(bidir_from_layer),
        "fp16_down_layers": [int(x) for x in (fp16_down_layers or [])],
        "max_native_tokens": int(max_native_tokens),
        "head_config": head.cfg.to_dict(),
        "calibration": cal,
    }
    if has_policy:
        manifest["policy_file"] = "fovea_policy.safetensors"
    src_th = _read_src_train_hparams(src)
    if src_th:
        manifest["train_hparams"] = src_th
    (dst / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_bundle_sha256sums(dst)
    return manifest


def _read_src_train_hparams(src: Path) -> dict[str, Any] | None:
    """Read optional `train_hparams` from source HF bundle manifest so quantized bundles preserve drift-check metadata."""
    mp = src / MANIFEST_FILENAME
    if not mp.is_file():
        return None
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None
    th = m.get("train_hparams")
    return dict(th) if isinstance(th, dict) and th else None


_EMBED_WEIGHT_KEYS = ("embed_tokens.weight", "model.embed_tokens.weight")


def _hf_dir_has_embed_weight(model_dir: Path) -> bool:
    """Fast header-only check whether any HF safetensors file in `model_dir` still holds `embed_tokens.weight`."""
    idx_p = model_dir / "model.safetensors.index.json"
    if idx_p.is_file():
        try:
            wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
            return any(k in wm for k in _EMBED_WEIGHT_KEYS)
        except Exception:
            pass
    for sf in sorted(model_dir.glob("model*.safetensors")):
        try:
            with open(sf, "rb") as fp:
                hdr_len = struct.unpack("<Q", fp.read(8))[0]
                hdr = json.loads(fp.read(hdr_len))
            if any(k in hdr for k in _EMBED_WEIGHT_KEYS):
                return True
        except Exception:
            continue
    return False


def _strip_embed_tokens_from_hf_dir(dst: Path) -> None:
    """Strip redundant FP16/BF16 `embed_tokens.weight` from single OR sharded HF safetensors in `dst`."""
    idx_p = dst / "model.safetensors.index.json"
    if idx_p.is_file():
        idx_data = json.loads(idx_p.read_text(encoding="utf-8"))
        wm: dict[str, str] = dict(idx_data.get("weight_map") or {})
        touched_shards: set[str] = set()
        removed_bytes = 0
        for k in _EMBED_WEIGHT_KEYS:
            if k in wm:
                touched_shards.add(wm.pop(k))
        if touched_shards:
            for shard_name in sorted(touched_shards):
                shard_p = dst / shard_name
                if not shard_p.is_file():
                    continue
                tensors: dict[str, torch.Tensor] = {}
                with safe_open(str(shard_p), framework="pt", device="cpu") as handle:
                    meta_st = handle.metadata()
                    for k in handle.keys():
                        t = handle.get_tensor(k)
                        if k in _EMBED_WEIGHT_KEYS:
                            removed_bytes += int(t.numel() * t.element_size())
                            continue
                        tensors[k] = t
                if tensors:
                    st_save(tensors, str(shard_p), metadata=meta_st)
                else:
                    shard_p.unlink()
                del tensors
            idx_data["weight_map"] = wm
            if isinstance(idx_data.get("metadata"), dict) and "total_size" in idx_data["metadata"]:
                idx_data["metadata"]["total_size"] = max(0, int(idx_data["metadata"]["total_size"]) - removed_bytes)
            idx_p.write_text(json.dumps(idx_data, indent=2) + "\n", encoding="utf-8")
        return

    single_sf = dst / "model.safetensors"
    if single_sf.is_file():
        tensors = {}
        with safe_open(str(single_sf), framework="pt", device="cpu") as handle:
            meta_st = handle.metadata()
            for k in handle.keys():
                if k in _EMBED_WEIGHT_KEYS:
                    continue
                tensors[k] = handle.get_tensor(k)
        st_save(tensors, str(single_sf), metadata=meta_st)
        del tensors


def apply_offline_swiglu_smooth(model: torch.nn.Module, layer_scales: dict[int, torch.Tensor]) -> None:
    """Lossless offline SwiGLU channel smoothing (`W_up[j] /= s_j`, `W_down[:, j] *= s_j`; 0 runtime ops/VRAM)."""
    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "model"):
        layers = getattr(model.model, "layers", None)
    if layers is None:
        raise AttributeError("Could not locate decoder `.layers` for SwiGLU channel smoothing")
    with torch.no_grad():
        for li, raw_s in layer_scales.items():
            mlp = layers[int(li)].mlp
            w_up = mlp.up_proj.weight
            w_down = mlp.down_proj.weight
            s = raw_s.detach().to(device=w_up.device, dtype=torch.float32).clamp(min=1e-3, max=1e3).view(-1)
            if s.numel() != w_up.shape[0] or s.numel() != w_down.shape[1]:
                raise ValueError(
                    f"Layer {li} smooth scale length {s.numel()} != intermediate_size ({w_up.shape[0]}, {w_down.shape[1]})"
                )
            w_up.copy_((w_up.float() / s.unsqueeze(1)).to(w_up.dtype))
            w_down.copy_((w_down.float() * s.unsqueeze(0)).to(w_down.dtype))


def _extract_embed_int8_from_hf_dir(src: Path, out_embed_path: Path) -> None:
    emb_w: torch.Tensor | None = None
    for sf in sorted(src.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for cand in _EMBED_WEIGHT_KEYS:
                if cand in keys:
                    emb_w = handle.get_tensor(cand)
                    break
        if emb_w is not None:
            break
    if emb_w is None:
        raise FileNotFoundError(f"embed_tokens.weight not found in {src}")
    st_save(quantize_embed_int8(emb_w), str(out_embed_path))
    del emb_w


def _copy_tokenizer_files(src: Path, dst: Path) -> None:
    import shutil

    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        sp = src / fname
        if sp.is_file():
            shutil.copy2(sp, dst / fname)


def pack_hf_model_to_bundle_bnb_int8(
    src_hf_dir: str | Path,
    out_dir: str | Path,
    *,
    head: FoveaV1Head,
    policy: ExpectileSafetyPolicy | None = None,
    model_id: str = "fovea-lite-1b-bnb-int8",
    bidir_from_layer: int = 0,
    fp16_down_layers: list[int] | None = None,
    llm_int8_threshold: float = 6.0,
    calibration: dict[str, Any] | None = None,
    max_native_tokens: int = 16384,
) -> dict[str, Any]:
    """Export a standard `transformers` + `bitsandbytes` INT8 `fovea_bundle_v1` (<1 GB disk & VRAM).

    - Linear backbone weights are pre-quantized via `BitsAndBytesConfig(load_in_8bit=True)` skipping only
      explicitly provided outlier `down_proj` layers so zero custom kernels are needed.
    - `embed_tokens.weight` is quantized to `embed_int8.safetensors` and stripped from `model*.safetensors`
      for zero-VRAM CPU mmap serving.
    """
    from transformers import BitsAndBytesConfig, LlamaModel

    src = Path(src_hf_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    skip_layers = [int(x) for x in (fp16_down_layers or [])]
    skip_modules = [f"layers.{i}.mlp.down_proj" for i in skip_layers]

    # 1. Quantize `embed_tokens.weight` -> standalone CPU-mmap `embed_int8.safetensors`
    _extract_embed_int8_from_hf_dir(src, dst / "embed_int8.safetensors")

    # 2. Pre-quantize backbone via standard `transformers` + `bitsandbytes` INT8
    qcfg = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_threshold=float(llm_int8_threshold),
        llm_int8_skip_modules=skip_modules or None,
    )
    device_map: Any = {"": 0} if torch.cuda.is_available() else {"": "cpu"}
    bb = LlamaModel.from_pretrained(
        src,
        quantization_config=qcfg,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map=device_map,
    ).eval()
    bb.save_pretrained(dst, safe_serialization=True)
    del bb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Strip redundant FP16 `embed_tokens.weight` from single or sharded HF safetensors
    _strip_embed_tokens_from_hf_dir(dst)

    # 4. Unquantized pure-FP32 head (+ optional pure-FP32 Expectile safety policy) & tokenizer files
    save_v1_heads_safetensors(head, dst / "fovea_heads.safetensors")
    has_policy = policy is not None
    if policy is not None:
        policy.save(dst / "fovea_policy.safetensors")
    _copy_tokenizer_files(src, dst)

    cal = dict(calibration or {})
    cal.setdefault("exists_temp", float(head.cfg.exists_temp))
    cal.setdefault("exists_bias", float(getattr(head.cfg, "exists_bias", 0.0)))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "format": "fovea_bundle_v1",
        "model_id": model_id,
        "backbone_format": "bnb_int8",
        "embed_file": "embed_int8.safetensors",
        "heads_file": "fovea_heads.safetensors",
        "bidir_from_layer": int(bidir_from_layer),
        "fp16_down_layers": skip_layers,
        "llm_int8_threshold": float(llm_int8_threshold),
        "max_native_tokens": int(max_native_tokens),
        "head_config": head.cfg.to_dict(),
        "calibration": cal,
    }
    if has_policy:
        manifest["policy_file"] = "fovea_policy.safetensors"
    src_th = _read_src_train_hparams(src)
    if src_th:
        manifest["train_hparams"] = src_th
    (dst / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_bundle_sha256sums(dst)
    return manifest


def pack_hf_model_to_bundle_bnb_nf4(
    src_hf_dir: str | Path,
    out_dir: str | Path,
    *,
    head: FoveaV1Head,
    policy: ExpectileSafetyPolicy | None = None,
    model_id: str = "fovea-3b-bnb-nf4",
    bidir_from_layer: int = 0,
    fp16_down_layers: list[int] | None = None,
    compute_dtype: torch.dtype | None = None,
    calibration: dict[str, Any] | None = None,
    max_native_tokens: int = 16384,
) -> dict[str, Any]:
    """Export a standard cross-platform `transformers` + `bitsandbytes` 4-bit NF4 double-quant `fovea_bundle_v1`.

    - Runs across CUDA (SM>=7.5), ROCm, Apple MPS, Intel XPU, and CPU with zero custom Triton kernels.
    - Supports dynamic load-time compute dtype adaptation (BF16 on Ampere+/XPU, FP16 on Turing/MPS) and
      true CPU idle offload (`Params4bit` + `quant_state` to CPU -> ~0 MB VRAM, bit-exact wake).
    - Offloads `embed_tokens.weight` into `embed_int8.safetensors` (~0 MB VRAM, ~0 MB anon RSS via OS mmap).
    """
    from transformers import BitsAndBytesConfig, LlamaModel

    src = Path(src_hf_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    skip_layers = [int(x) for x in (fp16_down_layers or [])]
    skip_modules = [f"layers.{i}.mlp.down_proj" for i in skip_layers]
    if compute_dtype is None:
        compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    # 1. Quantize `embed_tokens.weight` -> standalone CPU-mmap `embed_int8.safetensors`
    _extract_embed_int8_from_hf_dir(src, dst / "embed_int8.safetensors")

    # 2. Pre-quantize backbone via standard `transformers` + `bitsandbytes` NF4 double-quant
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
        llm_int8_skip_modules=skip_modules or None,
    )
    device_map: Any = {"": 0} if torch.cuda.is_available() else {"": "cpu"}
    bb = LlamaModel.from_pretrained(
        src,
        quantization_config=qcfg,
        dtype=compute_dtype,
        attn_implementation="sdpa",
        device_map=device_map,
    ).eval()
    bb.save_pretrained(dst, safe_serialization=True)
    del bb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Strip redundant `embed_tokens.weight` from single or sharded HF safetensors
    _strip_embed_tokens_from_hf_dir(dst)

    # 4. Unquantized pure-FP32 head (+ optional pure-FP32 Expectile safety policy) & tokenizer files
    save_v1_heads_safetensors(head, dst / "fovea_heads.safetensors")
    has_policy = policy is not None
    if policy is not None:
        policy.save(dst / "fovea_policy.safetensors")
    _copy_tokenizer_files(src, dst)

    cal = dict(calibration or {})
    cal.setdefault("exists_temp", float(head.cfg.exists_temp))
    cal.setdefault("exists_bias", float(getattr(head.cfg, "exists_bias", 0.0)))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "format": "fovea_bundle_v1",
        "model_id": model_id,
        "backbone_format": "bnb_nf4",
        "embed_file": "embed_int8.safetensors",
        "heads_file": "fovea_heads.safetensors",
        "bidir_from_layer": int(bidir_from_layer),
        "fp16_down_layers": skip_layers,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "max_native_tokens": int(max_native_tokens),
        "head_config": head.cfg.to_dict(),
        "calibration": cal,
    }
    if has_policy:
        manifest["policy_file"] = "fovea_policy.safetensors"
    src_th = _read_src_train_hparams(src)
    if src_th:
        manifest["train_hparams"] = src_th
    (dst / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_bundle_sha256sums(dst)
    return manifest


__all__ = [
    "MANIFEST_FILENAME",
    "MmapInt8EmbeddingModule",
    "NF4_QUANT_MAP",
    "SafeOpenInt8Embedding",
    "apply_offline_swiglu_smooth",
    "is_fovea_bundle_v1",
    "load_policy_from_bundle",
    "load_v1_head_from_bundle",
    "make_nested_quant_map",
    "pack_hf_model_to_bundle_bnb_int8",
    "pack_hf_model_to_bundle_bnb_nf4",
    "pack_hf_model_to_bundle_v1",
    "pack_hf_model_to_bundle_w8a8",
    "quantize_embed_int8",
    "quantize_int8_per_row",
    "quantize_nf4_pure_torch",
    "read_manifest_v1",
    "save_v1_heads_safetensors",
    "write_bundle_sha256sums",
]
