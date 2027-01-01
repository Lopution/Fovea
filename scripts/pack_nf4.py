"""Pack merged BF16 `Fovea-3B` (pure LlamaModel) -> single NF4 + Fused QKV/GateUp + INT8 CPU Embed.

Produces a ~2.0 GB directory directly loadable by our Triton W4A8 / NF4 inference engine:
  - `model_nf4_packed.safetensors` (per-row INT8 embed_tokens + all-22L fused QKV/GateUp NF4 dq=1)
  - `pack_meta.json` (with exact `fp16_down_layers` detected from live forward pass)
  - `heads_l16/`, `heads_l22/`, `tokenizer.*`, `config.json`, `export_verification_report.json`
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, LlamaModel


def _quantize_nf4_to_dict(w_fp16: torch.Tensor, prefix: str, out: dict[str, torch.Tensor]) -> None:
    import bitsandbytes as bnb

    p = bnb.nn.Params4bit(
        w_fp16.contiguous(),
        requires_grad=False,
        compress_statistics=True,
        quant_type="nf4",
    ).to("cuda")
    out[f"{prefix}.weight"] = p.data.detach().cpu().contiguous()
    for k, v in p.quant_state.as_dict(packed=True).items():
        out[f"{prefix}.qs.{k}"] = v.detach().cpu().contiguous()
    del p


def _detect_massive_down_layers(
    src_dir: Path,
    threshold: float = 120.0,
    *,
    scan_loop2: bool = False,
    bidir_from_layer: int = 0,
) -> list[int]:
    """Run one 1024-tok forward pass (respecting bidir_from_layer) to detect massive SwiGLU -> down_proj activations."""
    from fovea.runtime import configure_bidirectional_layers

    tok = AutoTokenizer.from_pretrained(src_dir)
    m = LlamaModel.from_pretrained(src_dir, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    if bidir_from_layer > 0:
        configure_bidirectional_layers(m, bidir_from_layer)
        print(f"  scanning down_proj with bidir_from_layer={bidir_from_layer}", flush=True)
    peaks: dict[int, float] = {}
    hooks = []

    def make_hook(li: int):
        def _hook(_mod, inp, _out):
            peaks[li] = max(peaks.get(li, 0.0), float(inp[0].abs().max().item()))
        return _hook

    for i, lay in enumerate(m.layers):
        hooks.append(lay.mlp.down_proj.register_forward_hook(make_hook(i)))

    sample = "Task: Find bug\nSource: app.py\nOutput:\n" + "\n".join(f"def fn_{i}(x): return x + {i}" for i in range(120))
    ids = torch.tensor([tok.encode(sample)], dtype=torch.long, device="cuda")
    with torch.no_grad():
        h1 = m(input_ids=ids, use_cache=False).last_hidden_state
        if scan_loop2:
            _ = m(inputs_embeds=h1, use_cache=False)
    for h in hooks:
        h.remove()
    del m
    torch.cuda.empty_cache()

    massive = sorted(i for i, v in peaks.items() if v >= threshold)
    print("  down_proj peak abs activations:", {i: round(v, 1) for i, v in sorted(peaks.items())})
    print("  detected fp16_down_layers (>=", threshold, "):", massive)
    return massive


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--dst-dir", type=Path, required=True)
    ap.add_argument("--model-version", default="Fovea-3B-v0.3")
    ap.add_argument("--scan-loop2", action="store_true", help="Also scan Loop-2 (inputs_embeds=h1) down_proj outliers")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.src_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])

    bidir_from_layer = 0
    from fovea.runtime import discover_exit_dirs

    exit_dirs = discover_exit_dirs(args.src_dir)
    if exit_dirs:
        deep_cfg_p = exit_dirs[-1][2] / "spotlight_config.json"
        if deep_cfg_p.is_file():
            bidir_from_layer = int(json.loads(deep_cfg_p.read_text(encoding="utf-8")).get("bidir_from_layer", 0) or 0)

    print("1/3 Scanning down_proj massive-activation layers...", flush=True)
    fp16_down_layers = _detect_massive_down_layers(
        args.src_dir, scan_loop2=args.scan_loop2, bidir_from_layer=bidir_from_layer,
    )

    # Support either single `model.safetensors` or sharded `model.safetensors.index.json`
    idx_file = args.src_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        shards = {fn: safe_open(str(args.src_dir / fn), framework="pt", device="cpu") for fn in set(wmap.values())}
        def get_t(key: str) -> torch.Tensor:
            k = key if key in wmap else f"model.{key}"
            return shards[wmap[k]].get_tensor(k)
    else:
        reader = safe_open(str(args.src_dir / "model.safetensors"), framework="pt", device="cpu")
        avail = set(reader.keys())
        shards = {"single": reader}
        def get_t(key: str) -> torch.Tensor:
            return reader.get_tensor(key if key in avail else f"model.{key}")

    packed: dict[str, torch.Tensor] = {}

    print(f"2/3 Packing embed_tokens -> per-row INT8 + {num_layers}L all-fused NF4 (dq=1)...")
    emb_f32 = get_t("embed_tokens.weight").float()
    scale = (emb_f32.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    packed["embed.weight_int8"] = torch.round(emb_f32 / scale).clamp(-127, 127).to(torch.int8).contiguous()
    packed["embed.scales"] = scale.to(torch.float16).contiguous()
    del emb_f32, scale
    gc.collect()

    packed["norm.weight"] = get_t("norm.weight").to(torch.float16).contiguous()

    for i in range(num_layers):
        pfx = f"layers.{i}"
        packed[f"{pfx}.input_layernorm.weight"] = get_t(f"{pfx}.input_layernorm.weight").to(torch.float16).contiguous()
        packed[f"{pfx}.post_attention_layernorm.weight"] = get_t(f"{pfx}.post_attention_layernorm.weight").to(torch.float16).contiguous()

        wq = get_t(f"{pfx}.self_attn.q_proj.weight").to(torch.float16)
        wk = get_t(f"{pfx}.self_attn.k_proj.weight").to(torch.float16)
        wv = get_t(f"{pfx}.self_attn.v_proj.weight").to(torch.float16)
        w_qkv = torch.cat((wq, wk, wv), dim=0)
        del wq, wk, wv
        _quantize_nf4_to_dict(w_qkv, f"{pfx}.self_attn.qkv_proj", packed)
        del w_qkv

        _quantize_nf4_to_dict(get_t(f"{pfx}.self_attn.o_proj.weight").to(torch.float16), f"{pfx}.self_attn.o_proj", packed)

        wg = get_t(f"{pfx}.mlp.gate_proj.weight").to(torch.float16)
        wu = get_t(f"{pfx}.mlp.up_proj.weight").to(torch.float16)
        w_gu = torch.cat((wg, wu), dim=0)
        del wg, wu
        _quantize_nf4_to_dict(w_gu, f"{pfx}.mlp.gate_up_proj", packed)
        del w_gu

        _quantize_nf4_to_dict(get_t(f"{pfx}.mlp.down_proj.weight").to(torch.float16), f"{pfx}.mlp.down_proj", packed)
        torch.cuda.empty_cache()
        if (i + 1) % 6 == 0 or i == num_layers - 1:
            print(f"  Packed layer {i:02d}/{num_layers - 1} (fused-QKV)", flush=True)

    shards.clear()
    gc.collect()

    out_st = args.dst_dir / "model_nf4_packed.safetensors"
    print(f"3/3 Writing {out_st} ({len(packed)} tensors)...", flush=True)
    save_file(packed, str(out_st))

    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "export_verification_report.json"):
        src_f = args.src_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, args.dst_dir / fname)
    head_subdirs = sorted({p.name for p in args.src_dir.iterdir() if p.is_dir() and p.name.startswith("heads_l")})
    for sub in head_subdirs:
        dst_sub = args.dst_dir / sub
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        shutil.copytree(args.src_dir / sub, dst_sub)

    rope_theta = float(
        (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta", 120000000.0))
    )
    meta = {
        "format": "fovea_nf4_packed_v1",
        "model": args.model_version,
        "quant_type": "nf4",
        "double_quant": True,
        "embed_quant": "per_row_int8",
        "unfused_qkv_layers": [],
        "fp16_down_layers": fp16_down_layers,
        "bidir_from_layer": bidir_from_layer,
        "num_layers": num_layers,
        "fast_exit_layer": int(exit_dirs[0][0]) if exit_dirs else 16,
        "deep_exit_layer": int(exit_dirs[-1][0]) if exit_dirs else num_layers,
        "num_loops": 1,
        "skip_loop_final_norm": False,
        "hidden_size": int(cfg["hidden_size"]),
        "intermediate_size": int(cfg["intermediate_size"]),
        "num_attention_heads": int(cfg["num_attention_heads"]),
        "num_key_value_heads": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
        "rope_theta": rope_theta,
        "pad_token_id": int(cfg.get("pad_token_id", 0) or 0),
    }
    (args.dst_dir / "pack_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Quick sha256 of packed safetensors for verified transfer
    h = hashlib.sha256()
    with out_st.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    sha = h.hexdigest()
    (args.dst_dir / "SHA256SUMS").write_text(f"{sha}  model_nf4_packed.safetensors\n", encoding="utf-8")

    size_mb = sum(f.stat().st_size for f in args.dst_dir.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"DONE in {time.perf_counter() - t0:.1f}s! Packed dir size: {size_mb:.1f} MB | sha256={sha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
