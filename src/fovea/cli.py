"""Unified CLI entrypoint for Fovea (`serve`, `doctor`, `health`, `shape`, `read`, `find`, `diff`, and stdin pipe)."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any

_MAX_READ_BYTES = 8 * 1024 * 1024
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_SUBCOMMANDS = frozenset({"serve", "doctor", "health", "shape", "read", "find", "diff"})
_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", "target", ".dart_tool"})
_SKIP_LOCKFILES = frozenset({"pubspec.lock", "Cargo.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "uv.lock"})
_SKIP_SUFFIXES = (".g.dart", ".freezed.dart", ".pb.dart", ".gen.dart", ".arb", ".svg", ".snap", ".min.js", ".min.css")

_TASTE_DIFF_PROBE = (
    "Find diff hunks with abstraction bloat, hand-rolled parsers/linters, single-use wrappers, "
    "dead config flags, or source-grep meta-tests that should be simplified or deleted."
)
_BUG_DIFF_PROBE = (
    "Find diff hunks with correctness risks: race conditions, stale state overwrites, "
    "lifecycle leaks, swallowed exceptions, silent fallbacks, or broken boundary contracts."
)


def _default_url() -> str:
    return os.getenv("FOVEA_URL", "http://127.0.0.1:8787").rstrip("/")


def _http_json(url: str, path: str, payload: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
    target = f"{url.rstrip('/')}{path}"
    if payload is None:
        req = urllib.request.Request(target, method="GET")
    else:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        data = gzip.compress(raw, compresslevel=1) if len(raw) >= 4096 else raw
        if data is not raw:
            headers["Content-Encoding"] = "gzip"
        req = urllib.request.Request(target, data=data, headers=headers, method="POST")
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        print(f"fovea: HTTP {exc.code} from {target}: {detail}", file=sys.stderr)
        raise SystemExit(2) from exc
    except Exception as exc:
        print(f"fovea: service unreachable at {target} ({exc}). Start with `fovea serve` or `systemctl --user start fovea.service`.", file=sys.stderr)
        raise SystemExit(1) from exc


def _read_text_file(path_str: str) -> tuple[Path, str]:
    p = Path(path_str).expanduser()
    if not p.is_file():
        print(f"fovea: file not found: {p}", file=sys.stderr)
        raise SystemExit(2)
    size = p.stat().st_size
    if size > _MAX_READ_BYTES:
        print(f"fovea: file exceeds {_MAX_READ_BYTES} bytes: {p}", file=sys.stderr)
        raise SystemExit(2)
    raw = p.read_bytes()
    if b"\x00" in raw[:8192]:
        print(f"fovea: refusing binary file: {p}", file=sys.stderr)
        raise SystemExit(2)
    return p, raw.decode("utf-8", errors="replace")


def _discover_files(root: Path, max_candidates: int) -> list[str]:
    if shutil.which("fd"):
        proc = subprocess.run(["fd", "--type", "f", "--color", "never"], cwd=str(root), capture_output=True, text=True)
        if proc.returncode == 0:
            return sorted(ln.strip().lstrip("./") for ln in proc.stdout.splitlines() if ln.strip())[:max_candidates]
    out: list[str] = []
    for r, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        for fn in sorted(files):
            if fn.startswith("."):
                continue
            out.append((Path(r) / fn).relative_to(root).as_posix())
            if len(out) >= max_candidates:
                return out
    return out


def _group_paths_as_tree(paths: list[str]) -> tuple[list[str], list[int | None]]:
    groups: OrderedDict[str, list[tuple[int, str]]] = OrderedDict()
    for idx, p in enumerate(paths):
        d, fn = p.rsplit("/", 1) if "/" in p else (".", p)
        groups.setdefault(d, []).append((idx, fn))
    lines: list[str] = []
    line_to_path: list[int | None] = []
    for d, entries in groups.items():
        lines.append(f"{d}/")
        line_to_path.append(None)
        for idx, fn in entries:
            lines.append(f"  {fn}")
            line_to_path.append(idx)
    return lines, line_to_path


def _parse_unified_diff_hunks(diff_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    hunks: list[dict[str, Any]] = []
    skipped: list[str] = []
    cur_file, cur_hdr, cur_lines, skip_cur = "", "", [], False

    def _flush() -> None:
        nonlocal cur_hdr, cur_lines
        if cur_file and cur_hdr and cur_lines and not skip_cur:
            changed = sum(1 for ln in cur_lines if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")))
            score_out = [f"{cur_file} {cur_hdr}"]
            used = len(score_out[0])
            for ln in cur_lines:
                c = ln[:160]
                if used + len(c) + 1 > 850:
                    break
                score_out.append(c)
                used += len(c) + 1
            hunks.append(
                {
                    "file": cur_file,
                    "header": cur_hdr,
                    "changed": changed,
                    "score_text": "\n".join(score_out),
                    "full_text": "\n".join(cur_lines),
                }
            )
        cur_hdr, cur_lines = "", []

    def _set_file(path_str: str) -> None:
        nonlocal cur_file, skip_cur
        cur_file = path_str
        if Path(cur_file).name in _SKIP_LOCKFILES or cur_file.endswith(_SKIP_SUFFIXES):
            skip_cur = True
            if cur_file not in skipped:
                skipped.append(cur_file)
        else:
            skip_cur = False

    saw_git_hdr = False
    pending_old_file = ""
    norm_lines = [raw_ln[:-1] if raw_ln.endswith("\r") else raw_ln for raw_ln in diff_text.split("\n")]
    for idx_ln, ln in enumerate(norm_lines):
        if ln.startswith("diff --git "):
            _flush()
            saw_git_hdr = True
            pending_old_file = ""
            # Handle paths with spaces (`diff --git a/foo b/bar.py b/foo b/bar.py`): split symmetrically when possible
            rest = ln[len("diff --git ") :]
            if rest.startswith("a/") and " b/" in rest:
                half = (len(rest) - 1) // 2
                if len(rest) % 2 == 1 and rest[half] == " " and rest[half + 1 :].startswith("b/") and rest[2:half] == rest[half + 3 :]:
                    _set_file(rest[half + 3 :])
                else:
                    _set_file(rest.rsplit(" b/", 1)[1])
            else:
                _set_file(ln)
        elif ln.startswith("--- ") and idx_ln + 1 < len(norm_lines) and norm_lines[idx_ln + 1].startswith("+++ "):
            _flush()
            p_old = ln[4:].split("\t", 1)[0].strip()
            if p_old != "/dev/null":
                pending_old_file = p_old[2:] if p_old.startswith("a/") else p_old
            else:
                pending_old_file = ""
        elif ln.startswith("+++ ") and not cur_hdr:
            # Authoritative b/ path (also handles plain `diff -u` and deleted files via `pending_old_file`)
            p_raw = ln[4:].split("\t", 1)[0].strip()
            if p_raw == "/dev/null":
                if not saw_git_hdr and pending_old_file:
                    _set_file(pending_old_file)
            else:
                p_clean = p_raw[2:] if p_raw.startswith("b/") else p_raw
                _set_file(p_clean)
        elif ln.startswith("@@ ") and not skip_cur:
            _flush()
            cur_hdr = ln
            saw_git_hdr = False
            pending_old_file = ""
        elif cur_hdr and not skip_cur:
            cur_lines.append(ln)
    _flush()
    return hunks, skipped


def _cmd_serve(rest: list[str]) -> int:
    from fovea import server

    sys.argv = ["fovea serve", *rest]
    server.main()
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    import importlib.util
    import torch

    from fovea.nf4_engine import resolve_device, resolve_dtype
    from fovea.triton_w4a8 import TRITON_AVAILABLE, can_use_triton_nf4, can_use_w4a8

    dev = resolve_device(args.device)
    w4_ok = can_use_w4a8(dev)
    dt = resolve_dtype(dev, args.dtype, prefer_fp16=w4_ok)
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "resolved_device": dev,
        "resolved_dtype": str(dt).replace("torch.", ""),
        "bitsandbytes_installed": importlib.util.find_spec("bitsandbytes") is not None,
        "triton_available": TRITON_AVAILABLE,
        "triton_nf4_eligible": can_use_triton_nf4(dev),
        "triton_w4a8_eligible": w4_ok,
    }
    if dev == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["compute_capability"] = f"{props.major}.{props.minor}"
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    try:
        with _OPENER.open(f"{args.url.rstrip('/')}/health", timeout=2.0) as resp:
            info["server_health"] = json.loads(resp.read().decode("utf-8"))
    except Exception:
        info["server_health"] = "unreachable"
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def _cmd_health(args: argparse.Namespace) -> int:
    print(json.dumps(_http_json(args.url, "/health", timeout=args.timeout), indent=2, ensure_ascii=False))
    return 0


def _cmd_shape(args: argparse.Namespace) -> int:
    if getattr(args, "file", None):
        p, text = _read_text_file(args.file)
        source = args.source or f"read {p}"
    else:
        text = sys.stdin.read()
        source = args.source or "stdin"
    if not text:
        return 0
    res = _http_json(
        args.url,
        "/v1/shape",
        {
            "text": text,
            "intent": args.intent,
            "source": source,
            "budget_chars": args.budget,
            "thinking": "max" if args.deep else "low",
            "number_lines": not getattr(args, "no_line_numbers", False),
            "save_spill": not getattr(args, "no_spill", False),
        },
        timeout=args.timeout,
    )
    out = str(res.get("shaped_text", text))
    sys.stdout.write(out + ("" if out.endswith("\n") else "\n"))
    return 0


def _cmd_read(args: argparse.Namespace) -> int:
    p, text = _read_text_file(args.path)
    res = _http_json(
        args.url,
        "/v1/shape",
        {
            "text": text,
            "intent": args.intent,
            "source": f"read {p}",
            "budget_chars": args.budget,
            "thinking": "max" if args.deep else "low",
            "save_spill": False,
            "number_lines": True,
        },
        timeout=args.timeout,
    )
    print(
        f"# {p} ({res.get('kept_lines')}/{res.get('total_lines')} lines, "
        f"saved {float(res.get('saved_ratio') or 0) * 100:.0f}%, mode={res.get('mode')}, {float(res.get('latency_ms') or 0):.0f}ms)"
    )
    out = str(res.get("shaped_text", text))
    sys.stdout.write(out + ("" if out.endswith("\n") else "\n"))
    return 0


def _cmd_find(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"fovea: directory not found: {root}", file=sys.stderr)
        return 2
    paths = _discover_files(root, args.max_candidates)
    if not paths:
        return 0
    if len(paths) <= args.top_k:
        for p in paths:
            print(p)
        return 0
    tree_lines, l2p = _group_paths_as_tree(paths)
    res = _http_json(
        args.url,
        "/v1/rank",
        {
            "model": "fovea",
            "state": {"task": f"Find source files implementing: {args.query}", "intent": args.query},
            "source": "git ls-files",
            "items": tree_lines,
            "questions": {"files": {"probe": f"Source file implementing {args.query}"}},
            "thinking": "max" if args.deep else "low",
        },
        timeout=args.timeout,
    )
    t_scores = res["answers"]["files"]["scores"]
    scores = [0.0] * len(paths)
    for li, pidx in enumerate(l2p):
        if pidx is not None and li < len(t_scores):
            scores[pidx] = float(t_scores[li])
    for rank, idx in enumerate(sorted(range(len(paths)), key=lambda i: -scores[i])[: args.top_k], 1):
        print(f"{rank:2d}. [{scores[idx]:.3f}] {paths[idx]}")
    return 0


def _cmd_diff(args: argparse.Namespace, git_args: list[str]) -> int:
    stat_text = ""
    use_stdin = git_args == ["-"]
    stdin_text = ""
    if use_stdin:
        stdin_text = sys.stdin.read()
    elif (not sys.stdin.isatty()) and not git_args:
        stdin_text = sys.stdin.read()
        use_stdin = bool(stdin_text.strip())

    if use_stdin:
        diff_text = stdin_text
        source = "git diff (stdin)"
    else:
        proc = subprocess.run(["git", "diff", "--no-color", *git_args], capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"fovea diff: git diff failed: {proc.stderr.strip()}", file=sys.stderr)
            return 2
        diff_text = proc.stdout
        source = "git diff " + " ".join(git_args) if git_args else "git diff"
        if not args.no_stat:
            st = subprocess.run(["git", "diff", "--stat", "--no-color", *git_args], capture_output=True, text=True)
            if st.returncode == 0:
                stat_text = st.stdout.strip()

    if not diff_text.strip():
        print("# fovea diff: empty diff")
        return 0
    if not args.force and len(diff_text) <= args.budget:
        if stat_text:
            print(stat_text + "\n")
        sys.stdout.write(diff_text + ("" if diff_text.endswith("\n") else "\n"))
        return 0

    hunks, skipped = _parse_unified_diff_hunks(diff_text)
    if not hunks:
        print("# fovea diff: no textual hunks to rank" + (f" (skipped {len(skipped)} files)" if skipped else ""))
        return 0

    total_hunks = len(hunks)
    capped_note = ""
    if len(hunks) > args.max_hunks:
        keep_idx = set(sorted(range(len(hunks)), key=lambda i: -hunks[i]["changed"])[: args.max_hunks])
        hunks = [h for i, h in enumerate(hunks) if i in keep_idx]
        capped_note = f"# note: diff has {total_hunks} hunks; triaged top {len(hunks)} largest hunks\n"

    questions: dict[str, dict[str, str]] = {
        "taste": {"probe": _TASTE_DIFF_PROBE},
        "bug": {"probe": _BUG_DIFF_PROBE},
    }
    if args.intent:
        questions["focus"] = {"probe": args.intent.strip()}

    res = _http_json(
        args.url,
        "/v1/rank",
        {
            "model": "fovea",
            "state": {
                "task": "Triage this git diff for taste-review subtraction smells and subtle correctness bugs.",
                "intent": args.intent or "taste-review and bug triage",
            },
            "source": source,
            "items": [h["score_text"] for h in hunks],
            "questions": questions,
            "thinking": "max" if args.deep else "low",
        },
        timeout=args.timeout,
    )
    ans = res["answers"]
    t_scores = ans["taste"]["scores"]
    b_scores = ans["bug"]["scores"]
    f_scores = ans["focus"]["scores"] if "focus" in ans else None

    def _comb(i: int) -> float:
        vals = [float(t_scores[i]), float(b_scores[i])]
        if f_scores is not None:
            vals.append(float(f_scores[i]))
        return max(vals)

    order = sorted(range(len(hunks)), key=lambda i: -_comb(i))
    picked: list[int] = []
    used_chars = 0
    for idx in order:
        if len(picked) >= args.top_k:
            break
        cost = len(hunks[idx]["full_text"]) + 80
        if picked and used_chars + cost > args.budget:
            continue
        picked.append(idx)
        used_chars += cost

    if stat_text:
        print(stat_text + "\n")
    if capped_note:
        sys.stdout.write(capped_note)
    print(f"# fovea diff triage: top {len(picked)}/{total_hunks} hunks ({res.get('usage', {}).get('input_tokens', 0)} toks)")
    if skipped:
        preview_sk = ", ".join(skipped[:8]) + (" ..." if len(skipped) > 8 else "")
        print(f"# skipped ({len(skipped)}): {preview_sk}")
    for rank, idx in enumerate(picked, 1):
        tags = f"taste={t_scores[idx]:.2f} bug={b_scores[idx]:.2f}"
        if f_scores is not None:
            tags += f" focus={f_scores[idx]:.2f}"
        h = hunks[idx]
        print(f"\n--- #{rank} [{tags}] {h['file']} {h['header']} ---")
        print(h["full_text"])

    picked_set = set(picked)
    omitted = len(hunks) - len(picked)
    if omitted > 0:
        om_files = sorted({hunks[i]["file"] for i in order if i not in picked_set})
        preview = ", ".join(om_files[:12]) + (" ..." if len(om_files) > 12 else "")
        print(f"\n# omitted {omitted} lower-priority hunks across: {preview}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    default_url = _default_url()

    if args_list and args_list[0] == "serve":
        return _cmd_serve(args_list[1:])

    if args_list and args_list[0] == "diff":
        ap = argparse.ArgumentParser(prog="fovea diff", description="Dual-probe [taste]+[bug] hunk triage for large git diffs.")
        ap.add_argument("-i", "--intent", default="", help="Optional extra focus probe")
        ap.add_argument("-k", "--top-k", type=int, default=12)
        ap.add_argument("-b", "--budget", type=int, default=6500)
        ap.add_argument("--max-hunks", type=int, default=60)
        ap.add_argument("--deep", action="store_true")
        ap.add_argument("--no-stat", action="store_true")
        ap.add_argument("--force", action="store_true")
        ap.add_argument("--url", default=default_url)
        ap.add_argument("--timeout", type=float, default=60.0)
        ns, git_args = ap.parse_known_args(args_list[1:])
        return _cmd_diff(ns, git_args)

    if args_list and args_list[0] in _SUBCOMMANDS:
        ap = argparse.ArgumentParser(prog="fovea", description="Fovea: neural context compiler & tool-output shaper")
        sub = ap.add_subparsers(dest="cmd", required=True)

        p_doc = sub.add_parser("doctor", help="Inspect hardware, quantization support, and daemon health")
        p_doc.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "xpu", "cpu"])
        p_doc.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
        p_doc.add_argument("--url", default=default_url)
        p_doc.set_defaults(func=_cmd_doctor)

        p_hl = sub.add_parser("health", help="Check local Fovea daemon health")
        p_hl.add_argument("--url", default=default_url)
        p_hl.add_argument("--timeout", type=float, default=5.0)
        p_hl.set_defaults(func=_cmd_health)

        p_sh = sub.add_parser("shape", help="Shape a file or stdin via the Fovea daemon")
        p_sh.add_argument("file", nargs="?", default=None)
        p_sh.add_argument("-i", "--intent", default="")
        p_sh.add_argument("-s", "--source", default="")
        p_sh.add_argument("-b", "--budget", type=int, default=3000)
        p_sh.add_argument("--deep", action="store_true")
        p_sh.add_argument("--no-line-numbers", action="store_true")
        p_sh.add_argument("--no-spill", action="store_true")
        p_sh.add_argument("--url", default=default_url)
        p_sh.add_argument("--timeout", type=float, default=30.0)
        p_sh.set_defaults(func=_cmd_shape)

        p_rd = sub.add_parser("read", help="Fovea-shape a large file by intent")
        p_rd.add_argument("path")
        p_rd.add_argument("-i", "--intent", required=True)
        p_rd.add_argument("-b", "--budget", type=int, default=3200)
        p_rd.add_argument("--deep", action="store_true")
        p_rd.add_argument("--url", default=default_url)
        p_rd.add_argument("--timeout", type=float, default=30.0)
        p_rd.set_defaults(func=_cmd_read)

        p_fd = sub.add_parser("find", help="Semantically rank repository file paths")
        p_fd.add_argument("root", nargs="?", default=".")
        p_fd.add_argument("-q", "--query", required=True)
        p_fd.add_argument("-k", "--top-k", type=int, default=20)
        p_fd.add_argument("--max-candidates", type=int, default=600)
        p_fd.add_argument("--deep", action="store_true")
        p_fd.add_argument("--url", default=default_url)
        p_fd.add_argument("--timeout", type=float, default=30.0)
        p_fd.set_defaults(func=_cmd_find)

        ns = ap.parse_args(args_list)
        return int(ns.func(ns))

    # Bare stdin pipe usage: `cmd | fovea -i "..."`
    ap = argparse.ArgumentParser(
        prog="fovea",
        description="Pipe command output through Fovea (or use subcommands: serve, doctor, health, shape, read, find, diff).",
    )
    ap.add_argument("-i", "--intent", default="")
    ap.add_argument("-s", "--source", default="stdin")
    ap.add_argument("-b", "--budget", type=int, default=3000)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--no-line-numbers", action="store_true")
    ap.add_argument("--no-spill", action="store_true")
    ap.add_argument("--url", default=default_url)
    ap.add_argument("--timeout", type=float, default=30.0)
    ns = ap.parse_args(args_list)
    if sys.stdin.isatty():
        ap.print_help()
        return 0
    return _cmd_shape(ns)


if __name__ == "__main__":
    raise SystemExit(main())
