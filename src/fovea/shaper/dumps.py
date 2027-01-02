"""Strictly lossless JSON / CSV dump compaction.

Clean port of `oh-my-pi/packages/coding-agent/src/spotlight/shape/dumps.ts`:
  - Only compacts whole-document strict JSON or RFC-4180 CSV (>=40 lines or >=6K chars).
  - NEVER runs `ast.literal_eval` on arbitrary code/logs and NEVER rewrites aligned prose/tables.
  - NEVER runs on `source_whole`, `source_ranged`, `doc_whole`, or `test_run`.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from fovea.shaper.lines import OmpShapeOutput, write_spill

DUMP_MIN_LINES = 40
DUMP_MIN_CHARS = 6_000


_ABSENT_SENTINEL = "<absent>"


def _fmt_scalar(v: Any, *, escape_pipe: bool = False) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        s = v.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\r")
        return s.replace("|", "\\|") if escape_pipe else s
    s = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return s.replace("|", "\\|") if escape_pipe else s


def _compact_json(obj: Any, indent: int = 0) -> list[str]:
    pad = "  " * indent
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) for x in obj):
            keys: list[str] = []
            seen: set[str] = set()
            for row in obj:
                for k in row.keys():
                    ks = str(k)
                    if ks not in seen:
                        seen.add(ks)
                        keys.append(ks)
            has_sentinel_collision = any(
                (k not in row and any(r.get(k) == _ABSENT_SENTINEL for r in obj)) for row in obj for k in keys
            )
            if (
                1 <= len(keys) <= 16
                and not has_sentinel_collision
                and all(not isinstance(v, (dict, list)) for row in obj for v in row.values())
            ):
                header = f"{pad}({len(obj)} rows) " + " | ".join(_fmt_scalar(k, escape_pipe=True) for k in keys)
                lines = [header]
                for row in obj:
                    lines.append(
                        pad + " | ".join(_ABSENT_SENTINEL if k not in row else _fmt_scalar(row[k], escape_pipe=True) for k in keys)
                    )
                return lines
        if all(not isinstance(x, (dict, list)) for x in obj):
            flat = "[" + ", ".join(_fmt_scalar(x) for x in obj) + "]"
            if len(flat) <= 160:
                return [pad + flat]
        out = [f"{pad}({len(obj)} items)"]
        for idx, x in enumerate(obj):
            if isinstance(x, (dict, list)):
                sub = _compact_json(x, indent + 1)
                out.append(f"{pad}- [{idx}]")
                out.extend(sub)
            else:
                out.append(f"{pad}- {_fmt_scalar(x)}")
        return out
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            fk = _fmt_scalar(str(k))
            if isinstance(v, (dict, list)):
                sub = _compact_json(v, indent + 1)
                if len(sub) == 1 and len(sub[0].strip()) <= 120:
                    out.append(f"{pad}{fk}: {sub[0].strip()}")
                else:
                    out.append(f"{pad}{fk}:")
                    out.extend(sub)
            else:
                out.append(f"{pad}{fk}: {_fmt_scalar(v)}")
        return out
    return [f"{pad}{_fmt_scalar(obj)}"]


def _try_compact_json(text: str) -> str | None:
    s = text.strip()
    if not s or s[0] not in "{[":
        return None
    try:
        obj = json.loads(s)
    except Exception:
        return None
    if not isinstance(obj, (dict, list)):
        return None
    return "\n".join(_compact_json(obj))


def _try_compact_csv(text: str) -> str | None:
    lines = text.splitlines()
    if len(lines) < DUMP_MIN_LINES:
        return None
    if "," not in lines[0] or lines[0].lstrip().startswith(("{", "[", "#", "diff ")):
        return None
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except Exception:
        return None
    if len(rows) < DUMP_MIN_LINES:
        return None
    ncols = len(rows[0])
    if ncols < 2 or ncols > 24:
        return None
    matching = sum(1 for r in rows[1:] if len(r) == ncols)
    if matching < 0.90 * (len(rows) - 1):
        return None
    out = [f"({len(rows) - 1} rows) " + " | ".join(_fmt_scalar(c.strip(), escape_pipe=True) for c in rows[0])]
    for r in rows[1:]:
        out.append(" | ".join(_fmt_scalar(c, escape_pipe=True) for c in r))
    return "\n".join(out)


def compact_data_dump(
    text: str,
    *,
    spill_dir: Path | None = None,
    source_label: str = "dump",
    is_source_file: bool = False,
) -> OmpShapeOutput | None:
    """Losslessly compact whole-document JSON or CSV dumps when it saves >=20% chars."""
    if is_source_file:
        return None
    raw_lines = text.split("\n")
    in_chars = len(text)
    if len(raw_lines) < DUMP_MIN_LINES and in_chars < DUMP_MIN_CHARS:
        return None

    kind = "JSON"
    compacted = _try_compact_json(text)
    if compacted is None:
        kind = "CSV"
        compacted = _try_compact_csv(text)
    if compacted is None:
        return None

    if len(compacted) >= int(in_chars * 0.80) or (len(compacted) + 128) >= int(in_chars * 0.85):
        return None

    spill_path = write_spill(text, spill_dir, source_label)
    header = f"[display only: compacted {kind}; verbatim: {spill_path}]" if spill_path else f"[display only: compacted {kind}]"
    shaped = f"{header}\n{compacted}"
    comp_lines = shaped.split("\n")
    return OmpShapeOutput(
        shaped_text=shaped,
        in_chars=in_chars,
        out_chars=len(shaped),
        kept_lines=len(comp_lines),
        total_lines=len(raw_lines),
        steps=("dump",),
        spill_path=spill_path,
        used_model=False,
    )
