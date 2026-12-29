"""Data schema for Fovea-3B training and validation samples."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SpotlightSample:
    sample_id: str
    domain: str  # code_lookup | hard_bug | diff | log | config_doc | path_find | compact
    source: str
    query: str
    lines: list[str]
    gold_lines: list[int]  # 0-based sorted unique indices; empty iff is_negative=True
    is_negative: bool = False
    difficulty: str = "std"  # std | hard | neg
    lang: str = "en"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "SpotlightSample":
        d = json.loads(line)
        return cls(**d)


def save_jsonl(samples: list[SpotlightSample], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.to_json() + "\n")


def load_jsonl(path: str | Path) -> list[SpotlightSample]:
    p = Path(path)
    out: list[SpotlightSample] = []
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(SpotlightSample.from_json(ln))
    return out
