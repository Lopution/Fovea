"""Fovea: Single-pass full-context line-level neural context compiler (PEP 562 lazy exports)."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fovea.backends import (
        BM25LineScorer,
        CompiledResult,
        LineScorer,
        SWEPrunerLineScorer,
        list_backends,
        load_scorer_backend,
        register_backend,
    )
    from fovea.device import resolve_device, resolve_dtype
    from fovea.heads import HeadConfig, SpotlightHeads, SpotlightLoss, SpotlightOutput
    from fovea.metrics import abstain_auroc, compute_ece, recall_at_frac, roc_auc_score
    from fovea.nf4_engine import FoveaHFEngine, FoveaNF4Engine, load_fovea_engine
    from fovea.prompt import PromptWindow, build_sandwich_windows

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BM25LineScorer": ("fovea.backends", "BM25LineScorer"),
    "CompiledResult": ("fovea.backends", "CompiledResult"),
    "LineScorer": ("fovea.backends", "LineScorer"),
    "SWEPrunerLineScorer": ("fovea.backends", "SWEPrunerLineScorer"),
    "list_backends": ("fovea.backends", "list_backends"),
    "load_scorer_backend": ("fovea.backends", "load_scorer_backend"),
    "register_backend": ("fovea.backends", "register_backend"),
    "resolve_device": ("fovea.device", "resolve_device"),
    "resolve_dtype": ("fovea.device", "resolve_dtype"),
    "HeadConfig": ("fovea.heads", "HeadConfig"),
    "SpotlightHeads": ("fovea.heads", "SpotlightHeads"),
    "SpotlightLoss": ("fovea.heads", "SpotlightLoss"),
    "SpotlightOutput": ("fovea.heads", "SpotlightOutput"),
    "abstain_auroc": ("fovea.metrics", "abstain_auroc"),
    "compute_ece": ("fovea.metrics", "compute_ece"),
    "recall_at_frac": ("fovea.metrics", "recall_at_frac"),
    "roc_auc_score": ("fovea.metrics", "roc_auc_score"),
    "FoveaHFEngine": ("fovea.nf4_engine", "FoveaHFEngine"),
    "FoveaNF4Engine": ("fovea.nf4_engine", "FoveaNF4Engine"),
    "load_fovea_engine": ("fovea.nf4_engine", "load_fovea_engine"),
    "PromptWindow": ("fovea.prompt", "PromptWindow"),
    "build_sandwich_windows": ("fovea.prompt", "build_sandwich_windows"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'fovea' has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
