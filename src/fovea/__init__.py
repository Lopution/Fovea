"""Fovea-3B: Single-pass full-context line-level neural context compiler."""
from __future__ import annotations

from fovea.heads import HeadConfig, SpotlightHeads, SpotlightLoss, SpotlightOutput
from fovea.metrics import (
    abstain_auroc,
    compute_ece,
    recall_at_frac,
    roc_auc_score,
)
from fovea.nf4_engine import (
    FoveaHFEngine,
    FoveaNF4Engine,
    load_fovea_engine,
    resolve_device,
    resolve_dtype,
)
from fovea.prompt import PromptWindow, build_sandwich_windows
from fovea.runtime import CompiledResult

__all__ = [
    "CompiledResult",
    "FoveaHFEngine",
    "FoveaNF4Engine",
    "HeadConfig",
    "PromptWindow",
    "SpotlightHeads",
    "SpotlightLoss",
    "SpotlightOutput",
    "abstain_auroc",
    "build_sandwich_windows",
    "compute_ece",
    "load_fovea_engine",
    "recall_at_frac",
    "resolve_device",
    "resolve_dtype",
    "roc_auc_score",
]
