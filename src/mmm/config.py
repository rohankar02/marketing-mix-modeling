from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    mean_spend: float
    std_spend: float
    adstock_alpha: float
    saturation_lam: float
    beta: float


@dataclass(frozen=True)
class MMMConfig:
    raw: dict[str, Any]
    channels: list[ChannelSpec]
    channel_names: list[str]
    holdout_weeks: int
    n_splits: int
    bayesian: dict[str, Any]
    optimization: dict[str, Any]


def load_config(path: str | Path = "config/mmm_config.yaml") -> MMMConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    channels = [
        ChannelSpec(
            name=name,
            mean_spend=float(spec["mean_spend"]),
            std_spend=float(spec["std_spend"]),
            adstock_alpha=float(spec["adstock_alpha"]),
            saturation_lam=float(spec["saturation_lam"]),
            beta=float(spec["beta"]),
        )
        for name, spec in raw["simulation"]["channels"].items()
    ]

    return MMMConfig(
        raw=raw,
        channels=channels,
        channel_names=[c.name for c in channels],
        holdout_weeks=int(raw["validation"]["holdout_weeks"]),
        n_splits=int(raw["validation"]["n_splits"]),
        bayesian=dict(raw["bayesian"]),
        optimization=dict(raw["optimization"]),
    )
