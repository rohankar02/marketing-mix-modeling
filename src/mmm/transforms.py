from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def geometric_adstock(
    x: ArrayLike,
    alpha: float,
    l_max: int = 8,
    normalize: bool = True,
) -> np.ndarray:
    """Apply finite-lag geometric adstock carryover to a 1D spend series."""
    arr = np.asarray(x, dtype=float)
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    if l_max < 1:
        raise ValueError(f"l_max must be >= 1, got {l_max}")

    lags = np.arange(l_max, dtype=float)
    weights = np.power(alpha, lags)
    if normalize:
        weights = weights / weights.sum()

    out = np.zeros_like(arr, dtype=float)
    for lag, w in enumerate(weights):
        if lag == 0:
            out += w * arr
        elif lag < len(arr):
            out[lag:] += w * arr[:-lag]
    return out


def logistic_saturation(x: ArrayLike, lam: float) -> np.ndarray:
    """Apply PyMC-Marketing compatible logistic saturation: (1 - exp(-lam * x)) / (1 + exp(-lam * x))."""
    arr = np.asarray(x, dtype=float)
    if lam <= 0.0:
        raise ValueError(f"lam must be > 0, got {lam}")
    scaled = np.clip(lam * arr, -50.0, 50.0)
    exp_neg = np.exp(-scaled)
    return (1.0 - exp_neg) / (1.0 + exp_neg)


def transform_channel(
    spend: ArrayLike,
    alpha: float,
    lam: float,
    scale: float,
    l_max: int = 8,
    normalize: bool = True,
) -> np.ndarray:
    """Scale spend, apply geometric adstock, then apply logistic saturation."""
    arr = np.asarray(spend, dtype=float)
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")
    adstocked = geometric_adstock(arr / scale, alpha=alpha, l_max=l_max, normalize=normalize)
    return logistic_saturation(adstocked, lam=lam)
