from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from mmm.transforms import logistic_saturation


@dataclass
class ChannelResponseCurve:
    name: str
    beta: float
    lam: float
    scale: float
    current_spend: float


@dataclass
class OptimizationResult:
    summary_table: pd.DataFrame
    total_budget: float
    current_total_contrib: float
    optimal_total_contrib: float
    expected_uplift_abs: float
    expected_uplift_pct: float
    success: bool
    message: str


def _channel_contrib(spend: float, curve: ChannelResponseCurve) -> float:
    return curve.beta * float(logistic_saturation(spend / curve.scale, lam=curve.lam))


def _marginal_roas(spend: float, curve: ChannelResponseCurve, eps: float = 1.0) -> float:
    return (_channel_contrib(spend + eps, curve) - _channel_contrib(spend - eps, curve)) / (2.0 * eps)


def optimize_budget_slsqp(
    curves: list[ChannelResponseCurve],
    total_budget_multiplier: float = 1.0,
    min_channel_ratio: float = 0.50,
    max_channel_ratio: float = 1.75,
) -> OptimizationResult:
    """Reallocate weekly media budget across channels using SLSQP under total and channel bounds."""
    current = np.array([c.current_spend for c in curves], dtype=float)
    total_budget = float(current.sum() * total_budget_multiplier)

    bounds = [
        (float(c.current_spend * min_channel_ratio), float(c.current_spend * max_channel_ratio))
        for c in curves
    ]

    min_possible = sum(lo for lo, _ in bounds)
    max_possible = sum(hi for _, hi in bounds)
    if not (min_possible <= total_budget <= max_possible):
        raise ValueError(
            f"Total budget {total_budget:.2f} is outside feasible bounds [{min_possible:.2f}, {max_possible:.2f}]."
        )

    def neg_total_contrib(x: np.ndarray) -> float:
        return -sum(_channel_contrib(float(x[i]), curves[i]) for i in range(len(curves)))

    constraints = [{"type": "eq", "fun": lambda x: float(np.sum(x) - total_budget)}]
    x0 = current * total_budget_multiplier

    res = minimize(
        neg_total_contrib,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500},
    )

    optimal = res.x if res.success else x0
    rows = []
    for i, c in enumerate(curves):
        cur_c = _channel_contrib(float(current[i]), c)
        opt_c = _channel_contrib(float(optimal[i]), c)
        rows.append(
            {
                "channel": c.name,
                "current_spend": round(float(current[i]), 2),
                "optimal_spend": round(float(optimal[i]), 2),
                "spend_change_pct": round(100.0 * (float(optimal[i]) - float(current[i])) / float(current[i]), 2),
                "current_contrib": round(cur_c, 2),
                "optimal_contrib": round(opt_c, 2),
                "current_roas": round(cur_c / float(current[i]), 4),
                "optimal_roas": round(opt_c / float(optimal[i]), 4),
                "marginal_roas_current": round(_marginal_roas(float(current[i]), c), 4),
                "marginal_roas_optimal": round(_marginal_roas(float(optimal[i]), c), 4),
            }
        )

    summary_df = pd.DataFrame(rows)
    cur_total = float(summary_df["current_contrib"].sum())
    opt_total = float(summary_df["optimal_contrib"].sum())
    uplift_abs = opt_total - cur_total
    uplift_pct = 100.0 * uplift_abs / cur_total if cur_total > 0 else 0.0

    return OptimizationResult(
        summary_table=summary_df,
        total_budget=round(total_budget, 2),
        current_total_contrib=round(cur_total, 2),
        optimal_total_contrib=round(opt_total, 2),
        expected_uplift_abs=round(uplift_abs, 2),
        expected_uplift_pct=round(uplift_pct, 2),
        success=bool(res.success),
        message=str(res.message),
    )
