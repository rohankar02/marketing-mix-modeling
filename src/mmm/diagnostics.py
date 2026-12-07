from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.outliers_influence import variance_inflation_factor

from mmm.baseline_ols import fit_baseline_ols, predict_baseline_ols


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE (%), and R2."""
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def compute_vif_table(design_matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) for all non-constant predictors."""
    cols = [c for c in design_matrix.columns if c != "const"]
    X = design_matrix[cols].to_numpy(dtype=float)
    X_with_const = np.column_stack([np.ones(len(X)), X])

    rows = []
    for idx, col in enumerate(cols, start=1):
        vif_val = float(variance_inflation_factor(X_with_const, idx))
        rows.append({"feature": col, "vif": round(vif_val, 3)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def run_timeseries_cv_baseline(
    train_df: pd.DataFrame,
    channel_names: list[str],
    n_splits: int = 4,
    l_max: int = 8,
) -> pd.DataFrame:
    """Run expanding-window TimeSeriesSplit cross-validation for the statsmodels baseline."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(train_df), start=1):
        tr_sub = train_df.iloc[tr_idx].reset_index(drop=True)
        val_sub = train_df.iloc[val_idx].reset_index(drop=True)

        fitted = fit_baseline_ols(tr_sub, channel_names=channel_names, l_max=l_max)
        preds = predict_baseline_ols(fitted, val_sub)
        metrics = compute_regression_metrics(val_sub["sales"].to_numpy(dtype=float), preds)
        rows.append(
            {
                "fold": fold,
                "train_weeks": len(tr_sub),
                "val_weeks": len(val_sub),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def extract_arviz_diagnostics(idata: az.InferenceData, var_names: list[str] | None = None) -> dict[str, object]:
    """Extract R-hat, bulk/tail ESS, divergences, and posterior predictive summary from InferenceData."""
    summary = az.summary(idata, var_names=var_names) if var_names else az.summary(idata)

    rhat_col = "r_hat" if "r_hat" in summary.columns else None
    ess_bulk_col = "ess_bulk" if "ess_bulk" in summary.columns else None
    ess_tail_col = "ess_tail" if "ess_tail" in summary.columns else None

    max_rhat = float(summary[rhat_col].max()) if rhat_col else float("nan")
    min_ess_bulk = float(summary[ess_bulk_col].min()) if ess_bulk_col else float("nan")
    min_ess_tail = float(summary[ess_tail_col].min()) if ess_tail_col else float("nan")

    divergences = 0
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        divergences = int(idata.sample_stats["diverging"].sum().item())

    return {
        "max_rhat": round(max_rhat, 4),
        "min_ess_bulk": round(min_ess_bulk, 1),
        "min_ess_tail": round(min_ess_tail, 1),
        "divergences": divergences,
        "summary_df": summary,
    }


def compute_ppc_coverage(
    y_true: np.ndarray,
    y_ppc_samples: np.ndarray,
    hdi_prob: float = 0.90,
) -> dict[str, float]:
    """Compute Posterior Predictive Check metrics: point-estimate fit and empirical HDI coverage."""
    y_pred_mean = np.mean(y_ppc_samples, axis=0)
    alpha = (1.0 - hdi_prob) / 2.0
    lower = np.quantile(y_ppc_samples, alpha, axis=0)
    upper = np.quantile(y_ppc_samples, 1.0 - alpha, axis=0)
    coverage = float(np.mean((y_true >= lower) & (y_true <= upper)))

    metrics = compute_regression_metrics(y_true, y_pred_mean)
    metrics["ppc_90_coverage"] = round(coverage, 4)
    return metrics
