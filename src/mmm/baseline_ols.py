from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize

from mmm.transforms import transform_channel


@dataclass
class BaselineOLSResult:
    model: sm.regression.linear_model.RegressionResultsWrapper
    channel_names: list[str]
    channel_params: dict[str, dict[str, float]]
    channel_scales: dict[str, float]
    l_max: int
    feature_columns: list[str]
    train_design_matrix: pd.DataFrame


def _build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["time_idx"].to_numpy(dtype=float)
    angle_1 = 2.0 * np.pi * t / 52.1775
    angle_2 = 4.0 * np.pi * t / 52.1775
    return pd.DataFrame(
        {
            "const": 1.0,
            "time_idx": t,
            "sin_1": np.sin(angle_1),
            "cos_1": np.cos(angle_1),
            "sin_2": np.sin(angle_2),
            "cos_2": np.cos(angle_2),
            "promo_flag": df["promo_flag"].to_numpy(dtype=float),
            "price_index_centered": df["price_index_centered"].to_numpy(dtype=float),
        },
        index=df.index,
    )


def build_design_matrix(
    df: pd.DataFrame,
    channel_names: list[str],
    channel_params: dict[str, dict[str, float]],
    channel_scales: dict[str, float],
    l_max: int = 8,
) -> pd.DataFrame:
    """Construct the full OLS design matrix using hand-written adstock and saturation transforms."""
    X = _build_base_features(df)
    for ch in channel_names:
        params = channel_params[ch]
        X[f"{ch}_sat"] = transform_channel(
            df[f"{ch}_spend"].to_numpy(dtype=float),
            alpha=params["alpha"],
            lam=params["lam"],
            scale=channel_scales[ch],
            l_max=l_max,
            normalize=True,
        )
    return X


def fit_baseline_ols(
    train_df: pd.DataFrame,
    channel_names: list[str],
    l_max: int = 8,
) -> BaselineOLSResult:
    """Fit a statsmodels OLS MMM by profiling adstock (alpha) and saturation (lam) parameters."""
    y = train_df["sales"].to_numpy(dtype=float)
    base_X = _build_base_features(train_df)
    channel_scales = {ch: float(train_df[f"{ch}_spend"].max()) for ch in channel_names}
    raw_spends = {ch: train_df[f"{ch}_spend"].to_numpy(dtype=float) for ch in channel_names}

    n_ch = len(channel_names)
    # Vector layout: [alpha_0, ..., alpha_{k-1}, lam_0, ..., lam_{k-1}]
    x0 = np.array([0.4] * n_ch + [2.0] * n_ch, dtype=float)
    bounds = [(0.01, 0.88)] * n_ch + [(0.3, 6.0)] * n_ch

    def objective(theta: np.ndarray) -> float:
        alphas = theta[:n_ch]
        lams = theta[n_ch:]
        media_cols = np.column_stack(
            [
                transform_channel(
                    raw_spends[ch],
                    alpha=float(alphas[i]),
                    lam=float(lams[i]),
                    scale=channel_scales[ch],
                    l_max=l_max,
                    normalize=True,
                )
                for i, ch in enumerate(channel_names)
            ]
        )
        X_mat = np.column_stack([base_X.to_numpy(dtype=float), media_cols])
        beta, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
        resid = y - X_mat @ beta
        sse = float(np.dot(resid, resid))
        # Penalize negative media coefficients so optimizer stays in economically valid region
        media_betas = beta[-n_ch:]
        neg_penalty = float(np.sum(np.minimum(media_betas, 0.0) ** 2)) * 1e6
        return sse + neg_penalty

    opt = minimize(objective, x0=x0, method="L-BFGS-B", bounds=bounds)
    best_alphas = opt.x[:n_ch]
    best_lams = opt.x[n_ch:]

    channel_params = {
        ch: {"alpha": float(best_alphas[i]), "lam": float(best_lams[i])}
        for i, ch in enumerate(channel_names)
    }

    design_df = build_design_matrix(
        train_df,
        channel_names=channel_names,
        channel_params=channel_params,
        channel_scales=channel_scales,
        l_max=l_max,
    )
    ols_model = sm.OLS(y, design_df).fit()

    return BaselineOLSResult(
        model=ols_model,
        channel_names=channel_names,
        channel_params=channel_params,
        channel_scales=channel_scales,
        l_max=l_max,
        feature_columns=list(design_df.columns),
        train_design_matrix=design_df,
    )


def predict_baseline_ols(result: BaselineOLSResult, df: pd.DataFrame) -> np.ndarray:
    """Generate sales predictions on a dataframe using fitted baseline OLS parameters."""
    X = build_design_matrix(
        df,
        channel_names=result.channel_names,
        channel_params=result.channel_params,
        channel_scales=result.channel_scales,
        l_max=result.l_max,
    )
    return result.model.predict(X[result.feature_columns]).to_numpy(dtype=float)


def decompose_baseline_contributions(
    result: BaselineOLSResult,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute weekly channel contributions from the fitted statsmodels baseline."""
    X = build_design_matrix(
        df,
        channel_names=result.channel_names,
        channel_params=result.channel_params,
        channel_scales=result.channel_scales,
        l_max=result.l_max,
    )
    params = result.model.params
    out = pd.DataFrame({"week_start": df["week_start"].values})
    for ch in result.channel_names:
        col = f"{ch}_sat"
        out[f"{ch}_contrib"] = X[col].to_numpy(dtype=float) * float(params[col])
    return out
