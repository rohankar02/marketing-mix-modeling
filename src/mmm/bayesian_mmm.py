from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation


@dataclass
class BayesianMMMResult:
    mmm: MMM
    channel_spend_cols: list[str]
    channel_names: list[str]
    control_cols: list[str]
    in_sample_ppc: np.ndarray
    holdout_ppc: np.ndarray
    channel_contributions: pd.DataFrame
    posterior_channel_params: pd.DataFrame


def fit_bayesian_mmm(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    channel_names: list[str],
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    cores: int = 1,
    target_accept: float = 0.90,
    adstock_l_max: int = 8,
    yearly_seasonality: int = 2,
    random_seed: int = 42,
) -> BayesianMMMResult:
    """Fit a PyMC-Marketing Bayesian MMM with GeometricAdstock and LogisticSaturation."""
    channel_spend_cols = [f"{ch}_spend" for ch in channel_names]
    control_cols = ["time_idx", "promo_flag", "price_index_centered"]
    feature_cols = ["week_start", *channel_spend_cols, *control_cols]

    X_train = train_df[feature_cols].copy()
    y_train = train_df["sales"].copy()

    X_holdout = holdout_df[feature_cols].copy()

    mmm = MMM(
        date_column="week_start",
        channel_columns=channel_spend_cols,
        target_column="sales",
        adstock=GeometricAdstock(l_max=adstock_l_max),
        saturation=LogisticSaturation(),
        control_columns=control_cols,
        yearly_seasonality=yearly_seasonality,
        adstock_first=True,
    )

    mmm.fit(
        X=X_train,
        y=y_train,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=cores,
        target_accept=target_accept,
        random_seed=random_seed,
        progressbar=False,
    )

    y_scale = float(y_train.max())

    # In-sample posterior predictive (scaled back to original sales units)
    ppc_in = mmm.sample_posterior_predictive(
        X=X_train,
        extend_idata=True,
        combined=True,
        include_last_observations=False,
        random_seed=random_seed,
        progressbar=False,
    )
    in_sample_ppc = ppc_in["y"].to_numpy().T * y_scale  # shape: (n_samples, n_train_weeks)

    # Out-of-time holdout posterior predictive (scaled back to original sales units)
    ppc_out = mmm.sample_posterior_predictive(
        X=X_holdout,
        extend_idata=False,
        combined=True,
        include_last_observations=True,
        random_seed=random_seed,
        progressbar=False,
    )
    holdout_ppc = ppc_out["y"].to_numpy().T * y_scale  # shape: (n_samples, n_holdout_weeks)

    # Channel contributions on original sales scale
    mean_contrib_df = mmm.compute_mean_contributions_over_time(central_tendency="mean")
    contrib_df = pd.DataFrame({"week_start": train_df["week_start"].values})
    for col_name, ch in zip(channel_spend_cols, channel_names, strict=True):
        if col_name in mean_contrib_df.columns:
            contrib_df[f"{ch}_contrib"] = mean_contrib_df[col_name].to_numpy(dtype=float)
        else:
            contrib_da = mmm.idata.posterior["channel_contribution"].mean(dim=("chain", "draw")) * y_scale
            contrib_df[f"{ch}_contrib"] = contrib_da.sel(channel=col_name).to_numpy(dtype=float)

    # Posterior mean channel parameters (alpha, lam, beta on original sales scale)
    post = mmm.idata.posterior
    param_rows = []
    for i, ch in enumerate(channel_names):
        col_name = channel_spend_cols[i]
        alpha_mean = float(post["adstock_alpha"].sel(channel=col_name).mean().item())
        lam_mean = float(post["saturation_lam"].sel(channel=col_name).mean().item())
        beta_scaled = float(post["saturation_beta"].sel(channel=col_name).mean().item())
        param_rows.append(
            {
                "channel": ch,
                "alpha_post_mean": round(alpha_mean, 4),
                "lam_post_mean": round(lam_mean, 4),
                "beta_orig_scale_mean": round(beta_scaled * y_scale, 2),
                "spend_scale": float(train_df[col_name].max()),
            }
        )
    posterior_params_df = pd.DataFrame(param_rows)

    return BayesianMMMResult(
        mmm=mmm,
        channel_spend_cols=channel_spend_cols,
        channel_names=channel_names,
        control_cols=control_cols,
        in_sample_ppc=in_sample_ppc,
        holdout_ppc=holdout_ppc,
        channel_contributions=contrib_df,
        posterior_channel_params=posterior_params_df,
    )
