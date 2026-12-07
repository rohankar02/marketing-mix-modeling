from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mmm.baseline_ols import (
    decompose_baseline_contributions,
    fit_baseline_ols,
    predict_baseline_ols,
)
from mmm.bayesian_mmm import fit_bayesian_mmm
from mmm.config import load_config
from mmm.data_sim import simulate_marketing_data
from mmm.diagnostics import (
    compute_ppc_coverage,
    compute_regression_metrics,
    compute_vif_table,
    extract_arviz_diagnostics,
    run_timeseries_cv_baseline,
)
from mmm.optimizer import ChannelResponseCurve, optimize_budget_slsqp
from mmm.transforms import logistic_saturation
from mmm.warehouse import build_modeling_mart


def _save_plots(
    out_dir: Path,
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    ols_holdout_pred: np.ndarray,
    bayes_in_ppc: np.ndarray,
    bayes_out_ppc: np.ndarray,
    recovery_df: pd.DataFrame,
    opt_df: pd.DataFrame,
    curves: list[ChannelResponseCurve],
) -> None:
    # 1. Actual vs Predicted (Train + Holdout with 90% HDI)
    fig, ax = plt.subplots(figsize=(12, 5))
    all_dates = pd.concat([train_df["week_start"], holdout_df["week_start"]])
    all_sales = pd.concat([train_df["sales"], holdout_df["sales"]])
    ax.plot(all_dates, all_sales, color="#1f2937", linewidth=1.6, label="Actual Sales")

    in_mean = bayes_in_ppc.mean(axis=0)
    out_mean = bayes_out_ppc.mean(axis=0)
    out_lo = np.quantile(bayes_out_ppc, 0.05, axis=0)
    out_hi = np.quantile(bayes_out_ppc, 0.95, axis=0)

    ax.plot(train_df["week_start"], in_mean, color="#2563eb", linewidth=1.3, alpha=0.85, label="Bayesian MMM (Train)")
    ax.plot(holdout_df["week_start"], out_mean, color="#059669", linewidth=1.8, label="Bayesian MMM (Holdout)")
    ax.fill_between(holdout_df["week_start"], out_lo, out_hi, color="#059669", alpha=0.2, label="Holdout 90% HDI")
    ax.plot(holdout_df["week_start"], ols_holdout_pred, color="#d97706", linestyle="--", linewidth=1.5, label="Statsmodels OLS (Holdout)")
    ax.axvline(holdout_df["week_start"].iloc[0], color="#6b7280", linestyle=":", linewidth=1.2)
    ax.set_title("Weekly Sales: In-Sample Fit & 26-Week Out-of-Time Holdout")
    ax.set_ylabel("Weekly Sales ($)")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "sales_fit_and_holdout.png", dpi=150)
    plt.close(fig)

    # 2. True vs Recovered Channel Contributions (Total Train Period)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(recovery_df))
    w = 0.25
    ax.bar(x - w, recovery_df["true_total_contrib"], width=w, label="Ground Truth", color="#1f2937")
    ax.bar(x, recovery_df["ols_total_contrib"], width=w, label="Statsmodels OLS", color="#d97706")
    ax.bar(x + w, recovery_df["bayes_total_contrib"], width=w, label="PyMC-Marketing MMM", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels([c.upper() for c in recovery_df["channel"]])
    ax.set_ylabel("Cumulative Contribution ($)")
    ax.set_title("Channel Contribution Recovery (156-Week Training Window)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "channel_contribution_recovery.png", dpi=150)
    plt.close(fig)

    # 3. Budget Reallocation (Current vs SLSQP Optimal)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(opt_df))
    w = 0.35
    ax.bar(x - w / 2, opt_df["current_spend"], width=w, label="Current Weekly Spend", color="#6b7280")
    ax.bar(x + w / 2, opt_df["optimal_spend"], width=w, label="SLSQP Optimal Spend", color="#059669")
    ax.set_xticks(x)
    ax.set_xticklabels([c.upper() for c in opt_df["channel"]])
    ax.set_ylabel("Weekly Spend ($)")
    ax.set_title("Budget Reallocation Under Equal-Budget Constraint")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "budget_reallocation.png", dpi=150)
    plt.close(fig)

    # 4. Channel Saturation Curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for c in curves:
        grid = np.linspace(0.0, c.scale * 1.15, 100)
        resp = c.beta * logistic_saturation(grid / c.scale, lam=c.lam)
        ax.plot(grid, resp, linewidth=2.0, label=c.name.upper())
        cur_resp = c.beta * float(logistic_saturation(c.current_spend / c.scale, lam=c.lam))
        ax.scatter([c.current_spend], [cur_resp], s=45, zorder=5)
    ax.set_xlabel("Weekly Spend ($)")
    ax.set_ylabel("Expected Weekly Contribution ($)")
    ax.set_title("Estimated Channel Saturation Curves (Dots = Current Mean Spend)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "saturation_curves.png", dpi=150)
    plt.close(fig)


def run_pipeline(config_path: str | Path = "config/mmm_config.yaml", out_dir: str | Path = "outputs") -> dict[str, object]:
    cfg = load_config(config_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Simulate raw tables and ground truth
    sim_data = simulate_marketing_data(cfg, raw_dir="data/raw")
    truth_df = sim_data["ground_truth"]

    # 2. Load into DuckDB & execute SQL feature joins
    mart = build_modeling_mart(raw_dir="data/raw", db_path="data/mmm_warehouse.duckdb", sql_dir="sql")

    # 3. Train / Holdout split
    holdout_n = cfg.holdout_weeks
    train_df = mart.iloc[:-holdout_n].reset_index(drop=True)
    holdout_df = mart.iloc[-holdout_n:].reset_index(drop=True)
    train_truth = truth_df.iloc[:-holdout_n].reset_index(drop=True)

    # 4. Statsmodels Baseline OLS + TimeSeriesSplit CV + VIF
    l_max = int(cfg.bayesian["adstock_l_max"])
    ols_res = fit_baseline_ols(train_df, channel_names=cfg.channel_names, l_max=l_max)
    ols_train_pred = predict_baseline_ols(ols_res, train_df)
    ols_holdout_pred = predict_baseline_ols(ols_res, holdout_df)

    ols_train_metrics = compute_regression_metrics(train_df["sales"].to_numpy(), ols_train_pred)
    ols_holdout_metrics = compute_regression_metrics(holdout_df["sales"].to_numpy(), ols_holdout_pred)
    cv_df = run_timeseries_cv_baseline(
        train_df,
        channel_names=cfg.channel_names,
        n_splits=cfg.n_splits,
        l_max=l_max,
    )
    vif_df = compute_vif_table(ols_res.train_design_matrix)
    ols_contrib_df = decompose_baseline_contributions(ols_res, train_df)

    # 5. PyMC-Marketing Bayesian MMM + ArviZ Diagnostics
    bayes_cfg = cfg.bayesian
    bayes_res = fit_bayesian_mmm(
        train_df=train_df,
        holdout_df=holdout_df,
        channel_names=cfg.channel_names,
        draws=int(bayes_cfg["draws"]),
        tune=int(bayes_cfg["tune"]),
        chains=int(bayes_cfg["chains"]),
        cores=int(bayes_cfg.get("cores", 1)),
        target_accept=float(bayes_cfg["target_accept"]),
        adstock_l_max=l_max,
        yearly_seasonality=int(bayes_cfg["yearly_seasonality"]),
        random_seed=int(bayes_cfg["random_seed"]),
    )

    arviz_diag = extract_arviz_diagnostics(
        bayes_res.mmm.idata,
        var_names=[
            "adstock_alpha",
            "saturation_lam",
            "saturation_beta",
            "gamma_control",
            "intercept_contribution",
            "y_sigma",
        ],
    )
    bayes_train_metrics = compute_ppc_coverage(train_df["sales"].to_numpy(), bayes_res.in_sample_ppc)
    bayes_holdout_metrics = compute_ppc_coverage(holdout_df["sales"].to_numpy(), bayes_res.holdout_ppc)

    # 6. Ground-Truth Parameter & Contribution Recovery Table
    true_cfg = {c.name: c for c in cfg.channels}
    recovery_rows = []
    for ch in cfg.channel_names:
        true_total = float(train_truth[f"true_{ch}_contrib"].sum())
        ols_total = float(ols_contrib_df[f"{ch}_contrib"].sum())
        bayes_total = float(bayes_res.channel_contributions[f"{ch}_contrib"].sum())
        b_row = bayes_res.posterior_channel_params.loc[
            bayes_res.posterior_channel_params["channel"] == ch
        ].iloc[0]
        recovery_rows.append(
            {
                "channel": ch,
                "true_alpha": true_cfg[ch].adstock_alpha,
                "ols_alpha": round(ols_res.channel_params[ch]["alpha"], 4),
                "bayes_alpha": float(b_row["alpha_post_mean"]),
                "true_lam": true_cfg[ch].saturation_lam,
                "ols_lam": round(ols_res.channel_params[ch]["lam"], 4),
                "bayes_lam": float(b_row["lam_post_mean"]),
                "true_total_contrib": round(true_total, 2),
                "ols_total_contrib": round(ols_total, 2),
                "bayes_total_contrib": round(bayes_total, 2),
                "bayes_contrib_err_pct": round(100.0 * (bayes_total - true_total) / true_total, 2),
            }
        )
    recovery_df = pd.DataFrame(recovery_rows)

    # 7. SLSQP Budget Reallocation
    opt_cfg = cfg.optimization
    curves = []
    for _, row in bayes_res.posterior_channel_params.iterrows():
        ch = str(row["channel"])
        curves.append(
            ChannelResponseCurve(
                name=ch,
                beta=float(row["beta_orig_scale_mean"]),
                lam=float(row["lam_post_mean"]),
                scale=float(row["spend_scale"]),
                current_spend=float(train_df[f"{ch}_spend"].mean()),
            )
        )

    opt_res = optimize_budget_slsqp(
        curves=curves,
        total_budget_multiplier=float(opt_cfg["total_budget_multiplier"]),
        min_channel_ratio=float(opt_cfg["min_channel_ratio"]),
        max_channel_ratio=float(opt_cfg["max_channel_ratio"]),
    )

    # 8. Persist outputs
    mart.to_csv(out_path / "modeling_mart.csv", index=False)
    cv_df.to_csv(out_path / "timeseries_cv_baseline.csv", index=False)
    vif_df.to_csv(out_path / "vif_table.csv", index=False)
    recovery_df.to_csv(out_path / "parameter_recovery.csv", index=False)
    opt_res.summary_table.to_csv(out_path / "budget_optimization.csv", index=False)
    arviz_diag["summary_df"].to_csv(out_path / "arviz_posterior_summary.csv")

    summary_payload = {
        "n_total_weeks": int(len(mart)),
        "n_train_weeks": int(len(train_df)),
        "n_holdout_weeks": int(len(holdout_df)),
        "ols_train_metrics": ols_train_metrics,
        "ols_holdout_metrics": ols_holdout_metrics,
        "bayes_train_metrics": bayes_train_metrics,
        "bayes_holdout_metrics": bayes_holdout_metrics,
        "arviz_max_rhat": arviz_diag["max_rhat"],
        "arviz_min_ess_bulk": arviz_diag["min_ess_bulk"],
        "arviz_min_ess_tail": arviz_diag["min_ess_tail"],
        "arviz_divergences": arviz_diag["divergences"],
        "optimization_total_budget": opt_res.total_budget,
        "optimization_current_contrib": opt_res.current_total_contrib,
        "optimization_optimal_contrib": opt_res.optimal_total_contrib,
        "optimization_uplift_abs": opt_res.expected_uplift_abs,
        "optimization_uplift_pct": opt_res.expected_uplift_pct,
        "optimization_success": opt_res.success,
    }
    (out_path / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    _save_plots(
        out_dir=out_path,
        train_df=train_df,
        holdout_df=holdout_df,
        ols_holdout_pred=ols_holdout_pred,
        bayes_in_ppc=bayes_res.in_sample_ppc,
        bayes_out_ppc=bayes_res.holdout_ppc,
        recovery_df=recovery_df,
        opt_df=opt_res.summary_table,
        curves=curves,
    )

    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end Marketing Mix Modeling pipeline.")
    parser.add_argument("--config", default="config/mmm_config.yaml", help="Path to YAML config.")
    parser.add_argument("--out-dir", default="outputs", help="Directory for output artifacts.")
    args = parser.parse_args()

    summary = run_pipeline(config_path=args.config, out_dir=args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
