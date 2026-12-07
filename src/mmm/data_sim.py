from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mmm.config import MMMConfig
from mmm.transforms import transform_channel


def simulate_marketing_data(
    cfg: MMMConfig,
    raw_dir: str | Path = "data/raw",
) -> dict[str, pd.DataFrame]:
    """Simulate weekly sales with known baseline, seasonality, controls, and channel effects.

    Writes normalized raw tables (daily channel spend, weekly promos/price, weekly sales)
    plus a ground-truth table of true channel contributions for recovery validation.
    """
    sim = cfg.raw["simulation"]
    rng = np.random.default_rng(int(sim["seed"]))
    n_weeks = int(sim["n_weeks"])
    l_max = int(cfg.bayesian["adstock_l_max"])

    week_starts = pd.date_range(start=sim["start_date"], periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks, dtype=float)

    # Organic baseline + linear trend + Fourier annual & semi-annual seasonality
    seas = sim["seasonality"]
    angle_1 = 2.0 * np.pi * t / 52.1775
    angle_2 = 4.0 * np.pi * t / 52.1775
    baseline = (
        float(sim["baseline_intercept"])
        + float(sim["trend_slope"]) * t
        + float(seas["annual_sin"]) * np.sin(angle_1)
        + float(seas["annual_cos"]) * np.cos(angle_1)
        + float(seas["semi_annual_sin"]) * np.sin(angle_2)
    )

    # Controls: promotional calendar (clustered Q4 / spring events) and price index
    promo_prob = 0.14 + 0.12 * np.maximum(0.0, np.sin(angle_1 - 0.5))
    promo_flag = rng.binomial(1, promo_prob, size=n_weeks).astype(float)
    price_index = 1.0 + 0.04 * np.sin(angle_1 + 1.2) + rng.normal(0.0, 0.025, size=n_weeks)
    price_centered = price_index - 1.0

    controls_cfg = sim["controls"]
    promo_contrib = float(controls_cfg["promo_effect"]) * promo_flag
    price_contrib = float(controls_cfg["price_index_effect"]) * price_centered

    # Channel spend with realistic seasonality + mild campaign pulsing + idiosyncratic noise
    macro_pulse = 0.12 * np.sin(angle_1 - 0.4)
    weekly_spend: dict[str, np.ndarray] = {}
    true_contrib: dict[str, np.ndarray] = {}

    for ch in cfg.channels:
        flighting = 1.0 + macro_pulse + 0.10 * rng.normal(0.0, 1.0, size=n_weeks)
        raw_spend = ch.mean_spend * flighting + ch.std_spend * rng.normal(0.0, 0.75, size=n_weeks)
        # Occasional burst campaigns
        burst = rng.binomial(1, 0.08, size=n_weeks) * ch.std_spend * 1.1
        spend = np.clip(raw_spend + burst, ch.mean_spend * 0.15, None)
        weekly_spend[ch.name] = np.round(spend, 2)

        scale = float(np.max(weekly_spend[ch.name]))
        effect = ch.beta * transform_channel(
            weekly_spend[ch.name],
            alpha=ch.adstock_alpha,
            lam=ch.saturation_lam,
            scale=scale,
            l_max=l_max,
            normalize=True,
        )
        true_contrib[ch.name] = effect

    noise = rng.normal(0.0, float(sim["noise_std"]), size=n_weeks)
    total_media = sum(true_contrib.values())
    sales = np.round(baseline + promo_contrib + price_contrib + total_media + noise, 2)

    # Disaggregate weekly spend into daily channel spend records for the SQL ingestion layer
    daily_rows: list[dict[str, object]] = []
    for i, week_dt in enumerate(week_starts):
        for ch_name, arr in weekly_spend.items():
            # Split weekly spend across 7 days with Dirichlet weights so SQL SUM() recovers exact weekly spend
            weights = rng.dirichlet(np.ones(7) * 4.0)
            daily_vals = np.round(arr[i] * weights, 2)
            # Adjust last day for rounding residual so weekly sum matches exactly
            daily_vals[-1] = np.round(arr[i] - daily_vals[:-1].sum(), 2)
            for d_offset in range(7):
                daily_rows.append(
                    {
                        "spend_date": (week_dt + pd.Timedelta(days=d_offset)).strftime("%Y-%m-%d"),
                        "channel": ch_name,
                        "spend": float(daily_vals[d_offset]),
                    }
                )

    raw_media_df = pd.DataFrame(daily_rows)
    raw_promo_price_df = pd.DataFrame(
        {
            "week_start": week_starts.strftime("%Y-%m-%d"),
            "promo_flag": promo_flag.astype(int),
            "price_index": np.round(price_index, 4),
        }
    )
    raw_sales_df = pd.DataFrame(
        {
            "week_start": week_starts.strftime("%Y-%m-%d"),
            "sales": sales,
        }
    )

    truth_df = pd.DataFrame(
        {
            "week_start": week_starts,
            "baseline_plus_seasonality": baseline,
            "promo_contrib": promo_contrib,
            "price_contrib": price_contrib,
            **{f"true_{ch}_contrib": vals for ch, vals in true_contrib.items()},
            "noise": noise,
            "sales": sales,
        }
    )

    out_path = Path(raw_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_media_df.to_csv(out_path / "raw_media_spend.csv", index=False)
    raw_promo_price_df.to_csv(out_path / "raw_promotions_price.csv", index=False)
    raw_sales_df.to_csv(out_path / "raw_sales_kpi.csv", index=False)
    truth_df.to_csv(out_path / "ground_truth_contributions.csv", index=False)

    return {
        "raw_media_spend": raw_media_df,
        "raw_promotions_price": raw_promo_price_df,
        "raw_sales_kpi": raw_sales_df,
        "ground_truth": truth_df,
    }
