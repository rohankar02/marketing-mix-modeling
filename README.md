# Marketing Mix Model (MMM)

A weekly Marketing Mix Modeling pipeline combining DuckDB SQL feature engineering, a `statsmodels` OLS baseline with hand-written adstock and saturation transforms, a `PyMC-Marketing` Bayesian MMM, `ArviZ` / `TimeSeriesSplit` / VIF diagnostics, and `scipy.optimize` (SLSQP) budget reallocation.

## Project Structure

```text
├── config/
│   └── mmm_config.yaml          # Simulation parameters, CV, MCMC, and optimizer constraints
├── docs/
│   └── model_development_doc.md # Model development & governance documentation
├── sql/
│   ├── 01_ingest_raw.sql        # Raw CSV ingestion into DuckDB
│   └── 02_build_features.sql    # Weekly spend aggregation & feature joins
├── src/mmm/
│   ├── config.py                # Typed YAML config loader
│   ├── data_sim.py              # 182-week synthetic data generator with ground truth
│   ├── warehouse.py             # DuckDB runner executing sql/*.sql
│   ├── transforms.py            # Geometric adstock & logistic saturation transforms
│   ├── baseline_ols.py          # Statsmodels OLS baseline with profiled transforms
│   ├── bayesian_mmm.py          # PyMC-Marketing Bayesian MMM wrapper
│   ├── diagnostics.py           # ArviZ diagnostics, VIF, TimeSeriesSplit CV, PPC coverage
│   ├── optimizer.py             # SLSQP constrained budget optimizer
│   └── pipeline.py              # End-to-end CLI entrypoint
├── tests/
│   ├── test_optimizer.py
│   ├── test_transforms.py
│   └── test_warehouse.py
└── pyproject.toml
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run tests and linter
ruff check src tests
pytest

# Run end-to-end pipeline
python -m mmm.pipeline --config config/mmm_config.yaml --out-dir outputs
```

## Outputs

Running `python -m mmm.pipeline` writes diagnostic tables and plots to `outputs/`:
- `metrics_summary.json`: Train/holdout metrics, PPC coverage, ArviZ summary, and optimization uplift
- `parameter_recovery.csv`: True vs. OLS vs. Bayesian adstock/saturation/contribution recovery
- `timeseries_cv_baseline.csv`: Expanding-window `TimeSeriesSplit` CV results
- `vif_table.csv`: Multicollinearity diagnostics (VIF)
- `budget_optimization.csv`: Current vs. SLSQP optimal weekly spend and marginal ROAS
- `sales_fit_and_holdout.png`, `channel_contribution_recovery.png`, `budget_reallocation.png`, `saturation_curves.png`
