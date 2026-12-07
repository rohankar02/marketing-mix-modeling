from mmm.config import load_config
from mmm.data_sim import simulate_marketing_data
from mmm.warehouse import build_modeling_mart


def test_duckdb_warehouse_preserves_weekly_totals(tmp_path):
    cfg = load_config("config/mmm_config.yaml")
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "test_mmm.duckdb"

    sim_data = simulate_marketing_data(cfg, raw_dir=raw_dir)
    mart = build_modeling_mart(raw_dir=raw_dir, db_path=db_path, sql_dir="sql")

    assert len(mart) == cfg.raw["simulation"]["n_weeks"]
    expected_cols = {
        "week_start",
        "time_idx",
        "sales",
        "tv_spend",
        "search_spend",
        "social_spend",
        "display_spend",
        "total_media_spend",
        "promo_flag",
        "price_index",
        "price_index_centered",
    }
    assert expected_cols.issubset(set(mart.columns))

    raw_total = sim_data["raw_media_spend"]["spend"].sum()
    mart_total = mart["total_media_spend"].sum()
    assert abs(raw_total - mart_total) < 1e-2
