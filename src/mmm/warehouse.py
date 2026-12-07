from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


def build_modeling_mart(
    raw_dir: str | Path = "data/raw",
    db_path: str | Path = "data/mmm_warehouse.duckdb",
    sql_dir: str | Path = "sql",
) -> pd.DataFrame:
    """Ingest raw CSVs into DuckDB, execute SQL aggregation and joins, and return the modeling mart."""
    raw_dir_path = Path(raw_dir).resolve()
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    sql_root = Path(sql_dir)

    ingest_sql = (sql_root / "01_ingest_raw.sql").read_text(encoding="utf-8").format(
        raw_dir=str(raw_dir_path)
    )
    features_sql = (sql_root / "02_build_features.sql").read_text(encoding="utf-8")

    con = duckdb.connect(str(db_file))
    try:
        con.execute(ingest_sql)
        con.execute(features_sql)
        mart = con.execute("SELECT * FROM mmm_modeling_mart ORDER BY week_start").fetchdf()
    finally:
        con.close()

    mart["week_start"] = pd.to_datetime(mart["week_start"])
    return mart
