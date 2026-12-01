"""Shared, leakage-safe recharge feature construction for Parts B and D."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SNAPSHOT = "2026-03-31"
NUMERIC_FEATURES = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAKAGE_FEATURES = ["closure_request_logged", "next_cycle_recharge_inr"]


def build_feature_table(subscribers: pd.DataFrame | None = None,
                        recharges: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join subscriber rows to as-of-snapshot successful and failed recharge features."""
    if subscribers is None:
        subscribers = pd.read_csv(ROOT / "data" / "clean" / "subscribers.csv")
    if recharges is None:
        recharges = pd.read_csv(ROOT / "data" / "clean" / "recharges.csv")
    recharges = recharges.copy()
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])
    recharges = recharges[recharges["recharge_date"] <= pd.Timestamp(SNAPSHOT)]
    recharges["status"] = recharges["status"].str.lower()
    counts = recharges.pivot_table(index="subscriber_id", columns="status", values="recharge_id",
                                   aggfunc="count", fill_value=0)
    for status in ("success", "failed"):
        if status not in counts:
            counts[status] = 0
    last_success = (recharges[recharges["status"] == "success"].groupby("subscriber_id")["recharge_date"].max())
    features = subscribers.merge(counts[["success", "failed"]].rename(columns={"success": "n_success_6m", "failed": "n_failed_6m"}),
                                 on="subscriber_id", how="left")
    features["n_success_6m"] = features["n_success_6m"].fillna(0).astype(int)
    features["n_failed_6m"] = features["n_failed_6m"].fillna(0).astype(int)
    features["recency_days"] = (pd.Timestamp(SNAPSHOT) - features["subscriber_id"].map(last_success)).dt.days
    return features


def build_feature_rows_from_sql(conn: sqlite3.Connection, subscriber_ids: list[str]) -> pd.DataFrame:
    """Read source features and snapshot recharge aggregates through SQL for selected IDs."""
    rows: list[dict] = []
    query = """SELECT s.*,
        COALESCE(SUM(CASE WHEN LOWER(r.status)='success' AND r.recharge_date <= ? THEN 1 ELSE 0 END),0) AS n_success_6m,
        COALESCE(SUM(CASE WHEN LOWER(r.status)='failed' AND r.recharge_date <= ? THEN 1 ELSE 0 END),0) AS n_failed_6m,
        CAST(julianday(?) - julianday(MAX(CASE WHEN LOWER(r.status)='success' AND r.recharge_date <= ? THEN r.recharge_date END)) AS INTEGER) AS recency_days
        FROM subscribers s LEFT JOIN recharges r ON r.subscriber_id=s.subscriber_id
        WHERE s.subscriber_id=? GROUP BY s.subscriber_id"""
    for subscriber_id in subscriber_ids:
        result = pd.read_sql_query(query, conn, params=[SNAPSHOT, SNAPSHOT, SNAPSHOT, SNAPSHOT, subscriber_id])
        if result.empty:
            raise KeyError(f"Unknown subscriber: {subscriber_id}")
        rows.append(result.iloc[0].to_dict())
    frame = pd.DataFrame(rows).replace({None: np.nan})
    for col in NUMERIC_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame
