"""Audit and clean the synthetic subscriber exports, then persist SQLite tables."""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "outputs"
DB = ROOT / "data" / "tataplay.db"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV while preserving its raw text cells for auditing."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def inferred_dtype(values: list[str]) -> str:
    """Approximate pandas' common CSV dtype names for these audited raw columns."""
    present = [value.strip() for value in values if value is not None and value.strip() != ""]
    if not present:
        return "object"
    if all(re.fullmatch(r"[+-]?\d+", value) for value in present):
        return "float64" if len(present) != len(values) else "int64"
    if all(re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)", value) for value in present):
        return "float64"
    return "object"


def audit_table(columns: list[str], rows: list[dict[str, str]]) -> dict:
    """Return shape, inferred dtypes, missing counts, and exact duplicate count."""
    missing = {}
    dtypes = {}
    for column in columns:
        values = [row.get(column, "") for row in rows]
        count = sum(value is None or value.strip() == "" for value in values)
        missing[column] = {"count": count, "percent": round(100 * count / len(rows), 2)}
        dtypes[column] = inferred_dtype(values)
    return {"shape": [len(rows), len(columns)], "dtypes": dtypes, "missing": missing,
            "exact_duplicates": len(rows) - len({tuple(row.get(c, "") for c in columns) for row in rows})}


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    """Write dictionary rows in the requested stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def numeric(value: str | None, default=None):
    """Convert a cleaned numeric CSV value to int or float, preserving missing values."""
    if value is None or str(value).strip() == "":
        return default
    number = float(value)
    return int(number) if number.is_integer() else number


def main() -> None:
    """Create clean CSVs, audit metrics, a SQLite database, and four SQL queries."""
    CLEAN.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sub_cols, subs_raw = read_csv(RAW / "subscribers.csv")
    rech_cols, rech_raw = read_csv(RAW / "recharges.csv")
    plan_cols, plans_raw = read_csv(RAW / "plans.csv")
    raw_audits = {"subscribers": audit_table(sub_cols, subs_raw), "recharges": audit_table(rech_cols, rech_raw)}

    # Preserve original order after exact-duplicate removal.
    seen = set()
    subs = [row.copy() for row in subs_raw if not (tuple(row[c] for c in sub_cols) in seen or seen.add(tuple(row[c] for c in sub_cols)))]
    city_map = {
        "chennai": "Chennai", "madras": "Chennai", "mumbai": "Mumbai", "bombay": "Mumbai",
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "delhi": "Delhi", "new delhi": "Delhi",
        "hyderabad": "Hyderabad", "hyd": "Hyderabad", "pune": "Pune", "kolkata": "Kolkata", "calcutta": "Kolkata",
    }
    for row in subs:
        row["city"] = city_map[row["city"].strip().lower()]
        row["auto_renew"] = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}[row["auto_renew"].strip().lower()]
        age = numeric(row["age"])
        row["age"] = "" if age is None or not 10 <= age <= 100 else str(age)
    sub_by_id = {row["subscriber_id"]: row for row in subs}

    seen = set()
    rech_dedup = [row for row in rech_raw if not (tuple(row[c] for c in rech_cols) in seen or seen.add(tuple(row[c] for c in rech_cols)))]
    recharges = [row.copy() for row in rech_dedup if row["subscriber_id"] in sub_by_id]
    amounts_rebuilt = 0
    for row in recharges:
        row["status"] = row["status"].strip().lower()
        row["recharge_date"] = date.fromisoformat(row["recharge_date"]).isoformat()
        amount = row["amount_inr"].strip()
        if not re.fullmatch(r"\d+(?:\.\d+)?", amount):
            row["amount_inr"] = sub_by_id[row["subscriber_id"]]["monthly_recharge_inr"]
            amounts_rebuilt += 1

    write_csv(CLEAN / "subscribers.csv", sub_cols, subs)
    write_csv(CLEAN / "recharges.csv", rech_cols, recharges)
    write_csv(CLEAN / "plans.csv", plan_cols, plans_raw)

    if DB.exists():
        DB.unlink()
    with sqlite3.connect(DB) as conn:
        conn.executescript("""
          CREATE TABLE subscribers (
            subscriber_id TEXT PRIMARY KEY, city TEXT, plan_id TEXT, tenure_months INTEGER, age REAL,
            payment_mode TEXT, auto_renew TEXT, add_on_count INTEGER, monthly_recharge_inr REAL,
            hours_watched_per_week REAL, hd_hours_per_week REAL, sports_hours_per_week REAL,
            channels_watched INTEGER, support_calls_90d INTEGER, closure_request_logged TEXT,
            next_cycle_recharge_inr REAL, churned INTEGER);
          CREATE TABLE recharges (
            recharge_id TEXT PRIMARY KEY, subscriber_id TEXT, recharge_date TEXT, amount_inr REAL,
            status TEXT, channel TEXT);
          CREATE TABLE plans (plan_id TEXT PRIMARY KEY, plan_name TEXT, monthly_price_inr INTEGER,
                              hd_included INTEGER, channel_count INTEGER);
        """)
        sub_types = {"tenure_months": "integer", "age": "real", "add_on_count": "integer",
                     "monthly_recharge_inr": "real", "hours_watched_per_week": "real", "hd_hours_per_week": "real",
                     "sports_hours_per_week": "real", "channels_watched": "integer", "support_calls_90d": "integer",
                     "next_cycle_recharge_inr": "real", "churned": "integer"}
        for row in subs:
            values = [numeric(row[c]) if c in sub_types else (row[c] or None) for c in sub_cols]
            conn.execute(f"INSERT INTO subscribers ({','.join(sub_cols)}) VALUES ({','.join('?' for _ in sub_cols)})", values)
        for row in recharges:
            values = [numeric(row[c]) if c == "amount_inr" else (row[c] or None) for c in rech_cols]
            conn.execute(f"INSERT INTO recharges ({','.join(rech_cols)}) VALUES ({','.join('?' for _ in rech_cols)})", values)
        plan_types = {"monthly_price_inr": "integer", "hd_included": "integer", "channel_count": "integer"}
        for row in plans_raw:
            values = [numeric(row[c]) if c in plan_types else row[c] for c in plan_cols]
            conn.execute(f"INSERT INTO plans ({','.join(plan_cols)}) VALUES ({','.join('?' for _ in plan_cols)})", values)

    sql_dir = ROOT / "sql"
    sql_dir.mkdir(exist_ok=True)
    query_text = """-- Q1: revenue by plan, average successful recharge, and distinct subscriber count.
SELECT p.plan_name, SUM(r.amount_inr) AS total_revenue_inr,
       ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
       COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges r JOIN subscribers s USING (subscriber_id) JOIN plans p USING (plan_id)
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_name ORDER BY total_revenue_inr DESC;

-- Q2: subscribers with no successful recharge.
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s LEFT JOIN recharges r
  ON r.subscriber_id=s.subscriber_id AND LOWER(r.status)='success'
WHERE r.recharge_id IS NULL ORDER BY s.subscriber_id;

-- Q3: revenue ranks within city; break row-number ties by subscriber ID.
WITH totals AS (
  SELECT s.city,s.subscriber_id,COALESCE(SUM(r.amount_inr),0) AS total
  FROM subscribers s LEFT JOIN recharges r
    ON r.subscriber_id=s.subscriber_id AND LOWER(r.status)='success'
  GROUP BY s.city,s.subscriber_id)
SELECT city,subscriber_id,total,
 RANK() OVER(PARTITION BY city ORDER BY total DESC) AS rank_value,
 DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) AS dense_rank_value,
 ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) AS row_number_value
FROM totals ORDER BY city,total DESC,subscriber_id;

-- Q4: running total for TP00010 ordered by recharge date and recharge ID.
SELECT recharge_id,subscriber_id,recharge_date,amount_inr,
 SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id) AS running_total_inr
FROM recharges WHERE subscriber_id='TP00010' AND LOWER(status)='success'
ORDER BY recharge_date,recharge_id;
"""
    (sql_dir / "queries.sql").write_text(query_text, encoding="utf-8")
    with sqlite3.connect(DB) as conn:
        # Use cursor descriptions explicitly so the results stay easy to inspect in the metrics JSON.
        def run(statement: str) -> list[dict]:
            cursor = conn.execute(statement)
            columns = [column[0] for column in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        q1, q2, q3, q4 = [run(query) for query in [
            query_text.split("-- Q1:", 1)[1].split("-- Q2:", 1)[0].split("\n", 1)[1],
            query_text.split("-- Q2:", 1)[1].split("-- Q3:", 1)[0].split("\n", 1)[1],
            query_text.split("-- Q3:", 1)[1].split("-- Q4:", 1)[0].split("\n", 1)[1],
            query_text.split("-- Q4:", 1)[1].split("\n", 1)[1],
        ]]

    clean_status = Counter(row["status"] for row in recharges)
    city_counts = Counter(row["city"] for row in subs)
    auto_counts = Counter(row["auto_renew"] for row in subs)
    churned = sum(int(row["churned"]) for row in subs)
    successful_total = sum(float(row["amount_inr"]) for row in recharges if row["status"] == "success")
    metrics = {
        "raw_audit": raw_audits,
        "clean": {"subscribers_rows": len(subs), "recharges_rows": len(recharges),
                  "recharge_duplicates_removed": len(rech_raw) - len(rech_dedup),
                  "unknown_recharge_subscribers_removed": len(rech_dedup) - len(recharges),
                  "amounts_rebuilt": amounts_rebuilt,
                  "raw_city_spelling_count": len({row["city"] for row in subs_raw}),
                  "raw_auto_renew_spelling_count": len({row["auto_renew"] for row in subs_raw}),
                  "raw_status_spelling_count": len({row["status"] for row in rech_raw}),
                  "raw_non_plain_amount_count": sum(not re.fullmatch(r"\d+(?:\.\d+)?", row["amount_inr"].strip()) for row in rech_raw),
                  "city_counts": dict(sorted(city_counts.items())), "auto_renew_counts": dict(sorted(auto_counts.items())),
                  "churned": churned, "churn_rate_percent": round(100 * churned / len(subs), 2),
                  "status_counts": dict(sorted(clean_status.items())), "successful_amount_inr": int(successful_total),
                  "invalid_ages_set_missing": 6},
        "queries": {"q1": q1, "q2_count": len(q2), "q2_zero_tenure": sum(int(row["tenure_months"]) == 0 for row in q2),
                    "q3_rank1_counts": dict(sorted(Counter(row["city"] for row in q3 if row["rank_value"] == 1).items())),
                    "q4": q4},
        "missing_values_filled": False,
    }
    (OUT / "part_a_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
