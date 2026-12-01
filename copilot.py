"""Build validated retention briefs from SQL features, saved churn scores, and policy retrieval."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError

import llm_client
import mock_llm
from features import FEATURES, ROOT, build_feature_rows_from_sql
from part_d import POLICY_DIR, build_policy_collection, retrieve

OUT = ROOT / "outputs"
_MODEL = None
_COLLECTION = None


class RetentionBrief(BaseModel):
    """Validated structured response for one subscriber retention recommendation."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def _risk_band(probability: float) -> str:
    """Map a churn probability to the brief's fixed High, Medium, or Low risk band."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def _expected_action(risk_band: str, tenure_months: int, failed_recharges: int) -> str:
    """Return the capstone's policy-backed retention action for the supplied facts."""
    if risk_band == "High" and failed_recharges >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if risk_band == "High" and tenure_months >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    if risk_band == "High":
        return "Offer a free add-on pack for 2 months."
    return "No retention offer applies; keep monitoring the account."


def _model():
    """Load and cache the saved Part B estimator."""
    global _MODEL
    if _MODEL is None:
        _MODEL = joblib.load(OUT / "churn_model.joblib")
    return _MODEL


def _collection():
    """Load and cache the in-memory policy collection for this process."""
    global _COLLECTION
    if _COLLECTION is None:
        _COLLECTION = build_policy_collection(400, 60)
    return _COLLECTION


def _policy_context(chunks: list[dict]) -> str:
    """Format three retrieved chunks with source labels for the mock and policy model."""
    return "\n\n".join(f"[{chunk['source']}]\n{chunk['text']}" for chunk in chunks)


def build_brief(subscriber_id: str, priority_row: dict | None = None) -> dict:
    """Build and consistency-check a Pydantic retention brief for one priority subscriber."""
    global _MODEL
    if priority_row is None:
        priorities = pd.read_csv(OUT / "retention_priority.csv")
        found = priorities[priorities["subscriber_id"] == subscriber_id]
        if found.empty:
            raise KeyError(f"Subscriber is not in retention_priority.csv: {subscriber_id}")
        priority_row = found.iloc[0].to_dict()
    with sqlite3.connect(ROOT / "data" / "tataplay.db") as conn:
        feature_frame = build_feature_rows_from_sql(conn, [subscriber_id])
    feature_frame = feature_frame.replace({None: np.nan})
    probability = float(priority_row["churn_probability"])
    rescored = float(_model().predict_proba(feature_frame[FEATURES])[:, 1][0])
    if round(probability, 4) != round(rescored, 4):
        raise AssertionError(f"Saved probability {probability:.8f} differs from re-score {rescored:.8f} for {subscriber_id}")
    risk_band = _risk_band(probability)
    segment_frame = pd.read_csv(OUT / "segments.csv")
    segment_row = segment_frame.loc[segment_frame["subscriber_id"] == subscriber_id]
    if segment_row.empty:
        raise KeyError(f"Subscriber has no segment assignment: {subscriber_id}")
    segment = str(segment_row.iloc[0]["segment_name"])
    tenure = int(feature_frame.iloc[0]["tenure_months"])
    n_failed = int(feature_frame.iloc[0]["n_failed_6m"])
    query = f"retention offer for a {risk_band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    chunks = retrieve(query, 3, _collection())
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system = ("RETENTION BRIEF. Reply with one JSON object only, following the required schema. "
              "Use only the policy context; do not invent an offer or source.\n"
              + parser.get_format_instructions())
    user = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {risk_band}\ntenure_months: {tenure}\n"
            f"failed_recharges_6m: {n_failed}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{_policy_context(chunks)}")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    brief = None
    attempts = 0
    for attempt in range(3):
        attempts += 1
        reply = llm_client.call_llm(messages)
        try:
            brief = parser.parse(reply)
            if brief.subscriber_id != subscriber_id:
                raise ValueError("subscriber_id did not match the facts")
            if brief.risk_band != risk_band:
                raise ValueError("risk_band did not match the facts")
            if brief.recommended_action != _expected_action(risk_band, tenure, n_failed):
                raise ValueError("recommended_action did not match the retention policy rule")
            valid_policy_names = {path.name for path in POLICY_DIR.glob("*.txt")}
            if brief.policy_source not in valid_policy_names:
                raise ValueError("policy_source is not a real policy filename")
            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("retention brief must cite retention_offers_policy.txt")
            break
        except (OutputParserException, ValidationError, ValueError) as exc:
            if attempt >= 2:
                raise RuntimeError(f"Could not validate retention brief for {subscriber_id}: {exc}") from exc
            messages = list(messages) + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"VALIDATION ERROR: {exc}. Return a corrected JSON object."},
            ]
    if brief is None:
        raise RuntimeError(f"No retention brief returned for {subscriber_id}")
    return {"subscriber_id": subscriber_id,
            "facts": {"risk_band": risk_band, "tenure_months": tenure,
                      "failed_recharges_6m": n_failed, "segment": segment,
                      "churn_probability": probability, "rescored_probability": rescored},
            "attempts": attempts, "brief": json.loads(brief.model_dump_json())}


def main() -> None:
    """Write one validated brief for every subscriber in the Part C priority list."""
    priority = pd.read_csv(OUT / "retention_priority.csv")
    mock_llm.reset()
    llm_client.reset_client_metrics()
    records = [build_brief(row.subscriber_id, row._asdict()) for row in priority.itertuples(index=False)]
    with (OUT / "retention_briefs.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    bands = Counter(record["facts"]["risk_band"] for record in records)
    actions = Counter(record["brief"]["recommended_action"] for record in records)
    summary = {"valid_briefs": len(records), "risk_bands": dict(bands), "recommended_actions": dict(actions),
               "rate_limits_recovered": llm_client.RECOVERED_RATE_LIMITS,
               "all_consistent": all(r["subscriber_id"] == r["brief"]["subscriber_id"] and
                                      r["facts"]["risk_band"] == r["brief"]["risk_band"] and
                                      r["brief"]["recommended_action"] == _expected_action(
                                          r["facts"]["risk_band"], r["facts"]["tenure_months"],
                                          r["facts"]["failed_recharges_6m"]) and
                                      r["brief"]["policy_source"] == "retention_offers_policy.txt" for r in records)}
    (OUT / "retention_brief_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
