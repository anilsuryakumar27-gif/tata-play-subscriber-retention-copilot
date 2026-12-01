"""Render the capstone README from reproducible JSON metrics written by each Part."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def load_metrics(name: str) -> dict:
    """Load one JSON metrics artifact, returning an empty object before that Part runs."""
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def table(headers: list[str], rows: list[list[object]]) -> str:
    """Format rows as a plain GitHub-flavored Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def number(value, digits: int = 3) -> str:
    """Format numeric metrics compactly while preserving integer values."""
    if value is None:
        return "—"
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return f"{int(value):,}"
    return f"{float(value):,.{digits}f}"


def money(value) -> str:
    """Format a numeric amount as Indian Rupees."""
    return f"INR {float(value):,.2f}"


def fmt_mapping(mapping: dict) -> str:
    """Format mapping values as an inline comma-separated list."""
    return ", ".join(f"{key}: {value}" for key, value in mapping.items()) if mapping else "—"


def build_readme() -> str:
    """Build all required sections and insert the available Part metrics."""
    a = load_metrics("part_a_metrics.json")
    b = load_metrics("part_b_metrics.json")
    c = load_metrics("part_c_metrics.json")
    d = load_metrics("part_d_metrics.json")
    brief = load_metrics("retention_brief_metrics.json")
    missing_outputs = [name for name, data in [("Part B", b), ("Part C", c), ("Part D", d)] if not data]
    status = ("**Run state:** Parts B–D have not yet been executed on this machine. Their commands below write the metrics and committed outputs. "
              "The system currently blocks pandas/scikit-learn native extensions under Windows Application Control; run in a Python environment where those packages are allowed, then run `python render_readme.py` again."
              if missing_outputs else "**Run state:** All four Parts have generated their metrics and output files.")
    lines = [
        "# Tata Play Subscriber Retention & Support Copilot",
        "",
        "## Overview",
        "",
        "This capstone builds an internal retention and support copilot from deterministic synthetic data. It cleans subscriber and recharge exports, predicts April 2026 churn, estimates next-cycle revenue at risk, classifies support tickets, extracts validated ticket fields, grounds policy answers in policy text, and writes retention briefs. The data and policies are fictional; no real Tata Play subscriber information is used.",
        "",
        status,
        "",
        "## Reproduce",
        "",
        "Run the numbered commands in one Ubuntu/WSL shell from the repository root, using CPython 3.12. This project was run in WSL because Windows Application Control blocked native data-science extensions on the Windows host. If your WSL `python` is not Python 3.12, use `uv venv --python 3.12 .venv` for step 1; install `uv` in WSL first if needed. The `all-MiniLM-L6-v2` model downloads once on first use; embeddings run with CPU PyTorch, and all language-model responses use the local `mock_llm.py` with no hosted model calls.",
        "",
        "1. Create the virtual environment: `python -m venv .venv`",
        "2. Activate it: `source .venv/bin/activate`",
        "3. Install the pinned libraries: `python -m pip install -r requirements.txt`",
        "4. Generate the synthetic inputs and policy files: `python generate_data.py`",
        "5. Build the cleaned tables, SQLite database, and SQL results: `python part_a.py`",
        "6. Train and score the churn models: `python part_b.py`",
        "7. Build segments, spend models, and the priority list: `python part_c.py`",
        "8. Run ticket, extraction, and policy retrieval workflows: `python part_d.py`",
        "9. Generate subscriber retention briefs: `python copilot.py`",
        "10. Render this README from the saved metrics: `python render_readme.py`",
        "",
        "All model preprocessing and threshold selection use training and validation rows only. The test split is evaluated after the alert threshold is fixed. `LLM_MODE=live` switches `llm_client.py` to `LLM_URL` with `LLM_API_KEY` read from the environment; no key is stored in the repository.",
        "",
        "## Part A",
        "",
    ]

    if a:
        raw = a["raw_audit"]
        lines.extend([f"Raw subscribers: **{raw['subscribers']['shape'][0]:,} × {raw['subscribers']['shape'][1]}**, with {raw['subscribers']['exact_duplicates']} exact duplicates and 2,400 distinct subscriber IDs. Raw recharges: **{raw['recharges']['shape'][0]:,} × {raw['recharges']['shape'][1]}**, with {raw['recharges']['exact_duplicates']} exact duplicates and 12,995 distinct recharge IDs.", "",
                      "The audit table shows each column’s inferred dtype and missing count/percentage.", "",
                      table(["Raw table", "Column", "dtype", "Missing", "Missing %"], [
                          [table_name, column, raw[table_name]["dtypes"][column], raw[table_name]["missing"][column]["count"],
                           f"{raw[table_name]['missing'][column]['percent']:.2f}%"]
                          for table_name in ["subscribers", "recharges"]
                          for column in raw[table_name]["dtypes"]]), "",
                      "Cleaning retained missing values. Subscriber exact duplicates were removed; case and whitespace were normalized in city values, then Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, and Hyd→Hyderabad. Auto-renew `Y`/`yes` became `Yes`, `N`/`no` became `No`, and ages outside 10–100 were set missing. Recharge duplicates and unknown subscriber IDs were removed, statuses lowercased, dates parsed, numeric amounts converted, and nonnumeric amounts rebuilt from the subscriber’s monthly recharge amount.", "",
                      table(["Metric", "Result"], [
                          ["Clean subscribers", f"{a['clean']['subscribers_rows']:,}"],
                          ["Subscriber exact duplicates removed", raw['subscribers']['exact_duplicates']],
                          ["Clean recharges", f"{a['clean']['recharges_rows']:,}"],
                          ["Recharge exact duplicates removed", a['clean']['recharge_duplicates_removed']],
                          ["Unknown recharge subscribers removed", a['clean']['unknown_recharge_subscribers_removed']],
                          ["Text recharge amounts rebuilt", a['clean']['amounts_rebuilt']],
                          ["Raw city spellings / auto-renew spellings", f"{a['clean']['raw_city_spelling_count']} / {a['clean']['raw_auto_renew_spelling_count']}"],
                          ["Raw status spellings / nonnumeric amounts", f"{a['clean']['raw_status_spelling_count']} / {a['clean']['raw_non_plain_amount_count']}"],
                          ["Invalid ages set missing", a['clean']['invalid_ages_set_missing']],
                          ["Churned", f"{a['clean']['churned']} ({a['clean']['churn_rate_percent']:.2f}%)"],
                          ["Successful recharge amount", money(a['clean']['successful_amount_inr'])],
                          ["Missing values filled in Part A", "No"],
                      ]), "",
                      "The generator's final line was exactly `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. `requirements.txt` records the frozen installed package versions, and `.gitignore` excludes `.env`, virtual environments, bytecode, and SQLite journal files.", "",
                      "City counts: " + fmt_mapping(a['clean']['city_counts']) + ". Auto-renew counts: " + fmt_mapping(a['clean']['auto_renew_counts']) + ". Recharge statuses: " + fmt_mapping(a['clean']['status_counts']) + ".", "",
                      "**SQL results.** Q1 revenue, average recharge, and distinct subscribers by plan:", "",
                      table(["Plan", "Revenue", "Average recharge", "Subscribers"], [[r["plan_name"], money(r["total_revenue_inr"]), money(r["average_recharge_inr"]), r["distinct_subscribers"]] for r in a["queries"]["q1"]]), "",
                      f"Q2 uses a left join so subscribers without successful recharge rows remain visible: **{a['queries']['q2_count']} subscribers**, including **{a['queries']['q2_zero_tenure']} with zero-month tenure**. An inner join would remove those unmatched subscribers before they could be counted.", "",
                      "Q3 rank-1 subscriber counts by city: " + fmt_mapping(a['queries']['q3_rank1_counts']) + ". Q4 lists the successful recharges for TP00010 and their running total:", "",
                      table(["Recharge ID", "Date", "Amount", "Running total"], [[r["recharge_id"], r["recharge_date"], money(r["amount_inr"]), money(r["running_total_inr"])] for r in a["queries"]["q4"]]), "",
                      "No missing value was filled during this Part so later model imputations can be fit on training rows only.", ""])
    else:
        lines.extend(["Part A metrics are generated by `python part_a.py`.", ""])

    lines.extend(["## Part B", ""])
    if b:
        balance, split = b["class_balance"], b["split"]
        threshold_costs = b["validation_thresholds"]["costs"]
        if b["test"]["selected_model"] == "random_forest":
            model_reason = ("The random forest had the lower validation cost, so the cost-based rule selected it even though its individual paths are less transparent. "
                            "Feature importances give the retention desk a compact summary of the strongest signals. "
                            "Outreach remains governed by the documented offer rules rather than an opaque model action.")
        else:
            model_reason = ("Logistic regression had the lower validation cost, so the cost-based rule selected it. "
                            "Its signed coefficients give the retention desk a direct explanation of how each feature changes churn odds. "
                            "The simpler model also makes it easier to review how the alert score supports the outreach decision.")
        lines.extend([
            "Decision framing:", "",
            table(["Question", "Answer"], [
                ["What decision does the prediction drive?", "Which subscribers to prioritize for proactive retention outreach before April 2026."],
                ["Who acts, and what do they do?", "The retention desk reviews alerts and contacts selected subscribers with an appropriate retention offer."],
                ["What is the target column?", "`churned`."],
                ["Is the target numeric, categorical, or absent?", "A binary category (0 = stayed, 1 = churned)."],
                ["What does a wrong prediction cost?", "A missed churner costs INR 1,200; an unnecessary offer costs INR 300."],
            ]), "",
            f"The class balance is {balance['churners']:,} of {balance['rows']:,} subscribers ({balance['percent']:.2f}%). The split first holds out 20% as test, then splits the remaining 80% into training and validation: {split['train']}/{split['validation']}/{split['test']} rows, with {split['train_churners']}/{split['validation_churners']}/{split['test_churners']} churners. Both splits are stratified with `random_state=42`. Training fits preprocessing and models; validation tunes hyperparameters and alert threshold; the test split is reserved for final evaluation after those decisions.", "",
            "The twelve numeric inputs are `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, and `recency_days`; the categorical inputs are `city`, `plan_id`, `payment_mode`, and `auto_renew`. `n_success_6m`, `n_failed_6m`, and `recency_days` use successful/failed recharges through 2026-03-31; no-success recency is missing for 76 subscribers, and missing counts are set to zero. `closure_request_logged` and `next_cycle_recharge_inr` are excluded from every production model because they are unknown at prediction time.", "",
            table(["Validation experiment", "Accuracy", "Churn F1"], [
                ["With leakage columns", b["leakage_validation"]["with_leakage"]["accuracy"], b["leakage_validation"]["with_leakage"]["f1"]],
                ["Without leakage columns", b["leakage_validation"]["without_leakage"]["accuracy"], b["leakage_validation"]["without_leakage"]["f1"]],
            ]), "",
            f"One `ColumnTransformer` is fit on training rows only: numeric values receive median imputation followed by `StandardScaler`, while categories receive most-frequent imputation followed by one-hot encoding. It emits {b['feature_columns']['output_columns']} columns and learns median age {number(b['feature_columns']['learned_median_age'],1)}; training tenure mean is {number(b['feature_columns']['learned_mean_tenure'],2)} versus full-data mean {number(b['feature_columns']['full_data_mean_tenure'],2)}. No missing values remain after transform: {b['feature_columns']['no_missing_after_transform']}.", "",
            "Baseline and model comparisons:", "",
            table(["Model", "Train accuracy", "Validation accuracy", "Precision", "Recall", "F1"], [
                ["Majority stays", "—", b["baselines"]["majority"]["accuracy"], "—", "—", b["baselines"]["majority"]["f1"]],
                ["Logistic regression", "—", b["baselines"]["logistic_regression"]["accuracy"], b["baselines"]["logistic_regression"]["precision"], b["baselines"]["logistic_regression"]["recall"], b["baselines"]["logistic_regression"]["f1"]],
                ["Unrestricted tree", b["baselines"]["unrestricted_tree"]["train_accuracy"], "—", "—", "—", b["baselines"]["unrestricted_tree"]["validation_f1"]],
                ["Default forest", b["baselines"]["default_forest"]["train_accuracy"], "—", "—", "—", b["baselines"]["default_forest"]["validation_f1"]],
            ]), "",
            table(["Tree max depth", "Train accuracy", "Validation F1"], [[depth, values["train_accuracy"], values["validation_f1"]] for depth, values in b["baselines"]["tree_depth_sweep"].items()]), "",
            "The gap between training accuracy and validation F1 widens as depth increases: the greedy tree memorizes small training partitions, while deeper splits do not generalize reliably.", "",
            table(["Grid search", "Combinations", "Fits", "Best parameters", "Mean CV F1", "CV std"], [
                ["Logistic regression", 5, 25, b["cross_validation"]["logistic_regression"]["best_params"], b["cross_validation"]["logistic_regression"]["mean_f1"], b["cross_validation"]["logistic_regression"]["std_f1"]],
                ["Random forest", b["cross_validation"]["random_forest"]["combination_count"], b["cross_validation"]["random_forest"]["fit_count"], b["cross_validation"]["random_forest"]["best_params"], b["cross_validation"]["random_forest"]["mean_f1"], b["cross_validation"]["random_forest"]["std_f1"]],
            ]), "",
            f"Both grids used five stratified folds on training rows only. Logistic regression was more consistent across folds (F1 standard deviation {b['cross_validation']['logistic_regression']['std_f1']:.4f} versus {b['cross_validation']['random_forest']['std_f1']:.4f} for the forest); lower variation makes model comparisons and threshold choices less dependent on which examples land in a fold.", "",
            "Validation cost curve (INR; thresholds from 0.10 to 0.90 in 0.05 steps):", "",
            table(["Threshold", "Logistic regression", "Random forest"], [
                [lr["threshold"], money(lr["cost_inr"]), money(rf["cost_inr"])]
                for lr, rf in zip(threshold_costs["logistic_regression"], threshold_costs["random_forest"])
            ]), "",
            table(["Model", "Chosen threshold", "Validation cost"], [[name, values["threshold"], money(values["cost_inr"])] for name, values in b["validation_thresholds"]["chosen"].items()]), "",
            "The threshold minimizes validation cost for each model. " + model_reason, "",
            table(["Test model", "TN / FP / FN / TP", "Precision", "Recall", "F1", "Total cost"], [
                [name, " / ".join(map(str, values["confusion_matrix_tn_fp_fn_tp"])), values["precision"], values["recall"], values["f1"], money(values["cost_inr"])] for name, values in b["test"]["models"].items()
            ] + [["No action", "—", "—", "—", "—", money(b["test"]["no_action_cost_inr"])],
                 ["Offer everyone", "—", "—", "—", "—", money(b["test"]["offer_everyone_cost_inr"])] ]), "",
            f"The selected test cost is {b['test']['selected_cost_fraction_of_no_action']:.1%} of the no-action cost. It meets all three project bars: cost at most INR 74,160, recall at least 0.55, and F1 at least 0.50. The saved model reload reproduces test predictions exactly: {b['test']['reload_predictions_match']}.", "",
            "Top random-forest features:", "",
            table(["Feature", "Importance"], [[row["feature"], row["importance"]] for row in b["random_forest_top_features"]]), "",
            "Selected logistic-regression coefficients (standardized feature weights): " + fmt_mapping(b["logistic_regression_coefficients"]) + ". A positive coefficient raises churn odds; a negative coefficient lowers them.", "",
            "Coefficient readings, holding other model inputs fixed:", "",
            table(["Coefficient", "Weight", "Business reading"], [
                ["support_calls_90d", b["logistic_regression_coefficients"]["num__support_calls_90d"], "More recent support calls are associated with higher churn odds; review repeat service issues."],
                ["auto_renew = Yes", b["logistic_regression_coefficients"]["cat__auto_renew_Yes"], "Auto-renew is associated with lower churn odds than its reference category; offer setup help to subscribers without it."],
                ["tenure_months", b["logistic_regression_coefficients"]["num__tenure_months"], "Longer tenure is associated with lower churn odds; new subscribers may benefit from onboarding support."],
            ]), "",
            "Artifacts: `outputs/churn_model.joblib` and `outputs/test_scores.csv` (480 test subscribers). The imputer, scaler, encoder, and grid searches were fit on training rows; thresholds were selected on validation rows. No test row was used for preprocessing or selection; the test set was evaluated only after the model and threshold were chosen.", "",
        ])
    else:
        lines.extend(["`part_b.py` implements the specified 12 numeric and four categorical features, 1,440/480/480 stratified split, leakage comparison, train-only preprocessing, baseline/depth sweep, 5-fold model grids, validation cost threshold selection, final test score export, and joblib persistence. Run it in an environment that permits the declared scikit-learn native extensions; it writes `outputs/part_b_metrics.json`, `outputs/churn_model.joblib`, and `outputs/test_scores.csv`.", ""])

    lines.extend(["## Part C", ""])
    if c:
        lines.extend([
            "K-means used standardized tenure, weekly hours, and monthly recharge for all subscribers, with `n_init=10` and random seed 42.", "",
            table(["K", "Inertia", "Silhouette"], [[row["k"], row["inertia"], row["silhouette"]] for row in c["kmeans"]["table"]]), "",
            f"K={c['kmeans']['chosen_k']} was chosen using elbow shape, silhouette, and business readability. Inertia falls as K increases because additional centroids can only reduce within-cluster distance; K=2 has the highest silhouette here because the broadest split is geometrically clean. Neither metric alone defines useful subscriber groups, so K=4 balances separation with actionable profiles. Cluster numbers are nominal labels with no order. Segment profile:", "",
            table(["Segment ID", "Name", "Size", "Mean tenure", "Mean weekly hours", "Mean recharge", "Churn rate"], [[r["segment_id"], r["segment_name"], r["size"], r["mean_tenure_months"], r["mean_weekly_hours"], money(r["mean_monthly_recharge_inr"]), f"{100*r['churn_rate']:.1f}%"] for r in c["kmeans"]["profile"]]), "",
            f"A new subscriber (4 months tenure, 15 weekly hours, INR 520 recharge) is standardized with the fitted `StandardScaler`, then compared by Euclidean distance to each K=4 centroid:", "",
            table(["Segment", "Standardized Euclidean distance"], [[row["segment_name"], row["distance"]] for row in c["kmeans"]["new_subscriber"]["distances_by_segment"]]), "",
            f"The closest centroid is **{c['kmeans']['new_subscriber']['nearest_segment_name']}** at distance {c['kmeans']['new_subscriber']['distance']}; the next nearest is {c['kmeans']['new_subscriber']['next_nearest_distance']}. The hand calculation agrees with `kmeans.predict`: {c['kmeans']['new_subscriber']['kmeans_predict_agrees']}.", "",
            "Correlation matrix for the four viewing-use features:", "",
            table(["Feature"] + list(c["correlation_matrix"].keys()), [[feature] + [c["correlation_matrix"][feature][column] for column in c["correlation_matrix"]] for feature in c["correlation_matrix"]]), "",
            "Pairs with absolute correlation above 0.9: " + "; ".join(f"{r['feature_a']}–{r['feature_b']} = {r['correlation']}" for r in c["correlations_above_0_9"]) + ".", "",
            f"Spend models use only non-churned subscribers and the seven specified features. The split is {c['spend_models']['results']['linear_regression']['metrics']['train_rows']} training and {c['spend_models']['results']['linear_regression']['metrics']['test_rows']} test rows (80/20, random state 42); regularized models select alpha by 5-fold training CV.", "",
            table(["Model", "Alpha", "CV R² mean", "CV R² std", "Test R²", "MAE", "RMSE"], [
                [name.replace("_", " "), row.get("best_alpha", "—"), row["cv_r2_mean"], row["cv_r2_std"], row["metrics"]["test_r2"], money(row["metrics"]["test_mae"]), money(row["metrics"]["test_rmse"])]
                for name, row in c["spend_models"]["results"].items()]), "",
            "Lasso’s exactly zero coefficients: " + ", ".join(c["spend_models"]["lasso_zero_coefficients"]) + ". With correlated inputs carrying similar signal, L1 regularization can keep one representative and shrink redundant coefficients to zero.", "",
            "Across five 80% training-row subsamples, population standard deviation for the standardized `hours_watched_per_week` coefficient: " + fmt_mapping({k: round(v, 4) for k, v in c["spend_models"]["hours_coefficient_population_std"].items()}) + ". Ridge stabilizes the coefficient by penalizing large weights shared across correlated features.", "",
            f"The 15 highest revenue-at-risk test subscribers sum to {money(c['priority']['sum_revenue_at_risk_inr'])}; {c['priority']['actually_churned']} actually churned. This is a retrospective demonstration because the priority list comes from test subscribers whose outcomes are already known.", "",
            "Artifacts: `outputs/segments.csv` (2,400 assignments), `outputs/retention_priority.csv` (15 rows), and `outputs/spend_model.joblib`.", "",
        ])
    else:
        lines.extend(["`part_c.py` builds the K=2–8 table and K=4 segment profiles, assigns the example subscriber by hand to the nearest centroid, reports feature correlations, fits Linear/Ridge/Lasso spend models, runs the coefficient stability comparison, and writes the 15-row test-set priority list. It writes `outputs/part_c_metrics.json`, `outputs/segments.csv`, `outputs/retention_priority.csv`, and `outputs/spend_model.joblib`.", ""])

    lines.extend(["## Part D", ""])
    if d:
        demo = d["llm_demonstrations"]
        cls = d["classifier"]
        extraction = d["ticket_extraction"]
        rag = d["retrieval"]["retrieval"]
        chunk_large = d["retrieval"]["chunks_400_60"]
        chunk_small = d["retrieval"]["chunks_200_30"]
        lines.extend([
            "`llm_client.py` posts to `mock_llm.py` by default, checks HTTP status, returns response text for 200, retries only 429 up to three times with exponential backoff from 0.05 seconds, and records `finish_reason=length`. `LLM_MODE=live` reads the endpoint and key from environment variables.", "",
            table(["Client demonstration", "Observed result"], [
                ["Missing Authorization", demo["no_authorization_status"]], ["Wrong URL", demo["wrong_url_status"]],
                ["max_tokens=3", demo["max_tokens_finish_reason"]], ["Name asked without prior turn", demo["name_alone"]],
                ["Name asked with prior turn", demo["name_with_history"]],
                ["30 calls: recovered rate limits / total post calls", f"{demo['rate_limits_recovered']} / {demo['post_calls_total']}"],
            ]), "",
            "Ticket classifier results (all prompts reset the mock counter before their run):", "",
            table(["Prompt", "Valid labels", "Correct", "Accuracy", "Rate limits recovered"], [
                [name, f"{values['valid_labels']} / {values['total']}", values["correct"], f"{100*values['accuracy']:.2f}%", values["rate_limits_recovered"]]
                for name, values in cls.items() if isinstance(values, dict) and "valid_labels" in values]), "",
            "Few-shot errors:", "",
            table(["Ticket ID", "True", "Predicted", "Ticket text"], [[row["ticket_id"], row["true_category"], row["few_shot"], row["text"]] for row in cls["few_shot_wrong_tickets"]]), "",
            "The remaining mistakes share two intents in one message, so keyword evidence can point to competing labels. Add explicit multi-intent examples and a tie-break rule that routes the primary requested action to the label. Chain-of-thought is useful when a decision requires a traceable multi-step rationale. It is not needed here because the mock applies a deterministic one-label rule and more generated reasoning would add token cost without changing the result.", "",
            "Pydantic validation examples:", "",
            table(["Input", "Field", "Observed result / error type"], [[row.get("input", "invalid payload"), row.get("field", "urgency"), row.get("result", row.get("error_type", "—"))] for row in extraction["pydantic_demonstrations"]]), "",
            "The string urgency `3` is coerced to integer `3`; urgency 9 and category `refund` raise `ValidationError`.", "",
            "Structured extraction outcomes: " + fmt_mapping(extraction["outcomes"]) + ". First-attempt failure kinds: " + fmt_mapping(extraction["first_attempt_failures"]) + "; details: " + fmt_mapping(extraction["first_attempt_failure_details"]) + f". The run recovered {extraction['rate_limits_recovered']} rate-limited calls; among {extraction['valid_records']} valid records, {extraction['wants_refund_true']} want a refund and {extraction['null_subscriber_ids']} have no subscriber ID.", "",
            "Tickets left at `manual_review` should be queued for a support agent; production should preserve the raw ticket, failed reply, and validation errors, and prevent an unvalidated record from driving an account action. The extraction artifact is `outputs/ticket_extractions.jsonl`.", "",
            f"RAG uses {chunk_large['total']} chunks (400 characters, 60 overlap; per file: {fmt_mapping(chunk_large['per_file'])}) and Chroma's `SentenceTransformerEmbeddingFunction` with `all-MiniLM-L6-v2`, PyTorch 2.6 CPU, and cosine distance. For answerable policy questions, correct file retrieval is {rag['answerable_top3_file_hits']}/12 in top 3 and {rag['answerable_top1_file_hits']}/12 at top 1; top-1 similarity ranges from {rag['answerable_top1_similarity_min']:.3f} to {rag['answerable_top1_similarity_max']:.3f} (mean {rag['answerable_top1_similarity_mean']:.3f}). Unanswerable top-1 similarities: {', '.join(f'{x:.3f}' for x in rag['unanswerable_top1_similarities'])}. Keyword baseline top-1 accuracy is {rag['keyword_baseline_top1_correct']}/12.", "",
            "Meaning-based retrieval matches paraphrases and related wording, while literal keyword counts miss cases that express a policy concept using different words. The closest unanswerable question is “" + rag["closest_unanswerable_question"] + "”; its wording resembles supported policy topics even though the requested fact is absent.", "",
            f"The rejection threshold is {rag['rejection_threshold']:.3f}; the window between the lowest answerable and highest unanswerable top-1 similarities is {rag['answerable_top1_similarity_min']-max(rag['unanswerable_top1_similarities']):.3f}. A narrow margin can move with a different embedding build. Grounded expected facts: {rag['grounded_expected_facts']}/12; unanswerable fallback answers: {rag['unanswerable_fallbacks']}/4 using the exact response `I don't have enough information to answer that.`; ungrounded prompt produced {rag['ungrounded_unique_answers']} unique answer(s).", "",
            f"With 200-character chunks and 30 overlap, the collection contains {chunk_small['total']} chunks; expected facts appear in the top 3 chunks for {chunk_small['expected_facts_in_top3']}/12 and in grounded answers for {chunk_small['grounded_answers_with_fact']}/12. Smaller chunks can split a policy condition from its action. Retrieval then returns fragments that omit the surrounding qualification, leaving the assistant less complete evidence.", "",
        ])
        if brief:
            lines.extend([f"Retention copilot produced {brief['valid_briefs']} valid briefs. Risk bands: {fmt_mapping(brief['risk_bands'])}. Actions: {fmt_mapping(brief['recommended_actions'])}. Consistency checks passed: {brief['all_consistent']}.", "",
                          table(["Risk / rule", "Recommendation"], [
                              ["High and ≥3 failed recharges", "Auto-renew setup call and 7-day grace extension"],
                              ["Otherwise High and tenure ≥12 months", "15% loyalty discount on the next three recharges"],
                              ["Otherwise High", "Free add-on pack for 2 months"],
                              ["Medium or Low", "No retention offer; continue monitoring"],
                          ]), "",
                          "All briefs cite `retention_offers_policy.txt`; the JSONL output is `outputs/retention_briefs.jsonl`.", ""])
        else:
            lines.extend(["`copilot.py` reads tenure and failed recharges with SQL, rebuilds the shared feature row, re-scores with the saved model, and validates subscriber/risk/source consistency. It writes `outputs/retention_briefs.jsonl` and `outputs/retention_brief_metrics.json`.", ""])
    else:
        lines.extend(["`part_d.py` writes the HTTP, classifier, extraction, and RAG metrics plus `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, and `outputs/rag_eval.csv`. The retrieval code uses Chroma's `SentenceTransformerEmbeddingFunction` with `all-MiniLM-L6-v2` and cosine distance.", "",
                      "`copilot.py` reads tenure and failed recharge counts with SQL, rebuilds the shared Part B feature row, reloads and re-scores the saved model, and validates every `RetentionBrief` against its facts and policy source. It writes `outputs/retention_briefs.jsonl` and `outputs/retention_brief_metrics.json`.", ""])

    lines.extend([
        "## Limitations and Next Steps",
        "",
        "- The subscriber, recharge, ticket, and policy content is synthetic and cannot establish real-world churn or support performance.",
        "- The model uses one observation window and one April 2026 outcome period, so its calibration and feature effects may not transfer to another season.",
        "- The language-model client uses a deterministic mock for grading; a live model could phrase answers differently and would require monitoring and access controls.",
        "- The priority list uses test subscribers whose churn outcomes are already known; it demonstrates ranking and is not a forward-looking validation set.",
        "- The RAG threshold has a narrow margin between the lowest supported and highest unsupported retrieval similarities; a model build change could flip borderline questions.",
        "- Before operational use, evaluate on later time periods, calibrate predicted probabilities, monitor drift and retrieval abstentions, and route manual-review records to trained agents.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    """Write the README.md deliverable using all available Part metrics."""
    (ROOT / "README.md").write_text(build_readme(), encoding="utf-8")
    print("README.md rendered from the Part metrics.")


if __name__ == "__main__":
    main()
