# Tata Play Subscriber Retention & Support Copilot

## Overview

This capstone builds an internal retention and support copilot from deterministic synthetic data. It cleans subscriber and recharge exports, predicts April 2026 churn, estimates next-cycle revenue at risk, classifies support tickets, extracts validated ticket fields, grounds policy answers in policy text, and writes retention briefs. The data and policies are fictional; no real Tata Play subscriber information is used.

**Run state:** All four Parts have generated their metrics and output files.

## Reproduce

Run the numbered commands in one Ubuntu/WSL shell from the repository root, using CPython 3.12. This project was run in WSL because Windows Application Control blocked native data-science extensions on the Windows host. If your WSL `python` is not Python 3.12, use `uv venv --python 3.12 .venv` for step 1; install `uv` in WSL first if needed. The `all-MiniLM-L6-v2` model downloads once on first use; embeddings run with CPU PyTorch, and all language-model responses use the local `mock_llm.py` with no hosted model calls.

1. Create the virtual environment: `python -m venv .venv`
2. Activate it: `source .venv/bin/activate`
3. Install the pinned libraries: `python -m pip install -r requirements.txt`
4. Generate the synthetic inputs and policy files: `python generate_data.py`
5. Build the cleaned tables, SQLite database, and SQL results: `python part_a.py`
6. Train and score the churn models: `python part_b.py`
7. Build segments, spend models, and the priority list: `python part_c.py`
8. Run ticket, extraction, and policy retrieval workflows: `python part_d.py`
9. Generate subscriber retention briefs: `python copilot.py`
10. Render this README from the saved metrics: `python render_readme.py`

All model preprocessing and threshold selection use training and validation rows only. The test split is evaluated after the alert threshold is fixed. `LLM_MODE=live` switches `llm_client.py` to `LLM_URL` with `LLM_API_KEY` read from the environment; no key is stored in the repository.

## Part A

Raw subscribers: **2,415 × 17**, with 15 exact duplicates and 2,400 distinct subscriber IDs. Raw recharges: **13,055 × 6**, with 60 exact duplicates and 12,995 distinct recharge IDs.

The audit table shows each column’s inferred dtype and missing count/percentage.

| Raw table | Column | dtype | Missing | Missing % |
| --- | --- | --- | --- | --- |
| subscribers | subscriber_id | object | 0 | 0.00% |
| subscribers | city | object | 0 | 0.00% |
| subscribers | plan_id | object | 0 | 0.00% |
| subscribers | tenure_months | int64 | 0 | 0.00% |
| subscribers | age | float64 | 99 | 4.10% |
| subscribers | payment_mode | object | 116 | 4.80% |
| subscribers | auto_renew | object | 0 | 0.00% |
| subscribers | add_on_count | int64 | 0 | 0.00% |
| subscribers | monthly_recharge_inr | int64 | 0 | 0.00% |
| subscribers | hours_watched_per_week | float64 | 0 | 0.00% |
| subscribers | hd_hours_per_week | float64 | 0 | 0.00% |
| subscribers | sports_hours_per_week | float64 | 0 | 0.00% |
| subscribers | channels_watched | int64 | 0 | 0.00% |
| subscribers | support_calls_90d | int64 | 0 | 0.00% |
| subscribers | closure_request_logged | object | 0 | 0.00% |
| subscribers | next_cycle_recharge_inr | float64 | 516 | 21.37% |
| subscribers | churned | int64 | 0 | 0.00% |
| recharges | recharge_id | object | 0 | 0.00% |
| recharges | subscriber_id | object | 0 | 0.00% |
| recharges | recharge_date | object | 0 | 0.00% |
| recharges | amount_inr | object | 0 | 0.00% |
| recharges | status | object | 0 | 0.00% |
| recharges | channel | object | 0 | 0.00% |

Cleaning retained missing values. Subscriber exact duplicates were removed; case and whitespace were normalized in city values, then Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, and Hyd→Hyderabad. Auto-renew `Y`/`yes` became `Yes`, `N`/`no` became `No`, and ages outside 10–100 were set missing. Recharge duplicates and unknown subscriber IDs were removed, statuses lowercased, dates parsed, numeric amounts converted, and nonnumeric amounts rebuilt from the subscriber’s monthly recharge amount.

| Metric | Result |
| --- | --- |
| Clean subscribers | 2,400 |
| Subscriber exact duplicates removed | 15 |
| Clean recharges | 12,985 |
| Recharge exact duplicates removed | 60 |
| Unknown recharge subscribers removed | 10 |
| Text recharge amounts rebuilt | 364 |
| Raw city spellings / auto-renew spellings | 22 / 6 |
| Raw status spellings / nonnumeric amounts | 6 / 366 |
| Invalid ages set missing | 6 |
| Churned | 514 (21.42%) |
| Successful recharge amount | INR 6,457,573.00 |
| Missing values filled in Part A | No |

The generator's final line was exactly `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. `requirements.txt` records the frozen installed package versions, and `.gitignore` excludes `.env`, virtual environments, bytecode, and SQLite journal files.

City counts: Bengaluru: 386, Chennai: 391, Delhi: 436, Hyderabad: 262, Kolkata: 156, Mumbai: 524, Pune: 245. Auto-renew counts: No: 1355, Yes: 1045. Recharge statuses: failed: 1422, pending: 121, success: 11442.

**SQL results.** Q1 revenue, average recharge, and distinct subscribers by plan:

| Plan | Revenue | Average recharge | Subscribers |
| --- | --- | --- | --- |
| Premium | INR 1,471,199.00 | INR 860.35 | 339 |
| Standard | INR 1,323,622.00 | INR 492.60 | 559 |
| Standard HD | INR 1,283,471.00 | INR 645.61 | 407 |
| Premium Plus | INR 1,262,398.00 | INR 1,075.30 | 228 |
| Basic | INR 782,554.00 | INR 326.61 | 493 |
| Basic Lite | INR 334,329.00 | INR 224.83 | 298 |

Q2 uses a left join so subscribers without successful recharge rows remain visible: **76 subscribers**, including **68 with zero-month tenure**. An inner join would remove those unmatched subscribers before they could be counted.

Q3 rank-1 subscriber counts by city: Bengaluru: 10, Chennai: 10, Delhi: 5, Hyderabad: 5, Kolkata: 2, Mumbai: 6, Pune: 4. Q4 lists the successful recharges for TP00010 and their running total:

| Recharge ID | Date | Amount | Running total |
| --- | --- | --- | --- |
| R000053 | 2025-10-15 | INR 498.00 | INR 498.00 |
| R000055 | 2025-12-15 | INR 498.00 | INR 996.00 |
| R000056 | 2026-01-15 | INR 498.00 | INR 1,494.00 |
| R000057 | 2026-02-15 | INR 498.00 | INR 1,992.00 |
| R000058 | 2026-03-13 | INR 498.00 | INR 2,490.00 |

No missing value was filled during this Part so later model imputations can be fit on training rows only.

## Part B

Decision framing:

| Question | Answer |
| --- | --- |
| What decision does the prediction drive? | Which subscribers to prioritize for proactive retention outreach before April 2026. |
| Who acts, and what do they do? | The retention desk reviews alerts and contacts selected subscribers with an appropriate retention offer. |
| What is the target column? | `churned`. |
| Is the target numeric, categorical, or absent? | A binary category (0 = stayed, 1 = churned). |
| What does a wrong prediction cost? | A missed churner costs INR 1,200; an unnecessary offer costs INR 300. |

The class balance is 514 of 2,400 subscribers (21.42%). The split first holds out 20% as test, then splits the remaining 80% into training and validation: 1440/480/480 rows, with 308/103/103 churners. Both splits are stratified with `random_state=42`. Training fits preprocessing and models; validation tunes hyperparameters and alert threshold; the test split is reserved for final evaluation after those decisions.

The twelve numeric inputs are `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, and `recency_days`; the categorical inputs are `city`, `plan_id`, `payment_mode`, and `auto_renew`. `n_success_6m`, `n_failed_6m`, and `recency_days` use successful/failed recharges through 2026-03-31; no-success recency is missing for 76 subscribers, and missing counts are set to zero. `closure_request_logged` and `next_cycle_recharge_inr` are excluded from every production model because they are unknown at prediction time.

| Validation experiment | Accuracy | Churn F1 |
| --- | --- | --- |
| With leakage columns | 0.9833 | 0.9612 |
| Without leakage columns | 0.8229 | 0.5143 |

One `ColumnTransformer` is fit on training rows only: numeric values receive median imputation followed by `StandardScaler`, while categories receive most-frequent imputation followed by one-hot encoding. It emits 31 columns and learns median age 38; training tenure mean is 22.65 versus full-data mean 22.46. No missing values remain after transform: True.

Baseline and model comparisons:

| Model | Train accuracy | Validation accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Majority stays | — | 0.7854 | — | — | 0.0 |
| Logistic regression | — | 0.8333 | 0.6456 | 0.4951 | 0.5604 |
| Unrestricted tree | 1.0 | — | — | — | 0.4595 |
| Default forest | 1.0 | — | — | — | 0.5143 |

| Tree max depth | Train accuracy | Validation F1 |
| --- | --- | --- |
| 1 | 0.8146 | 0.4339 |
| 2 | 0.8319 | 0.4129 |
| 3 | 0.8389 | 0.4076 |
| 4 | 0.8438 | 0.4217 |
| 5 | 0.8625 | 0.5288 |
| 6 | 0.8826 | 0.5446 |
| 7 | 0.9076 | 0.488 |
| 8 | 0.9243 | 0.4893 |
| 9 | 0.9437 | 0.4679 |
| 10 | 0.9569 | 0.4404 |

The gap between training accuracy and validation F1 widens as depth increases: the greedy tree memorizes small training partitions, while deeper splits do not generalize reliably.

| Grid search | Combinations | Fits | Best parameters | Mean CV F1 | CV std |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 5 | 25 | {'model__C': 100} | 0.5073 | 0.0352 |
| Random forest | 45 | 225 | {'model__max_depth': 8, 'model__max_features': 5, 'model__n_estimators': 100} | 0.4385 | 0.0614 |

Both grids used five stratified folds on training rows only. Logistic regression was more consistent across folds (F1 standard deviation 0.0352 versus 0.0614 for the forest); lower variation makes model comparisons and threshold choices less dependent on which examples land in a fold.

Validation cost curve (INR; thresholds from 0.10 to 0.90 in 0.05 steps):

| Threshold | Logistic regression | Random forest |
| --- | --- | --- |
| 0.1 | INR 65,400.00 | INR 76,800.00 |
| 0.15 | INR 61,200.00 | INR 63,600.00 |
| 0.2 | INR 56,400.00 | INR 55,800.00 |
| 0.25 | INR 60,600.00 | INR 54,300.00 |
| 0.3 | INR 61,500.00 | INR 53,100.00 |
| 0.35 | INR 62,400.00 | INR 58,800.00 |
| 0.4 | INR 63,900.00 | INR 58,200.00 |
| 0.45 | INR 66,600.00 | INR 66,000.00 |
| 0.5 | INR 72,300.00 | INR 75,600.00 |
| 0.55 | INR 75,300.00 | INR 89,700.00 |
| 0.6 | INR 79,500.00 | INR 100,500.00 |
| 0.65 | INR 80,400.00 | INR 107,100.00 |
| 0.7 | INR 85,800.00 | INR 109,200.00 |
| 0.75 | INR 88,500.00 | INR 118,800.00 |
| 0.8 | INR 91,800.00 | INR 122,400.00 |
| 0.85 | INR 98,400.00 | INR 122,400.00 |
| 0.9 | INR 109,200.00 | INR 123,600.00 |

| Model | Chosen threshold | Validation cost |
| --- | --- | --- |
| logistic_regression | 0.2 | INR 56,400.00 |
| random_forest | 0.3 | INR 53,100.00 |

The threshold minimizes validation cost for each model. The random forest had the lower validation cost, so the cost-based rule selected it even though its individual paths are less transparent. Feature importances give the retention desk a compact summary of the strongest signals. Outreach remains governed by the documented offer rules rather than an opaque model action.

| Test model | TN / FP / FN / TP | Precision | Recall | F1 | Total cost |
| --- | --- | --- | --- | --- | --- |
| logistic_regression | 275 / 102 / 17 / 86 | 0.4574 | 0.835 | 0.5911 | INR 51,000.00 |
| random_forest | 310 / 67 / 29 / 74 | 0.5248 | 0.7184 | 0.6066 | INR 54,900.00 |
| No action | — | — | — | — | INR 123,600.00 |
| Offer everyone | — | — | — | — | INR 113,100.00 |

The selected test cost is 44.4% of the no-action cost. It meets all three project bars: cost at most INR 74,160, recall at least 0.55, and F1 at least 0.50. The saved model reload reproduces test predictions exactly: True.

Top random-forest features:

| Feature | Importance |
| --- | --- |
| num__support_calls_90d | 0.1961 |
| num__recency_days | 0.0906 |
| num__tenure_months | 0.0818 |
| num__n_success_6m | 0.0786 |
| num__hd_hours_per_week | 0.0668 |

Selected logistic-regression coefficients (standardized feature weights): cat__auto_renew_Yes: -1.3237, num__support_calls_90d: 1.0747, cat__city_Kolkata: -0.5677, cat__payment_mode_NetBanking: -0.5278, num__tenure_months: -0.5112, cat__payment_mode_UPI: -0.35, cat__plan_id_P06: -0.3008, cat__city_Mumbai: -0.2915, cat__plan_id_P01: -0.2901, cat__auto_renew_No: 0.289, num__recency_days: 0.2727, cat__city_Delhi: -0.2673, num__monthly_recharge_inr: -0.2227, num__n_success_6m: -0.2183, num__n_failed_6m: 0.2111. A positive coefficient raises churn odds; a negative coefficient lowers them.

Coefficient readings, holding other model inputs fixed:

| Coefficient | Weight | Business reading |
| --- | --- | --- |
| support_calls_90d | 1.0747 | More recent support calls are associated with higher churn odds; review repeat service issues. |
| auto_renew = Yes | -1.3237 | Auto-renew is associated with lower churn odds than its reference category; offer setup help to subscribers without it. |
| tenure_months | -0.5112 | Longer tenure is associated with lower churn odds; new subscribers may benefit from onboarding support. |

Artifacts: `outputs/churn_model.joblib` and `outputs/test_scores.csv` (480 test subscribers). The imputer, scaler, encoder, and grid searches were fit on training rows; thresholds were selected on validation rows. No test row was used for preprocessing or selection; the test set was evaluated only after the model and threshold were chosen.

## Part C

K-means used standardized tenure, weekly hours, and monthly recharge for all subscribers, with `n_init=10` and random seed 42.

| K | Inertia | Silhouette |
| --- | --- | --- |
| 2 | 3728.22 | 0.4199 |
| 3 | 2812.96 | 0.3464 |
| 4 | 2193.93 | 0.34 |
| 5 | 1781.09 | 0.3434 |
| 6 | 1502.48 | 0.344 |
| 7 | 1292.83 | 0.3638 |
| 8 | 1191.42 | 0.3355 |

K=4 was chosen using elbow shape, silhouette, and business readability. Inertia falls as K increases because additional centroids can only reduce within-cluster distance; K=2 has the highest silhouette here because the broadest split is geometrically clean. Neither metric alone defines useful subscriber groups, so K=4 balances separation with actionable profiles. Cluster numbers are nominal labels with no order. Segment profile:

| Segment ID | Name | Size | Mean tenure | Mean weekly hours | Mean recharge | Churn rate |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Everyday Viewers | 593 | 23.58 | 7.08 | INR 301.33 | 22.4% |
| 1 | Loyal Core | 543 | 34.16 | 22.24 | INR 559.73 | 13.4% |
| 2 | Premium | 480 | 34.2 | 33.64 | INR 942.32 | 10.6% |
| 3 | At-Risk | 784 | 6.32 | 14.85 | INR 513.51 | 32.8% |

A new subscriber (4 months tenure, 15 weekly hours, INR 520 recharge) is standardized with the fitted `StandardScaler`, then compared by Euclidean distance to each K=4 centroid:

| Segment | Standardized Euclidean distance |
| --- | --- |
| Everyday Viewers | 1.7083 |
| Loyal Core | 2.0937 |
| Premium | 3.117 |
| At-Risk | 0.1529 |

The closest centroid is **At-Risk** at distance 0.1529; the next nearest is 1.7083. The hand calculation agrees with `kmeans.predict`: True.

Correlation matrix for the four viewing-use features:

| Feature | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
| --- | --- | --- | --- | --- |
| hours_watched_per_week | 1.0 | 0.9788 | 0.9469 | 0.9378 |
| hd_hours_per_week | 0.9788 | 1.0 | 0.9267 | 0.9208 |
| sports_hours_per_week | 0.9469 | 0.9267 | 1.0 | 0.8914 |
| channels_watched | 0.9378 | 0.9208 | 0.8914 | 1.0 |

Pairs with absolute correlation above 0.9: hours_watched_per_week–hd_hours_per_week = 0.9788; hours_watched_per_week–sports_hours_per_week = 0.9469; hours_watched_per_week–channels_watched = 0.9378; hd_hours_per_week–sports_hours_per_week = 0.9267; hd_hours_per_week–channels_watched = 0.9208.

Spend models use only non-churned subscribers and the seven specified features. The split is 1508 training and 378 test rows (80/20, random state 42); regularized models select alpha by 5-fold training CV.

| Model | Alpha | CV R² mean | CV R² std | Test R² | MAE | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| ridge | 0.01 | 0.9941 | 0.0007 | 0.993 | INR 20.16 | INR 24.70 |
| lasso | 0.1 | 0.9941 | 0.0007 | 0.993 | INR 20.11 | INR 24.65 |
| linear regression | — | 0.9941 | 0.0007 | 0.993 | INR 20.16 | INR 24.70 |

Lasso’s exactly zero coefficients: tenure_months, hours_watched_per_week, channels_watched. With correlated inputs carrying similar signal, L1 regularization can keep one representative and shrink redundant coefficients to zero.

Across five 80% training-row subsamples, population standard deviation for the standardized `hours_watched_per_week` coefficient: linear_regression: 1.9451, ridge_alpha_30: 0.8955. Ridge stabilizes the coefficient by penalizing large weights shared across correlated features.

The 15 highest revenue-at-risk test subscribers sum to INR 8,716.53; 12 actually churned. This is a retrospective demonstration because the priority list comes from test subscribers whose outcomes are already known.

Artifacts: `outputs/segments.csv` (2,400 assignments), `outputs/retention_priority.csv` (15 rows), and `outputs/spend_model.joblib`.

## Part D

`llm_client.py` posts to `mock_llm.py` by default, checks HTTP status, returns response text for 200, retries only 429 up to three times with exponential backoff from 0.05 seconds, and records `finish_reason=length`. `LLM_MODE=live` reads the endpoint and key from environment variables.

| Client demonstration | Observed result |
| --- | --- |
| Missing Authorization | 401 |
| Wrong URL | 404 |
| max_tokens=3 | length |
| Name asked without prior turn | I do not know your name. |
| Name asked with prior turn | Your name is Asha. |
| 30 calls: recovered rate limits / total post calls | 3 / 33 |

Ticket classifier results (all prompts reset the mock counter before their run):

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
| --- | --- | --- | --- | --- |
| weak | 0 / 146 | 0 | 0.00% | 18 |
| zero_shot | 146 / 146 | 123 | 84.25% | 18 |
| few_shot | 146 / 146 | 142 | 97.26% | 18 |

Few-shot errors:

| Ticket ID | True | Predicted | Ticket text |
| --- | --- | --- | --- |
| T0041 | plan_change | billing | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | cancellation | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | cancellation | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

The remaining mistakes share two intents in one message, so keyword evidence can point to competing labels. Add explicit multi-intent examples and a tie-break rule that routes the primary requested action to the label. Chain-of-thought is useful when a decision requires a traceable multi-step rationale. It is not needed here because the mock applies a deterministic one-label rule and more generated reasoning would add token cost without changing the result.

Pydantic validation examples:

| Input | Field | Observed result / error type |
| --- | --- | --- |
| urgency='3' | urgency | 3 |
| invalid payload | urgency | less_than_equal |
| invalid payload | category | literal_error |

The string urgency `3` is coerced to integer `3`; urgency 9 and category `refund` raise `ValidationError`.

Structured extraction outcomes: valid_first_attempt: 118, valid_after_one_retry: 28, manual_review: 4. First-attempt failure kinds: invalid_json: 16, schema_invalid_json: 16; details: chatty_non_json: 12, unreadable_non_json: 4, urgency_out_of_range: 6, category_outside_literal: 10. The run recovered 23 rate-limited calls; among 146 valid records, 31 want a refund and 75 have no subscriber ID.

Tickets left at `manual_review` should be queued for a support agent; production should preserve the raw ticket, failed reply, and validation errors, and prevent an unvalidated record from driving an account action. The extraction artifact is `outputs/ticket_extractions.jsonl`.

RAG uses 13 chunks (400 characters, 60 overlap; per file: cancellation_policy.txt: 2, plan_change_policy.txt: 3, recharge_and_refund_policy.txt: 3, retention_offers_policy.txt: 3, technical_support_policy.txt: 2) and Chroma's `SentenceTransformerEmbeddingFunction` with `all-MiniLM-L6-v2`, PyTorch 2.6 CPU, and cosine distance. For answerable policy questions, correct file retrieval is 12/12 in top 3 and 12/12 at top 1; top-1 similarity ranges from 0.334 to 0.637 (mean 0.514). Unanswerable top-1 similarities: 0.069, -0.047, 0.295, 0.304. Keyword baseline top-1 accuracy is 9/12.

Meaning-based retrieval matches paraphrases and related wording, while literal keyword counts miss cases that express a policy concept using different words. The closest unanswerable question is “Is international roaming available on the mobile app?”; its wording resembles supported policy topics even though the requested fact is absent.

The rejection threshold is 0.319; the window between the lowest answerable and highest unanswerable top-1 similarities is 0.030. A narrow margin can move with a different embedding build. Grounded expected facts: 12/12; unanswerable fallback answers: 4/4 using the exact response `I don't have enough information to answer that.`; ungrounded prompt produced 1 unique answer(s).

With 200-character chunks and 30 overlap, the collection contains 25 chunks; expected facts appear in the top 3 chunks for 11/12 and in grounded answers for 8/12. Smaller chunks can split a policy condition from its action. Retrieval then returns fragments that omit the surrounding qualification, leaving the assistant less complete evidence.

Retention copilot produced 15 valid briefs. Risk bands: High: 14, Medium: 1. Actions: Offer an auto-renew setup call and a 7 day grace extension.: 4, Offer a loyalty discount of 15 percent on the next three recharges.: 4, Offer a free add-on pack for 2 months.: 6, No retention offer applies; keep monitoring the account.: 1. Consistency checks passed: True.

| Risk / rule | Recommendation |
| --- | --- |
| High and ≥3 failed recharges | Auto-renew setup call and 7-day grace extension |
| Otherwise High and tenure ≥12 months | 15% loyalty discount on the next three recharges |
| Otherwise High | Free add-on pack for 2 months |
| Medium or Low | No retention offer; continue monitoring |

All briefs cite `retention_offers_policy.txt`; the JSONL output is `outputs/retention_briefs.jsonl`.

## Limitations and Next Steps

- The subscriber, recharge, ticket, and policy content is synthetic and cannot establish real-world churn or support performance.
- The model uses one observation window and one April 2026 outcome period, so its calibration and feature effects may not transfer to another season.
- The language-model client uses a deterministic mock for grading; a live model could phrase answers differently and would require monitoring and access controls.
- The priority list uses test subscribers whose churn outcomes are already known; it demonstrates ranking and is not a forward-looking validation set.
- The RAG threshold has a narrow margin between the lowest supported and highest unsupported retrieval similarities; a model build change could flip borderline questions.
- Before operational use, evaluate on later time periods, calibrate predicted probabilities, monitor drift and retrieval abstentions, and route manual-review records to trained agents.
