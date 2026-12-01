"""Build subscriber segments, estimate next-cycle spend, and rank revenue at risk."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import build_feature_table

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
CLUSTER_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
SPEND_FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
                  "sports_hours_per_week", "channels_watched", "support_calls_90d"]


def regression_scores(model: Pipeline, X_train: pd.DataFrame, y_train: pd.Series,
                      X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Return cross-validated and held-out regression metrics for a fitted pipeline."""
    pred = model.predict(X_test)
    return {
        "test_r2": round(float(r2_score(y_test, pred)), 4),
        "test_mae": round(float(mean_absolute_error(y_test, pred)), 2),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
    }


def main() -> None:
    """Run K-means and spend-model comparisons, then write segment and risk outputs."""
    OUT.mkdir(parents=True, exist_ok=True)
    data = build_feature_table()
    data["churned"] = data["churned"].astype(int)

    cluster_scaler = StandardScaler()
    X_cluster = cluster_scaler.fit_transform(data[CLUSTER_FEATURES])
    cluster_rows = []
    cluster_models = {}
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(X_cluster)
        cluster_models[k] = (model, labels)
        cluster_rows.append({"k": k, "inertia": round(float(model.inertia_), 2),
                             "silhouette": round(float(silhouette_score(X_cluster, labels)), 4)})
    chosen_k = 4
    kmeans, labels = cluster_models[chosen_k]
    clustered = data[["subscriber_id", "tenure_months", "hours_watched_per_week", "monthly_recharge_inr", "churned"]].copy()
    clustered["segment_id"] = labels
    profile = (clustered.groupby("segment_id").agg(
        size=("subscriber_id", "size"), mean_tenure_months=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"), churn_rate=("churned", "mean"))
        .reset_index())
    at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])
    premium_id = int(profile.loc[profile["mean_monthly_recharge_inr"].idxmax(), "segment_id"])
    segment_names = {}
    for row in profile.to_dict(orient="records"):
        segment_id = int(row["segment_id"])
        if segment_id == at_risk_id:
            segment_names[segment_id] = "At-Risk"
        elif segment_id == premium_id:
            segment_names[segment_id] = "Premium"
        elif row["mean_tenure_months"] >= profile["mean_tenure_months"].median():
            segment_names[segment_id] = "Loyal Core"
        else:
            segment_names[segment_id] = "Everyday Viewers"
    profile["segment_name"] = profile["segment_id"].map(segment_names)
    profile = profile.sort_values("segment_id")
    profile_for_json = profile.copy()
    profile_for_json["churn_rate"] = profile_for_json["churn_rate"].round(4)
    profile_for_json["mean_tenure_months"] = profile_for_json["mean_tenure_months"].round(2)
    profile_for_json["mean_weekly_hours"] = profile_for_json["mean_weekly_hours"].round(2)
    profile_for_json["mean_monthly_recharge_inr"] = profile_for_json["mean_monthly_recharge_inr"].round(2)

    new_customer = pd.DataFrame([{"tenure_months": 4, "hours_watched_per_week": 15,
                                  "monthly_recharge_inr": 520}], columns=CLUSTER_FEATURES)
    scaled_new = cluster_scaler.transform(new_customer)[0]
    distances = np.linalg.norm(kmeans.cluster_centers_ - scaled_new, axis=1)
    nearest_id = int(np.argmin(distances))
    predicted_id = int(kmeans.predict(cluster_scaler.transform(new_customer))[0])

    corr_columns = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
    correlation = data[corr_columns].corr().round(4)
    high_correlations = []
    for i, left in enumerate(corr_columns):
        for right in corr_columns[i + 1:]:
            value = float(correlation.loc[left, right])
            if abs(value) > 0.9:
                high_correlations.append({"feature_a": left, "feature_b": right, "correlation": round(value, 4)})

    nonchurn = data[data["churned"] == 0].copy()
    target = pd.to_numeric(nonchurn["next_cycle_recharge_inr"], errors="coerce")
    valid_target = target.notna()
    nonchurn = nonchurn.loc[valid_target]
    target = target.loc[valid_target].astype(float)
    X_spend = nonchurn[SPEND_FEATURES]
    x_train, x_test, y_train, y_test = train_test_split(X_spend, target, test_size=0.2, random_state=42)
    alpha_grid = {"model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]}
    cv_models = {}
    cv_summary = {}
    for name, estimator in [("ridge", Ridge()), ("lasso", Lasso(max_iter=10000))]:
        grid = GridSearchCV(Pipeline([("scale", StandardScaler()), ("model", estimator)]),
                            alpha_grid, scoring="r2", cv=5, n_jobs=1)
        grid.fit(x_train, y_train)
        cv_models[name] = grid.best_estimator_
        cv_summary[name] = {"best_alpha": float(grid.best_params_["model__alpha"]),
                            "cv_r2_mean": round(float(grid.best_score_), 4),
                            "cv_r2_std": round(float(grid.cv_results_["std_test_score"][grid.best_index_]), 4),
                            "metrics": regression_scores(grid.best_estimator_, x_train, y_train, x_test, y_test)}
    linear = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
    linear.fit(x_train, y_train)
    linear_cv = cross_val_score(linear, x_train, y_train, cv=5, scoring="r2")
    cv_summary["linear_regression"] = {"cv_r2_mean": round(float(linear_cv.mean()), 4),
                                       "cv_r2_std": round(float(linear_cv.std()), 4),
                                       "metrics": regression_scores(linear, x_train, y_train, x_test, y_test)}
    ridge = cv_models["ridge"]
    lasso = cv_models["lasso"]
    joblib.dump(ridge, OUT / "spend_model.joblib")
    lasso_coefs = lasso.named_steps["model"].coef_
    lasso_zero = [name for name, value in zip(SPEND_FEATURES, lasso_coefs) if float(value) == 0.0]

    stability = {"linear_regression": [], "ridge_alpha_30": []}
    for seed in range(5):
        sample = x_train.sample(frac=0.8, random_state=seed)
        sample_y = y_train.loc[sample.index]
        lin = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]).fit(sample, sample_y)
        rid = Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=30))]).fit(sample, sample_y)
        idx = SPEND_FEATURES.index("hours_watched_per_week")
        stability["linear_regression"].append(float(lin.named_steps["model"].coef_[idx]))
        stability["ridge_alpha_30"].append(float(rid.named_steps["model"].coef_[idx]))
    stability_std = {key: float(np.std(values, ddof=0)) for key, values in stability.items()}

    test_scores = pd.read_csv(OUT / "test_scores.csv")
    test_subscribers = data[data["subscriber_id"].isin(test_scores["subscriber_id"])].copy()
    test_spend_x = test_subscribers[SPEND_FEATURES]
    predicted_spend = ridge.predict(test_spend_x)
    predictions = pd.DataFrame({"subscriber_id": test_subscribers["subscriber_id"].to_numpy(),
                                "predicted_next_recharge_inr": predicted_spend})
    priority = test_scores.merge(predictions, on="subscriber_id")
    priority["revenue_at_risk_inr"] = priority["churn_probability"] * priority["predicted_next_recharge_inr"]
    segments = pd.DataFrame({"subscriber_id": data["subscriber_id"], "segment_id": labels.astype(int)})
    segments["segment_name"] = segments["segment_id"].map(segment_names)
    segments.to_csv(OUT / "segments.csv", index=False)
    priority = priority.merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id")
    priority = priority.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    priority_cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
                     "segment_name", "churned"]
    priority[priority_cols].to_csv(OUT / "retention_priority.csv", index=False, float_format="%.8f")

    metrics = {
        "kmeans": {"table": cluster_rows, "chosen_k": chosen_k,
                   "profile": profile_for_json.to_dict(orient="records"),
                   "new_subscriber": {"nearest_segment_id": nearest_id, "nearest_segment_name": segment_names[nearest_id],
                       "distance": round(float(distances[nearest_id]), 4),
                       "next_nearest_distance": round(float(np.sort(distances)[1]), 4),
                       "distances_by_segment": [{"segment_id": i, "segment_name": segment_names[i],
                           "distance": round(float(distances[i]), 4)} for i in range(len(distances))],
                       "kmeans_predict_agrees": nearest_id == predicted_id}},
        "correlation_matrix": correlation.to_dict(orient="index"), "correlations_above_0_9": high_correlations,
        "spend_models": {"split": {"train": int(len(x_train)), "test": int(len(x_test))},
                         "results": cv_summary, "lasso_zero_coefficients": lasso_zero,
                         "hours_coefficient_subsamples": stability,
                         "hours_coefficient_population_std": stability_std},
        "priority": {"rows": int(len(priority)), "sum_revenue_at_risk_inr": round(float(priority["revenue_at_risk_inr"].sum()), 2),
                     "actually_churned": int(priority["churned"].sum())},
    }
    (OUT / "part_c_metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
