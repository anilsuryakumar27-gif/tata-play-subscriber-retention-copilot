"""Train a leakage-safe churn classifier and select an alert threshold on validation only."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL_FEATURES, FEATURES, LEAKAGE_FEATURES, NUMERIC_FEATURES, build_feature_table

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Create the single train-fitted impute, scale, and one-hot preprocessing plan."""
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)],
                             verbose_feature_names_out=True)


def score_binary(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return positive-class binary classification metrics with stable zero handling."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def threshold_cost(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Measure false-negative and false-positive cost at one chosen alert threshold."""
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 2),
        "cost_inr": int(1200 * fn + 300 * fp),
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
        **score_binary(y_true, predictions),
    }


def main() -> None:
    """Fit baselines and cross-validated models, then persist the selected model and scores."""
    OUT.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)
    data = build_feature_table()
    data["churned"] = data["churned"].astype(int)
    X, y = data[FEATURES], data["churned"].to_numpy()
    all_indices = np.arange(len(data))
    train_val_idx, test_idx = train_test_split(all_indices, test_size=0.2, stratify=y, random_state=42)
    train_idx, val_idx = train_test_split(train_val_idx, test_size=0.25,
                                          stratify=y[train_val_idx], random_state=42)
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_val, y_val = X.iloc[val_idx], y[val_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    transformed_train = prep.fit_transform(X_train)
    num_imputer = prep.named_transformers_["num"].named_steps["imputer"]
    num_scaler = prep.named_transformers_["num"].named_steps["scaler"]
    dense_train = transformed_train.toarray() if hasattr(transformed_train, "toarray") else np.asarray(transformed_train)
    transformed_has_missing = bool(np.isnan(dense_train).any())

    leakage_data = data[FEATURES + LEAKAGE_FEATURES]
    leakage_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leakage_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leakage_pipe = Pipeline([("prep", make_preprocessor(leakage_num, leakage_cat)),
                             ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
    leakage_pipe.fit(leakage_data.iloc[train_idx], y_train)
    leakage_val_pred = leakage_pipe.predict(leakage_data.iloc[val_idx])
    safe_leakage_forest = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                                    ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
    safe_leakage_forest.fit(X_train, y_train)
    safe_leakage_pred = safe_leakage_forest.predict(X_val)

    majority_pred = np.zeros(len(y_val), dtype=int)
    majority = {"accuracy": round(float(accuracy_score(y_val, majority_pred)), 4),
                "f1": round(float(f1_score(y_val, majority_pred, zero_division=0)), 4)}
    logistic = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                         ("model", LogisticRegression(max_iter=1000))])
    logistic.fit(X_train, y_train)
    logistic_validation = score_binary(y_val, logistic.predict(X_val))
    tree_rows = {}
    for depth in range(1, 11):
        tree = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                         ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))])
        tree.fit(X_train, y_train)
        tree_rows[str(depth)] = {
            "train_accuracy": round(float(accuracy_score(y_train, tree.predict(X_train))), 4),
            "validation_f1": round(float(f1_score(y_val, tree.predict(X_val), zero_division=0)), 4),
        }
    unrestricted_tree = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                                   ("model", DecisionTreeClassifier(random_state=42))])
    unrestricted_tree.fit(X_train, y_train)
    default_forest = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                               ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
    default_forest.fit(X_train, y_train)

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    logistic_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                  ("model", LogisticRegression(max_iter=1000))]),
        {"model__C": [0.01, 0.1, 1, 10, 100]}, scoring="f1", cv=folds, n_jobs=1, return_train_score=False,
    )
    forest_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                  ("model", RandomForestClassifier(random_state=42))]),
        {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
         "model__max_features": [3, 4, 5]}, scoring="f1", cv=folds, n_jobs=1, return_train_score=False,
    )
    logistic_grid.fit(X_train, y_train)
    forest_grid.fit(X_train, y_train)

    candidate_models = {"logistic_regression": logistic_grid.best_estimator_,
                        "random_forest": forest_grid.best_estimator_}
    val_probabilities = {name: model.predict_proba(X_val)[:, 1] for name, model in candidate_models.items()}
    thresholds = [round(float(t), 2) for t in np.arange(0.10, 0.901, 0.05)]
    validation_costs: dict[str, list[dict]] = {}
    chosen_validation: dict[str, dict] = {}
    for name, probabilities in val_probabilities.items():
        curve = [threshold_cost(y_val, probabilities, t) for t in thresholds]
        validation_costs[name] = curve
        chosen_validation[name] = min(curve, key=lambda row: (row["cost_inr"], -row["recall"], -row["threshold"]))
    selected_name = min(chosen_validation, key=lambda name: (chosen_validation[name]["cost_inr"], name != "random_forest"))
    selected_model = candidate_models[selected_name]
    selected_threshold = chosen_validation[selected_name]["threshold"]

    # Test metrics are computed only after model and threshold selection are complete.
    test_results = {}
    for name, model in candidate_models.items():
        test_results[name] = threshold_cost(y_test, model.predict_proba(X_test)[:, 1], chosen_validation[name]["threshold"])
    test_probabilities = selected_model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= selected_threshold).astype(int)
    model_path = OUT / "churn_model.joblib"
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)
    reload_predictions_match = bool(np.array_equal(selected_model.predict(X_test), reloaded.predict(X_test)))
    scores = pd.DataFrame({
        "subscriber_id": data.iloc[test_idx]["subscriber_id"].to_numpy(),
        "churn_probability": test_probabilities,
        "churned": y_test,
    })
    scores.to_csv(OUT / "test_scores.csv", index=False, float_format="%.8f")

    rf_best = forest_grid.best_estimator_
    feature_names = rf_best.named_steps["prep"].get_feature_names_out()
    rf_importances = rf_best.named_steps["model"].feature_importances_
    importance_order = np.argsort(rf_importances)[::-1][:5]
    importance = [{"feature": str(feature_names[i]), "importance": round(float(rf_importances[i]), 4)}
                  for i in importance_order]
    lr_best = logistic_grid.best_estimator_
    lr_names = lr_best.named_steps["prep"].get_feature_names_out()
    lr_coefs = lr_best.named_steps["model"].coef_[0]
    selected_coef_indices = list(np.argsort(np.abs(lr_coefs))[::-1][:15])
    for wanted in ("num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"):
        match = np.flatnonzero(lr_names == wanted)
        if len(match) and int(match[0]) not in selected_coef_indices:
            selected_coef_indices.append(int(match[0]))
    coefficient_signs = {str(lr_names[i]): round(float(lr_coefs[i]), 4) for i in selected_coef_indices}

    no_action_cost = int(1200 * int(y_test.sum()))
    everyone_cost = int(300 * int((y_test == 0).sum()))
    metrics = {
        "class_balance": {"churners": int(y.sum()), "rows": int(len(y)), "percent": round(100 * float(y.mean()), 2)},
        "split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx),
                  "train_churners": int(y_train.sum()), "validation_churners": int(y_val.sum()), "test_churners": int(y_test.sum())},
        "feature_columns": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES,
                            "output_columns": int(transformed_train.shape[1]),
                            "learned_median_age": float(num_imputer.statistics_[NUMERIC_FEATURES.index("age")]),
                            "learned_mean_tenure": float(num_scaler.mean_[NUMERIC_FEATURES.index("tenure_months")]),
                            "full_data_mean_tenure": float(pd.to_numeric(data["tenure_months"]).mean()),
                            "no_missing_after_transform": not transformed_has_missing},
        "leakage_validation": {"with_leakage": score_binary(y_val, leakage_val_pred),
                               "without_leakage": score_binary(y_val, safe_leakage_pred)},
        "baselines": {"majority": majority, "logistic_regression": logistic_validation,
                      "unrestricted_tree": {"train_accuracy": round(float(accuracy_score(y_train, unrestricted_tree.predict(X_train))), 4),
                                             "validation_f1": round(float(f1_score(y_val, unrestricted_tree.predict(X_val), zero_division=0)), 4)},
                      "default_forest": {"train_accuracy": round(float(accuracy_score(y_train, default_forest.predict(X_train))), 4),
                                         "validation_f1": round(float(f1_score(y_val, default_forest.predict(X_val), zero_division=0)), 4)},
                      "tree_depth_sweep": tree_rows},
        "cross_validation": {
            "folds": 5,
            "logistic_regression": {"best_params": logistic_grid.best_params_,
                "mean_f1": round(float(logistic_grid.best_score_), 4),
                "std_f1": round(float(logistic_grid.cv_results_["std_test_score"][logistic_grid.best_index_]), 4)},
            "random_forest": {"combination_count": len(forest_grid.cv_results_["params"]),
                "fit_count": len(forest_grid.cv_results_["params"]) * 5, "best_params": forest_grid.best_params_,
                "mean_f1": round(float(forest_grid.best_score_), 4),
                "std_f1": round(float(forest_grid.cv_results_["std_test_score"][forest_grid.best_index_]), 4)},
        },
        "validation_thresholds": {"costs": validation_costs, "chosen": chosen_validation,
                                  "selected_model": selected_name, "selected_threshold": selected_threshold},
        "test": {"models": test_results, "no_action_cost_inr": no_action_cost,
                 "offer_everyone_cost_inr": everyone_cost,
                 "selected_cost_fraction_of_no_action": round(test_results[selected_name]["cost_inr"] / no_action_cost, 4),
                 "selected_model": selected_name, "selected_threshold": selected_threshold,
                 "reload_predictions_match": reload_predictions_match},
        "random_forest_top_features": importance,
        "logistic_regression_coefficients": coefficient_signs,
    }
    (OUT / "part_b_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
