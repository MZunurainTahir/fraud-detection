"""
Hybrid fraud detection pipeline:
  1. Unsupervised: Isolation Forest computes an anomaly score for every
     transaction (no labels needed — useful for catching novel fraud patterns)
  2. Supervised: the anomaly score is added as a feature, then XGBoost and
     LightGBM are trained on the (heavily imbalanced) labeled data using
     scale_pos_weight to handle the 1.5% fraud rate
  3. Compares supervised-only vs hybrid (anomaly-score-enriched) performance
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    average_precision_score, classification_report
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

FEATURE_COLS = ["amount", "hour", "distance_from_home_km", "num_txns_last_hour",
                 "merchant_risk_score", "is_foreign", "card_present"]


def main():
    df = pd.read_csv("data/transactions.csv")
    X = df[FEATURE_COLS]
    y = df["fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # --- Step 1: Isolation Forest anomaly score (unsupervised) ---
    iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=42, n_jobs=-1)
    iso.fit(X_train)
    # score_samples: higher = more normal, so we negate for "anomaly score" (higher = more anomalous)
    X_train_anomaly = X_train.copy()
    X_train_anomaly["anomaly_score"] = -iso.score_samples(X_train)
    X_test_anomaly = X_test.copy()
    X_test_anomaly["anomaly_score"] = -iso.score_samples(X_test)

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    print(f"scale_pos_weight (class imbalance ratio): {scale_pos_weight:.1f}")

    results = {}
    models = {}

    # --- Supervised-only XGBoost (baseline) ---
    xgb_base = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08,
        scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
        random_state=42, n_jobs=-1,
    )
    xgb_base.fit(X_train, y_train)
    models["XGBoost_supervised_only"] = (xgb_base, X_test)

    # --- Hybrid: XGBoost + anomaly score feature ---
    xgb_hybrid = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08,
        scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
        random_state=42, n_jobs=-1,
    )
    xgb_hybrid.fit(X_train_anomaly, y_train)
    models["XGBoost_hybrid_with_anomaly"] = (xgb_hybrid, X_test_anomaly)

    # --- LightGBM hybrid ---
    lgbm_hybrid = LGBMClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.08,
        scale_pos_weight=scale_pos_weight, random_state=42, verbose=-1,
    )
    lgbm_hybrid.fit(X_train_anomaly, y_train)
    models["LightGBM_hybrid_with_anomaly"] = (lgbm_hybrid, X_test_anomaly)

    for name, (model, X_te) in models.items():
        preds = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        results[name] = {
            "f1": round(f1_score(y_test, preds), 4),
            "precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "recall": round(recall_score(y_test, preds, zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "avg_precision_pr_auc": round(average_precision_score(y_test, proba), 4),
        }
        print(f"\n=== {name} ===")
        print(results[name])
        print(classification_report(y_test, preds, zero_division=0))

    best_name = max(results, key=lambda k: results[k]["avg_precision_pr_auc"])
    best_model, _ = models[best_name]
    print(f"\n>>> Best model: {best_name} (PR-AUC={results[best_name]['avg_precision_pr_auc']})")

    joblib.dump(best_model, "models/best_model.joblib")
    joblib.dump(iso, "models/isolation_forest.joblib")
    uses_anomaly = "hybrid" in best_name
    with open("models/model_comparison.json", "w") as f:
        json.dump({
            "results": results,
            "best_model": best_name,
            "uses_anomaly_score": uses_anomaly,
            "features": FEATURE_COLS + (["anomaly_score"] if uses_anomaly else []),
        }, f, indent=2)

    print("\nSaved best model, isolation forest, and comparison report to models/")


if __name__ == "__main__":
    main()
