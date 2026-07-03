"""
Real-time fraud scoring engine. Takes a single transaction, computes its
isolation-forest anomaly score, feeds it (plus raw features) into the best
supervised model, and returns a fraud probability + decision + reason codes.
"""
import joblib
import numpy as np
import pandas as pd

BASE_FEATURES = ["amount", "hour", "distance_from_home_km", "num_txns_last_hour",
                  "merchant_risk_score", "is_foreign", "card_present"]


class FraudDetectionEngine:
    def __init__(self, model_path="models/best_model.joblib", iso_path="models/isolation_forest.joblib",
                 uses_anomaly=True):
        self.model = joblib.load(model_path)
        self.iso = joblib.load(iso_path)
        self.uses_anomaly = uses_anomaly

    def score(self, txn: dict):
        X = pd.DataFrame([[txn[c] for c in BASE_FEATURES]], columns=BASE_FEATURES)
        anomaly_score = float(-self.iso.score_samples(X)[0])

        if self.uses_anomaly:
            X_model = X.copy()
            X_model["anomaly_score"] = anomaly_score
        else:
            X_model = X

        proba = float(self.model.predict_proba(X_model)[0][1])

        if proba >= 0.7:
            decision = "BLOCK"
        elif proba >= 0.3:
            decision = "FLAG_FOR_REVIEW"
        else:
            decision = "APPROVE"

        # Simple reason codes based on feature thresholds (interpretable rules
        # layered on top of the ML score, common in real fraud systems)
        reasons = []
        if txn["distance_from_home_km"] > 50:
            reasons.append("Transaction far from home location")
        if txn["hour"] in [0, 1, 2, 3, 4]:
            reasons.append("Unusual transaction hour (late night)")
        if txn["num_txns_last_hour"] >= 3:
            reasons.append("High transaction velocity")
        if txn["merchant_risk_score"] > 0.5:
            reasons.append("High-risk merchant category")
        if txn["is_foreign"] == 1:
            reasons.append("Foreign transaction")
        if anomaly_score > 0.5:
            reasons.append("Statistically anomalous transaction pattern (Isolation Forest)")

        return {
            "fraud_probability": round(proba, 4),
            "anomaly_score": round(anomaly_score, 4),
            "decision": decision,
            "reason_codes": reasons or ["No strong individual risk signals; score driven by feature combination"],
        }


if __name__ == "__main__":
    import json
    with open("models/model_comparison.json") as f:
        comp = json.load(f)

    engine = FraudDetectionEngine(uses_anomaly=comp["uses_anomaly_score"])

    test_txns = [
        {"amount": 45.0, "hour": 14, "distance_from_home_km": 3, "num_txns_last_hour": 1,
         "merchant_risk_score": 0.15, "is_foreign": 0, "card_present": 1},
        {"amount": 890.0, "hour": 3, "distance_from_home_km": 120, "num_txns_last_hour": 5,
         "merchant_risk_score": 0.75, "is_foreign": 1, "card_present": 0},
    ]
    for t in test_txns:
        print(t)
        print(engine.score(t))
        print()
