"""
Generates a synthetic credit-card-style transaction dataset for fraud
detection, with a highly imbalanced fraud rate (~1.5%) similar to real-world
fraud datasets (e.g. the ULB Kaggle credit card fraud dataset). Includes
behavioral features that mimic anonymized PCA-style features plus
interpretable ones (amount, hour, distance-from-home).
"""
import numpy as np
import pandas as pd

np.random.seed(42)


def generate_dataset(n=20000, fraud_rate=0.015):
    n_fraud = int(n * fraud_rate)
    n_normal = n - n_fraud

    def normal_txns(k):
        return pd.DataFrame({
            "amount": np.round(np.random.lognormal(3.2, 1.0, k), 2),
            "hour": np.random.choice(range(24), k, p=_hour_probs(normal=True)),
            "distance_from_home_km": np.round(np.abs(np.random.normal(5, 8, k)), 2),
            "num_txns_last_hour": np.random.poisson(1.2, k),
            "merchant_risk_score": np.clip(np.random.normal(0.2, 0.15, k), 0, 1),
            "is_foreign": np.random.choice([0, 1], k, p=[0.95, 0.05]),
            "card_present": np.random.choice([0, 1], k, p=[0.3, 0.7]),
            "fraud": 0,
        })

    def fraud_txns(k):
        return pd.DataFrame({
            "amount": np.round(np.random.lognormal(4.5, 1.3, k), 2),
            "hour": np.random.choice(range(24), k, p=_hour_probs(normal=False)),
            "distance_from_home_km": np.round(np.abs(np.random.normal(80, 60, k)), 2),
            "num_txns_last_hour": np.random.poisson(4.5, k),
            "merchant_risk_score": np.clip(np.random.normal(0.65, 0.2, k), 0, 1),
            "is_foreign": np.random.choice([0, 1], k, p=[0.55, 0.45]),
            "card_present": np.random.choice([0, 1], k, p=[0.85, 0.15]),
            "fraud": 1,
        })

    def _hour_probs(normal=True):
        hours = np.arange(24)
        if normal:
            # peak around 12-20h
            p = np.exp(-0.5 * ((hours - 15) / 5) ** 2)
        else:
            # fraud skews late night / early morning
            p = np.exp(-0.5 * ((hours - 3) / 4) ** 2) + 0.3
        return p / p.sum()

    df = pd.concat([normal_txns(n_normal), fraud_txns(n_fraud)], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df["transaction_id"] = [f"TXN{100000+i}" for i in range(len(df))]
    cols = ["transaction_id"] + [c for c in df.columns if c != "transaction_id"]
    return df[cols]


if __name__ == "__main__":
    df = generate_dataset(20000, fraud_rate=0.015)
    df.to_csv("data/transactions.csv", index=False)
    print(f"Generated {len(df)} transactions")
    print(f"Fraud rate: {df['fraud'].mean():.3%}  ({df['fraud'].sum()} fraud cases)")
