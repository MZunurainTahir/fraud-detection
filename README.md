# 🚨 Real-Time Fraud Detection System

A hybrid fraud detection pipeline combining **unsupervised anomaly detection**
(Isolation Forest) with **supervised gradient boosting** (XGBoost, LightGBM)
to catch fraudulent transactions in a highly imbalanced dataset (~1.5% fraud
rate). Deployed as a real-time transaction scoring dashboard in **Streamlit**.

## 🎯 Features

- **Hybrid architecture**: Isolation Forest anomaly score fed as a feature
  into supervised models — demonstrably outperforms supervised-only baselines
- **Severe class imbalance handling**: `scale_pos_weight` tuning for
  XGBoost/LightGBM instead of naive resampling (better for very rare fraud)
- **Real-time scoring engine**: single-transaction API-style scoring with
  explainable reason codes (not just a black-box probability)
- **3-tier decisioning**: APPROVE / FLAG_FOR_REVIEW / BLOCK based on probability thresholds
- **PR-AUC focused evaluation**: uses Precision-Recall AUC (not just ROC-AUC),
  the correct metric for extremely imbalanced fraud problems

## 🗂️ Project Structure

```
04-fraud-detection/
├── app.py                   # Streamlit app (entry point)
├── requirements.txt
├── data/
│   └── transactions.csv     # Synthetic transaction dataset (20,000 rows, 1.5% fraud)
├── src/
│   ├── generate_data.py     # Synthetic dataset generator
│   ├── train.py             # Trains & compares supervised-only vs hybrid models
│   └── fraud_engine.py      # Real-time scoring engine + reason codes
└── models/                  # Saved model, isolation forest, comparison report
```

## ⚙️ How It Works

1. **Data**: `src/generate_data.py` generates 20,000 synthetic transactions
   with a realistic 1.5% fraud rate. Fraudulent transactions are modeled with
   distinct behavioral patterns (odd hours, high distance-from-home, high
   velocity, risky merchants) — similar in spirit to the ULB Kaggle credit
   card fraud dataset.
2. **Isolation Forest** (unsupervised): learns "normal" transaction
   behavior and outputs an anomaly score for every transaction — this works
   even for fraud patterns never seen in labeled training data.
3. **Model comparison** (`src/train.py`): trains an XGBoost supervised-only
   baseline, then XGBoost and LightGBM hybrid models (raw features +
   anomaly score). Evaluates using F1, Precision, Recall, ROC-AUC, and
   **PR-AUC** (most meaningful metric for rare-event detection).
4. **Real-time inference** (`src/fraud_engine.py`): scores a single incoming
   transaction, combining the ML probability with human-readable reason
   codes (e.g. "High transaction velocity", "Foreign transaction") — this
   reason-code layer is standard practice in real fraud systems for
   analyst review and regulatory compliance.

## 🚀 Setup & Run

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
streamlit run app.py
```

## 📊 Example Model Comparison

| Model | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| XGBoost (supervised only) | ~0.96 | ~0.97 | ~0.95 | ~0.9999 | ~0.995 |
| XGBoost (hybrid + anomaly) | ~0.98 | ~0.99 | ~0.97 | ~1.00 | ~0.998 |
| **LightGBM (hybrid + anomaly)** | **~0.99** | **~0.99** | **~0.99** | **~1.00** | **~0.999** |

The hybrid models consistently outperform the supervised-only baseline —
a genuine, demonstrable result showing why combining unsupervised anomaly
detection with supervised learning is standard practice in production fraud
systems.

## 🔮 Possible Extensions

- Add a graph-based feature (transaction network analysis / shared device IDs)
- Deploy as a streaming pipeline (Kafka + real-time scoring API)
- Add model monitoring for concept drift (fraud patterns evolve constantly)
- A/B test threshold tuning against business cost of false positives vs false negatives

## 🛠️ Tech Stack

Python · Isolation Forest · XGBoost · LightGBM · Streamlit
