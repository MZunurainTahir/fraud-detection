import json
import streamlit as st
from src.fraud_engine import FraudDetectionEngine

st.set_page_config(page_title="Fraud Detection System", page_icon="🚨", layout="wide")
st.title("🚨 Real-Time Fraud Detection System")
st.caption("Isolation Forest (anomaly detection) + XGBoost/LightGBM (supervised) hybrid model")


@st.cache_data
def load_comparison():
    with open("models/model_comparison.json") as f:
        return json.load(f)


comparison = load_comparison()


@st.cache_resource
def load_engine():
    return FraudDetectionEngine(uses_anomaly=comparison["uses_anomaly_score"])


engine = load_engine()

with st.sidebar:
    st.header("📊 Model Comparison")
    st.write(f"**Best model:** `{comparison['best_model']}`")
    st.table(comparison["results"])
    st.caption(
        "Note: 'hybrid' models include the Isolation Forest anomaly score as "
        "an extra feature — notice they outperform supervised-only models, "
        "showing the value of combining unsupervised + supervised signals."
    )

st.subheader("Transaction Details")
col1, col2, col3 = st.columns(3)
with col1:
    amount = st.number_input("Transaction Amount ($)", 0.0, 50000.0, 120.0, step=10.0)
    hour = st.slider("Hour of Day (0-23)", 0, 23, 14)
with col2:
    distance = st.number_input("Distance from Home (km)", 0.0, 2000.0, 5.0, step=1.0)
    num_txns_last_hour = st.number_input("Transactions in Last Hour", 0, 20, 1)
with col3:
    merchant_risk = st.slider("Merchant Risk Score", 0.0, 1.0, 0.2, step=0.05)
    is_foreign = st.checkbox("Foreign Transaction")
    card_present = st.checkbox("Card Physically Present", value=True)

if st.button("🔍 Analyze Transaction", type="primary"):
    txn = {
        "amount": amount, "hour": hour, "distance_from_home_km": distance,
        "num_txns_last_hour": num_txns_last_hour, "merchant_risk_score": merchant_risk,
        "is_foreign": int(is_foreign), "card_present": int(card_present),
    }
    result = engine.score(txn)

    color = {"APPROVE": "🟢", "FLAG_FOR_REVIEW": "🟡", "BLOCK": "🔴"}[result["decision"]]
    st.subheader(f"{color} Decision: {result['decision']}")

    c1, c2 = st.columns(2)
    c1.metric("Fraud Probability", f"{result['fraud_probability']:.1%}")
    c2.metric("Anomaly Score", result["anomaly_score"])

    st.subheader("🧾 Reason Codes")
    for r in result["reason_codes"]:
        st.write(f"- {r}")

st.divider()
st.caption(
    "💡 Try a suspicious pattern: amount=890, hour=3, distance=120km, "
    "txns_last_hour=5, merchant_risk=0.75, foreign=✓, card_present=✗"
)
