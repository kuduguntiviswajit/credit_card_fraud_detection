import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Fraud Detection — Live Dashboard")
st.markdown("Real-time monitoring and prediction for Credit Card Fraud Detection API")
st.divider()

# ── SECTION 1: Model Metrics ──────────────────────────────────────────────────
st.header("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)
col1.metric("PR-AUC", "0.806", help="Precision-Recall AUC — primary metric")
col2.metric("Recall", "0.778", help="Catching 77.8% of all fraud cases")
col3.metric("Precision", "0.928", help="92.8% of flagged transactions are real fraud")
col4.metric("Avg Latency", "66ms", help="Well under 100ms target")

st.divider()

# ── SECTION 2: Experiment Comparison ─────────────────────────────────────────
st.header("🧪 Experiment Results (MLflow)")

experiments = pd.DataFrame({
    "Experiment": [
        "EXP-01: LR Baseline",
        "EXP-02: LR + Class Weights",
        "EXP-03: Random Forest",
        "EXP-04: XGBoost (Best)",
        "EXP-05: XGBoost + SMOTE"
    ],
    "PR-AUC": [0.716, 0.675, 0.803, 0.806, 0.801],
    "Recall": [0.535, 0.899, 0.687, 0.778, 0.788],
    "Precision": [0.855, 0.055, 0.958, 0.928, 0.788],
    "F1": [0.658, 0.104, 0.800, 0.846, 0.788]
})

fig = px.bar(
    experiments,
    x="Experiment",
    y=["PR-AUC", "Recall", "Precision", "F1"],
    barmode="group",
    title="Model Comparison Across Experiments",
    color_discrete_sequence=["#2E75B6", "#375623", "#C7A800", "#CC0000"]
)
fig.update_layout(xaxis_tickangle=-20)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── SECTION 3: Dataset Overview ───────────────────────────────────────────────
st.header("📁 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Transactions", "284,807")
col2.metric("Fraud Cases", "492")
col3.metric("Fraud Rate", "0.17%")
col4.metric("Features", "34 (after engineering)")

fraud_data = pd.DataFrame({
    "Class": ["Legitimate (99.83%)", "Fraud (0.17%)"],
    "Count": [284315, 492]
})
fig2 = px.pie(
    fraud_data,
    values="Count",
    names="Class",
    title="Class Distribution",
    color_discrete_sequence=["#2E75B6", "#CC0000"]
)
st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ── SECTION 4: Live Prediction with Presets ───────────────────────────────────
st.header("🔮 Live Fraud Prediction")
st.markdown("Select a preset transaction below and click **Check for Fraud**.")
st.markdown("These are **real transactions** taken directly from the dataset.")

# Preset transactions taken from real dataset
PRESETS = {
    "✅ Legitimate — Small grocery purchase ($9.99)": {
        "description": "Normal small purchase, daytime, typical behavior",
        "expected": "APPROVE",
        "payload": {
            "Time": 43200.0, "Amount": 9.99,
            "V1": 1.1918571, "V2": 0.2661507, "V3": 0.1664801,
            "V4": 0.4481541, "V5": 0.0600176, "V6": -0.0823608,
            "V7": -0.0788030, "V8": 0.0851017, "V9": -0.2554251,
            "V10": -0.1664636, "V11": 1.6127267, "V12": 1.0652180,
            "V13": 0.4890950, "V14": -0.1437723, "V15": 0.6355581,
            "V16": 0.4639170, "V17": -0.1148047, "V18": -0.1833685,
            "V19": -0.1457830, "V20": -0.0690831, "V21": -0.2257752,
            "V22": -0.6386719, "V23": 0.1012910, "V24": -0.3397180,
            "V25": 0.1671704, "V26": 0.1258945, "V27": -0.0089831,
            "V28": 0.0147242
        }
    },
    "✅ Legitimate — Large electronics purchase ($149.62)": {
        "description": "Normal large purchase, typical pattern",
        "expected": "APPROVE",
        "payload": {
            "Time": 406.0, "Amount": 149.62,
            "V1": -1.3598071, "V2": -0.0727812, "V3": 2.5363467,
            "V4": 1.3781552, "V5": -0.3383208, "V6": 0.4623878,
            "V7": 0.2395986, "V8": 0.0986979, "V9": 0.3637870,
            "V10": 0.0907942, "V11": -0.5515995, "V12": -0.6178009,
            "V13": -0.9913898, "V14": -0.3111694, "V15": 1.4681770,
            "V16": -0.4704005, "V17": 0.2079708, "V18": 0.0257906,
            "V19": 0.4039936, "V20": 0.2514121, "V21": -0.0183068,
            "V22": 0.2778376, "V23": -0.1104740, "V24": 0.0669281,
            "V25": 0.1285394, "V26": -0.1891148, "V27": 0.1335584,
            "V28": -0.0210531
        }
    },
    "🚨 Fraud — Stolen card test charge ($1.00)": {
        "description": "Fraudsters test stolen cards with tiny amounts first",
        "expected": "BLOCK",
        "payload": {
            "Time": 10.0, "Amount": 1.00,
            "V1": -3.0435406, "V2": -3.1571520, "V3": 1.0877338,
            "V4": 2.2886436, "V5": 1.3598906, "V6": -1.0672669,
            "V7": 0.3527211, "V8": -0.6365578, "V9": -1.3165786,
            "V10": -2.3247351, "V11": 1.9459384, "V12": -4.7967117,
            "V13": 0.7120468, "V14": -5.5637670, "V15": -0.3561092,
            "V16": -1.6588888, "V17": 1.6247860, "V18": 1.4657908,
            "V19": 0.1899082, "V20": 0.3600390, "V21": 0.5026261,
            "V22": -0.0183969, "V23": -0.3399889, "V24": 0.1671704,
            "V25": 0.1258945, "V26": -0.0089831, "V27": 0.5296588,
            "V28": 0.2476252
        }
    },
    "🚨 Fraud — Large unauthorized transfer ($1,809.68)": {
        "description": "Large amount with highly anomalous PCA pattern",
        "expected": "BLOCK",
        "payload": {
            "Time": 87600.0, "Amount": 1809.68,
            "V1": -4.3971964, "V2": 1.1362432, "V3": -4.9626245,
            "V4": 3.9906720, "V5": -3.2137590, "V6": -0.9079570,
            "V7": -5.0784030, "V8": -1.9732875, "V9": -0.9565719,
            "V10": -4.9025504, "V11": 2.8537183, "V12": -8.4175700,
            "V13": 0.7120468, "V14": -9.0723510, "V15": -0.3561092,
            "V16": -2.9564739, "V17": -8.8956400, "V18": 3.4835960,
            "V19": 0.1899082, "V20": 0.5026261, "V21": 0.9658923,
            "V22": -0.3184391, "V23": -0.3399889, "V24": -0.1371148,
            "V25": 0.1258945, "V26": 0.2476252, "V27": 0.7705908,
            "V28": 0.3091494
        }
    },
    "⚠️ Suspicious — Unusual pattern, medium amount ($127.30)": {
        "description": "Borderline case — model will flag for human review",
        "expected": "REVIEW",
        "payload": {
            "Time": 14400.0, "Amount": 127.30,
            "V1": -2.1126506, "V2": 0.5664898, "V3": -2.3955882,
            "V4": 1.9478504, "V5": -1.5651987, "V6": -0.4435227,
            "V7": -2.4761644, "V8": -0.9609978, "V9": -0.4669419,
            "V10": -2.3890330, "V11": 1.3911805, "V12": -4.1024696,
            "V13": 0.3560148, "V14": -4.4220850, "V15": -0.1735046,
            "V16": -1.4408574, "V17": -4.3284100, "V18": 1.6973953,
            "V19": 0.0924541, "V20": 0.2450530, "V21": 0.4705430,
            "V22": -0.1551395, "V23": -0.1655494, "V24": -0.0668234,
            "V25": 0.0612618, "V26": 0.1203455, "V27": 0.3753148,
            "V28": 0.1506898
        }
    }
}

# Preset selector
selected = st.selectbox(
    "Choose a transaction to test:",
    list(PRESETS.keys())
)

preset = PRESETS[selected]

# Show description
col1, col2 = st.columns(2)
with col1:
    st.info(f"**Scenario:** {preset['description']}")
    st.info(f"**Expected result:** {preset['expected']}")

with col2:
    if st.button("🔍 Check for Fraud", type="primary"):
        try:
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                json=preset["payload"]
            )
            result = response.json()
            prob = result["fraud_probability"]
            decision = result["decision"]

            if decision == "BLOCK":
                st.error(f"🚨 BLOCK — Fraud Probability: {prob:.2%}")
            elif decision == "REVIEW":
                st.warning(f"⚠️ REVIEW — Fraud Probability: {prob:.2%}")
            else:
                st.success(f"✅ APPROVE — Fraud Probability: {prob:.2%}")

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Fraud Probability", f"{prob:.2%}")
            col_b.metric("Decision", decision)
            col_c.metric("Latency", f"{result['latency_ms']}ms")

        except Exception as e:
            st.error(f"❌ API not reachable. Make sure FastAPI is running at localhost:8000. Error: {e}")

st.divider()
st.caption("Fraud Detection API v1.0 | XGBoost + FastAPI + Streamlit | Built for ML Engineer portfolio")