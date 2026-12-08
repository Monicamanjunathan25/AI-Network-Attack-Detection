import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

st.set_page_config(
    page_title="CyberGuard AI",
    page_icon="🛡️",
    layout="wide"
)

model = joblib.load("network_attack_model.pkl")
features = joblib.load("model_features.pkl")
scaler = joblib.load("scaler.pkl")

st.markdown("""
<style>
.stApp {
    background: #101D32;
    color: #FFFFFF;
}
[data-testid="stMetric"] {
    background: #1D3049;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #344A64;
}
h1, h2, h3, p, label {
    color: #FFFFFF !important;
}
.stButton button {
    background: #16A085;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ CYBERGUARD AI")
st.subheader("Network Security Monitoring Center")
st.caption("AI-Powered Network Attack Detection System")

st.divider()

st.markdown("### 📊 Security Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", "Logistic Regression")
c2.metric("Features", len(features))
c3.metric("Training Accuracy", "94.44%")
c4.metric("Scaling", "StandardScaler")

st.divider()

st.markdown("### 📂 Upload Network Dataset")

uploaded_file = st.file_uploader(
    "Choose your network traffic CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file, encoding="latin1")
    data.columns = data.columns.str.strip()

    actual_labels = None

    if "Label" in data.columns:
        actual_labels = data["Label"].astype(str).str.strip().str.upper()
        actual_labels = (actual_labels != "BENIGN").astype(int)
        data = data.drop(columns=["Label"])

    missing = [col for col in features if col not in data.columns]

    if missing:
        st.error("Required features are missing from the uploaded file.")
        st.write(missing)

    else:
        X = data[features]
        X = X.replace([float("inf"), -float("inf")], 0).fillna(0)

        predictions = model.predict(scaler.transform(X))

        normal = int((predictions == 0).sum())
        attacks = int((predictions == 1).sum())

        st.divider()
        st.markdown("### 🔍 Detection Results")

        a, b, c = st.columns(3)
        a.metric("Total Records", f"{len(predictions):,}")
        b.metric("Normal Traffic", f"{normal:,}")
        c.metric("Detected Attacks", f"{attacks:,}")

        if attacks:
            st.error(f"⚠️ {attacks:,} potential attack records detected!")
        else:
            st.success("No attacks detected in this dataset.")

        chart_data = pd.DataFrame({
            "Traffic Type": ["Normal", "Attack"],
            "Records": [normal, attacks]
        })

        fig = px.pie(
            chart_data,
            names="Traffic Type",
            values="Records",
            hole=0.55,
            title="Network Traffic Distribution"
        )
        fig.update_layout(
            paper_bgcolor="#1D3049",
            plot_bgcolor="#1D3049",
            font_color="white"
        )
        st.plotly_chart(fig, use_container_width=True)

        if actual_labels is not None:
            st.divider()
            st.markdown("### 📈 Model Performance")

            acc = accuracy_score(actual_labels, predictions)
            prec = precision_score(actual_labels, predictions, zero_division=0)
            rec = recall_score(actual_labels, predictions, zero_division=0)
            f1 = f1_score(actual_labels, predictions, zero_division=0)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{acc*100:.2f}%")
            m2.metric("Precision", f"{prec*100:.2f}%")
            m3.metric("Recall", f"{rec*100:.2f}%")
            m4.metric("F1 Score", f"{f1*100:.2f}%")

            cm = confusion_matrix(
                actual_labels, predictions, labels=[0, 1]
            )

            cm_df = pd.DataFrame(
                cm,
                index=["Actual Normal", "Actual Attack"],
                columns=["Predicted Normal", "Predicted Attack"]
            )

            st.markdown("### Confusion Matrix")
            st.dataframe(cm_df, use_container_width=True)

        st.markdown("### Individual Predictions")
        result = pd.DataFrame({
            "Prediction": [
                "Attack" if p == 1 else "Normal"
                for p in predictions
            ]
        })
        st.dataframe(result.head(100), use_container_width=True)
        st.caption("Showing the first 100 predictions.")

st.divider()
st.caption("CYBERGUARD AI | Machine Learning Network Security Project")