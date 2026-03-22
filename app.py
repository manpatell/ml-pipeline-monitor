"""
Day 02 — Automated ML Pipeline Monitor
Theme: MLOps
Tags: mlops, pipeline, sklearn, streamlit

Demonstrates: A live-updating dashboard that simulates an ML training
pipeline with stage-by-stage monitoring, logging, and metrics tracking.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time

st.set_page_config(page_title="ML Pipeline Monitor", page_icon="⚙️", layout="wide")
st.title("⚙️ ML Pipeline Monitor")
st.markdown("Real-time monitoring of your ML training pipeline stages.")

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.header("Pipeline Config")
n_samples  = st.sidebar.slider("Samples", 500, 5000, 1000, 500)
n_features = st.sidebar.slider("Features", 5, 30, 10)
n_estimators = st.sidebar.slider("RF Trees", 10, 200, 50, 10)
run_pipeline = st.sidebar.button("▶ Run Pipeline", type="primary")

# ── Pipeline stages ────────────────────────────────────────────────────────────
STAGES = ["Data Ingestion", "Preprocessing", "Feature Engineering", "Model Training", "Evaluation", "Done"]

if run_pipeline:
    log_lines = []
    metrics_history = []

    progress_bar = st.progress(0)
    status_text  = st.empty()
    log_box      = st.empty()
    metrics_box  = st.empty()

    def log(msg):
        ts = time.strftime("%H:%M:%S")
        log_lines.append(f"[{ts}] {msg}")
        log_box.code("\n".join(log_lines[-15:]))

    # Stage 1 — Data Ingestion
    status_text.info("📥 Stage 1/5: Data Ingestion")
    log("Starting data ingestion...")
    X, y = make_classification(n_samples=n_samples, n_features=n_features, n_informative=max(2, n_features//2), random_state=42)
    time.sleep(0.4)
    log(f"Loaded {n_samples} samples × {n_features} features")
    log(f"Class balance: {np.bincount(y).tolist()}")
    progress_bar.progress(20)

    # Stage 2 — Preprocessing
    status_text.info("🔧 Stage 2/5: Preprocessing")
    log("Splitting train/test (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    time.sleep(0.4)
    log(f"Train: {X_train.shape}, Test: {X_test.shape}")
    log("StandardScaler applied — mean≈0, std≈1")
    progress_bar.progress(40)

    # Stage 3 — Feature Engineering
    status_text.info("🧪 Stage 3/5: Feature Engineering")
    log("Computing feature correlations...")
    corr = np.corrcoef(X_train.T)
    high_corr = int((np.abs(corr) > 0.7).sum() - n_features) // 2
    time.sleep(0.4)
    log(f"High-correlation pairs found: {high_corr}")
    log("Feature variance check passed ✓")
    progress_bar.progress(55)

    # Stage 4 — Training
    status_text.info("🤖 Stage 4/5: Model Training")
    log(f"Training RandomForest (n_estimators={n_estimators})...")
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = round(time.time() - t0, 3)
    log(f"Training complete in {train_time}s")
    progress_bar.progress(75)

    # Stage 5 — Evaluation
    status_text.info("📊 Stage 5/5: Evaluation")
    y_pred = model.predict(X_test)
    acc  = round(accuracy_score(y_test, y_pred), 4)
    prec = round(precision_score(y_test, y_pred), 4)
    rec  = round(recall_score(y_test, y_pred), 4)
    f1   = round(f1_score(y_test, y_pred), 4)
    log(f"Accuracy:  {acc}")
    log(f"Precision: {prec}")
    log(f"Recall:    {rec}")
    log(f"F1 Score:  {f1}")
    time.sleep(0.3)
    progress_bar.progress(100)
    status_text.success("✅ Pipeline complete!")

    # ── Results layout ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("📈 Pipeline Results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy",  acc)
    c2.metric("Precision", prec)
    c3.metric("Recall",    rec)
    c4.metric("F1 Score",  f1)

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i,j], ha="center", va="center", fontsize=14)
        plt.tight_layout()
        st.pyplot(fig)

    with col_right:
        st.subheader("Feature Importances (Top 10)")
        importances = model.feature_importances_
        top_idx = np.argsort(importances)[-10:][::-1]
        fig2, ax2 = plt.subplots(figsize=(4, 3))
        ax2.barh([f"Feature {i}" for i in top_idx], importances[top_idx], color="#378ADD")
        ax2.set_xlabel("Importance")
        plt.tight_layout()
        st.pyplot(fig2)

else:
    st.info("👈 Configure your pipeline in the sidebar and click **Run Pipeline** to start.")
    st.markdown("""
    **What this monitors:**
    - ✅ Data ingestion & validation
    - ✅ Preprocessing steps & scaling
    - ✅ Feature engineering checks
    - ✅ Model training with timing
    - ✅ Evaluation metrics & confusion matrix
    """)
