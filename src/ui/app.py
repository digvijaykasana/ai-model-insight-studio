
from __future__ import annotations
import io
import streamlit as st
import pandas as pd
import numpy as np
from joblib import load

from src.config.settings import SETTINGS
from src.core.evaluator import infer_task, evaluate_predictions
from src.core.explainability import compute_shap
from src.core.visualizer import plot_predictions_vs_target, plot_residuals, plot_feature_importance
from src.tracking.mlflow_manager import log_metrics
from src.utils.pdf_exporter import export_report

st.set_page_config(page_title=SETTINGS.app_title, layout="wide")
st.title(SETTINGS.app_title)

with st.sidebar:
    st.header("Artifacts")
    model_file = st.file_uploader("Upload model (.joblib or .pkl)", type=["joblib","pkl"])
    data_file = st.file_uploader("Upload dataset (.csv)", type=["csv"])

tab_overview, tab_eval, tab_explain, tab_export = st.tabs(["Overview", "Evaluate", "Explain", "Export"])

@st.cache_data(show_spinner=False)
def read_csv_bytes(b: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(b))

model = None
df = None
if model_file is not None:
    try:
        model = load(model_file)
        st.sidebar.success("Model loaded.")
    except Exception as e:
        st.sidebar.error(f"Model load error: {e}")

if data_file is not None:
    try:
        df = read_csv_bytes(data_file.read())
        st.sidebar.success(f"Data loaded: {df.shape[0]} rows × {df.shape[1]} cols")
    except Exception as e:
        st.sidebar.error(f"CSV read error: {e}")

with tab_overview:
    st.subheader("Dataset Preview")
    if df is not None:
        st.dataframe(df.head(20))
        st.caption(f"Columns: {', '.join(df.columns)}")
    else:
        st.info("Upload a dataset CSV.")

with tab_eval:
    st.subheader("Evaluate")
    if model is not None and df is not None:
        target = st.selectbox("Target column", df.columns)
        feature_cols = st.multiselect("Feature columns", [c for c in df.columns if c != target], default=[c for c in df.columns if c != target])
        go = st.button("Run evaluation")
        if go:
            try:
                X = df[feature_cols]
                y = df[target]
                task = infer_task(y)
                if hasattr(model, "predict_proba") and task == "classification":
                    proba = model.predict_proba(X)
                    y_pred = proba[:, 1] if proba.ndim == 2 and proba.shape[1] == 2 else proba.argmax(axis=1)
                else:
                    y_pred = model.predict(X)
                metrics = evaluate_predictions(y, y_pred, task)
                st.json(metrics)
                log_metrics("evaluation", metrics)
                plot_predictions_vs_target(y, np.array(y_pred))
                if task == "regression":
                    plot_residuals(y, np.array(y_pred))
                st.session_state["X_eval"] = X
                st.session_state["y_eval"] = y
                st.session_state["y_pred"] = y_pred
                st.session_state["task"] = task
            except Exception as e:
                st.error(str(e))
    else:
        st.info("Upload model and dataset.")

with tab_explain:
    st.subheader("Explain")
    if "X_eval" in st.session_state and model is not None:
        max_samples = st.slider("Max samples for SHAP", min_value=50, max_value=1000, value=200, step=50)
        if st.button("Compute SHAP"):
            try:
                sv, feats = compute_shap(model, st.session_state["X_eval"], max_samples=max_samples)
                importances = np.mean(np.abs(sv), axis=0) if hasattr(sv, "ndim") and sv.ndim > 1 else np.array(sv)
                plot_feature_importance(feats, importances)
            except Exception as e:
                st.error(str(e))
    else:
        st.info("Run evaluation first.")

with tab_export:
    st.subheader("Export")
    title = st.text_input("Report title", "Model Evaluation Report")
    if st.button("Export PDF"):
        parts = []
        if "task" in st.session_state:
            parts.append(f"Task: {st.session_state['task']}")
        if "y_eval" in st.session_state and "y_pred" in st.session_state:
            y = st.session_state["y_eval"]
            yp = st.session_state["y_pred"]
            from src.core.evaluator import evaluate_predictions
            m = evaluate_predictions(y, yp, st.session_state.get("task","regression"))
            parts.append("Metrics:")
            for k,v in m.items():
                parts.append(f"- {k}: {v:.4f}" if isinstance(v, float) else f"- {k}: {v}")
        text = "\n".join(parts) if parts else "No metrics available."
        out = export_report(title, text)
        st.success(f"Saved: {out}")
