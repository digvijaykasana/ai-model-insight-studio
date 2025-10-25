
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

def plot_predictions_vs_target(y_true: pd.Series, y_pred: np.ndarray, title: str = "Predictions vs Target"):
    fig = px.scatter(x=y_true, y=y_pred, labels={"x":"y_true","y":"y_pred"}, title=title, trendline="ols")
    st.plotly_chart(fig, use_container_width=True)

def plot_residuals(y_true: pd.Series, y_pred: np.ndarray, title: str = "Residuals"):
    resid = y_true - y_pred
    fig = px.histogram(x=resid, nbins=40, title=title)
    st.plotly_chart(fig, use_container_width=True)

def plot_feature_importance(feats: list[str], importances: np.ndarray, title: str = "Feature Importance (|SHAP|)"):
    order = (importances.argsort())[::-1]
    fig = px.bar(x=[feats[i] for i in order], y=[float(importances[i]) for i in order],
                 labels={"x":"Feature","y":"Importance"}, title=title)
    st.plotly_chart(fig, use_container_width=True)
