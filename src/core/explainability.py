
from __future__ import annotations
from typing import Any, Tuple
import numpy as np
import pandas as pd
import shap

def compute_shap(model: Any, X: pd.DataFrame, max_samples: int = 200) -> tuple[np.ndarray, list[str]]:
    feats = list(X.columns)
    Xs = X.sample(min(max_samples, len(X)), random_state=42) if len(X) > max_samples else X
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xs)
        if isinstance(sv, list):
            sv = (np.stack([np.abs(v).mean(axis=0) for v in sv], axis=0)).mean(axis=0)
        else:
            sv = np.abs(sv)
        return sv, feats
    except Exception:
        background = shap.kmeans(Xs, 20) if len(Xs) >= 20 else Xs
        explainer = shap.KernelExplainer(model.predict, background)
        sv = explainer.shap_values(Xs, nsamples=100)
        if isinstance(sv, list):
            sv = (np.stack([np.abs(v).mean(axis=0) for v in sv], axis=0)).mean(axis=0)
        else:
            sv = np.abs(sv)
        return sv, feats
