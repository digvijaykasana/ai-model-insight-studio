
from __future__ import annotations
from typing import Dict, Any, Literal
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, r2_score, mean_squared_error, mean_absolute_error

Task = Literal["classification","regression"]

def infer_task(y: pd.Series) -> Task:
    if y.dtype.kind in ("i","b") and y.nunique() <= 25:
        return "classification"
    if y.dtype.kind in ("O","b") and y.nunique() <= 25:
        return "classification"
    return "regression"

def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, task: Task) -> Dict[str, Any]:
    if task == "classification":
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        if y_pred_arr.ndim == 1 and np.issubdtype(y_pred_arr.dtype, np.floating) and set(np.unique(y_pred_arr)) - {0.0,1.0}:
            y_pred_arr = (y_pred_arr >= 0.5).astype(int)
        return {
            "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
            "precision_macro": float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        }
    else:
        return {
            "r2": float(r2_score(y_true, y_pred)),
            "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
        }
