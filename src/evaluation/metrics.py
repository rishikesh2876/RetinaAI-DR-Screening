"""Comprehensive evaluation metrics for Diabetic Retinopathy classification."""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils.constants import DR_CLASS_MAPPING, DR_CLASS_NAMES, NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("EvaluationMetrics")


def compute_classification_metrics(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Computes full suite of classification metrics for multi-class DR grading.
    
    Includes Accuracy, Macro/Weighted Precision, Recall, F1, Quadratic Weighted Kappa (QWK),
    and per-class performance metrics.
    
    Args:
        y_true: Ground truth target labels (0 to 4).
        y_pred: Predicted class labels (0 to 4).
        class_names: Optional list of class names (defaults to DR_CLASS_NAMES).
        
    Returns:
        Structured dictionary containing all computed metrics.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    names = class_names or DR_CLASS_NAMES

    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    weighted_prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Quadratic Weighted Kappa (standard clinical ophthalmology agreement metric)
    try:
        qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    except Exception as e:
        logger.warning(f"Could not compute QWK: {e}")
        qwk = 0.0

    # Per-class metrics
    per_class_prec = precision_score(y_true, y_pred, average=None, labels=list(range(NUM_CLASSES)), zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, labels=list(range(NUM_CLASSES)), zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=list(range(NUM_CLASSES)), zero_division=0)

    classwise = {}
    for c in range(NUM_CLASSES):
        support_count = int(np.sum(y_true == c))
        classwise[f"class_{c}_{DR_CLASS_MAPPING[c]}"] = {
            "grade": c,
            "class_name": DR_CLASS_MAPPING[c],
            "precision": round(float(per_class_prec[c]), 4),
            "recall": round(float(per_class_rec[c]), 4),
            "f1_score": round(float(per_class_f1[c]), 4),
            "support": support_count,
        }

    metrics = {
        "accuracy": round(acc, 4),
        "quadratic_weighted_kappa": round(qwk, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(weighted_prec, 4),
        "weighted_recall": round(weighted_rec, 4),
        "weighted_f1": round(weighted_f1, 4),
        "total_samples": int(len(y_true)),
        "classwise_metrics": classwise,
    }

    return metrics


def generate_classification_report_df(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    class_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Generates a formatted pandas DataFrame classification report."""
    names = class_names or DR_CLASS_NAMES
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=names,
        labels=list(range(NUM_CLASSES)),
        output_dict=True,
        zero_division=0,
    )
    df = pd.DataFrame(report_dict).transpose().reset_index()
    df.rename(columns={"index": "class_or_metric"}, inplace=True)
    return df
