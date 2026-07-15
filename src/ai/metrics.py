"""
ai/metrics.py

Evaluation metrics for xhwhealthagent AI models.

Provides:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


class ModelMetrics:
    """
    Calculates ML performance metrics.
    """

    # -------------------------------------------------

    @staticmethod
    def calculate(
        y_true: np.ndarray,
        y_probability: np.ndarray,
        threshold: float = 0.5,
    ) -> Dict:
        """
        Calculate all metrics.

        Parameters:

        y_true:
            Actual labels

            0 = healthy
            1 = failure


        y_probability:
            Model output probability


        threshold:
            Classification threshold

        """

        y_pred = (
            y_probability >= threshold
        ).astype(int)


        results = {

            "accuracy":
                accuracy_score(
                    y_true,
                    y_pred,
                ),

            "precision":
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                ),

            "recall":
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                ),

            "f1":
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                ),

            "confusion_matrix":
                confusion_matrix(
                    y_true,
                    y_pred,
                ).tolist(),
        }


        # ROC-AUC requires both classes

        try:

            results["roc_auc"] = (
                roc_auc_score(
                    y_true,
                    y_probability,
                )
            )

        except ValueError:

            results["roc_auc"] = None


        return results


    # -------------------------------------------------

    @staticmethod
    def health_grade(
        metrics: Dict,
    ) -> str:
        """
        Convert metrics into a simple grade.
        """

        f1 = metrics.get(
            "f1",
            0,
        )


        if f1 >= 0.90:

            return "excellent"


        if f1 >= 0.75:

            return "good"


        if f1 >= 0.50:

            return "needs_improvement"


        return "poor"
