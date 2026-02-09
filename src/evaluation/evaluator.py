"""
Model evaluation and comparison utilities.

Provides tools to compare a CleanLearning-trained model against a baseline
model trained on the original noisy data, producing accuracy metrics,
classification reports, and summaries of detected label issues.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import accuracy_score, classification_report

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Compare baseline and CleanLearning-trained models.

    Trains a baseline model on the noisy data, then compares its performance
    against a CleanLearning-trained model on clean test data.

    Args:
        baseline_clf: An sklearn-compatible classifier to use as baseline.
            Will be cloned before fitting so the original instance is unchanged.

    Example:
        >>> from sklearn.linear_model import LogisticRegression
        >>> evaluator = ModelEvaluator(baseline_clf=LogisticRegression())
        >>> evaluator.fit_baseline(X_train, noisy_labels)
        >>> results = evaluator.compare(X_test, y_test, clean_model=trainer)
        >>> print(results["summary"])
    """

    def __init__(self, baseline_clf: BaseEstimator) -> None:
        self._baseline_clf = clone(baseline_clf)
        self._baseline_fitted = False

    def fit_baseline(self, X: np.ndarray, labels: np.ndarray) -> "ModelEvaluator":
        """Train the baseline model on the raw (noisy) data.

        Args:
            X: Feature matrix of shape (N, D).
            labels: Noisy label array of shape (N,).

        Returns:
            self, for method chaining.
        """
        logger.info("Training baseline model on %d noisy examples...", len(labels))
        self._baseline_clf.fit(X, labels)
        self._baseline_fitted = True
        logger.info("Baseline training complete.")
        return self

    def evaluate_model(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "model",
    ) -> Dict[str, Any]:
        """Evaluate a single model on test data.

        Args:
            model: A fitted model with a predict() method.
            X_test: Test feature matrix.
            y_test: True test labels.
            model_name: A descriptive name for logging.

        Returns:
            Dictionary with "accuracy", "predictions", and "report" keys.
        """
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions, output_dict=True)

        logger.info("%s accuracy: %.4f", model_name, accuracy)
        return {
            "accuracy": accuracy,
            "predictions": predictions,
            "report": report,
        }

    def compare(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        clean_model: Any,
        label_issues_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Compare baseline and CleanLearning models.

        Args:
            X_test: Test feature matrix.
            y_test: True test labels.
            clean_model: A fitted CleanLearningTrainer (or any object with
                predict() method) trained on cleaned data.
            label_issues_df: Optional DataFrame of label issues for summary stats.

        Returns:
            Dictionary with keys:
                - baseline: evaluation dict for baseline model
                - cleanlearning: evaluation dict for CleanLearning model
                - improvement: absolute accuracy improvement
                - summary: human-readable summary string

        Raises:
            RuntimeError: If the baseline has not been fitted yet.
        """
        if not self._baseline_fitted:
            raise RuntimeError("Baseline not fitted. Call fit_baseline() first.")

        baseline_results = self.evaluate_model(
            self._baseline_clf, X_test, y_test, model_name="Baseline"
        )
        clean_results = self.evaluate_model(
            clean_model, X_test, y_test, model_name="CleanLearning"
        )

        improvement = clean_results["accuracy"] - baseline_results["accuracy"]

        summary_lines = [
            "=" * 60,
            "Model Comparison Results",
            "=" * 60,
            f"  Baseline accuracy (noisy data):     {baseline_results['accuracy']:.4f}",
            f"  CleanLearning accuracy (clean data): {clean_results['accuracy']:.4f}",
            f"  Improvement:                         {improvement:+.4f}",
        ]

        if label_issues_df is not None:
            n_issues = label_issues_df["is_label_issue"].sum()
            total = len(label_issues_df)
            avg_quality = label_issues_df["label_quality"].mean()
            summary_lines.extend([
                "",
                "Label Issue Summary:",
                f"  Issues detected:       {n_issues} / {total} ({100.0 * n_issues / total:.1f}%)",
                f"  Mean label quality:    {avg_quality:.4f}",
            ])

        summary_lines.append("=" * 60)
        summary = "\n".join(summary_lines)

        return {
            "baseline": baseline_results,
            "cleanlearning": clean_results,
            "improvement": improvement,
            "summary": summary,
        }
