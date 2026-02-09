"""
CleanLearning training pipeline.

Wraps cleanlab's CleanLearning class with a structured interface for
initializing, detecting label issues, training on cleaned data, and
inspecting results. Implements the core 5-step workflow:

    1. Prepare classifier and data
    2. Initialize CleanLearning
    3. Find label issues
    4. Fit on cleaned data
    5. Evaluate the robust model
"""

import logging
from typing import Any, Dict, Optional, Type

import numpy as np
import pandas as pd
from cleanlab.classification import CleanLearning
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


class CleanLearningTrainer:
    """Orchestrates CleanLearning robust training on noisy data.

    This trainer wraps the CleanLearning API to provide a step-by-step
    interface for the full label-cleaning and retraining pipeline.

    Args:
        clf: An sklearn-compatible classifier instance. Must implement
            fit(), predict(), predict_proba(), and ideally score().
            Defaults to LogisticRegression if not provided.
        cv_n_folds: Number of cross-validation folds for computing
            out-of-sample predicted probabilities.
        seed: Random seed for reproducibility of CV splits.
        find_label_issues_kwargs: Extra keyword arguments passed through
            to cleanlab's filter.find_label_issues internally.
        label_quality_scores_kwargs: Extra keyword arguments passed through
            to cleanlab's rank.get_label_quality_scores internally.
        verbose: Whether to print progress messages.
        low_memory: Use batched label-issue detection for large datasets.

    Example:
        >>> from sklearn.ensemble import GradientBoostingClassifier
        >>> trainer = CleanLearningTrainer(
        ...     clf=GradientBoostingClassifier(n_estimators=100),
        ...     cv_n_folds=5,
        ...     verbose=True,
        ... )
        >>> label_issues = trainer.find_label_issues(X_train, noisy_labels)
        >>> trainer.fit(X_train, noisy_labels)
        >>> predictions = trainer.predict(X_test)
    """

    def __init__(
        self,
        clf: Optional[BaseEstimator] = None,
        cv_n_folds: int = 5,
        seed: Optional[int] = None,
        find_label_issues_kwargs: Optional[Dict[str, Any]] = None,
        label_quality_scores_kwargs: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
        low_memory: bool = False,
    ) -> None:
        if clf is None:
            clf = LogisticRegression(solver="lbfgs", max_iter=1000)
            logger.info("No classifier provided; defaulting to LogisticRegression.")

        self.cl = CleanLearning(
            clf=clf,
            cv_n_folds=cv_n_folds,
            seed=seed,
            find_label_issues_kwargs=find_label_issues_kwargs or {},
            label_quality_scores_kwargs=label_quality_scores_kwargs or {},
            verbose=verbose,
            low_memory=low_memory,
        )
        self._is_fitted = False
        self._label_issues_df: Optional[pd.DataFrame] = None
        logger.info(
            "Initialized CleanLearningTrainer (clf=%s, cv_n_folds=%d, seed=%s)",
            type(clf).__name__, cv_n_folds, seed,
        )

    def find_label_issues(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        pred_probs: Optional[np.ndarray] = None,
        thresholds: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Identify potential label issues in the dataset.

        Runs cross-validation to obtain out-of-sample predicted probabilities,
        then uses confident learning to detect mislabeled examples.

        Args:
            X: Feature matrix of shape (N, D).
            labels: Noisy label array of shape (N,) with integers in 0..K-1.
            pred_probs: Optional pre-computed predicted probabilities of shape
                (N, K). If provided, cross-validation is skipped.
            thresholds: Optional per-class threshold array of shape (K,) for
                the confident joint computation.

        Returns:
            DataFrame with columns:
                - is_label_issue: bool, True if the example is likely mislabeled
                - label_quality: float in [0, 1], lower means worse label
                - given_label: the original (potentially noisy) label
                - predicted_label: the model's predicted class
        """
        logger.info("Finding label issues in %d examples...", len(labels))
        self._label_issues_df = self.cl.find_label_issues(
            X=X,
            labels=labels,
            pred_probs=pred_probs,
            thresholds=thresholds,
        )
        n_issues = self._label_issues_df["is_label_issue"].sum()
        logger.info("Found %d label issues (%.1f%% of dataset)",
                     n_issues, 100.0 * n_issues / len(labels))
        return self._label_issues_df

    def fit(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        pred_probs: Optional[np.ndarray] = None,
        label_issues: Optional[pd.DataFrame] = None,
        sample_weight: Optional[np.ndarray] = None,
        clf_kwargs: Optional[Dict[str, Any]] = None,
        clf_final_kwargs: Optional[Dict[str, Any]] = None,
    ) -> "CleanLearningTrainer":
        """Train the classifier on cleaned data.

        Internally detects label issues (unless pre-computed), removes
        mislabeled examples, and retrains the wrapped classifier on the
        remaining clean subset.

        Args:
            X: Feature matrix of shape (N, D).
            labels: Noisy label array of shape (N,).
            pred_probs: Optional pre-computed predicted probabilities.
            label_issues: Optional pre-computed label issues DataFrame
                (from find_label_issues). Skips re-detection if provided.
            sample_weight: Optional per-example weights for training.
            clf_kwargs: Extra kwargs for clf.fit() during cross-validation.
            clf_final_kwargs: Extra kwargs for the final clf.fit() on clean data.

        Returns:
            self, for method chaining.
        """
        logger.info("Starting CleanLearning fit on %d examples...", len(labels))
        self.cl.fit(
            X=X,
            labels=labels,
            pred_probs=pred_probs,
            label_issues=label_issues,
            sample_weight=sample_weight,
            clf_kwargs=clf_kwargs or {},
            clf_final_kwargs=clf_final_kwargs or {},
        )
        self._is_fitted = True
        self._label_issues_df = self.cl.get_label_issues()
        n_issues = self._label_issues_df["is_label_issue"].sum() if self._label_issues_df is not None else 0
        logger.info("Fit complete. %d label issues pruned from training.", n_issues)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels using the trained robust model.

        Args:
            X: Feature matrix of shape (N, D).

        Returns:
            Array of predicted class labels of shape (N,).

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        return self.cl.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities using the trained robust model.

        Args:
            X: Feature matrix of shape (N, D).

        Returns:
            Array of predicted probabilities of shape (N, K).

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        return self.cl.predict_proba(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Evaluate accuracy on test data.

        Args:
            X: Test feature matrix.
            y: True test labels.

        Returns:
            Accuracy score as a float.

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        return self.cl.score(X, y)

    def get_label_issues(self) -> Optional[pd.DataFrame]:
        """Access the stored label issues DataFrame.

        Returns:
            DataFrame with label issue info, or None if not yet computed.
        """
        return self._label_issues_df

    def get_confident_joint(self) -> Optional[np.ndarray]:
        """Access the estimated confident joint matrix.

        The confident joint is a K x K matrix where entry (i, j) estimates
        the count of examples with noisy label i and true label j.

        Returns:
            Confident joint array of shape (K, K), or None if not yet computed.
        """
        return self.cl.confident_joint

    def get_noise_matrix(self) -> Optional[np.ndarray]:
        """Access the estimated noise matrix P(noisy_label | true_label).

        Returns:
            Noise matrix array of shape (K, K), or None if not yet computed.
        """
        return self.cl.noise_matrix
