"""Tests for the CleanLearning robust training workflow."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_demo_dataset, inject_label_noise, prepare_data_splits
from src.training.trainer import CleanLearningTrainer
from src.evaluation.evaluator import ModelEvaluator


@pytest.fixture
def sample_data():
    """Generate a small synthetic dataset for testing."""
    X, y = make_classification(
        n_samples=200, n_features=10, n_informative=5,
        n_classes=3, n_clusters_per_class=1, random_state=42,
    )
    return X, y


class TestDataset:
    def test_load_iris(self):
        X, y = load_demo_dataset("iris")
        assert X.shape == (150, 4)
        assert len(np.unique(y)) == 3

    def test_load_synthetic(self):
        X, y = load_demo_dataset("synthetic", n_samples=100, n_features=5, n_classes=2)
        assert X.shape[0] == 100
        assert X.shape[1] == 5

    def test_load_unknown_raises(self):
        with pytest.raises(ValueError):
            load_demo_dataset("nonexistent")

    def test_inject_noise(self):
        labels = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0])
        noisy, mask = inject_label_noise(labels, noise_rate=0.3, random_state=42)
        assert len(noisy) == len(labels)
        assert mask.sum() == 3  # 30% of 10

    def test_inject_noise_bounds(self):
        labels = np.array([0, 1, 2])
        with pytest.raises(ValueError):
            inject_label_noise(labels, noise_rate=1.5)

    def test_prepare_splits(self, sample_data):
        X, y = sample_data
        splits = prepare_data_splits(X, y, test_size=0.25)
        assert splits["X_train"].shape[0] == 150
        assert splits["X_test"].shape[0] == 50


class TestTrainer:
    def test_find_label_issues(self, sample_data):
        X, y = sample_data
        noisy_y, _ = inject_label_noise(y, noise_rate=0.2, random_state=42)

        trainer = CleanLearningTrainer(cv_n_folds=3, seed=42)
        issues = trainer.find_label_issues(X, noisy_y)

        assert "is_label_issue" in issues.columns
        assert "label_quality" in issues.columns
        assert len(issues) == len(noisy_y)

    def test_fit_and_predict(self, sample_data):
        X, y = sample_data
        noisy_y, _ = inject_label_noise(y, noise_rate=0.2, random_state=42)

        trainer = CleanLearningTrainer(cv_n_folds=3, seed=42)
        trainer.fit(X, noisy_y)

        preds = trainer.predict(X)
        assert len(preds) == len(y)

    def test_predict_before_fit_raises(self, sample_data):
        X, y = sample_data
        trainer = CleanLearningTrainer()
        with pytest.raises(RuntimeError):
            trainer.predict(X)


class TestEvaluator:
    def test_compare(self, sample_data):
        X, y = sample_data
        noisy_y, _ = inject_label_noise(y, noise_rate=0.2, random_state=42)
        splits = prepare_data_splits(X, y, test_size=0.3, random_state=42)
        noisy_train, _ = inject_label_noise(splits["y_train"], noise_rate=0.2, random_state=42)

        trainer = CleanLearningTrainer(cv_n_folds=3, seed=42)
        trainer.fit(splits["X_train"], noisy_train)

        evaluator = ModelEvaluator(
            baseline_clf=LogisticRegression(solver="lbfgs", max_iter=1000)
        )
        evaluator.fit_baseline(splits["X_train"], noisy_train)

        results = evaluator.compare(
            splits["X_test"], splits["y_test"], clean_model=trainer
        )

        assert "baseline" in results
        assert "cleanlearning" in results
        assert "improvement" in results
        assert "summary" in results
        assert 0.0 <= results["baseline"]["accuracy"] <= 1.0
        assert 0.0 <= results["cleanlearning"]["accuracy"] <= 1.0
