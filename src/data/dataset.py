"""
Dataset loading, noise injection, and preparation utilities.

Provides functions to load datasets (built-in or custom), inject synthetic
label noise for experimentation, and prepare train/test splits suitable for
the CleanLearning robust training workflow.
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer, load_digits, make_classification
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

BUILTIN_DATASETS = {
    "iris": load_iris,
    "breast_cancer": load_breast_cancer,
    "digits": load_digits,
}


def load_demo_dataset(
    name: str = "iris",
    n_samples: int = 0,
    n_features: int = 20,
    n_classes: int = 3,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a built-in sklearn dataset or generate a synthetic one.

    Args:
        name: Dataset name. One of "iris", "breast_cancer", "digits", or "synthetic".
        n_samples: Number of samples for synthetic dataset (ignored for built-in).
        n_features: Number of features for synthetic dataset (ignored for built-in).
        n_classes: Number of classes for synthetic dataset (ignored for built-in).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X, y) where X is the feature matrix and y is the label array.

    Raises:
        ValueError: If the dataset name is not recognized.
    """
    if name in BUILTIN_DATASETS:
        data = BUILTIN_DATASETS[name]()
        logger.info("Loaded '%s' dataset: %d samples, %d features, %d classes",
                     name, data.data.shape[0], data.data.shape[1],
                     len(np.unique(data.target)))
        return data.data, data.target

    if name == "synthetic":
        if n_samples <= 0:
            n_samples = 500
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=max(n_features // 2, 2),
            n_classes=n_classes,
            n_clusters_per_class=1,
            random_state=random_state,
        )
        logger.info("Generated synthetic dataset: %d samples, %d features, %d classes",
                     n_samples, n_features, n_classes)
        return X, y

    raise ValueError(
        f"Unknown dataset '{name}'. Choose from: {list(BUILTIN_DATASETS.keys()) + ['synthetic']}"
    )


def inject_label_noise(
    labels: np.ndarray,
    noise_rate: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject uniform random label noise into a clean label array.

    Randomly flips a fraction of labels to a different class to simulate
    real-world label errors.

    Args:
        labels: Clean integer label array of shape (N,).
        noise_rate: Fraction of labels to corrupt (between 0.0 and 1.0).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (noisy_labels, noise_mask) where noisy_labels has corrupted
        entries and noise_mask is a boolean array indicating which labels were
        flipped.

    Raises:
        ValueError: If noise_rate is not in [0, 1].
    """
    if not 0.0 <= noise_rate <= 1.0:
        raise ValueError(f"noise_rate must be between 0 and 1, got {noise_rate}")

    rng = np.random.RandomState(random_state)
    classes = np.unique(labels)
    n = len(labels)
    n_noisy = int(n * noise_rate)

    noisy_labels = labels.copy()
    noise_indices = rng.choice(n, size=n_noisy, replace=False)
    noise_mask = np.zeros(n, dtype=bool)

    for idx in noise_indices:
        original = labels[idx]
        # Pick a different class uniformly at random
        alternatives = classes[classes != original]
        noisy_labels[idx] = rng.choice(alternatives)
        noise_mask[idx] = True

    actual_noise = noise_mask.sum()
    logger.info("Injected noise into %d / %d labels (%.1f%%)",
                actual_noise, n, 100.0 * actual_noise / n)
    return noisy_labels, noise_mask


def prepare_data_splits(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """Split features and labels into train and test sets.

    Args:
        X: Feature matrix of shape (N, D).
        y: Label array of shape (N,).
        test_size: Fraction of data to hold out for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Dictionary with keys "X_train", "X_test", "y_train", "y_test".
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    logger.info("Split data: %d train, %d test (%.0f%% held out)",
                len(y_train), len(y_test), test_size * 100)
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
