#!/usr/bin/env python3
"""
Train a robust classifier using CleanLearning.

End-to-end script that loads data, optionally injects label noise,
detects and removes mislabeled examples via CleanLearning, trains
a classifier on the cleaned data, and compares against a baseline.

Usage:
    python scripts/train.py
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --dataset iris --noise-rate 0.3 --verbose
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_demo_dataset, inject_label_noise, prepare_data_splits
from src.training.trainer import CleanLearningTrainer
from src.evaluation.evaluator import ModelEvaluator
from src.utils.helpers import setup_logging, load_config

logger = logging.getLogger(__name__)


def build_classifier(config: dict):
    """Construct an sklearn classifier from config settings.

    Args:
        config: Classifier configuration dictionary with 'type' and 'params'.

    Returns:
        An sklearn-compatible classifier instance.
    """
    clf_type = config.get("type", "logistic_regression")
    params = config.get("params", {}).get(clf_type, {})

    if clf_type == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**params)
    elif clf_type == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(**params)
    elif clf_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**params)
    else:
        raise ValueError(f"Unknown classifier type: {clf_type}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Dataset name: iris, breast_cancer, digits, or synthetic",
    )
    parser.add_argument(
        "--noise-rate", type=float, default=None,
        help="Fraction of labels to corrupt with noise (0.0 to 1.0)",
    )
    parser.add_argument(
        "--cv-folds", type=int, default=None,
        help="Number of cross-validation folds for CleanLearning",
    )
    parser.add_argument(
        "--classifier", type=str, default=None,
        help="Classifier type: logistic_regression, gradient_boosting, random_forest",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose output",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    # Load config file (fall back to defaults)
    config_path = args.config
    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
        if default_path.exists():
            config_path = str(default_path)

    if config_path:
        config = load_config(config_path)
    else:
        config = {}

    # CLI arguments override config file
    dataset_cfg = config.get("dataset", {})
    noise_cfg = config.get("noise", {})
    clf_cfg = config.get("classifier", {})
    cl_cfg = config.get("clean_learning", {})
    log_cfg = config.get("logging", {})

    dataset_name = args.dataset or dataset_cfg.get("name", "iris")
    noise_rate = args.noise_rate if args.noise_rate is not None else noise_cfg.get("rate", 0.2)
    cv_folds = args.cv_folds or cl_cfg.get("cv_n_folds", 5)
    seed = args.seed if args.seed is not None else dataset_cfg.get("random_state", 42)
    verbose = args.verbose or cl_cfg.get("verbose", False)

    if args.classifier:
        clf_cfg["type"] = args.classifier

    # Setup logging
    setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_file=log_cfg.get("log_file"),
    )

    logger.info("=" * 60)
    logger.info("CleanLearning Robust Training")
    logger.info("=" * 60)

    # Step 1: Load and prepare data
    logger.info("Step 1: Loading dataset '%s'...", dataset_name)
    X, y_clean = load_demo_dataset(
        name=dataset_name,
        n_samples=dataset_cfg.get("synthetic", {}).get("n_samples", 500),
        n_features=dataset_cfg.get("synthetic", {}).get("n_features", 20),
        n_classes=dataset_cfg.get("synthetic", {}).get("n_classes", 3),
        random_state=seed,
    )

    splits = prepare_data_splits(
        X, y_clean,
        test_size=dataset_cfg.get("test_size", 0.2),
        random_state=seed,
    )

    # Inject noise into training labels only
    if noise_rate > 0:
        logger.info("Injecting %.0f%% label noise into training data...", noise_rate * 100)
        noisy_train_labels, noise_mask = inject_label_noise(
            splits["y_train"],
            noise_rate=noise_rate,
            random_state=noise_cfg.get("random_state", seed),
        )
    else:
        noisy_train_labels = splits["y_train"]
        noise_mask = None

    # Step 2: Build classifier and initialize CleanLearning
    logger.info("Step 2: Initializing CleanLearning with %s classifier...",
                clf_cfg.get("type", "logistic_regression"))
    clf = build_classifier(clf_cfg)

    trainer = CleanLearningTrainer(
        clf=clf,
        cv_n_folds=cv_folds,
        seed=cl_cfg.get("seed", seed),
        find_label_issues_kwargs=cl_cfg.get("find_label_issues_kwargs", {}),
        label_quality_scores_kwargs=cl_cfg.get("label_quality_scores_kwargs", {}),
        verbose=verbose,
        low_memory=cl_cfg.get("low_memory", False),
    )

    # Step 3: Find label issues
    logger.info("Step 3: Detecting label issues...")
    label_issues_df = trainer.find_label_issues(
        splits["X_train"], noisy_train_labels,
    )

    n_issues = label_issues_df["is_label_issue"].sum()
    logger.info("Detected %d label issues out of %d training examples",
                n_issues, len(noisy_train_labels))

    if noise_mask is not None:
        # Compare detected issues against known injected noise
        detected_of_injected = label_issues_df["is_label_issue"][noise_mask].sum()
        total_injected = noise_mask.sum()
        logger.info("Of %d injected errors, %d were detected (recall: %.1f%%)",
                     total_injected, detected_of_injected,
                     100.0 * detected_of_injected / max(total_injected, 1))

    # Step 4: Fit on cleaned data
    logger.info("Step 4: Training on cleaned data...")
    trainer.fit(
        splits["X_train"],
        noisy_train_labels,
        label_issues=label_issues_df,
    )

    # Step 5: Evaluate
    logger.info("Step 5: Evaluating robust model...")
    evaluator = ModelEvaluator(baseline_clf=build_classifier(clf_cfg))
    evaluator.fit_baseline(splits["X_train"], noisy_train_labels)

    results = evaluator.compare(
        splits["X_test"],
        splits["y_test"],
        clean_model=trainer,
        label_issues_df=label_issues_df,
    )

    print("\n" + results["summary"])

    # Show the confident joint if available
    cj = trainer.get_confident_joint()
    if cj is not None:
        logger.info("Confident joint matrix (noise structure):\n%s", cj)

    logger.info("Done.")
    return results


if __name__ == "__main__":
    main()
