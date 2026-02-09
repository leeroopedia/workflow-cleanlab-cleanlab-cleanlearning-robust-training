#!/usr/bin/env python3
"""
Evaluate CleanLearning across multiple noise levels.

Runs the CleanLearning workflow at several noise rates to measure how
robust the approach is under varying amounts of label corruption.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --dataset breast_cancer --noise-levels 0.05 0.1 0.2 0.3 0.4
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_demo_dataset, inject_label_noise, prepare_data_splits
from src.training.trainer import CleanLearningTrainer
from src.evaluation.evaluator import ModelEvaluator
from src.utils.helpers import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset", type=str, default="iris",
        help="Dataset name: iris, breast_cancer, digits, or synthetic",
    )
    parser.add_argument(
        "--noise-levels", type=float, nargs="+",
        default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.4],
        help="List of noise rates to evaluate",
    )
    parser.add_argument(
        "--cv-folds", type=int, default=5,
        help="Number of cross-validation folds",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed",
    )
    args = parser.parse_args()

    setup_logging(level="INFO")

    logger.info("CleanLearning Noise Robustness Evaluation")
    logger.info("=" * 60)

    X, y_clean = load_demo_dataset(name=args.dataset, random_state=args.seed)
    splits = prepare_data_splits(X, y_clean, random_state=args.seed)

    results = []

    for noise_rate in args.noise_levels:
        logger.info("Evaluating at noise_rate = %.2f ...", noise_rate)

        if noise_rate > 0:
            noisy_labels, _ = inject_label_noise(
                splits["y_train"], noise_rate=noise_rate, random_state=args.seed,
            )
        else:
            noisy_labels = splits["y_train"]

        # Baseline
        from sklearn.linear_model import LogisticRegression
        baseline = LogisticRegression(solver="lbfgs", max_iter=1000)
        baseline.fit(splits["X_train"], noisy_labels)
        baseline_acc = baseline.score(splits["X_test"], splits["y_test"])

        # CleanLearning
        trainer = CleanLearningTrainer(
            cv_n_folds=args.cv_folds, seed=args.seed, verbose=False,
        )
        trainer.fit(splits["X_train"], noisy_labels)
        clean_acc = trainer.score(splits["X_test"], splits["y_test"])

        improvement = clean_acc - baseline_acc
        results.append({
            "noise_rate": noise_rate,
            "baseline_acc": baseline_acc,
            "clean_acc": clean_acc,
            "improvement": improvement,
        })

    # Print summary table
    print("\n" + "=" * 70)
    print("Noise Robustness Evaluation Results")
    print("=" * 70)
    print(f"{'Noise Rate':>12s} | {'Baseline':>10s} | {'CleanLearning':>14s} | {'Improvement':>12s}")
    print("-" * 70)

    for r in results:
        print(f"{r['noise_rate']:>12.2f} | {r['baseline_acc']:>10.4f} | "
              f"{r['clean_acc']:>14.4f} | {r['improvement']:>+12.4f}")

    print("=" * 70)
    logger.info("Done.")


if __name__ == "__main__":
    main()
