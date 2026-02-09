#!/usr/bin/env python3
"""
Detect label issues without retraining.

Standalone script that identifies potentially mislabeled examples in a
dataset and outputs a report, without modifying or retraining the model.
Useful for data auditing and quality assessment.

Usage:
    python scripts/find_issues.py
    python scripts/find_issues.py --dataset digits --noise-rate 0.15 --top 20
    python scripts/find_issues.py --output label_issues.csv
    python scripts/find_issues.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_demo_dataset, inject_label_noise, prepare_data_splits
from src.training.trainer import CleanLearningTrainer
from src.utils.helpers import setup_logging, load_config

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--dataset", type=str, default="iris",
        help="Dataset name: iris, breast_cancer, digits, or synthetic",
    )
    parser.add_argument(
        "--noise-rate", type=float, default=0.2,
        help="Fraction of labels to corrupt with noise",
    )
    parser.add_argument(
        "--top", type=int, default=10,
        help="Number of worst label issues to display",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save label issues as CSV file",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    setup_logging(level="INFO")

    logger.info("Label Issue Detection")
    logger.info("=" * 60)

    # Load data
    X, y_clean = load_demo_dataset(name=args.dataset, random_state=args.seed)
    splits = prepare_data_splits(X, y_clean, random_state=args.seed)

    # Inject noise
    if args.noise_rate > 0:
        noisy_labels, noise_mask = inject_label_noise(
            splits["y_train"], noise_rate=args.noise_rate, random_state=args.seed,
        )
    else:
        noisy_labels = splits["y_train"]
        noise_mask = None

    # Find label issues
    trainer = CleanLearningTrainer(cv_n_folds=5, seed=args.seed, verbose=True)
    label_issues_df = trainer.find_label_issues(splits["X_train"], noisy_labels)

    # Sort by label quality (ascending = worst first)
    sorted_issues = label_issues_df.sort_values("label_quality", ascending=True)

    # Print top issues
    print(f"\nTop {args.top} most likely label issues:")
    print("-" * 60)
    issues_only = sorted_issues[sorted_issues["is_label_issue"]].head(args.top)
    for idx, row in issues_only.iterrows():
        print(f"  Example {idx:>5d}: "
              f"given={int(row['given_label']):d}, "
              f"predicted={int(row['predicted_label']):d}, "
              f"quality={row['label_quality']:.4f}")

    n_issues = label_issues_df["is_label_issue"].sum()
    total = len(label_issues_df)
    print(f"\nTotal issues: {n_issues} / {total} ({100.0 * n_issues / total:.1f}%)")
    print(f"Mean label quality: {label_issues_df['label_quality'].mean():.4f}")

    if noise_mask is not None:
        detected = label_issues_df["is_label_issue"][noise_mask].sum()
        total_injected = noise_mask.sum()
        print(f"Detection recall: {detected} / {total_injected} "
              f"({100.0 * detected / max(total_injected, 1):.1f}%)")

    # Save to CSV if requested
    if args.output:
        label_issues_df.to_csv(args.output, index=True)
        logger.info("Saved label issues to %s", args.output)

    logger.info("Done.")


if __name__ == "__main__":
    main()
