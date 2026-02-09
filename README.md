# CleanLearning Robust Training

> Train classifiers that are robust to label noise by automatically detecting and removing mislabeled examples using cleanlab's CleanLearning wrapper.

## Overview

### What is this?

This workflow automates the process of training a machine learning classifier on a dataset that may contain labeling errors. Instead of requiring you to manually review and fix every label, it uses [confident learning](https://arxiv.org/abs/1911.00068) to statistically identify which examples are likely mislabeled, removes them, and retrains the model on the remaining clean data. The result is a model that performs as if it had been trained on correctly labeled data.

### Why use this?

Real-world datasets almost always contain labeling errors — studies have found that even benchmark datasets like ImageNet and CIFAR contain 3-6% label errors. Training on noisy labels degrades model performance and leads to unreliable predictions. Manual data cleaning is expensive and doesn't scale. CleanLearning automates this entire pipeline through a single sklearn-compatible API, giving you a cleaner model without manual data curation.

### When to use this?

Use this workflow when:

- You suspect your classification dataset has labeling errors (crowdsourced labels, automated labeling, etc.)
- You want to improve model accuracy without collecting more data
- You need an sklearn-compatible solution that drops into existing ML pipelines
- You want to audit a dataset for label quality before training

**Example use cases:**

- Cleaning crowdsourced annotation datasets before training a production classifier
- Improving accuracy on legacy datasets with known quality issues
- Auditing a new dataset to understand its noise characteristics
- Training robust models when perfect labels are too expensive to obtain

---

## Quick Start

### Prerequisites

- Python 3.10+
- No GPU required — this workflow operates on tabular features and sklearn classifiers

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-cleanlab-cleanlab-cleanlearning-robust-training.git
cd workflow-cleanlab-cleanlab-cleanlearning-robust-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full workflow with default settings (Iris dataset, 20% noise)
python scripts/train.py

# Use a specific dataset and noise level
python scripts/train.py --dataset breast_cancer --noise-rate 0.3

# Use a different classifier
python scripts/train.py --classifier gradient_boosting --verbose

# Use a custom config file
python scripts/train.py --config config/default.yaml
```

---

## Project Structure

```
workflow-cleanlab-cleanlab-cleanlearning-robust-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Dataset loading, noise injection, splits
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # CleanLearning training pipeline
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py          # Model comparison and metrics
│   └── utils/
│       ├── __init__.py
│       └── helpers.py            # Logging setup and config loading
├── scripts/
│   ├── train.py                  # Full workflow: load → clean → train → evaluate
│   ├── find_issues.py            # Detect label issues only (no retraining)
│   └── evaluate.py               # Evaluate across multiple noise levels
└── tests/
    ├── __init__.py
    └── test_workflow.py           # Unit tests for all components
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: data handling (`src/data/`), the training pipeline (`src/training/`), evaluation and comparison (`src/evaluation/`), and shared utilities (`src/utils/`). Entry-point scripts in `scripts/` provide different ways to run the workflow. This separation makes it straightforward to swap classifiers, change datasets, or extend the evaluation without touching unrelated code.

---

## Configuration

All settings can be controlled via `config/default.yaml` or overridden with CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset.name` | Dataset to use (`iris`, `breast_cancer`, `digits`, `synthetic`) | `iris` |
| `noise.rate` | Fraction of training labels to corrupt | `0.2` |
| `classifier.type` | Classifier type (`logistic_regression`, `gradient_boosting`, `random_forest`) | `logistic_regression` |
| `clean_learning.cv_n_folds` | Number of cross-validation folds | `5` |
| `clean_learning.find_label_issues_kwargs.filter_by` | Label issue filtering strategy | `prune_by_noise_rate` |
| `clean_learning.label_quality_scores_kwargs.method` | Label quality scoring method | `self_confidence` |

### Filtering Strategies

The `filter_by` parameter controls how label issues are identified:

| Strategy | Description |
|----------|-------------|
| `prune_by_noise_rate` | Remove examples proportional to estimated noise rate per class |
| `prune_by_class` | Remove a fixed number of examples per class |
| `both` | Intersection of `prune_by_noise_rate` and `prune_by_class` |
| `confident_learning` | Use the confident joint directly |
| `predicted_neq_given` | Flag examples where predicted label differs from given label |
| `low_normalized_margin` | Flag examples with low margin between top-2 predicted classes |
| `low_self_confidence` | Flag examples with low predicted probability for their given label |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps, mirroring the CleanLearning API:

**Step 1 — Prepare data.** Load a dataset and (optionally) inject synthetic label noise for experimentation. The scripts include built-in datasets and noise injection, but you can substitute your own data.

**Step 2 — Initialize CleanLearning.** Wrap any sklearn-compatible classifier with CleanLearning. The classifier must implement `fit()`, `predict()`, and `predict_proba()`.

**Step 3 — Find label issues.** Cross-validate the classifier to get out-of-sample predicted probabilities, then use confident learning to flag mislabeled examples. The output is a DataFrame with per-example quality scores.

**Step 4 — Fit on cleaned data.** Remove detected label issues from the training set and retrain the classifier on the clean subset. Sample weights compensate for the removed data.

**Step 5 — Evaluate.** Compare the robust model against a baseline trained on the noisy data.

### Detect Label Issues Only

```bash
# Find issues and export to CSV (no retraining)
python scripts/find_issues.py --dataset digits --noise-rate 0.15 --output issues.csv --top 20
```

### Evaluate Across Noise Levels

```bash
# See how CleanLearning performs at various noise rates
python scripts/evaluate.py --dataset iris --noise-levels 0.0 0.1 0.2 0.3 0.4
```

### Using Your Own Data

To use your own dataset, modify `src/data/dataset.py` or load data directly in a script:

```python
import numpy as np
from src.training.trainer import CleanLearningTrainer
from src.evaluation.evaluator import ModelEvaluator
from sklearn.ensemble import GradientBoostingClassifier

# Load your own data
X_train = np.load("my_features_train.npy")
y_train = np.load("my_labels_train.npy")  # potentially noisy
X_test = np.load("my_features_test.npy")
y_test = np.load("my_labels_test.npy")    # clean test labels

# Train with CleanLearning
trainer = CleanLearningTrainer(
    clf=GradientBoostingClassifier(n_estimators=200),
    cv_n_folds=5,
    verbose=True,
)
trainer.fit(X_train, y_train)

# Evaluate
print(f"Accuracy: {trainer.score(X_test, y_test):.4f}")
```

### Using Non-sklearn Models

CleanLearning requires an sklearn-compatible interface. For PyTorch models, use [skorch](https://skorch.readthedocs.io/). For Keras models, use [SciKeras](https://www.adriangb.com/scikeras/). The key requirement is that the wrapped model implements `fit()`, `predict()`, `predict_proba()`, and is clonable via `sklearn.base.clone`.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures.

---

## References

- [cleanlab repository](https://github.com/cleanlab/cleanlab) — The underlying library this workflow wraps
- [Confident Learning paper](https://arxiv.org/abs/1911.00068) — Northcutt et al., 2021. The theory behind cleanlab's algorithms
- [cleanlab documentation](https://docs.cleanlab.ai) — Official docs with tutorials and API reference
- [In-depth overview tutorial](https://docs.cleanlab.ai/stable/tutorials/indepth_overview.html) — Detailed walkthrough of cleanlab internals

---

## License

MIT
