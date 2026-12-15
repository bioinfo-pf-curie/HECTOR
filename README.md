# HECTOR

![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

**HECTOR** is a **Machine Learning package for hierarchical classification** that is fully compatible with **Scikit-learn** and **XGBoost**.  
It provides a clean API, command-line interface (CLI), and tools for training, prediction, and feature selection, focusing on **gene expression data analysis**.

---

## 📦 Project Structure

```
HECTOR/
├── HECTOR.def             # Singularity definition file
├── pyproject.toml          # Build system and dependencies
├── requirements.txt        # Pinned environment to reproduce analyses
├── src/
│   └── HECTOR/
│       ├── __init__.py
│       ├── cli.py               # CLI entrypoint (train, predict, feature selection)
│       ├── train.py             # Training entrypoint for HierarchicalClassifier
│       ├── predict.py           # Prediction entrypoint
│       ├── features_selection.py# Feature selection methods
│       └── HierarchicalClassifier.py # Core hierarchical classifier
```

---

## 🚀 Features

- **Hierarchical Classification**  
  Classify samples into a hierarchical structure: coarse "family" classes and fine-grained "label" classes.

- **Sklearn-compatible API**  
  Implements `.fit()`, `.predict()`, `.predict_proba()` and integrates seamlessly with Scikit-learn pipelines.

- **Multiple Training Methods**  
  - `level`: one family estimator and one global label estimator
  - `family`: one label estimator per family

- **CLI Tools**  
  - `train`: Train a model from a YAML configuration  
  - `predict`: Run predictions with a trained model  
  - `featureselect`: Perform feature selection with multiple methods and consensus

- **Feature Selection**  
  - Variance threshold, ANOVA, Mutual Information  
  - RFE, Lasso, Random Forest  
  - Consensus analysis and UpSet plots

- **Reproducibility**  
  - Saves the training configuration (`used_config.yaml`) alongside the model  
  - `requirements.txt` pins the environment used for the analyses  
  - Optional GPU feature selection (Lasso, Random Forest) with RAPIDS/cuML if available

---

## ⚙️ Installation

Requires Python 3.12+.

### From source
```bash
git clone https://github.com/bioinfo-pf-curie/HECTOR
cd hierarchical-classifier
pip install .              # dependencies are declared in pyproject.toml
```

Optional extras:
```bash
pip install ".[shap]"      # SHAP explanations (HierarchicalClassifier.explain_samples)
pip install ".[gpu]"       # RAPIDS cuML for GPU feature selection
```

To reproduce the exact environment of the analyses, run `pip install -r requirements.txt` first.

### With Singularity
The project provides a `HECTOR.def` definition file for containerized environments:
```bash
singularity build HECTOR.sif HECTOR.def
```

---

## 🖥️ Command-Line Usage

After installation, the following commands are available:

### Training
```bash
train --config path/to/config.yaml
```
- Loads data, performs cross-validation, trains final model
- Saves results, logs, metrics, and trained model

### Prediction
```bash
predict --input-path data.csv --model model_dir_or_file.skops --output-dir results/ [--metadata meta.csv]
```
- `--model` accepts either a `.skops` file or a directory containing `my-model.skops`
- The input CSV is expected as genes × samples (it is transposed internally) and log1p-transformed
- Harmonizes input features with the trained model (missing features are set to 0)
- Outputs family/label predictions with probabilities

### Feature Selection
```bash
featureselect --xpath features.csv.gz --ypath labels.csv --on label
```
- `--xpath` must be a gzip-compressed genes × samples CSV; `--ypath` a CSV without header (sample, family, label)
- Runs multiple selection methods
- Produces consensus robust features and plots (written to the current directory with the prefix `feature_selection_met500`)

---

## 📂 Example YAML Config (Training)

Below is an example configuration file with **inline comments explaining each parameter**:

```yaml
system:                # Required section; values are only logged for now (not applied to the estimators)
  device: cpu
  n_jobs: -1

data:
  X_path: data/features.csv  # Path to input features (CSV, optionally compressed via `compression`)
  y_path: data/labels.csv    # Path to labels file (CSV, no header: sample, family, label)
  index_col: 0               # Column index to use as sample ID
  transpose: true            # Transpose the input features (set to true if genes are rows)

model:
  method: level                                     # "level" (single global label estimator) or "family" (one estimator per family)
  random_state: 42                                  # random_state to use or None (also used for the CV shuffle)
  use_sample_weights: effective_number              # Optional: "effective_number", "inverse_freq" or "balanced"
  family_model:                                     # family model to use and the parameters
    class: "sklearn.neighbors.KNeighborsClassifier" # <sklearn.class> for family model
    params:
      n_neighbors: 5
      weights: "uniform"
      
  label_model:                                       # label model to use and the parameters
    class: "sklearn.ensemble.RandomForestClassifier" # <sklearn.class> for label model
    params:
      n_estimators: 300
      max_depth: 4

cv:
  n_splits: 5                # Number of folds for StratifiedKFold cross-validation
  shuffle: true              # Shuffle samples before splitting into folds

output:
  dir: ./results             # Base output directory for training results
```

---

## 🧑‍💻 API (Python Usage)

```python
import pandas as pd
from xgboost import XGBClassifier
from HECTOR import HierarchicalClassifier

# Load data
X = pd.read_csv("features.csv", index_col=0)
y = pd.read_csv("labels.csv", names=["family","label"], index_col=0)

# Build classifier
clf = HierarchicalClassifier(
    family_estimator=XGBClassifier(),
    label_estimator=XGBClassifier(),
    method="level"
)

clf.fit(X, y)
preds = clf.predict(X)
probas = clf.predict_proba(X)
```

---

## 📊 Outputs

- Training:
  - Cross-validation scores (`cv_scores.csv`)
  - Per-fold predictions (`predictions_fold_*.csv`)
  - Final trained model (`my-model.skops`)
  - Feature importance comparison (`feature_importance_full_comparison.csv`)
  - Used configuration (`used_config.yaml`)

- Prediction:
  - Predictions with family/label and probabilities (`predictions.csv`)
  - Logs (`predict.log`)

- Feature Selection:
  - Selected features CSVs
  - Consensus plots (histogram, heatmap, UpSet plot)

---

## 🧪 Dependencies

Main libraries (declared in `pyproject.toml`):
- `numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`
- `xgboost`
- `matplotlib`, `seaborn`, `upsetplot`
- `pyyaml`, `click`, `skops`
- Optional: `shap` (explanations), `cuml` (GPU)

---

## 👤 Authors

- **Pierre Gestraud** – [Institut Curie] – pierre.gestraud@curie.fr
- **Loïc Broihier** – [Institut Curie] – loic.broihier@curie.fr

---

## 📄 License

This software is distributed under the license described in the `LICENSE.md` file.

---

## 🤝 Contributing

Contributions are welcome! Please:
- Fork the repository
- Create a feature branch (`git checkout -b feature/your-feature`)
- Submit a Pull Request

---

## 📝 Citation

If you use HECTOR in academic work, please cite:  
> Gestraud, et al. *Explainable Hierarchical Classification Predicts Tissue of Origin and Informs Treatment in Cancers of Unknown Primary 
---

