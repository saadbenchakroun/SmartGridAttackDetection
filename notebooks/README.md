# Smart Grid Cyber Attack Detection — Notebooks

## Overview

Three Jupyter notebooks implementing machine learning pipelines for detecting cyber attacks in smart grid power systems using the UAH/ORNL dataset (15 CSV files, 78,377 rows × 128 features).

## Notebooks

| Notebook | Description | Runtime |
|----------|-------------|---------|
| `01_multiclass_classification.ipynb` | Full 5-class pipeline: feature selection (128→86), RF, XGBoost, LightGBM, Voting Ensemble. Detailed explanations at each step. | ~5 min |
| `02_binary_classification.ipynb` | Binary Attack vs Normal classification: RF, XGBoost, ROC curves, confusion matrices. | ~1 min |
| `03_full_pipeline.ipynb` | Both binary and multiclass in a single notebook. Self-contained — no cross-references. | ~5 min |

## How to Run

1. **Environment**: Google Colab (free tier, T4 GPU or CPU — tree methods don't need GPU)
2. **Data**: Place the 15 CSV files at `/content/drive/MyDrive/multiclassDataset/`
3. **Run**: Open the notebook in Colab → Runtime → Run all
4. **Output**: All models, figures, and reports saved to `/content/drive/MyDrive/pfe_final_outputs/`

## Order

- **For binary only**: Run `02_binary_classification.ipynb`
- **For multiclass only**: Run `01_multiclass_classification.ipynb`
- **For both**: Run `03_full_pipeline.ipynb`

## Requirements

```
pandas, numpy, scikit-learn, xgboost, lightgbm, matplotlib, seaborn, joblib, scipy
```

All auto-installed via `!pip install` in the first cell.

## Best Results

- **Binary (Attack vs Normal)**: XGBoost — F1=0.9894, Accuracy=98.01%, ROC AUC=0.9872
- **Multiclass (5-class)**: Voting Ensemble (RF+XGBoost+LightGBM) — Macro F1=0.6475, Accuracy=69.66%
