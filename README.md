# Customer Churn Feature Engineering

Graded Assignment 1, Feature Engineering, BITS Pilani (Trimester 1).
Abhi Sanjaybhai Brahmbhatt, 2026EM1100478.

The assignment builds a reusable scikit-learn preprocessing and feature engineering pipeline for a synthetic customer churn dataset (5,000 records, 32 variables). It covers exploratory analysis, missing-value treatment, transformations and encoding, feature construction and selection, an evaluation of PCA, and the final pipeline.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhisb134/customer-churn-feature-engineering/blob/main/outputs/literature/2026EM1100478_Feature_Engineering_Assignment.ipynb)

## Contents

| Path | Description |
|---|---|
| `outputs/literature/2026EM1100478_Feature_Engineering_Assignment.ipynb` | Notebook (executed, with outputs) |
| `outputs/literature/2026EM1100478_Feature_Engineering_Assignment_Report.pdf` | Feature engineering report (PDF) |
| `outputs/literature/2026EM1100478_Feature_Engineering_Assignment_Report.docx` | Feature engineering report (Word) |
| `outputs/dataset/Graded_Assignment_Dataset.csv` | Dataset |
| `outputs/intermediate/` | Fitted pipeline (`joblib`) and processed train/test sets |
| `outputs/figures/`, `figures/` | Figures produced by the notebook |
| `Feature_Engineering_Report.md` | Source of the report |

## Running the notebook

Open the notebook in Google Colab with the badge above and select **Runtime > Run all**. When no local copy of the dataset is present, the first cell downloads it from this repository:

```
https://raw.githubusercontent.com/Abhisb134/customer-churn-feature-engineering/main/outputs/dataset/Graded_Assignment_Dataset.csv
```

To run locally, use Python 3.10 or later with pandas, scikit-learn, matplotlib, seaborn, scipy and joblib installed.
