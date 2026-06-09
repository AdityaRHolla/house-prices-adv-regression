# House Prices: Advanced Regression Pipeline

A highly modular, production-ready machine learning repository designed to solve the classic Kaggle House Prices competition. This project implements strict cross-validation safeguards, custom domain feature engineering, and automated experiment tracking to optimize house price predictions.

## 🚀 Key Achievements & Performance Metrics
* **Top Performance**: Achieved a cross-validated **Validation RMSE of 0.11455** and a **Kaggle Public Leaderboard Score of 0.13033**.
* **Model Choice**: Proved that a highly optimized linear baseline (**Ridge Regression**) outperforms complex boosting frameworks (`XGBoost`, `Random Forest`) on small datasets with hundreds of sparse one-hot encoded variables.

## 🏗️ Project Architecture
The repository uses a modular structure to isolate configuration, data tracking, and deployment tasks:

```text
├── data/
│   ├── raw/                 # Original Kaggle data frames (train.csv, test.csv)
│   └── processed/           # Cleaned and engineered datasets
├── notebooks/
│   ├── 1.0-eda-nulls-trends.ipynb
│   └── 2.0-feature-engineering.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py            # Unified global parameters and file paths
│   ├── data_loader.py       # Safe ingestion, outlier handling, and memory reduction
│   ├── features.py          # Custom domain pipelines and skewness handling
│   ├── train.py             # Fold-isolated cross-validation and hyperparameter tuning
│   └── evaluate.py          # Detailed residual profiling and segment analysis
├── metrics_ledger.txt       # Append-only ledger recording all baseline runs
├── .gitignore
├── requirements.txt
└── README.md
```

## 🛠️ Data Engineering & Feature Pipeline
* **Memory Optimization**: Implemented a defensive bitwise downcasting script that optimizes data matrices to save memory.
* **Structural Imputation**: Grouped and resolved missing data using clear domain logic (e.g., mapping structural absence tokens to `"None"` or `0` and statistical errors to column modes).
* **Domain Feature Assembly**: Built high-value prediction signals, including `TotalSF` (Total Square Footage), composite bathroom indices, property age adjustments, and location-quality interaction terms.
* **Mathematical Stabilization**: Applied automated `np.log1p` transformations to highly skewed features while explicitly protecting engineered variables from double-log flattening traps.

## 🔬 Validation & Experimental Results
The repository implements a **5-Fold Cross-Validation** strategy to prevent data leakage. Every experiment updates an append-only ledger file (`metrics_ledger.txt`) to record progress:

* **Experiment 001 (Ridge Baseline)**: Validation RMSE `0.11488` | *Ill-conditioned warnings triggered.*
* **Experiment 002 (Tree Ensembles)**: Random Forest `0.13233` / XGBoost `0.11811` | *Overfitting captured.*
* **Experiment 003 (Optimized Unscaled Ridge)**: Validation RMSE `0.11455` | *Leaderboard Score: 0.13033. Clean, optimal champion configuration.*

## 💻 Installation & Usage
1. Clone the repository and navigate to the project folder:
   ```bash
   git clone https://github.com
   cd house-prices-regression
   ```
2. Install the necessary packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the development steps inside the `notebooks/` directory or run training scripts via the pipeline launcher.
