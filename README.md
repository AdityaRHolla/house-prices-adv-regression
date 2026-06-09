# House Prices: Advanced Regression Pipeline

A highly modular, production-ready machine learning repository designed to solve the classic Kaggle House Prices competition. This project implements strict cross-validation safeguards, global domain feature engineering, and a multi-family ensemble blending architecture to predict real estate values safely without overfitting.

## 🚀 Key Achievements & Performance Metrics
* **Top Performance**: Achieved a cross-validated **Validation RMSE of 0.11121** and a **Kaggle Public Leaderboard Score of 0.12598**.
* **Generalized Machine Learning**: Refused to hardcode location-specific interaction rules (preventing target leakage). Instead, implemented global, non-linear domain features that allow the models to naturally adapt to unique low-end and high-end property segments.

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
│   ├── train.py             # Fold-isolated cross-validation and ensemble blending loops
│   └── evaluate.py          # Detailed residual profiling and segment analysis
├── metrics_ledger.txt       # Append-only ledger recording all baseline runs
├── .gitignore
├── requirements.txt
└── README.md
```

## 🛠️ Advanced Data Engineering
* **The Scale Inversion Trap**: Resolved a critical bug where applying log transforms to engineered columns stripped their mathematical signal. Restructured the pipeline to compute skewness and log transforms strictly on raw data columns.
* **Global Condition-Weighted Area**: Addressed a linear regression bias where area metrics drowned out condition scores. Created a global `Condition_Adjusted_SF` feature ($TotalSF \times \frac{OverallCond}{5.0}$) to scale down large, rundown properties across all neighborhoods automatically.
* **Zoning Depreciation Indicators**: Developed a generalized `Commercial_LowQual_SF` feature to penalize large properties sitting in low-marketability commercial or high-density residential zones without hardcoding specific neighborhood names.

## 🔬 Production Ensemble Blending
Instead of relying on a single model family, this pipeline implements an **Advanced Ensemble Blend** running across robust **5-Fold Cross-Validation** boundaries:

* **Linear Model (Ridge)**: Captures steady, continuous property area pricing trends with extreme stability.
* **Non-Linear Model (XGBoost)**: Uses recursive decision tree splits to capture sudden structural shifts and multi-variable interaction patterns.
* **The Blend (70% Ridge / 30% XGBoost)**: Combines both models to cancel out individual residual errors. This drove our final score down to its winning window.

### 📊 Historical Experiment Ledger
* **Baseline Ridge**: Validation RMSE `0.11488` | *Ill-conditioned warnings detected.*
* **Lasso Feature Selection**: Validation RMSE `0.11513` | *Failed optimization convergence.*
* **Global Condition-Adjusted Ridge**: Validation RMSE `0.11412` | *Leaderboard Score: 0.13033.*
* **Production Ensemble Blend**: Validation RMSE `0.11121` | *Leaderboard Score: 0.12598.*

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
3. Open the notebooks or trigger the training loops inside the `src/` modules to execute the production ensemble pipeline.
