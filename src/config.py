import os
from pathlib import Path

# Base project geometry
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Data infrastructure paths
RAW_DATA_DIR: str = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR: str = os.path.join(BASE_DIR, "data", "processed")

TRAIN_PATH: str = os.path.join(RAW_DATA_DIR, "train.csv")
TEST_PATH: str = os.path.join(RAW_DATA_DIR, "test.csv")
LEDGER_PATH: str = os.path.join(BASE_DIR, "metrics_ledger.csv")

# Global modeling settings
TARGET_COL: str = "SalePrice"
RANDOM_STATE: int = 42
N_SPLITS: int = 5

# --- Metadata Mapping Records for Data Cleaning ---
# Structural Nulls: Missing value explicitly indicates feature absence
NONE_COLS: list[str] = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "MasVnrType",
]

# Numeric Absence Nulls: Missing values map to zero because the structure does not exist
ZERO_COLS: list[str] = [
    "GarageYrBlt",
    "GarageArea",
    "GarageCars",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "MasVnrArea",
]

# Statistical Failure Nulls: True missing values that must be imputed using mode values
MODE_COLS: list[str] = [
    "MSZoning",
    "Electrical",
    "KitchenQual",
    "Exterior1st",
    "Exterior2nd",
    "SaleType",
    "Functional",
]

# --- Feature Engineering Field Groupings ---
# Continuous numerical areas to sum up for total house size
AREA_COLS: list[str] = ["GrLivArea", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]

# Bathroom metrics to calculate complete plumbing capacity
BATH_COLS: list[str] = ["FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"]

# High-importance quality and condition features to multiply together
QUALITY_INTERACTION_COLS: list[tuple[str, str]] = [
    ("OverallQual", "OverallCond"),
    ("ExterQual", "ExterCond"),
    ("BsmtQual", "BsmtCond"),
]
# --- High Error Target Focus Areas ---
HIGH_ERROR_NEIGHBORHOODS: list[str] = [
    "IDOTRR",
    "SWISU",
    "ClearCr",
    "OldTown",
    "Edwards",
]
# --- Multicollinearity Mask Settings ---
CORRELATION_THRESHOLD: float = 0.85
DENSITY_TARGET_COL: str = "SalePrice"
