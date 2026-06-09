import numpy as np
import pandas as pd
from src import config


def reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Iterates through all columns of a dataframe and modifies the data type

    to reduce memory usage without losing information. Safely skips mixed text/numeric types.
    """
    for col in df.columns:
        col_type = df[col].dtype

        # Strict check: only touch columns that are explicitly sub-types of numbers
        if np.issubdtype(col_type, np.number):
            c_min = df[col].min()
            c_max = df[col].max()

            # Handle Integers
            if np.issubdtype(col_type, np.integer):
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)

            # Handle Floats
            elif np.issubdtype(col_type, np.floating):
                if (
                    c_min > np.finfo(np.float32).min
                    and c_max < np.finfo(np.float32).max
                ):
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)

    return df


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loads raw train and test datasets directly from configuration paths."""
    print("⏳ Loading raw train dataset...")
    train: pd.DataFrame = pd.read_csv(config.TRAIN_PATH)

    print("⏳ Loading raw test dataset...")
    test: pd.DataFrame = pd.read_csv(config.TEST_PATH)

    print(f"✓ Datasets loaded. Train: {train.shape} | Test: {test.shape}")
    return train, test


def remove_extreme_outliers(train_df: pd.DataFrame) -> pd.DataFrame:
    """Removes standard mathematical anomalies recommended by the dataset documentation."""
    print("✂️ Filtering out historical outlier properties...")
    # Target large houses sold at deep discounts that break linear trends
    outlier_condition = (train_df["GrLivArea"] > 4000) & (
        train_df["SalePrice"] < 300000
    )
    outliers = train_df[outlier_condition]

    if not outliers.empty:
        train_df = train_df.drop(outliers.index).reset_index(drop=True)
        print(f"✓ Stripped {len(outliers)} structural outliers from training matrix.")
    return train_df


def prepare_train_data(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Isolates target matrices, strips keys, and applies variance stabilizing log transforms."""
    # Apply historical outlier filtration rules
    train_clean = remove_extreme_outliers(train_df)

    print("📐 Splitting training matrices and applying target log transformation...")
    y_raw: pd.Series = train_clean[config.TARGET_COL]
    X: pd.DataFrame = train_clean.drop(columns=["Id", config.TARGET_COL])

    # Log transform shifts right-skewed sale distribution to normal gaussian distribution
    y_log: pd.Series = np.log1p(y_raw).astype(np.float32)
    y_log.name = "log_saleprice"

    # Run memory downcasting pipeline to protect execution footprint
    X = reduce_mem_usage(X)

    return X, y_log


def prepare_test_data(test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepares the evaluation inference frame and returns tracking identification tokens."""
    print("🏷️ Isolating reference keys from evaluation test matrix...")
    test_ids: pd.Series = test_df["Id"].astype(np.int32)
    X_test: pd.DataFrame = test_df.drop(columns=["Id"])

    # Match performance optimizations used during training pipeline
    X_test = reduce_mem_usage(X_test)

    return X_test, test_ids
