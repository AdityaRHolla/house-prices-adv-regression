import pandas as pd
import numpy as np
from src import config
from statsmodels.stats.outliers_influence import variance_inflation_factor

# --- Hardcoded structural mapping rules for categorical order transformations ---
QUALITY_MAP: dict[str, int] = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
EXPOSURE_MAP: dict[str, int] = {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0}
BSMT_FIN_MAP: dict[str, int] = {
    "GLQ": 6,
    "ALQ": 5,
    "BLQ": 4,
    "Rec": 3,
    "LwQ": 2,
    "Unf": 1,
    "None": 0,
}


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fills missing values using explicit domain definitions without leaking information."""
    print("🧼 Imputing missing data columns using metadata rules...")
    df_clean = df.copy()

    # 1. Structural Absence: Missing values mean the asset does not exist
    for col in config.NONE_COLS:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna("None")

    # 2. Numerical Absence: Missing metrics default to zero
    for col in config.ZERO_COLS:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna(0)

    # 3. Statistical Failures: Replace actual missing values with the column mode
    for col in config.MODE_COLS:
        if col in df_clean.columns:
            if not df_clean[col].mode().empty:
                mode_val = df_clean[col].mode().iloc[0]
                df_clean[col] = df_clean[col].fillna(mode_val)
            else:
                df_clean[col] = df_clean[col].fillna("None")

    # 4. Neighborhood Dependency: Group by neighborhood to fill street-front metrics
    if "LotFrontage" in df_clean.columns:
        df_clean["LotFrontage"] = df_clean.groupby("Neighborhood")[
            "LotFrontage"
        ].transform(lambda x: x.fillna(x.median()))

    return df_clean


def encode_ordinal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Converts ordered character text metrics into explicit continuous scaling integers."""
    print("🔢 Converting ordinal text scales into clean ranking integers...")
    df_encoded = df.copy()

    # Map general quality and condition scales
    qual_cols: list[str] = [
        "ExterQual",
        "ExterCond",
        "BsmtQual",
        "BsmtCond",
        "HeatingQC",
        "KitchenQual",
        "FireplaceQu",
        "GarageQual",
        "GarageCond",
        "PoolQC",
    ]
    for col in qual_cols:
        if col in df_encoded.columns:
            df_encoded[col] = df_encoded[col].map(QUALITY_MAP).fillna(0).astype(np.int8)

    # Map basement exposure levels
    if "BsmtExposure" in df_encoded.columns:
        df_encoded["BsmtExposure"] = (
            df_encoded["BsmtExposure"].map(EXPOSURE_MAP).fillna(0).astype(np.int8)
        )

    # Map basement finish ratings
    fin_cols: list[str] = ["BsmtFinType1", "BsmtFinType2"]
    for col in fin_cols:
        if col in df_encoded.columns:
            df_encoded[col] = (
                df_encoded[col].map(BSMT_FIN_MAP).fillna(0).astype(np.int8)
            )

    return df_encoded


def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates powerful aggregated features based on real estate domain logic."""
    print("🛠️ Engineering domain-specific property features...")
    df_feat = df.copy()

    # [Keep all your existing code here for TotalSF, TotalBathrooms, PropertyAge, etc.]
    if all(col in df_feat.columns for col in config.AREA_COLS):
        df_feat["TotalSF"] = (df_feat["GrLivArea"] + df_feat["TotalBsmtSF"]).astype(
            np.float32
        )

        df_feat["TotalPorchSF"] = (
            df_feat.get("OpenPorchSF", 0)
            + df_feat.get("EnclosedPorch", 0)
            + df_feat.get("3SsnPorch", 0)
            + df_feat.get("ScreenPorch", 0)
            + df_feat.get("WoodDeckSF", 0)
        ).astype(np.float32)

    if all(col in df_feat.columns for col in config.BATH_COLS):
        df_feat["TotalBathrooms"] = (
            df_feat["FullBath"]
            + (0.5 * df_feat["HalfBath"])
            + df_feat["BsmtFullBath"]
            + (0.5 * df_feat["BsmtHalfBath"])
        ).astype(np.float32)

    if "YearBuilt" in df_feat.columns and "YrSold" in df_feat.columns:
        df_feat["PropertyAge"] = (df_feat["YrSold"] - df_feat["YearBuilt"]).astype(
            np.int16
        )
        df_feat["YearsSinceRemod"] = (
            df_feat["YrSold"] - df_feat["YearRemodAdd"]
        ).astype(np.int16)
        df_feat["IsNewProperty"] = (df_feat["YearBuilt"] == df_feat["YrSold"]).astype(
            np.int8
        )
        df_feat["WasRemodeled"] = (
            df_feat["YearBuilt"] != df_feat["YearRemodAdd"]
        ).astype(np.int8)

    for qual, cond in config.QUALITY_INTERACTION_COLS:
        if qual in df_feat.columns and cond in df_feat.columns:
            df_feat[f"{qual}_{cond}_Interaction"] = (
                df_feat[qual] * df_feat[cond]
            ).astype(np.int16)

    # --- NEW ADDITIONS FOR ADVANCED TUNING ---

    # 1. Neighborhood Quality Multipliers: Helps the linear model penalize or boost specific target locations
    if "Neighborhood" in df_feat.columns and "OverallQual" in df_feat.columns:
        for nbhd in config.HIGH_ERROR_NEIGHBORHOODS:
            df_feat[f"Is_{nbhd}"] = (df_feat["Neighborhood"] == nbhd).astype(np.int8)
            df_feat[f"{nbhd}_Qual_Interaction"] = (
                df_feat[f"Is_{nbhd}"] * df_feat["OverallQual"]
            ).astype(np.int16)

    # 2. Garage Delta Tracking: If a garage was added years after the house was built, it changes property value trends
    if "YearBuilt" in df_feat.columns and "GarageYrBlt" in df_feat.columns:
        # Fill missing garage years with house build year temporarily to do the math safely
        temp_garage_yr = (
            df_feat["GarageYrBlt"].replace(0, np.nan).fillna(df_feat["YearBuilt"])
        )
        df_feat["GarageAddedLater"] = (temp_garage_yr > df_feat["YearBuilt"]).astype(
            np.int8
        )

    # 3. Overall Living Score: Combine total space with absolute quality grade
    if "TotalSF" in df_feat.columns and "OverallQual" in df_feat.columns:
        df_feat["TotalSF_Qual_Score"] = (
            df_feat["TotalSF"] * df_feat["OverallQual"]
        ).astype(np.float32)

    return df_feat


def fix_numerical_skewness(
    train_df: pd.DataFrame, test_df: pd.DataFrame, skew_threshold: float = 0.75
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculates skewness headers on train features only, and applies the exact map to test features."""
    print(
        f"📊 Analyzing numeric skewness based on Train blueprints (Threshold: > {skew_threshold})..."
    )
    df_train_skew = train_df.copy()
    df_test_skew = test_df.copy()

    numeric_cols = df_train_skew.select_dtypes(include=[np.number]).columns.tolist()

    exclude_cols = [
        "IsNewProperty",
        "WasRemodeled",
        "TotalSF",
        "TotalPorchSF",
        "TotalBathrooms",
        "PropertyAge",
        "YearsSinceRemod",
        "GarageAddedLater",
        "TotalSF_Qual_Score",
        "OverallQual_OverallCond_Interaction",
        "ExterQual_ExterCond_Interaction",
        "BsmtQual_BsmtCond_Interaction",
    ]

    calc_cols = [
        c
        for c in numeric_cols
        if c not in exclude_cols and not c.endswith("_Interaction")
    ]

    # Calculate skewness scores STRICTLY using the training set rows
    skew_scores = df_train_skew[calc_cols].skew().sort_values(ascending=False)
    high_skew_cols = skew_scores[abs(skew_scores) > skew_threshold].index.tolist()

    print(
        f"🔀 Applying log1p to {len(high_skew_cols)} matching features across both datasets..."
    )
    for col in high_skew_cols:
        df_train_skew[col] = np.log1p(df_train_skew[col]).astype(np.float32)
        if col in df_test_skew.columns:
            df_test_skew[col] = np.log1p(df_test_skew[col]).astype(np.float32)

    return df_train_skew, df_test_skew


def check_for_hidden_string_nulls(df: pd.DataFrame, name: str) -> None:
    """Scans a dataframe for hidden text-based null representations like 'NA' or blanks."""
    print(f"🕵️ Scanning {name} matrix for hidden text-based null tokens...")

    # Common text string variations of nulls
    hidden_tokens = ["NA", "N/A", "null", "NULL", "", " "]
    total_hidden = 0

    for col in df.select_dtypes(include=["object"]).columns:
        # Match exact string tokens after removing any accidental spaces
        matches = df[col].astype(str).str.strip().isin(hidden_tokens).sum()
        if matches > 0:
            print(
                f"⚠️ Column [{col}] contains {matches} literal text-based null strings."
            )
            total_hidden += matches

    if total_hidden == 0:
        print(f"✓ {name} is perfectly clean! No hidden text-based null strings found.")
    else:
        print(f"🚨 Total hidden text nulls found in {name}: {total_hidden}")


def apply_vif_mask(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    vif_threshold: float = 10.0,
    protected_cols: list[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Uses Variance Inflation Factor to automatically drop columns causing multicollinearity traps."""
    if protected_cols is None:
        protected_cols = []

    print(
        f"🛡️ Running Variance Inflation Factor (VIF) structural health scan (Threshold: {vif_threshold})..."
    )

    # Isolate numeric columns for calculation
    numeric_df = train_df.select_dtypes(include=[np.number]).dropna()

    # Drop columns with zero variance to avoid infinity division errors
    zero_variance_cols = [c for c in numeric_df.columns if numeric_df[c].var() == 0]
    numeric_df = numeric_df.drop(columns=zero_variance_cols)

    to_drop = []

    # Check VIF score for each column
    for i, col in enumerate(numeric_df.columns):
        if col in protected_cols:
            continue

        try:
            vif_score = variance_inflation_factor(numeric_df.values, i)
            if vif_score > vif_threshold:
                to_drop.append(col)
        except Exception:
            # Safely skip structural calculation errors
            continue

    print(
        f"✂️ VIF filter identified {len(to_drop)} true statistical duplicate columns for removal."
    )

    # Execute the mask cleanly across both matrix boundaries
    train_masked = train_df.drop(columns=to_drop + zero_variance_cols, errors="ignore")
    test_masked = test_df.drop(columns=to_drop + zero_variance_cols, errors="ignore")

    return train_masked, test_masked


def run_clean_pipeline(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Orchestrates the entire cleaning and data transformation matrix pipeline."""
    # Step 1: Structural verification health checks
    check_for_hidden_string_nulls(train_df, "Train")
    check_for_hidden_string_nulls(test_df, "Test")

    # Step 2: Impute missing columns
    train_clean = impute_missing_values(train_df)
    test_clean = impute_missing_values(test_df)

    # Step 3: Transform text scales into integers
    train_ord = encode_ordinal_features(train_clean)
    test_ord = encode_ordinal_features(test_clean)

    # Step 4: Advanced domain feature engineering
    train_eng = engineer_domain_features(train_ord)
    test_eng = engineer_domain_features(test_ord)

    # --- FIX: Pass both sets to isolate the skewness calculations safely ---
    train_norm, test_norm = fix_numerical_skewness(train_eng, test_eng)

    # Step 5: Use dummy encoding to handle remaining text fields safely
    print("🎭 Running one-hot encoding across combined matrix frames...")
    combined = pd.concat([train_norm, test_norm], keys=["train", "test"])
    nominal_cols = combined.select_dtypes(include=["object"]).columns.tolist()
    combined_encoded = pd.get_dummies(combined, columns=nominal_cols, drop_first=True)

    # Extract datasets with fully flattened standard indices
    X_train_final = combined_encoded.xs("train").copy().reset_index(drop=True)
    X_test_final = combined_encoded.xs("test").copy()

    print(
        f"✓ Pipeline execution completed. Train: {X_train_final.shape} | Test: {X_test_final.shape}"
    )
    return X_train_final, X_test_final
