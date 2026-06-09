import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error
from src import config


def run_unscaled_alpha_search(X_train: pd.DataFrame, y_train_log: pd.Series) -> float:
    """Sweeps across small alpha values to find the best setting for unscaled Ridge data."""
    print("🔎 Commencing automated UNSCALED Ridge alpha hyperparameter search...")

    # Precise, smaller alpha strengths for unscaled feature sets
    alpha_options = [0.1, 0.5, 1.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 30.0, 50.0]
    best_alpha = None
    best_global_rmse = float("inf")

    kf = KFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)

    for alpha in alpha_options:
        oof_predictions = np.zeros(len(X_train))

        for train_idx, val_idx in kf.split(X_train):
            X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_va = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]

            # Train directly on raw unscaled metrics
            model = Ridge(alpha=alpha, random_state=config.RANDOM_STATE)
            model.fit(X_tr, y_tr)
            oof_predictions[val_idx] = model.predict(X_va)

        current_rmse = root_mean_squared_error(y_train_log, oof_predictions)
        print(
            f"   ▫️ Tested Alpha: {alpha:<5} | Global Validation RMSE: {current_rmse:.5f}"
        )

        if current_rmse < best_global_rmse:
            best_global_rmse = current_rmse
            best_alpha = alpha

    print(
        f"🎯 Search Complete! Best Unscaled Alpha: {best_alpha} with RMSE: {best_global_rmse:.5f}"
    )
    return best_alpha


def run_ridge_baseline_training(
    X_train: pd.DataFrame,
    y_train_log: pd.Series,
    alpha: float = 10.0,
    experiment_name: str = "unscaled_ridge_run",
) -> tuple[list, np.ndarray]:
    """Trains a definitive baseline Ridge model using raw scales to preserve importance."""
    print(f"🏋️ Initializing unscaled training loop with Alpha={alpha}...")

    oof_predictions = np.zeros(len(X_train))
    kf = KFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    trained_models = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_va = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]

        # We train directly on raw scales, using alpha=10.0 as your baseline champion setup
        model = Ridge(alpha=alpha, random_state=config.RANDOM_STATE)
        model.fit(X_tr, y_tr)

        oof_predictions[val_idx] = model.predict(X_va)
        trained_models.append(model)

        fold_rmse = root_mean_squared_error(y_va, oof_predictions[val_idx])
        print(f"  🔹 Fold {fold + 1} Ridge Validation RMSE: {fold_rmse:.5f}")

    global_rmse = root_mean_squared_error(y_train_log, oof_predictions)
    print(f"\n🎉 Ridge Out-of-Fold Validation RMSE Score: {global_rmse:.5f}")

    ledger_path = os.path.join(config.BASE_DIR, "metrics_ledger.txt")
    with open(ledger_path, "a") as f:
        f.write(
            f"Run: {experiment_name} | Unscaled Ridge (Alpha={alpha}) | Validation RMSE: {global_rmse:.5f}\n"
        )

    print(f"📝 Appended score cleanly to metrics ledger file.")
    return trained_models, oof_predictions


def run_lasso_training(
    X_train: pd.DataFrame,
    y_train_log: pd.Series,
    experiment_name: str = "scaled_lasso_run",
) -> tuple[list, np.ndarray]:
    """Trains a Lasso Regression model with fold-isolated feature standardization."""
    print("🤠 Initializing Scaled Lasso feature selection engine...")

    oof_predictions = np.zeros(X_train.shape[0])
    kf = KFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    trained_models = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train_log)):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_va = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]

        # --- FIX: Scale features inside the fold to protect convergence math ---
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_va_scaled = scaler.transform(X_va)

        # Standard L1 penalty tuning for scaled features
        model = Lasso(alpha=0.005, random_state=config.RANDOM_STATE, max_iter=3000)
        model.fit(X_tr_scaled, y_tr)

        # Predict using scaled validation features
        oof_predictions[val_idx] = model.predict(X_va_scaled)

        # Save both scaler and model together as a tuple for future test inference
        trained_models.append((scaler, model))

        fold_rmse = root_mean_squared_error(y_va, oof_predictions[val_idx])
        print(f"  🔸 Fold {fold + 1} Scaled Lasso Validation RMSE: {fold_rmse:.5f}")

    global_rmse = root_mean_squared_error(y_train_log, oof_predictions)
    print(f"\n🎉 Scaled Lasso Out-of-Fold Validation RMSE Score: {global_rmse:.5f}")

    # Write metrics cleanly to your text ledger file
    ledger_path = os.path.join(config.BASE_DIR, "metrics_ledger.txt")
    with open(ledger_path, "a") as f:
        f.write(
            f"Run: {experiment_name} | Scaled Lasso Loop | Validation RMSE: {global_rmse:.5f}\n"
        )

    print("📝 Appended score cleanly to metrics ledger file.")
    return trained_models, oof_predictions


def run_elasticnet_training(
    X_train: pd.DataFrame,
    y_train_log: pd.Series,
    experiment_name: str = "elasticnet_run",
) -> tuple[list, np.ndarray]:
    """Trains an ElasticNet hybrid model using fold-isolated feature standardization."""
    print("🧬 Initializing ElasticNet hybrid engine...")
    oof_predictions = np.zeros(len(X_train))
    kf = KFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    trained_models = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train_log)):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_va = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_va_scaled = scaler.transform(X_va)

        # l1_ratio=0.5 splits the penalty equally between Ridge and Lasso
        model = ElasticNet(
            alpha=0.001, l1_ratio=0.5, random_state=config.RANDOM_STATE, max_iter=3000
        )
        model.fit(X_tr_scaled, y_tr)

        oof_predictions[val_idx] = model.predict(X_va_scaled)
        trained_models.append((scaler, model))

        fold_rmse = root_mean_squared_error(y_va, oof_predictions[val_idx])
        print(f"  🔹 Fold {fold + 1} ElasticNet RMSE: {fold_rmse:.5f}")

    global_rmse = root_mean_squared_error(y_train_log, oof_predictions)
    print(f"\n🎉 ElasticNet Out-of-Fold Validation RMSE Score: {global_rmse:.5f}")

    with open(os.path.join(config.BASE_DIR, "metrics_ledger.txt"), "a") as f:
        f.write(
            f"Run: {experiment_name} | ElasticNet Hybrid | Validation RMSE: {global_rmse:.5f}\n"
        )
    return trained_models, oof_predictions


def run_random_forest_training(
    X_train: pd.DataFrame,
    y_train_log: pd.Series,
    experiment_name: str = "random_forest_run",
) -> tuple[list, np.ndarray]:
    """Trains a non-linear Random Forest ensemble. (No scaling required)"""
    print("🌲 Initializing Random Forest ensemble engine...")
    oof_predictions = np.zeros(len(X_train))
    kf = KFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    trained_models = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train_log)):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_va = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]

        # Restrict depth and features slightly to protect against overfitting on small samples
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=15,
            max_features="sqrt",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr)

        oof_predictions[val_idx] = model.predict(X_va)
        trained_models.append(model)

        fold_rmse = root_mean_squared_error(y_va, oof_predictions[val_idx])
        print(f"  🔹 Fold {fold + 1} Random Forest RMSE: {fold_rmse:.5f}")

    global_rmse = root_mean_squared_error(y_train_log, oof_predictions)
    print(f"\n🎉 Random Forest Out-of-Fold Validation RMSE Score: {global_rmse:.5f}")

    with open(os.path.join(config.BASE_DIR, "metrics_ledger.txt"), "a") as f:
        f.write(
            f"Run: {experiment_name} | Random Forest Tree Ensemble | Validation RMSE: {global_rmse:.5f}\n"
        )
    return trained_models, oof_predictions


def run_xgboost_training(
    X_train: pd.DataFrame, y_train_log: pd.Series, experiment_name: str = "xgboost_run"
) -> tuple[list, np.ndarray]:
    """Trains a non-linear XGBoost Regressor across cross-validation folds."""
    print("🚀 Initializing XGBoost gradient boosting engine...")

    oof_predictions = np.zeros(len(X_train))
    kf = KFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    trained_models = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train_log)):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_va = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]

        # Light tuning: low learning rate and shallow trees to protect against small data overfitting
        model = XGBRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )

        # Train with early stopping to prevent over-fitting
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

        oof_predictions[val_idx] = model.predict(X_va)
        trained_models.append(model)

        fold_rmse = root_mean_squared_error(y_va, oof_predictions[val_idx])
        print(f"  🔹 Fold {fold + 1} XGBoost RMSE: {fold_rmse:.5f}")

    global_rmse = root_mean_squared_error(y_train_log, oof_predictions)
    print(f"\n🎉 XGBoost Out-of-Fold Validation RMSE Score: {global_rmse:.5f}")

    with open(os.path.join(config.BASE_DIR, "metrics_ledger.txt"), "a") as f:
        f.write(
            f"Run: {experiment_name} | XGBoost Regressor | Validation RMSE: {global_rmse:.5f}\n"
        )

    print("📝 Appended score cleanly to metrics ledger file.")
    return trained_models, oof_predictions


def generate_submission(
    X_train_reference: pd.DataFrame,
    X_test: pd.DataFrame,
    test_ids: pd.Series,
    trained_models: list,
) -> pd.DataFrame:
    """Forces column alignment and generates predictions using direct index positions."""
    print("🔮 Aligning evaluation features and starting direct inference...")

    # Force test columns to match the training data layout exactly
    X_test_aligned = X_test.copy()
    X_test_aligned = X_test_aligned.reindex(
        columns=X_train_reference.columns, fill_value=0
    )

    # Initialize a flat 1D array for predictions
    test_preds_log = np.zeros(len(X_test_aligned))

    # Average the predictions across all trained fold models
    for model in trained_models:
        test_preds_log += model.predict(X_test_aligned) / len(trained_models)

    # Invert the log transform back to actual dollar amounts
    final_raw_preds = np.expm1(test_preds_log)

    # Build your submission using a clean, safe dictionary structure
    submission = pd.DataFrame({"Id": test_ids.values, "SalePrice": final_raw_preds})

    print(
        f"✓ Direct inference complete. Generated predictions shape: {submission.shape}"
    )
    return submission
