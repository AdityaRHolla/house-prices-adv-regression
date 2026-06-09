import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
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

    print("📝 Appended score cleanly to metrics ledger file.")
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


def run_production_ensemble(
    X_train: pd.DataFrame, y_train_log: pd.Series
) -> tuple[list, list, float]:
    """Trains independent Ridge and XGBoost pipelines and blends their predictions safely."""
    print("🚀 Initializing production-grade Ensemble Blending loop...")

    kf = KFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)

    ridge_oof = np.zeros(len(X_train))
    xgb_oof = np.zeros(len(X_train))

    ridge_models = []
    xgb_models = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_va = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]

        # 1. Train Ridge Baseline on this fold
        ridge_model = Ridge(alpha=7.5, random_state=config.RANDOM_STATE)
        ridge_model.fit(X_tr, y_tr)
        ridge_oof[val_idx] = ridge_model.predict(X_va)
        ridge_models.append(ridge_model)

        # 2. Train XGBoost Challenger on this fold
        xgb_model = XGBRegressor(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        xgb_oof[val_idx] = xgb_model.predict(X_va)
        xgb_models.append(xgb_model)

        print(f"  🔹 Fold {fold + 1} Pipelines Completed.")

    # Calculate individual baseline scores
    ridge_score = root_mean_squared_error(y_train_log, ridge_oof)
    xgb_score = root_mean_squared_error(y_train_log, xgb_oof)

    # 3. Blend predictions (70% Ridge weight to prioritize linear stability, 30% XGBoost to fix anomalies)
    blended_oof = (0.7 * ridge_oof) + (0.3 * xgb_oof)
    ensemble_score = root_mean_squared_error(y_train_log, blended_oof)

    print("\n📊 --- Cross-Validation Results ---")
    print(f"    ▫️ Isolated Ridge RMSE  : {ridge_score:.5f}")
    print(f"    ▫️ Isolated XGBoost RMSE: {xgb_score:.5f}")
    print(f"    🌟 Blended Ensemble RMSE: {ensemble_score:.5f}")

    with open(os.path.join(config.BASE_DIR, "metrics_ledger.txt"), "a") as f:
        f.write(
            f"Run: Production Ensemble Blend | Ridge 0.7 + XGB 0.3 | Blended Validation RMSE: {ensemble_score:.5f}\n"
        )

    return ridge_models, xgb_models, blended_oof


def generate_ensemble_submission(
    X_train_reference: pd.DataFrame,
    X_test: pd.DataFrame,
    test_ids: pd.Series,
    ridge_models: list,
    xgb_models: list,
) -> pd.DataFrame:
    """Combines predictions from linear and non-linear fold models using an ensemble blend."""
    print("🔮 Aligning test matrices and launching ensemble inference...")

    # Force columns to match training blueprints exactly
    X_test_aligned = X_test.copy()
    X_test_aligned = X_test_aligned.reindex(
        columns=X_train_reference.columns, fill_value=0
    )

    ridge_preds_log = np.zeros(len(X_test_aligned))
    xgb_preds_log = np.zeros(len(X_test_aligned))

    # 1. Collect Ridge predictions across folds
    for model in ridge_models:
        ridge_preds_log += model.predict(X_test_aligned) / len(ridge_models)

    # 2. Collect XGBoost predictions across folds
    for model in xgb_models:
        xgb_preds_log += model.predict(X_test_aligned) / len(xgb_models)

    # 3. Apply the 70/30 blending weights matching our validation script
    final_blended_preds_log = (0.7 * ridge_preds_log) + (0.3 * xgb_preds_log)

    # Invert the log transform back to actual dollar amounts
    final_raw_preds = np.expm1(final_blended_preds_log)

    # Build final Kaggle compliant dataframe using direct index positions
    submission = pd.DataFrame({"Id": test_ids.values, "SalePrice": final_raw_preds})

    print(
        f"✓ Ensemble inference complete. Final output matrix shape: {submission.shape}"
    )
    return submission
