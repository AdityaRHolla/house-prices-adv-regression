# import os
import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_error
# from src import config


def run_comprehensive_evaluation(
    train_df: pd.DataFrame, y_true_log: pd.Series, oof_predictions_log: np.ndarray
) -> pd.DataFrame:
    """Executes production-grade residual analysis to profile systematic errors."""
    print("\n🔍 Launching comprehensive model validation and residual analysis...")

    # Calculate global validation statistics
    global_rmse = root_mean_squared_error(y_true_log, oof_predictions_log)
    global_mae = mean_absolute_error(y_true_log, oof_predictions_log)
    global_r2 = r2_score(y_true_log, oof_predictions_log)

    print("📊 --- Global Out-of-Fold Performance Metrics ---")
    print(f"    ▫️ Validation RMSE (Log Space): {global_rmse:.5f}")
    print(f"    ▫️ Validation MAE (Log Space) : {global_mae:.5f}")
    print(f"    ▫️ Variance Explained (R² Score): {global_r2:.5f}")

    # Build a dedicated, clean residual analysis dataframe
    eval_df = train_df.copy()
    eval_df["true_log_price"] = y_true_log.values
    eval_df["pred_log_price"] = oof_predictions_log

    # Invert back to raw currency values safely
    eval_df["true_price"] = np.expm1(y_true_log.values)
    eval_df["pred_price"] = np.expm1(oof_predictions_log)

    # Calculate directional and absolute residuals
    eval_df["log_residual"] = eval_df["true_log_price"] - eval_df["pred_log_price"]
    eval_df["absolute_currency_error"] = np.abs(
        eval_df["true_price"] - eval_df["pred_price"]
    )
    eval_df["absolute_log_error"] = np.abs(eval_df["log_residual"])

    print("\n🚨 --- Top 5 Worst Overpredictions (Model estimated way too high) ---")
    worst_over = eval_df.sort_values(by="log_residual", ascending=True).head(5)
    print(
        worst_over[
            ["Neighborhood", "GrLivArea", "true_price", "pred_price", "log_residual"]
        ]
    )

    print("\n🚨 --- Top 5 Worst Underpredictions (Model estimated way too low) ---")
    worst_under = eval_df.sort_values(by="log_residual", ascending=False).head(5)
    print(
        worst_under[
            ["Neighborhood", "GrLivArea", "true_price", "pred_price", "log_residual"]
        ]
    )

    # Segment error profile across continuous price brackets
    print("\n💰 --- Average Log Error across Property Value Segments ---")
    eval_df["price_bracket"] = pd.qcut(
        eval_df["true_price"], q=4, labels=["Low", "Medium", "High", "Luxury"]
    )
    bracket_analysis = eval_df.groupby("price_bracket", observed=True)[
        "absolute_log_error"
    ].mean()
    print(bracket_analysis)

    return eval_df
