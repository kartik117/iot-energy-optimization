"""
05_train_forecasting_models.py
------------------------------
Trains and evaluates multiple forecasting models on the feature dataset.

Models:
  1. Persistence baseline (predict t+1 = t)
  2. Linear Regression
  3. Random Forest Regressor
  4. Gradient Boosting Regressor
  5. ARIMA (univariate time-series)

Usage:
    python src/05_train_forecasting_models.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).parent.parent / "models"
SCREENSHOTS = Path(__file__).parent.parent / "screenshots"
FEATURES_CSV = PROCESSED_DIR / "telemetry_features.csv"
TARGET = "total_power_kw"
TEST_RATIO = 0.2
# -----------------------------------------------------------------------------

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 200


def load_and_split(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"], index_col="timestamp")
    df = df.sort_index()

    device_cols = ["heater_kw", "fridge_kw", "lights_kw", "table_lamps_kw",
                   "water_heater_kw", "tv_kw", "laptops_kw", "pc_kw", "ps5_kw",
                   "chargers_kw", "microwave_kw", "air_fryer_kw",
                   "washer_kw", "dryer_kw"]
    df = df.drop(columns=[c for c in device_cols if c in df.columns])

    split_idx = int(len(df) * (1 - TEST_RATIO))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    print(f"Train: {len(X_train)} rows | {X_train.index.min()} --> {X_train.index.max()}")
    print(f"Test:  {len(X_test)} rows | {X_test.index.min()} --> {X_test.index.max()}")
    print(f"Features: {len(X_train.columns)}")

    return X_train, X_test, y_train, y_test


def evaluate(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    mask = y_true_arr > 0.05
    mape = (np.abs((y_true_arr[mask] - y_pred_arr[mask]) / y_true_arr[mask])).mean() * 100 \
        if mask.sum() > 0 else np.nan
    r2 = r2_score(y_true, y_pred)
    return {"Model": name, "MAE (kW)": mae, "RMSE (kW)": rmse,
            "MAPE (%)": mape, "R2": r2}


def run_persistence(y_test):
    y_pred = y_test.shift(1).bfill()
    return y_pred


def run_linear_regression(X_train, y_train, X_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    with open(MODELS_DIR / "linear_regression.pkl", "wb") as f:
        pickle.dump({"model": model, "scaler": scaler,
                     "features": list(X_train.columns)}, f)
    return y_pred


def run_random_forest(X_train, y_train, X_test):
    model = RandomForestRegressor(n_estimators=100, max_depth=15,
                                   random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    with open(MODELS_DIR / "random_forest.pkl", "wb") as f:
        pickle.dump({"model": model, "features": list(X_train.columns)}, f)
    return y_pred, model


def run_gradient_boosting(X_train, y_train, X_test):
    model = GradientBoostingRegressor(n_estimators=150, max_depth=5,
                                       learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    with open(MODELS_DIR / "gradient_boosting.pkl", "wb") as f:
        pickle.dump({"model": model, "features": list(X_train.columns)}, f)
    return y_pred


def run_arima(y_train, y_test):
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        print("  WARNING: statsmodels not installed. Skipping ARIMA.")
        print("  Install with: pip install statsmodels")
        return None

    print("  Fitting ARIMA(2,1,2)...")
    y_train_sampled = y_train.iloc[-min(1500, len(y_train)):]

    model = ARIMA(y_train_sampled, order=(2, 1, 2))
    fitted = model.fit()

    forecast = fitted.forecast(steps=len(y_test))
    forecast.index = y_test.index

    with open(MODELS_DIR / "arima.pkl", "wb") as f:
        pickle.dump(fitted, f)
    return forecast


def plot_predictions(y_test, predictions_dict, fname):
    fig, ax = plt.subplots(figsize=(14, 6))
    window = 500 if len(y_test) > 500 else len(y_test)
    idx = y_test.index[:window]

    ax.plot(idx, y_test.iloc[:window].values, label="Actual",
            color="black", linewidth=1.8, alpha=0.9)

    colors = ["#E63946", "#2E86AB", "#F4A261", "#06A77D", "#9D4EDD"]
    for (name, pred), color in zip(predictions_dict.items(), colors):
        if pred is None:
            continue
        ax.plot(idx, np.asarray(pred)[:window], label=name,
                color=color, linewidth=1.2, alpha=0.75)

    ax.set_title("Model Predictions vs Actual (First 500 Test Points)",
                 fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Total Power (kW)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS / fname, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_feature_importance(rf_model, feature_names, fname):
    importances = pd.Series(rf_model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    importances.plot(kind="barh", ax=ax, color="#2E86AB")
    ax.set_title("Top 15 Features - Random Forest Importance", fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS / fname, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_metrics_table(metrics_df, fname):
    fig, ax = plt.subplots(figsize=(9, 2 + 0.4 * len(metrics_df)))
    ax.axis("off")
    cell_text = metrics_df.round(4).values
    table = ax.table(cellText=cell_text, colLabels=metrics_df.columns,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.6)
    for i in range(len(metrics_df.columns)):
        table[(0, i)].set_facecolor("#2E86AB")
        table[(0, i)].set_text_props(color="white", fontweight="bold")
    ax.set_title("Forecasting Model Comparison", fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(SCREENSHOTS / fname, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    SCREENSHOTS.mkdir(exist_ok=True)

    print("=" * 60)
    print("FORECASTING MODEL TRAINING")
    print("=" * 60)
    X_train, X_test, y_train, y_test = load_and_split(FEATURES_CSV)
    predictions = {}

    print("\n[1/5] Persistence baseline...")
    predictions["Persistence"] = run_persistence(y_test)

    print("[2/5] Linear Regression...")
    predictions["Linear Regression"] = run_linear_regression(X_train, y_train, X_test)

    print("[3/5] Random Forest...")
    predictions["Random Forest"], rf_model = run_random_forest(X_train, y_train, X_test)

    print("[4/5] Gradient Boosting...")
    predictions["Gradient Boosting"] = run_gradient_boosting(X_train, y_train, X_test)

    print("[5/5] ARIMA...")
    predictions["ARIMA"] = run_arima(y_train, y_test)

    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)
    results = []
    for name, pred in predictions.items():
        if pred is None:
            continue
        results.append(evaluate(y_test, pred, name))
    metrics_df = pd.DataFrame(results)
    print(metrics_df.to_string(index=False))

    metrics_df.to_csv(PROCESSED_DIR / "model_metrics.csv", index=False)
    print(f"\nSaved metrics to: {PROCESSED_DIR / 'model_metrics.csv'}")

    print("\nGenerating plots...")
    plot_predictions(y_test, predictions, "fig_model_predictions.png")
    plot_feature_importance(rf_model, X_train.columns, "fig_feature_importance.png")
    plot_metrics_table(metrics_df, "fig_metrics_table.png")

    print("\n" + "=" * 60)
    print("DONE. Models saved to:", MODELS_DIR)
    print("Plots saved to:", SCREENSHOTS)
    print("=" * 60)


if __name__ == "__main__":
    main()