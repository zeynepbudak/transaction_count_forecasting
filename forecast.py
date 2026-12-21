"""
Daily Transaction Volume Forecasting with LightGBM
=================================================

Forecasts the daily number of transactions of each iyzico merchant for the
next three months (92 days).

Validation design
    train        2018-01-01 - 2020-06-30   model fitting
    early stop   2020-07-01 - 2020-09-30   choose the number of boosting rounds
    test         2020-10-01 - 2020-12-31   final evaluation (SMAPE)

All lag, rolling and exponentially weighted features are shifted by at least
92 days, so that every feature is known at the time of the forecast.

Usage:
    python forecast.py --data data/iyzico_data.csv
    python forecast.py --data data/iyzico_data.csv --eda
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 170)

TARGET = "Total_Transaction"
HORIZON = 92  # days between the forecast date and the last forecast day
EARLY_STOP_START = "2020-07-01"
TEST_START = "2020-10-01"

LAGS = [92, 120, 150, 180, 270, 364, 365, 366, 540, 728, 730]
ROLLING_WINDOWS = [30, 90, 180, 365]
EWM_ALPHAS = [0.95, 0.9, 0.7, 0.5]
EWM_LAGS = [92, 180, 365]

# Days with unusual shopping behaviour (2020 included, because it is in the test period)
BLACK_FRIDAY = ["2018-11-23", "2018-11-24", "2019-11-29", "2019-11-30", "2020-11-27", "2020-11-28"]
SUMMER_SOLSTICE = [f"{year}-06-{day}" for year in (2018, 2019, 2020) for day in (19, 20, 21, 22)]

LGB_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "num_leaves": 10,
    "learning_rate": 0.02,
    "feature_fraction": 0.8,
    "max_depth": 5,
    "seed": 42,
    "verbose": -1,
}


# -----------------------------------------------------------------------------
# 1. Data and exploration
# -----------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[col for col in df.columns if col.startswith("Unnamed")])
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    return df.sort_values(["merchant_id", "transaction_date"]).reset_index(drop=True)


def explore(df, output):
    """Print a short summary and save the daily transactions of each merchant."""
    print(f"Period: {df['transaction_date'].min():%Y-%m-%d} - {df['transaction_date'].max():%Y-%m-%d}")
    summary = df.groupby("merchant_id").agg(
        days=("transaction_date", "count"),
        total_transactions=(TARGET, "sum"),
        total_paid=("Total_Paid", "sum"),
    )
    print(summary, "\n")

    merchants = df["merchant_id"].unique()
    fig, axes = plt.subplots(len(merchants), 1, figsize=(14, 2.2 * len(merchants)), sharex=True)
    for ax, merchant in zip(np.atleast_1d(axes), merchants):
        data = df[df["merchant_id"] == merchant]
        ax.plot(data["transaction_date"], data[TARGET], linewidth=0.6)
        ax.set_title(f"Merchant {merchant}", fontsize=10)
    fig.tight_layout()
    fig.savefig(output / "daily_transactions.png", dpi=110)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 2. Features
# -----------------------------------------------------------------------------
def add_date_features(df):
    date = df["transaction_date"].dt
    df["month"] = date.month
    df["day_of_month"] = date.day
    df["day_of_year"] = date.dayofyear
    df["week_of_year"] = date.isocalendar().week.astype(int)
    df["day_of_week"] = date.dayofweek
    df["is_weekend"] = (date.dayofweek >= 5).astype(int)   # Saturday and Sunday
    df["is_month_start"] = date.is_month_start.astype(int)
    df["is_month_end"] = date.is_month_end.astype(int)
    df["quarter"] = date.quarter
    df["is_black_friday"] = df["transaction_date"].isin(pd.to_datetime(BLACK_FRIDAY)).astype(int)
    df["is_summer_solstice"] = df["transaction_date"].isin(pd.to_datetime(SUMMER_SOLSTICE)).astype(int)
    return df


def add_history_features(df):
    """Lag, rolling mean and EWM features, all shifted by at least HORIZON days."""
    series = df.groupby("merchant_id")[TARGET]
    for lag in LAGS:
        df[f"lag_{lag}"] = series.shift(lag)
    for window in ROLLING_WINDOWS:
        df[f"roll_mean_{window}"] = series.transform(lambda x: x.shift(HORIZON).rolling(window, min_periods=10).mean())
    for alpha in EWM_ALPHAS:
        for lag in EWM_LAGS:
            name = f"ewm_{str(alpha).replace('.', '')}_lag_{lag}"
            df[name] = series.transform(lambda x: x.shift(lag).ewm(alpha=alpha).mean())
    return df


def build_features(df):
    df = add_history_features(add_date_features(df.copy()))
    df = pd.get_dummies(df, columns=["merchant_id", "day_of_week", "month"], dtype=int)
    df["log_target"] = np.log1p(df[TARGET])
    return df


# -----------------------------------------------------------------------------
# 3. Evaluation
# -----------------------------------------------------------------------------
def smape(actual, forecast):
    """Symmetric mean absolute percentage error, in percent (0 = perfect)."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    keep = ~((actual == 0) & (forecast == 0))
    actual, forecast = actual[keep], forecast[keep]
    return 200 * np.mean(np.abs(forecast - actual) / (np.abs(actual) + np.abs(forecast)))


def seasonal_naive(test):
    """Baseline: the value of the same weekday one year (364 days) earlier."""
    return test["lag_364"].values


def main():
    parser = argparse.ArgumentParser(description="Daily transaction forecasting with LightGBM")
    parser.add_argument("--data", default="data/iyzico_data.csv", help="Path to the input CSV")
    parser.add_argument("--output", default="output", help="Folder for results and figures")
    parser.add_argument("--eda", action="store_true", help="Print the exploratory analysis")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True)

    raw = load_data(args.data)
    if args.eda:
        explore(raw, output)

    data = build_features(raw)
    features = [c for c in data.columns if c not in ["transaction_date", TARGET, "Total_Paid", "log_target"]]

    train = data[data["transaction_date"] < EARLY_STOP_START]
    early = data[(data["transaction_date"] >= EARLY_STOP_START) & (data["transaction_date"] < TEST_START)]
    test = data[data["transaction_date"] >= TEST_START]
    print(f"Train: {len(train)} rows | early stopping: {len(early)} rows | test: {len(test)} rows")

    # Step 1: choose the number of boosting rounds on the early-stopping period
    model = lgb.train(
        LGB_PARAMS,
        lgb.Dataset(train[features], train["log_target"]),
        num_boost_round=3000,
        valid_sets=[lgb.Dataset(early[features], early["log_target"])],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    rounds = model.best_iteration
    print(f"Best number of boosting rounds: {rounds}")

    # Step 2: refit on all data before the test period and forecast the test period
    train_all = pd.concat([train, early])
    model = lgb.train(LGB_PARAMS, lgb.Dataset(train_all[features], train_all["log_target"]), num_boost_round=rounds)
    forecast = np.expm1(model.predict(test[features]))

    results = pd.DataFrame({
        "Model": ["LightGBM", "Seasonal naive (same weekday last year)"],
        "Test SMAPE": [smape(test[TARGET], forecast), smape(test[TARGET], seasonal_naive(test))],
    }).round(2)
    print("\nTest period (2020-10-01 - 2020-12-31):")
    print(results.to_string(index=False))
    results.to_csv(output / "test_results.csv", index=False)

    importance = pd.Series(model.feature_importance("gain"), index=features)
    importance = (100 * importance / importance.sum()).nlargest(20).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    importance.plot.barh(ax=ax)
    ax.set_xlabel("Share of total gain (%)")
    ax.set_title("Feature importance")
    fig.tight_layout()
    fig.savefig(output / "feature_importance.png", dpi=120)
    plt.close(fig)
    print(f"\nFeature importance saved to {output / 'feature_importance.png'}")


if __name__ == "__main__":
    main()
