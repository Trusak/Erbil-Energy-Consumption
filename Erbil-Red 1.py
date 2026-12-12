import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
!pip install catboost
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

# --------------------
# Config
# --------------------
DATA_PATH = "/content/Erbil-Red 1.xlsx"
RANDOM_STATE = 42
sns.set_style("whitegrid")
np.random.seed(RANDOM_STATE)

WEATHER_COLS = [
    "AirTC_mean","AirTC_min","AirTC_max","RH_mean","RH_min","RH_max",
    "BP_mbar_mean","BP_mbar_min","BP_mbar_max","WS_ms_Avg_mean",
    "WS_ms_Avg_min","WS_ms_Avg_max","ws_gust_Max_mean","ws_gust_Max_min",
    "ws_gust_Max_max","WindDir_mean","SlrkW_Avg_mean","SlrkW_Avg_max", "SlrMJ_Tot_sum"
]


def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2  = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}

def evaluate_append(results, name, y_true, y_pred):
    m = metrics(y_true, y_pred)
    results.append({"Model": name, "R2": m["R2"], "MAE": m["MAE"], "RMSE": m["RMSE"]})
    return results

# Load & Aggregate
--
def load_and_aggregate(path):
    df = pd.read_excel(path, parse_dates=["date"])
    df = df.rename(columns={"date": "timestamp", "PlantNumber": "House ID"})
    df = df.dropna(subset=["House ID"]).copy()
    df["House ID"] = df["House ID"].astype(int).astype("category")
    df["Date"] = df["timestamp"].dt.date

    # Aggregation dictionary
    agg_dict = {"kwh": "sum"}
    for c in WEATHER_COLS:
        if c in df.columns:
            agg_dict[c] = "mean"

    daily = df.groupby(["House ID","Date"], observed=True).agg(agg_dict).reset_index()
    daily["Date"] = pd.to_datetime(daily["Date"])
    daily["Month"] = daily["Date"].dt.month
    daily["DayOfWeek"] = daily["Date"].dt.dayofweek

    # Weekend = Friday & Saturday
    daily["is_weekend"] = ((daily["DayOfWeek"] >= 4) & (daily["DayOfWeek"] <= 5)).astype(int)

    return daily

# Feature Engineering (past values only: no leakage)
def make_features(daily):
    daily = daily.sort_values(["House ID","Date"]).reset_index(drop=True)
    grp = daily.groupby("House ID", observed=True)["kwh"]

    # Lag & rolling features (each household separately, past days only)
    daily["lag_1"] = grp.shift(1)                      # yesterday
    daily["lag_7"] = grp.shift(7)                      # same weekday last week
    daily["diff_1"] = daily["lag_1"] - grp.shift(2)    # yesterday - day before yesterday
    daily["roll7_mean"] = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())  # mean of last 7 days

    # Derived weather features
    daily["temp_range"] = daily["AirTC_max"] - daily["AirTC_min"]
    daily["RH_range"] = daily["RH_max"] - daily["RH_min"]

    # One-hot encoding
    daily = pd.get_dummies(daily, columns=["Month","DayOfWeek"], drop_first=True)
    daily = daily.dropna().reset_index(drop=True)
    return daily

# Main
if __name__ == "__main__":
    daily = load_and_aggregate(DATA_PATH)
    feats = make_features(daily)

    target = "kwh"
    exclude = ["House ID", "timestamp", "Date"]
    feature_cols = [c for c in feats.columns if c not in exclude + [target]]
    print(f"Number of input features: {len(feature_cols)}")
    print(f"Number of households: {feats['House ID'].nunique()}, number of daily records: {len(feats)}")

    X = feats[feature_cols].astype(float).values
    y = feats[target].values
    dates = feats["Date"].values

    # Train/test split 
    split_frac = 0.8
    split_idx = int(len(X) * split_frac)

    # Scaling (fitted on training data only)
    scaler = MinMaxScaler()
    X_train_unscaled = X[:split_idx]
    X_test_unscaled  = X[split_idx:]
    scaler.fit(X_train_unscaled)
    X_scaled = scaler.transform(X)
    joblib.dump(scaler, "models/global_scaler.pkl") if os.path.isdir("models") else joblib.dump(scaler, "global_scaler.pkl")

    # Tree Models
    X_train = X_scaled[:split_idx]
    X_test  = X_scaled[split_idx:]
    y_train = y[:split_idx]
    y_test  = y[split_idx:]

    tree_models = {
        "DecisionTree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(random_state=RANDOM_STATE, n_estimators=200, learning_rate=0.05, max_depth=5),
        "LightGBM": LGBMRegressor(random_state=RANDOM_STATE),
        "CatBoost": CatBoostRegressor(verbose=0, random_state=RANDOM_STATE)
    }

    preds = {}
    results = []

    for name, model in tree_models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        preds[name] = {"y_pred": y_pred, "indices": np.arange(split_idx, len(X))}
        results = evaluate_append(results, name, y_test, y_pred)

    # Plot
    plt.figure(figsize=(14,6))
    plt.plot(y_test[:200], label="Actual", color="black", linewidth=2)
    for name, info in preds.items():
        plt.plot(info["y_pred"][:200], label=name, alpha=0.8)
    plt.xlabel("Day", fontsize=13, fontweight="bold")
    plt.ylabel("Electricity consumption (kWh)", fontsize=13, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig("actual_vs_predicted_erbil_red1.png", dpi=300)
    plt.show()

    #  Results Table
    results_df = pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)
    print("\n=== Model comparison ===")
    print(results_df)
    results_df.to_csv("models/global_model_comparison.csv", index=False) if os.path.isdir("models") else results_df.to_csv("global_model_comparison.csv", index=False)
