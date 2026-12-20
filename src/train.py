"""Reproduce the evaluation and build the deployment model.

Run from the repository root (after python -m src.clean):
    python -m src.train
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import FEATURES, TARGET, add_features, property_key
from src.model import deploy_regressor, make_model

SPLIT = "2025-08-01"     # train before, test from this date
MODEL_DIR = "models"


def evaluate(model, X, y):
    p = model.predict(X)
    return {"MAE ($)": mean_absolute_error(y, p),
            "RMSE ($)": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p),
            "Median error (%)": float(np.median(np.abs(p - y) / y) * 100)}


def build_lookup(df):
    """Small facts the app needs for its dropdowns and input checks."""
    counts = df["suburb"].value_counts()
    keep = counts[counts >= 10].index
    sub = df[df["suburb"].isin(keep)]
    suburb_postcodes = {s: sorted(g["postcode"].unique().tolist())
                        for s, g in sub.groupby("suburb")}
    zoning_counts = df["zoning"].dropna().value_counts().drop("UNKNOWN", errors="ignore")
    area_bounds = {}
    for t, g in df.groupby("property_type"):
        a = g["area_sqm"].dropna()
        area_bounds[t] = [float(a.quantile(0.01)), float(a.quantile(0.99))]
    last = pd.to_datetime(df["contract_date"]).max()
    return {"suburb_postcodes": suburb_postcodes,
            "zoning_options": sorted(zoning_counts[zoning_counts >= 100].index.tolist()),
            "area_bounds_sqm": area_bounds,
            "latest_month": last.strftime("%Y-%m")}


def main():
    clean = pd.read_csv("data/clean_sales.csv", parse_dates=["contract_date"],
                        dtype={"postcode": str, "property_id": str}, low_memory=False)
    df = add_features(clean)

    train = df[df["contract_date"] < SPLIT]
    test = df[df["contract_date"] >= SPLIT]
    test = test[~property_key(test).isin(set(property_key(train)))]
    print(f"Train: {len(train):,} | Test: {len(test):,}")

    results = {}
    for name, reg in [("Dummy (median)", DummyRegressor(strategy="median")),
                      ("Linear regression", LinearRegression()),
                      ("Random forest (deployed settings)", deploy_regressor())]:
        print("Training:", name)
        m = make_model(reg).fit(train[FEATURES], train[TARGET])
        results[name] = evaluate(m, test[FEATURES], test[TARGET])
    print(pd.DataFrame(results).T.round(3).to_string())

    # Refit on ALL cleaned sales so the app reflects the most recent months
    print("Refitting deployment model on all data...")
    final = make_model(deploy_regressor()).fit(df[FEATURES], df[TARGET])

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(final, f"{MODEL_DIR}/price_model.joblib", compress=3)
    rf = results["Random forest (deployed settings)"]
    metrics = {k: round(float(v), 4) for k, v in rf.items()}
    metrics.update({"train_rows": int(len(train)), "test_rows": int(len(test)),
                    "train_period": "2024-01 to 2025-07", "test_period": "2025-08 to 2025-10",
                    "note": "Scores are from a model trained on the train period only. "
                            "The deployed model is refit on all data."})
    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(f"{MODEL_DIR}/lookup.json", "w") as f:
        json.dump(build_lookup(df), f)
    size = os.path.getsize(f"{MODEL_DIR}/price_model.joblib") / 1e6
    print(f"Saved model ({size:.1f} MB), metrics.json and lookup.json to {MODEL_DIR}/")


if __name__ == "__main__":
    main()