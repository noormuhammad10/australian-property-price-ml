"""Feature engineering shared by training and the Streamlit app."""
import numpy as np
import pandas as pd

TARGET = "price"
CAT_ENCODED = ["suburb", "postcode", "suburb_type"]     # many categories -> target encoding
CAT_ONEHOT = ["property_type", "zoning", "sale_month"]
NUMERIC = ["log_area", "sale_month_index"]
FEATURES = CAT_ENCODED + CAT_ONEHOT + NUMERIC

FIRST_YEAR = 2024   # sale_month_index 0 = January 2024


def add_features(df):
    """Add model features to a DataFrame with the cleaned sales columns
    (suburb, postcode, property_type, zoning, area_sqm, contract_date)."""
    out = df.copy()
    dates = pd.to_datetime(out["contract_date"])
    out["sale_month_index"] = (dates.dt.year - FIRST_YEAR) * 12 + dates.dt.month - 1
    out["sale_month"] = dates.dt.month.astype(str)            # 1-12 as a category
    out["zoning"] = out["zoning"].fillna("UNKNOWN")           # units have no zoning
    out["log_area"] = np.log1p(out["area_sqm"])               # missing stays missing
    out["suburb_type"] = out["suburb"] + "_" + out["property_type"]
    return out


def property_key(df):
    """One identifier per individual property: id + strata lot + unit number."""
    return (df["property_id"] + "|" + df["strata_lot_number"].astype("string").fillna("")
            + "|" + df["unit_number"].astype("string").fillna(""))