import numpy as np
import pandas as pd

from src.features import FEATURES, add_features, property_key


def _row(**overrides):
    row = {"suburb": "TESTVILLE", "postcode": "2000", "property_type": "House",
           "zoning": "R2", "area_sqm": 600.0, "contract_date": "2024-01-15"}
    row.update(overrides)
    return pd.DataFrame([row])


def test_month_index_starts_at_zero_in_january_2024():
    assert add_features(_row())["sale_month_index"].iloc[0] == 0


def test_month_index_for_october_2025_is_21():
    out = add_features(_row(contract_date="2025-10-15"))
    assert out["sale_month_index"].iloc[0] == 21
    assert out["sale_month"].iloc[0] == "10"


def test_missing_zoning_becomes_unknown():
    assert add_features(_row(zoning=None))["zoning"].iloc[0] == "UNKNOWN"


def test_log_area_is_computed_and_missing_stays_missing():
    out = add_features(pd.concat([_row(area_sqm=100.0), _row(area_sqm=np.nan)]))
    assert np.isclose(out["log_area"].iloc[0], np.log1p(100.0))
    assert np.isnan(out["log_area"].iloc[1])


def test_suburb_type_feature_combines_suburb_and_type():
    assert add_features(_row(property_type="Unit"))["suburb_type"].iloc[0] == "TESTVILLE_Unit"


def test_all_model_features_are_produced():
    out = add_features(_row())
    assert all(col in out.columns for col in FEATURES)


def test_property_key_separates_units_in_the_same_building():
    df = pd.DataFrame({"property_id": ["1", "1"], "strata_lot_number": ["5", "6"],
                       "unit_number": ["5", "6"]})
    keys = property_key(df)
    assert keys.iloc[0] != keys.iloc[1]