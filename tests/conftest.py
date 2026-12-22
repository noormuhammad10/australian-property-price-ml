import json
from pathlib import Path

import joblib
import pytest

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


@pytest.fixture
def small_lookup():
    """A tiny made-up lookup so validation tests do not depend on real data."""
    return {
        "suburb_postcodes": {"TESTVILLE": ["2000"], "TWINTOWN": ["2010", "2011"]},
        "zoning_options": ["R2", "R3"],
        "area_bounds_sqm": {"House": [200.0, 2000.0], "Unit": [50.0, 250.0]},
        "latest_month": "2025-10",
    }


@pytest.fixture(scope="session")
def real_lookup():
    path = MODEL_DIR / "lookup.json"
    if not path.exists():
        pytest.skip("models/lookup.json not found - run python -m src.train first")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def real_model():
    path = MODEL_DIR / "price_model.joblib"
    if not path.exists():
        pytest.skip("models/price_model.joblib not found - run python -m src.train first")
    return joblib.load(path)


@pytest.fixture(scope="session")
def real_suburb(real_lookup):
    """A real suburb and one of its postcodes, taken from the lookup file."""
    suburb = sorted(real_lookup["suburb_postcodes"])[0]
    return suburb, real_lookup["suburb_postcodes"][suburb][0]