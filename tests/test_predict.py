import numpy as np
import pytest

from src.predict import (InputError, build_input_frame, predict_price,
                         soft_warnings, validate_inputs)
from src.features import FEATURES


# ---------- input validation (uses a tiny made-up lookup) ----------

def test_valid_house_has_no_errors(small_lookup):
    assert validate_inputs(small_lookup, "TESTVILLE", "2000", "House", 600.0, "R2") == []


def test_unit_without_area_is_allowed(small_lookup):
    assert validate_inputs(small_lookup, "TESTVILLE", "2000", "Unit", None, None) == []


def test_house_without_area_is_rejected(small_lookup):
    errors = validate_inputs(small_lookup, "TESTVILLE", "2000", "House", None, "R2")
    assert any("required" in e for e in errors)


def test_unknown_suburb_is_rejected(small_lookup):
    errors = validate_inputs(small_lookup, "NOWHERE", "2000", "House", 600.0, "R2")
    assert any("suburb" in e.lower() for e in errors)


def test_missing_suburb_is_rejected(small_lookup):
    assert validate_inputs(small_lookup, None, None, "House", 600.0, "R2")


def test_postcode_must_match_suburb(small_lookup):
    errors = validate_inputs(small_lookup, "TESTVILLE", "2010", "House", 600.0, "R2")
    assert any("postcode" in e.lower() for e in errors)


def test_invalid_property_type_is_rejected(small_lookup):
    assert validate_inputs(small_lookup, "TESTVILLE", "2000", "Castle", 600.0, "R2")


@pytest.mark.parametrize("bad_area", [0, -5, float("nan"), float("inf"), "big", True, 5, 1e9])
def test_impossible_areas_are_rejected_for_houses(small_lookup, bad_area):
    assert validate_inputs(small_lookup, "TESTVILLE", "2000", "House", bad_area, "R2")


def test_unusual_but_possible_area_gives_warning_not_error(small_lookup):
    assert validate_inputs(small_lookup, "TESTVILLE", "2000", "House", 50_000.0, "R2") == []
    assert soft_warnings(small_lookup, "House", 50_000.0)


def test_typical_area_gives_no_warning(small_lookup):
    assert soft_warnings(small_lookup, "House", 600.0) == []


# ---------- model inputs and predictions (use the real saved model) ----------

def test_input_frame_has_exactly_the_model_features(real_lookup, real_suburb):
    suburb, postcode = real_suburb
    frame = build_input_frame(real_lookup, suburb, postcode, "House", 600.0, "R2")
    assert list(frame.columns) == FEATURES
    assert len(frame) == 1


def test_house_prediction_is_a_plausible_rounded_dollar_amount(real_model, real_lookup, real_suburb):
    suburb, postcode = real_suburb
    price = predict_price(real_model, real_lookup, suburb, postcode, "House", 600.0, "R2")
    assert isinstance(price, int)
    assert price % 10_000 == 0
    assert 100_000 <= price <= 20_000_000


def test_unit_prediction_works_without_area(real_model, real_lookup, real_suburb):
    suburb, postcode = real_suburb
    price = predict_price(real_model, real_lookup, suburb, postcode, "Unit")
    assert price > 0


def test_model_handles_a_suburb_it_has_never_seen(real_model, real_lookup):
    frame = build_input_frame(real_lookup, "NEVER SEEN BEFORE", "2999", "House", 600.0, "R2")
    assert np.isfinite(real_model.predict(frame)[0])


def test_invalid_input_raises_input_error_with_messages(real_model, real_lookup):
    with pytest.raises(InputError) as info:
        predict_price(real_model, real_lookup, "NOT A SUBURB", "0000", "House", -1.0, "R2")
    assert len(info.value.messages) >= 2