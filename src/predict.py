"""Input validation and price prediction, kept separate from the Streamlit page
so it can be tested with pytest."""
import math

import pandas as pd

from src.features import FEATURES, add_features

VALID_TYPES = ("House", "Unit")
HARD_AREA_LIMITS_SQM = (10, 100_000)    # anything outside this is rejected


class InputError(ValueError):
    """Raised with a list of messages when the inputs are not valid."""

    def __init__(self, messages):
        self.messages = list(messages)
        super().__init__("; ".join(self.messages))


def _is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def validate_inputs(lookup, suburb, postcode, property_type, area_sqm, zoning):
    """Return a list of error messages (empty list means the inputs are valid)."""
    errors = []

    if property_type not in VALID_TYPES:
        errors.append("Property type must be House or Unit.")

    suburbs = lookup["suburb_postcodes"]
    if _is_missing(suburb) or suburb not in suburbs:
        errors.append("Please choose a suburb from the list.")
    elif postcode not in suburbs[suburb]:
        errors.append("That postcode does not match the chosen suburb.")

    if _is_missing(area_sqm):
        if property_type == "House":
            errors.append("Land area is required for a house.")
    elif isinstance(area_sqm, bool) or not isinstance(area_sqm, (int, float)):
        errors.append("Land area must be a number.")
    elif not math.isfinite(area_sqm) or area_sqm <= 0:
        errors.append("Land area must be a positive number.")
    elif not HARD_AREA_LIMITS_SQM[0] <= area_sqm <= HARD_AREA_LIMITS_SQM[1]:
        errors.append(f"Land area must be between {HARD_AREA_LIMITS_SQM[0]} and "
                      f"{HARD_AREA_LIMITS_SQM[1]:,} sqm.")

    if property_type == "House" and not _is_missing(zoning) \
            and zoning not in lookup["zoning_options"]:
        errors.append("Please choose a zoning from the list.")

    return errors


def soft_warnings(lookup, property_type, area_sqm):
    """Warnings for unusual but allowed inputs (the estimate is less reliable)."""
    warnings = []
    bounds = lookup["area_bounds_sqm"].get(property_type)
    if bounds and not _is_missing(area_sqm) and isinstance(area_sqm, (int, float)):
        low, high = bounds
        if area_sqm < low or area_sqm > high:
            warnings.append(f"A land area of {area_sqm:,.0f} sqm is unusual for a "
                            f"{property_type.lower()}, so this estimate is less reliable.")
    return warnings


def build_input_frame(lookup, suburb, postcode, property_type, area_sqm, zoning):
    """One-row DataFrame in the format the model expects, dated to the most recent month."""
    if property_type == "Unit":
        zoning = None                       # units have no zoning in the data
    row = {"suburb": suburb, "postcode": postcode, "property_type": property_type,
           "zoning": zoning, "area_sqm": None if _is_missing(area_sqm) else float(area_sqm),
           "contract_date": f"{lookup['latest_month']}-15"}
    frame = pd.DataFrame([row])
    frame["area_sqm"] = frame["area_sqm"].astype("float64")
    return add_features(frame)[FEATURES]


def predict_price(model, lookup, suburb, postcode, property_type, area_sqm=None, zoning=None):
    """Validate, predict, and return the estimate in dollars rounded to $10,000."""
    errors = validate_inputs(lookup, suburb, postcode, property_type, area_sqm, zoning)
    if errors:
        raise InputError(errors)
    X = build_input_frame(lookup, suburb, postcode, property_type, area_sqm, zoning)
    return int(round(float(model.predict(X)[0]), -4))