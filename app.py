"""Australian property price estimator (educational demo)."""
import json
from pathlib import Path

import joblib
import streamlit as st

from src.predict import InputError, predict_price, soft_warnings

MODEL_DIR = Path(__file__).parent / "models"

st.set_page_config(page_title="NSW Property Price Estimator", page_icon="🏠")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "price_model.joblib")


@st.cache_data
def load_json(name):
    with open(MODEL_DIR / name) as f:
        return json.load(f)


model = load_model()
lookup = load_json("lookup.json")
metrics = load_json("metrics.json")

st.title("🏠 NSW Property Price Estimator")
st.caption("An educational machine-learning demo. These are estimates, "
           "**not professional valuations**.")

property_type = st.radio("Property type", ["House", "Unit"], horizontal=True)
suburb = st.selectbox("Suburb", sorted(lookup["suburb_postcodes"]), index=None,
                      placeholder="Start typing a suburb...")

postcode = None
if suburb:
    postcodes = lookup["suburb_postcodes"][suburb]
    postcode = postcodes[0] if len(postcodes) == 1 else st.selectbox("Postcode", postcodes)
    if len(postcodes) == 1:
        st.write(f"Postcode: **{postcode}**")

area_sqm, zoning = None, None
if property_type == "House":
    area_sqm = st.number_input("Land area (sqm)", min_value=0.0, value=600.0, step=10.0)
    options = lookup["zoning_options"]
    zoning = st.selectbox("Zoning", options,
                          index=options.index("R2") if "R2" in options else 0,
                          help="Land zoning code. R2 is low-density residential. "
                               "If unsure, leave the default.")
else:
    known = st.checkbox("I know the land / lot area")
    if known:
        area_sqm = st.number_input("Land area (sqm)", min_value=0.0, value=100.0, step=5.0)

if st.button("Estimate price", type="primary"):
    try:
        price = predict_price(model, lookup, suburb, postcode, property_type,
                              area_sqm=area_sqm, zoning=zoning)
    except InputError as e:
        for message in e.messages:
            st.error(message)
    else:
        for w in soft_warnings(lookup, property_type, area_sqm):
            st.warning(w)
        pct = metrics["Median error (%)"] / 100
        low = round(price * (1 - pct), -4)
        high = round(price * (1 + pct), -4)
        st.subheader(f"Estimated price: ${price:,.0f}")
        # the backslash before each $ stops Streamlit treating the text between them as maths
        st.write(f"A typical range is about **\\${low:,.0f} to \\${high:,.0f}**. "
                 f"Half of the model's test predictions were within about "
                 f"{metrics['Median error (%)']:.0f}% of the actual price.")
        st.caption(f"Based on market conditions up to {lookup['latest_month']}.")

st.divider()
st.subheader("How accurate is this?")
col1, col2, col3 = st.columns(3)
col1.metric("Test-set MAE", f"${metrics['MAE ($)']:,.0f}")
col2.metric("Median error", f"{metrics['Median error (%)']:.1f}%")
col3.metric("R²", f"{metrics['R2']:.2f}")
st.caption(f"Scores come from {metrics['test_rows']:,} held-out sales "
           f"({metrics['test_period']}). The model uses location, property type, "
           "land area and sale date only; it has no bedroom, bathroom or condition data. "
           "Expensive properties have larger dollar errors.")
st.caption("Contains NSW Valuer General Property Sales Information, used with permission "
           "for non-commercial educational purposes.")