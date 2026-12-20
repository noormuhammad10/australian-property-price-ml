"""Build the cleaned residential sales dataset from the raw PSI .DAT files.

Run from the repository root:   python -m src.clean
"""
from pathlib import Path
import pandas as pd

from src.load_psi import load_psi, clean_types

START_DATE = "2024-01-01"
END_DATE = "2025-10-31"       # later months are incomplete (sales not yet registered)
PRICE_MIN = 150_000
PRICE_MAX = 10_000_000


def build_clean_dataset(data_dir):
    """Return (clean_df, log_df). log_df shows rows remaining after each step."""
    raw, _ = load_psi(data_dir)
    d = clean_types(raw)
    d = d.replace(r"^\s*$", pd.NA, regex=True)   # blank text -> missing

    log = []

    def step(name, frame):
        log.append((name, len(frame)))
        return frame

    d = step("All sales loaded", d)
    d = step("Has property id and contract date",
             d[d["property_id"].notna() & d["contract_date"].notna()])

    # Same sale is often re-reported in later weekly files: keep one copy
    d = d.sort_values("sale_code", na_position="first")
    d = step("Repeated reports of same sale removed",
             d.drop_duplicates(subset=["property_id", "contract_date", "price"], keep="first"))

    d = step("Residential only", d[d["primary_purpose"] == "RESIDENCE"])
    d = step(f"Contract date {START_DATE} to {END_DATE}",
             d[(d["contract_date"] >= START_DATE) & (d["contract_date"] <= END_DATE)])

    share = pd.to_numeric(d["percent_interest"], errors="coerce")
    d = step("Whole-property sales (no part shares)", d[~share.between(1, 99)])
    d = step(f"Price ${PRICE_MIN:,} to ${PRICE_MAX:,}",
             d[d["price"].between(PRICE_MIN, PRICE_MAX)])
    d = step("Has suburb and postcode", d.dropna(subset=["suburb", "postcode"]))

    clean = d.copy()
    clean["property_type"] = clean["is_strata"].map({True: "Unit", False: "House"})
    clean = clean.sort_values("contract_date").reset_index(drop=True)
    return clean, pd.DataFrame(log, columns=["step", "rows"])


if __name__ == "__main__":
    clean, log = build_clean_dataset("data")
    print(log.to_string(index=False))
    out = Path("data") / "clean_sales.csv"
    clean.to_csv(out, index=False)
    print(f"\nSaved {len(clean):,} rows to {out}")