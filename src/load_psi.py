"""Load NSW Valuer General PSI bulk sales (.DAT files) into one DataFrame.

Only 'B' records (the sales) are kept. Fields are ';'-separated.
"""
from pathlib import Path
import pandas as pd

COLUMNS = [
    "record_type", "district_code", "property_id", "sale_counter",
    "download_datetime", "property_name", "unit_number", "house_number",
    "street_name", "suburb", "postcode", "area", "area_type",
    "contract_date", "settlement_date", "price", "zoning",
    "nature_of_property", "primary_purpose", "strata_lot_number",
    "component_code", "sale_code", "percent_interest", "dealing_number",
]


def load_psi(data_dir):
    rows = []
    files = sorted(Path(data_dir).rglob("*.DAT"))
    for f in files:
        with open(f, encoding="latin-1") as fh:
            for line in fh:
                if line.startswith("B;"):
                    parts = line.rstrip("\r\n").split(";")
                    parts = (parts + [""] * 24)[:24]  # pad/trim to 24 fields
                    parts.append(f.name)
                    rows.append(parts)
    df = pd.DataFrame(rows, columns=COLUMNS + ["source_file"])
    return df, len(files)


def clean_types(df):
    df = df.copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["contract_date"] = pd.to_datetime(df["contract_date"], format="%Y%m%d", errors="coerce")
    df["settlement_date"] = pd.to_datetime(df["settlement_date"], format="%Y%m%d", errors="coerce")
    # area_type: H = hectares, M = square metres
    df["area_sqm"] = df["area"].where(df["area_type"] != "H", df["area"] * 10_000)
    df["is_strata"] = df["strata_lot_number"].str.strip() != ""
    return df