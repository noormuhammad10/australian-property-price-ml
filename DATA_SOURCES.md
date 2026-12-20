# Data sources

## Dataset
- Name: NSW Valuer General – Bulk Property Sales Information (PSI)
- Source: Valuer General NSW / NSW Government
- Link: https://www.nsw.gov.au/housing-and-construction/land-values-nsw/how-to-find-property-sales-information
- Downloaded on: 9 December 2026
- Files used: yearly bulk sales files for 2024 and 2025
- Licence: CC BY-NC-ND 4.0 (non-commercial use only)
- Geographic coverage: New South Wales (3,941 suburbs, 615 postcodes in the raw data)
- Date range: contract dates from 1 January 2024 to 31 October 2025 (after cleaning)
- Rows: 454,518 sales loaded (24 fields each); 299,626 residential sales after cleaning

## Permitted use
The licence allows non-commercial use only. On 10 November 2026 the NSW
Valuer General privacy and data team confirmed by email that using the data
in this portfolio project is fine, as long as it is not commercialised. This
project is educational, is not sold, and charges no one for access. The raw
data is NOT redistributed in this repository. It is excluded by .gitignore.
On 10 December 2026 the Value NSW privacy and data team also confirmed by
email that hosting a free public demo that uses a model trained on this data,
and showing summary charts on GitHub, is fine, provided the data itself is not
published. This repository therefore contains no raw or derived sales data, only
code, summary charts and the trained model used by the demo.

## Cleaning applied
- Removed sales with no property ID or contract date
- Removed repeated reports of the same sale (same property, contract date and price)
- Kept residential sales only
- Kept contract dates from 1 January 2024 to 31 October 2025
- Removed part-share sales (percent interest between 1 and 99)
- Kept prices between $150,000 and $10,000,000
- Removed sales with no suburb or postcode

## Limitations
- No bedroom or bathroom fields, so the model uses location, land area, property type and sale date.
- Units have no zoning data and about 62% have no land area.
- Property type is inferred: sales with a strata lot number are treated as units, all others as houses.
- Sale codes (about 10% of residential sales) are not explained in the official data elements fact sheet, so those sales were kept and the limitation is noted.
- Nov–Dec 2025 sales were excluded because recent sales had not yet been registered.
- The $10M price cap removes some genuine high-end sales.
- Predictions are educational estimates, not professional valuations.