# Australian Property Price Predictor

An educational machine-learning project that estimates NSW residential sale prices from location, property type and land area, with a deployed Streamlit demo.

**Live demo:** https://australian-property-price-ml.streamlit.app/

![App screenshot](docs/app_screenshot.png)

> **Disclaimer:** these are educational estimates, **not professional valuations**.

## The problem
Given a suburb, property type (house or unit) and land area, estimate what a residential property would sell for. The model is trained on about 300,000 real NSW sales from 2024 to October 2025.

## Data
- **Source:** NSW Valuer General, [Bulk Property Sales Information](https://www.nsw.gov.au/housing-and-construction/land-values-nsw/how-to-find-property-sales-information) (licence CC BY-NC-ND 4.0, non-commercial use).
- **Permission:** the Value NSW privacy and data team confirmed by email that this non-commercial portfolio project, including a free public demo using a trained model and summary charts on GitHub, is fine, provided the raw data is not published.
- **The raw data is not in this repository.** It is excluded by `.gitignore`.
- 454,518 sales loaded, 299,626 residential sales after cleaning. Full details, cleaning steps and limitations are in [DATA_SOURCES.md](DATA_SOURCES.md).

*Contains NSW Valuer General Property Sales Information, used with permission for non-commercial educational purposes.*

## What the data shows
| | |
|---|---|
| ![Price distribution](figures/01_price_distribution.png) | ![Sales per month](figures/02_sales_per_month.png) |
| Prices are right-skewed; units sell for less than houses | Sales volume is steady except around holidays; the last two months of 2025 are incomplete, so they were excluded |

Exploration notebook: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

## Approach
1. **Cleaning** (`src/clean.py`): removed repeated reports of the same sale, kept residential sales only, removed part-share sales and extreme prices ($150k to $10M), kept contract dates from Jan 2024 to Oct 2025.
2. **Features** (`src/features.py`): suburb, postcode, suburb + property type, property type (house or unit, inferred from strata lot), zoning, log land area, month of sale and a month index.
3. **Leakage-safe pipeline** (`src/model.py`): scikit-learn `Pipeline` and `ColumnTransformer`. Suburbs are target-encoded inside cross-validation folds, missing land areas are imputed from training data only, and price is modelled on a log scale.
4. **Time-based split:** trained on Jan 2024 to Jul 2025 and tested on Aug to Oct 2025, because a real prediction is always for a future sale. Test sales of properties already seen in training (about 3%) were removed to avoid duplicate-property contamination.
5. **Model selection:** compared a dummy baseline, linear regression and a random forest with time-ordered cross-validation. Adding a suburb + property type feature cut the random forest's cross-validated MAE from about $330k to about $294k. Forest settings were tuned with cross-validation, then sized down (60 trees, minimum leaf size 20) so the deployed model is about 20 MB with only about 1 to 2% accuracy cost.
6. The deployed model is refit on all cleaned data so it reflects the most recent months. The scores below come from the train-only model.

Modelling notebook: [notebooks/02_modelling.ipynb](notebooks/02_modelling.ipynb).

## Results (held-out test set: Aug to Oct 2025, 43,244 sales)
| Model | MAE | RMSE | R² | Median error |
|---|---|---|---|---|
| Dummy (median price) | $579k | $1,016k | -0.12 | 35.3% |
| Linear regression | $310k | $583k | 0.63 | 17.3% |
| **Random forest (deployed)** | **$280k** | **$544k** | **0.68** | **15.3%** |

In plain terms, half of the model's predictions are within about 15% of the actual sale price, and it explains about 68% of the variation in prices. Dollar errors are larger for expensive properties.

## Limitations
- **No bedroom, bathroom or condition data** in the source, which limits accuracy.
- Units usually have no land area or zoning in the data, so unit estimates rely mostly on suburb and sales timing.
- Property type is inferred from the strata lot number, so some townhouses and duplexes may be misclassified.
- The `sale_code` field is undocumented in the official fact sheet. Those sales (about 10%) were kept.
- Estimates reflect the market up to October 2025 and do not update automatically.
- About 0.2% of test sales were in suburbs unseen in training, and these fall back to the overall average.
- The app's "unusual area" warning uses NSW-wide ranges, so it rarely triggers in urban suburbs.

## Run it yourself
Requires Python 3.13.

```bash
git clone https://github.com/noormuhammad10/australian-property-price-ml.git
cd australian-property-price-ml
python -m venv .venv
.venv\Scripts\activate          # Windows (on Mac/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

**Run the app** (uses the model already in `models/`):
```bash
streamlit run app.py
```

**Run the tests** (29 pytest tests covering features, input validation and predictions):
```bash
pytest
```

**Rebuild the model from the raw data:** download the 2024 and 2025 yearly files from the NSW link above, extract all zip files so the `.DAT` files are under `data/`, then:
```bash
python -m src.clean      # builds data/clean_sales.csv
python -m src.train      # evaluates the models and saves models/
```

## Project structure
```
app.py            Streamlit app
src/              cleaning, features, model, training, prediction and validation
tests/            pytest tests
notebooks/        exploration and modelling notebooks
models/           trained model, metrics and lookup file
figures/          charts from the exploration notebook
DATA_SOURCES.md   data source, licence, permission, cleaning and limitations
```

## Possible improvements
- Suburb-specific input checks and warnings
- Quantile or interval models for proper prediction ranges
- More years of data, with a retraining schedule
- Features such as distance to the CBD or transport, built from open data

## Licence
Code is released under the MIT licence. The sales data is not included and remains subject to its own licence and terms (see DATA_SOURCES.md).

*Built by Noor Muhammad Khan, UNSW Software Engineering.*