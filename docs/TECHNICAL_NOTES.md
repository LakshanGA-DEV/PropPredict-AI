# Technical notes

## Train with your own CSVs

Place files at `data/india_houses.csv` and `data/us_houses.csv`. Both need a `price` column (the sale price, not price per square foot) and numeric property columns. Columns that are not listed here are ignored.

**India:** `price, area, bedrooms, bathrooms, floor, total_floors, age_years, rera_approved`, plus `dist_metro, dist_bus, dist_railway, dist_highway, dist_it_park, dist_school` in km. Optional: `city, facing, builder`.

**USA:** `price, area, lot_area, bedrooms, bathrooms`, plus `year_built, year_remodeled, school_rating, walk_score, transit_score, bike_score, flood_zone, fire_zone, hoa_fees, commute_time, bsmt_total_sqft, bsmt_finished_sqft, hvac_age`. Optional: `zipcode`.

If a whole distance column (India) or a whole column from the second US group is missing, one fixed default is used for every row. That is convenient for a first run, but the model learns nothing from such a column. Defaults and accepted alternative headings are in `load_india_data()` and `load_us_data()`. Rows with missing required values, or prices outside the accepted range, are skipped and counted in the output.

After changing data or feature code, delete the model files and restart:

```bash
rm -f india_model.joblib us_model.joblib
python -m uvicorn api:app
```

Tuned hyperparameters are reused only for the exact data they were tuned on. The server also warns when a model was trained on synthetic data but a real CSV is now present.

| Environment variable | Effect |
|---|---|
| `PROPPREDICT_QUICK_TRAIN=1` | Small models on 180 rows, for tests and demos |
| `PROPPREDICT_MODEL_DIR` | Where model files are stored (default: project folder) |
| `FORCE_TUNE=1` | Repeat hyperparameter tuning |

Only load `.joblib` files that you made yourself. Loading one can run code.

## Pipeline

1. **Split.** 64% fit, 16% calibration, 20% test. The three parts never overlap.
2. **Features.** `engineer_india_features` and `engineer_us_features` never read the price. The same functions run for training, single requests and CSV uploads.
3. **Category encoding.** City, builder, facing and ZIP become the mean log price of that category in the fit rows. Training rows are encoded out of fold, so a row never sees its own price. Rare categories are pulled towards the overall mean. Spellings are normalised first: `mumbai`, `Mumbai ` and `Bombay` are one city, and `90210`, `90210.0` and `90210-1234` are one ZIP.
4. **Stack.** XGBoost, LightGBM, CatBoost, Random Forest and Ridge predict `log1p(price)`; a Lasso blends them using out-of-fold predictions.
5. **Interval.** See below.
6. **Evaluation.** The test rows are scored for both the stack and a simple price-per-square-foot baseline.

## Prediction intervals

Two gradient-boosting models estimate the 10% and 90% quantiles of log price. Their raw band is not trustworthy on its own, so it is corrected with split conformal prediction:

- The interval for adjustment `t` is `[min(q10 - t, point), max(q90 + t, point)]`, so it always contains the displayed estimate.
- For each calibration row, compute the smallest `t` whose interval contains the true price.
- Use the `ceil((n + 1) × 0.80)`-th smallest of those values.

Working in log space makes the correction a percentage of the price. A fixed rupee or dollar amount would be too wide for cheap homes and too narrow for expensive ones. The result is about 80% **average** coverage if new properties resemble the calibration rows. Coverage within a price band can differ: in the recorded run, the US model covered 75% of the cheapest third, 89% of the middle third and 75% of the most expensive third.

## Explanations

The blender is linear and SHAP values are additive, so the ensemble's SHAP values are the blender-weighted sum of each base model's SHAP values. A test checks that they add up to the actual prediction.

This matters: in the recorded run, the blender gave XGBoost and LightGBM a weight of zero, so explaining XGBoost alone would describe a model that has no influence on the price. Derived features are added to the input they come from (for example, `log_area` counts as `area`).

## API

| Route | Purpose |
|---|---|
| `GET /health` | Status and training source |
| `GET /models` | Held-out metrics, baseline and known categories |
| `GET /template/{india\|usa}` | Example CSV for bulk prediction |
| `POST /predict/india`, `POST /predict/usa` | Estimate, interval, explanation, warnings, negotiation note |
| `POST /predict/bulk?mode=india` (or `usa`) | CSV upload, 1 to 5,000 rows, up to 5 MB |
| `POST /calc/rent-vs-buy` | 30-year net cost comparison |
| `POST /predict/future` | Assumed growth rate by city or state |
| `POST /score/investment` | Scenario score from your own assumptions |

**Negotiation note:** a listing is called overpriced or underpriced only when it is outside the model's interval. Inside it, the model cannot tell.

**Rent versus buy:** buying costs are the upfront cash, loan payments and upkeep, minus equity. Renting costs are the rent paid, minus what the renter's upfront cash would have earned. Breakeven is the first year from which buying stays cheaper until year 30. Income tax effects, selling costs and investing the monthly difference are left out.

## Frontend

The page uses a pre-built stylesheet. After changing classes in `index.html` or `static/app.js`, rebuild it (needs Node.js); CI fails if it is out of date:

```bash
npx tailwindcss@3.4.17 -i static/src/input.css -o static/styles.css --minify
```

With VS Code Live Server, the page calls the API at `http://127.0.0.1:8000`. To use another address, set `window.PROPPREDICT_API_URL` before `static/app.js` loads.

## Browser walkthrough

With the app running in another terminal:

```bash
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python tests/browser_smoke.py
```

This opens the real page in Chromium and goes through predictions for both markets, the calculators, CSV upload and download, comparison and error handling. It also fails if the page contacts any other website. Add `--show-browser` to watch, or `--channel chrome` to use an installed Chrome. Safari and Firefox have not been tested.
