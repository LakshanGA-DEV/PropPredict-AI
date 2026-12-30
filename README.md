# PropPredict AI

[![PropPredict CI](https://github.com/LakshanGA-DEV/PropPredict-AI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LakshanGA-DEV/PropPredict-AI/actions/workflows/ci.yml) [![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An experimental house-price estimation application for India and the United States. I built it to explore what happens when a machine learning model is turned into a usable application rather than left in a notebook.

The project combines a FastAPI service, region-specific feature engineering, stacked regression models and an interactive web interface. A major part of the work was learning how to avoid data leakage, evaluate on unseen examples and communicate uncertainty instead of presenting a prediction as a guaranteed price.

> **Scope:** this is a learning prototype. The default training data is synthetic, so the results below say nothing about real-market accuracy. It is not an appraisal.

**[See it in action](#demo)**: screenshots and a short recording.

## Landing page

Open `/static/landing.html` in the running app. Everything on it moves and can be tried out.

![PropPredict AI landing page](docs/media/landing-page.webp)

<details>
<summary>On a phone</summary>

<img src="docs/media/landing-page-phone.webp" alt="PropPredict AI landing page on a phone" width="300">

</details>

## What it does

- Estimates property prices for India and the US from region-specific inputs.
- Returns a calibrated interval (about 80% coverage target) with every estimate.
- Explains the full stacked ensemble with SHAP, as a percentage effect for each input.
- Warns when an input is outside what the model was trained on, such as an unknown city.
- Supports CSV batch prediction, with downloadable example files, and property comparison.
- Provides clearly labelled illustrative rent-versus-buy, growth and investment scenarios.

## Demo

![PropPredict dashboard](docs/media/dashboard.png)

![Synthetic prediction result](docs/media/prediction.png)

[Watch the browser demonstration](docs/media/demo.webm). The images and video use synthetic demonstration data, not actual property valuations.

## Architecture

```mermaid
flowchart LR
    T["Synthetic or supplied CSV"] --> P["Fit / calibration / test split"]
    P -->|fit rows| M["Stack: XGBoost, LightGBM, CatBoost, Random Forest, Ridge"]
    P -->|fit rows| Q["10% and 90% quantile models"]
    P -->|calibration rows| C["Conformal adjustment"]
    P -->|test rows| R["Held-out metrics vs baseline"]
    U["Dashboard or CSV upload"] --> A["FastAPI + Pydantic validation"]
    A --> F["Shared features and category encoding"]
    F --> M
    F --> Q
    M --> O["Estimate, interval, SHAP, warnings"]
    Q --> C --> O
    O --> U
```

## Results on synthetic data

Full training run, 5,000 synthetic rows per market: 3,200 to fit, 800 to calibrate, 1,000 held out.

| Held-out measure | India | USA |
|---|---:|---:|
| MAPE, stacked model | 10.5% | 14.8% |
| MAPE, baseline (area × median price per sq ft of the location) | 13.4% | 17.3% |
| R², stacked model | 0.941 | 0.894 |
| R², baseline | 0.911 | 0.858 |
| Interval coverage (target 80%) | 82.4% | 79.7% |
| Median interval width, as a share of the estimate | 44% | 52% |

How to read these numbers:

- The synthetic prices contain random noise that no model can predict. That noise alone gives a MAPE of about 10.4% for India and 14.5% for the US, so the models are close to the best possible score **on this generator**. Real housing data is far harder.
- The simple baseline is close behind. On real data, the ensemble has to earn its complexity against it, so training always prints both.
- Only the inputs that the generator uses (area, location, age, and bedrooms for India) can matter here. Small effects for the others are expected.

## Run locally

Python 3.11 to 3.13.

```bash
git clone https://github.com/LakshanGA-DEV/PropPredict-AI.git
cd PropPredict-AI
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m uvicorn api:app
```

To install the exact versions the tests pass with on Python 3.12, use `python -m pip install -r requirements-lock.txt` (or `requirements-dev-lock.txt` for the test tools too).

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the dashboard or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the API. The first start trains both models, then saves them for later starts. For a quick look with small models, use `PROPPREDICT_QUICK_TRAIN=1 python -m uvicorn api:app` instead (macOS and Linux).

Everything the page needs is in the repository, so the dashboard works without internet access.

**Updating from an older version?** Delete `india_model.joblib` and `us_model.joblib` once, then restart. The model format has changed.

### Use your own data

Put `india_houses.csv` and/or `us_houses.csv` in `data/`, delete the matching `.joblib` file and restart. Required columns are listed in the [technical notes](docs/TECHNICAL_NOTES.md#train-with-your-own-csvs).

## Technology

| Layer | Tools |
|---|---|
| API | Python, FastAPI, Pydantic, Uvicorn |
| ML | scikit-learn, XGBoost, LightGBM, CatBoost, Optuna |
| Data | NumPy, Pandas |
| Explainability | SHAP |
| Frontend | HTML, JavaScript, Tailwind CSS, Chart.js |
| Testing | unittest, Playwright, Ruff, GitHub Actions |

## Repository structure

```text
api.py                    FastAPI endpoints, validation and warnings
training.py               Shared training, calibration and evaluation pipeline
model_india.py            India market definition
model_usa.py              US market definition
feature_engineering.py    Features, category encoding, intervals, data loading
explain.py                SHAP explanations for the whole ensemble
index.html, static/       Dashboard, styles, fonts and chart libraries
tests/                    Unit, API and browser tests
scripts/                  Demo screenshot capture
docs/                     Technical notes and demo media
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
ruff check .
python -m unittest discover -s tests -v
```

The suite trains small models in a temporary folder and calls the real API. It checks target leakage, training-only encoding, interval coverage, that SHAP contributions add up to the prediction, CSV handling, and the calculators against hand-worked values. The browser walkthrough is described in the [technical notes](docs/TECHNICAL_NOTES.md#browser-walkthrough). GitHub Actions runs all of it on every change.

## Limitations

- No real housing dataset is included, and accuracy on real markets has not been measured.
- The 80% interval is an average over similar properties. It is not a guarantee for one home, and it does not hold for places or sizes unlike the training data.
- SHAP shows what moved the model's estimate, not what causes prices.
- Rent-versus-buy, growth and investment figures come from assumptions you can edit, not from a trained forecast.
- There is no login or rate limiting. Run it locally; add both before putting it on the public internet.

## License

Original project code is available under the [MIT License](LICENSE). Bundled Chart.js, its annotation plugin and the Inter and Space Grotesk fonts keep their own licenses, stored next to the files.
