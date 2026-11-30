# PropPredict AI

[![PropPredict CI](https://github.com/LakshanGA-DEV/PropPredict-AI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LakshanGA-DEV/PropPredict-AI/actions/workflows/ci.yml) [![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An experimental house-price estimation application for India and the United States. I built it to explore what happens when a machine learning model is turned into a usable application rather than left in a notebook.

The project combines a FastAPI service, region-specific feature engineering, stacked regression models and an interactive web interface. A major part of the work was learning how to avoid data leakage, evaluate on unseen examples and communicate uncertainty instead of presenting a prediction as a guaranteed price.

## What it does

- Estimates property prices for India and the US using region-specific inputs.
- Returns an approximate prediction interval alongside the estimate.
- Explains contributions from the XGBoost base learner using SHAP.
- Supports CSV batch prediction and property comparison.
- Provides clearly labeled illustrative rent-versus-buy and growth scenarios.

**Scope:** this is a learning prototype. Default training data is synthetic, so test results do not establish real-market accuracy. It is not an appraisal or a production valuation service.

## Demo

<!-- DEMO_MEDIA_START -->
The [visual evidence folder](docs/media/) contains the capture instructions and, after the browser workflow succeeds, screenshots and a short demonstration recording from the actual application using synthetic data. No UI mockup is represented as a live screenshot.
<!-- DEMO_MEDIA_END -->

## Architecture

```mermaid
flowchart LR
    U["Web dashboard / CSV input"] --> A["FastAPI + Pydantic validation"]
    A --> F["Region-specific features"]
    F --> E["Training-time category maps"]
    E --> M["Stacked regression"]
    E --> Q["Quantile models"]
    M --> C["Calibrated estimate and interval"]
    Q --> C
    M --> S["XGBoost base-learner SHAP"]
    C --> U
    S --> U
    T["Synthetic or supplied training CSVs"] --> P["Fit / calibration / test splits"]
    P --> M
    P --> Q
    P --> C
```

## Technology

| Layer | Tools |
|---|---|
| API | Python, FastAPI, Pydantic, Uvicorn |
| ML | scikit-learn, XGBoost, LightGBM, CatBoost, Optuna |
| Data | NumPy, Pandas |
| Explainability | SHAP |
| Frontend | HTML, JavaScript, Tailwind CSS, Chart.js |
| Testing | unittest, Playwright, GitHub Actions |

## Run locally

Python 3.11–3.13 is recommended. Clone the repository, create an environment and install the dependencies.

```bash
git clone https://github.com/LakshanGA-DEV/PropPredict-AI.git
cd PropPredict-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
PROPPREDICT_QUICK_TRAIN=1 python -m uvicorn api:app
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the dashboard, or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the API. Quick training is intended only for demonstrations. For full training, stop the server, remove the locally generated quick-mode model files if appropriate, then run `python -m uvicorn api:app`. Training starts when model files are missing. Do not load model files from untrusted sources.

The browser interface uses CDN-hosted Tailwind and Chart.js, so internet access may be required for full visual rendering.

## Repository structure

```text
api.py                    FastAPI endpoints and input validation
feature_engineering.py    Feature transformations and encoding
model_india.py            India training pipeline
model_usa.py              US training pipeline
index.html                Interactive dashboard
tests/                    Regression and browser tests
docs/                     Architecture, demo and technical notes
.github/workflows/        Continuous integration
```

## Verification and limitations

The regression suite checks target leakage, training-only encoding, consistent inference, calibration and data consistency. [Recorded test results](TEST_RESULTS.md) describe previous runs; [GitHub Actions](https://github.com/LakshanGA-DEV/PropPredict-AI/actions) shows the status of current automated checks. See [technical notes](docs/TECHNICAL_NOTES.md) for training data requirements, API endpoints, and detailed limitations.

The interval targets approximately 80% marginal coverage under suitable calibration assumptions; it is not a guarantee for an individual property. SHAP explains the XGBoost component, not the entire stacked ensemble. Synthetic demonstrations are not evidence of real-world predictive performance.

I used AI-assisted development during this project. The emphasis is on understanding, reproducing and improving the engineering decisions, not treating generated code or evaluation metrics as automatically correct.

## License

Original project code is available under the [MIT License](LICENSE). Third-party dependencies retain their own licenses.
