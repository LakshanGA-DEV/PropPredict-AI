"""PropPredict FastAPI service. All predictions use training-time preprocessing."""
import csv
import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from explain import EnsembleExplainer, group_contributions
from feature_engineering import apply_encoding_map, category_key, price_interval
from model_india import INDIA
from model_usa import USA
from training import BASE_DIR as DATA_ROOT
from training import SCHEMA_VERSION, is_quick, model_dir, predict_log, to_matrix, train

BASE_DIR = Path(__file__).resolve().parent
MAX_CSV_BYTES = 5_000_000
MAX_CSV_ROWS = 5000
EXPLANATION_SCOPE = 'full stacked ensemble, log-price scale'
Mode = Literal['india', 'usa']
MARKETS = {'india': INDIA, 'usa': USA}
CURRENCY = {'india': 'INR', 'usa': 'USD'}

logger = logging.getLogger('uvicorn.error')
BUNDLES = {}
EXPLAINERS = {}


def _load_bundle(market):
    path = model_dir() / f'{market.key}_model.joblib'
    if not path.exists():
        logger.info('%s missing; training the %s model...', path.name, market.label)
        return train(market)
    bundle = joblib.load(path)  # Only load model files you trust.
    if bundle.get('schema_version') != SCHEMA_VERSION:
        raise RuntimeError(f'{path} was made by an older version of this project. '
                           'Delete it and restart to retrain.')
    if bundle['quick'] and not is_quick():
        logger.warning('%s is a small quick-training model. Delete it and restart for full training.',
                       path.name)
    if bundle['source'] != 'real CSV' and (DATA_ROOT / 'data' / market.csv_name).exists():
        logger.warning('%s was trained on synthetic data but data/%s now exists. '
                       'Delete the model file and restart to train on it.', path.name, market.csv_name)
    return bundle


def _build_explainer(mode, bundle):
    try:
        return EnsembleExplainer(bundle['model'], bundle['features'])
    except Exception:
        # Predictions still work; the response then says explanations are unavailable.
        logger.exception('SHAP explanations unavailable for %s', mode)
        return None


@asynccontextmanager
async def lifespan(_app):
    for mode, market in MARKETS.items():
        BUNDLES[mode] = _load_bundle(market)
        EXPLAINERS[mode] = _build_explainer(mode, BUNDLES[mode])
    yield
    BUNDLES.clear()
    EXPLAINERS.clear()


app = FastAPI(title='PropPredict AI API', version='3.0', lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=['null'],  # index.html opened directly from disk
    allow_origin_regex=r'http://(localhost|127\.0\.0\.1)(:\d+)?',
    allow_methods=['GET', 'POST'],
    allow_headers=['Content-Type'],
)

@app.exception_handler(RequestValidationError)
def invalid_request(_request, exc):
    # The default handler echoes the input, which crashes on infinity (not valid JSON).
    return JSONResponse(status_code=422, content={'detail': [
        {'type': e['type'], 'loc': list(e['loc']), 'msg': e['msg']} for e in exc.errors()]})


app.mount('/static', StaticFiles(directory=BASE_DIR / 'static'), name='static')


class StrictNumbers(BaseModel):
    """Reject NaN and infinity instead of silently predicting from a median."""
    model_config = ConfigDict(allow_inf_nan=False)


Distance = Annotated[float, Field(ge=0, le=500)]
Flag = Annotated[int, Field(ge=0, le=1)]
Score = Annotated[int, Field(ge=0, le=100)]


class IndiaHouseRequest(StrictNumbers):
    area: float = Field(gt=0, le=1_000_000)
    bedrooms: int = Field(ge=0, le=50)
    bathrooms: int = Field(ge=0, le=50)
    floor: int = Field(ge=0, le=300)
    total_floors: int = Field(ge=1, le=300)
    dist_metro: Distance
    dist_bus: Distance
    dist_railway: Distance
    dist_highway: Distance
    dist_it_park: Distance
    dist_school: Distance
    age_years: int = Field(ge=0, le=300)
    rera_approved: Flag
    listing_price: float = Field(default=0, ge=0)
    city: str = Field(default='Unknown', min_length=1, max_length=100)
    facing: str = Field(default='East', max_length=30)
    builder: str = Field(default='Unknown', max_length=100)

    @model_validator(mode='after')
    def floor_not_above_building(self):
        if self.floor > self.total_floors:
            raise ValueError('Property floor cannot exceed total floors')
        return self


class USHouseRequest(StrictNumbers):
    area: float = Field(gt=0, le=1_000_000)
    lot_area: float = Field(ge=0)
    bedrooms: int = Field(ge=0, le=50)
    bathrooms: float = Field(ge=0, le=50, multiple_of=0.5)  # half baths are common in the US
    year_built: int = Field(ge=1700, le=2100)
    year_remodeled: int = Field(ge=1700, le=2100)
    school_rating: int = Field(ge=1, le=10)
    walk_score: Score
    transit_score: Score
    bike_score: Score
    flood_zone: Flag
    fire_zone: Flag
    hoa_fees: float = Field(ge=0)
    commute_time: float = Field(ge=0)
    bsmt_total_sqft: float = Field(ge=0)
    bsmt_finished_sqft: float = Field(ge=0)
    hvac_age: int = Field(ge=0, le=100)
    listing_price: float = Field(default=0, ge=0)
    zipcode: int = Field(default=90210, ge=501, le=99950)

    @model_validator(mode='after')
    def valid_building(self):
        if self.year_remodeled < self.year_built:
            raise ValueError('Remodel year cannot precede build year')
        if self.bsmt_finished_sqft > self.bsmt_total_sqft:
            raise ValueError('Finished basement exceeds total basement area')
        return self


SCHEMAS = {'india': IndiaHouseRequest, 'usa': USHouseRequest}
EXAMPLES = {
    'india': {'area': 1200, 'bedrooms': 2, 'bathrooms': 2, 'floor': 5, 'total_floors': 15,
              'dist_metro': 2.5, 'dist_bus': 2, 'dist_railway': 5, 'dist_highway': 3,
              'dist_it_park': 5, 'dist_school': 1.5, 'age_years': 5, 'rera_approved': 1,
              'listing_price': '', 'city': 'Bengaluru', 'facing': 'East', 'builder': 'Unknown'},
    'usa': {'area': 1800, 'lot_area': 6000, 'bedrooms': 3, 'bathrooms': 2.5, 'year_built': 1995,
            'year_remodeled': 2000, 'school_rating': 7, 'walk_score': 65, 'transit_score': 50,
            'bike_score': 50, 'flood_zone': 0, 'fire_zone': 0, 'hoa_fees': 150,
            'commute_time': 30, 'bsmt_total_sqft': 800, 'bsmt_finished_sqft': 600,
            'hvac_age': 5, 'listing_price': '', 'zipcode': 90210},
}


class InvestmentScoreRequest(StrictNumbers):
    predicted_price: float = Field(gt=0)
    locality_cagr: float = Field(ge=0, le=0.30)
    rental_yield: float = Field(ge=0, le=0.20)
    infrastructure_score: float = Field(ge=0, le=1)
    price_vs_fair_value: float = Field(ge=-1)


class RentVsBuyRequest(StrictNumbers):
    property_price: float = Field(gt=0)
    monthly_rent: float = Field(ge=0)
    down_payment_pct: float = Field(ge=0, le=1)
    loan_interest_rate: float = Field(ge=0, le=1)
    loan_tenure_years: int = Field(ge=1, le=50)
    annual_price_growth: float = Field(gt=-1, le=1)
    annual_rent_growth: float = Field(gt=-1, le=1)
    currency: Literal['INR', 'USD']
    # Illustrative defaults; every one can be changed by the caller.
    annual_upkeep_pct: float = Field(default=0.015, ge=0, le=0.2)
    purchase_cost_pct: float = Field(default=0.05, ge=0, le=0.3)
    investment_return: float = Field(default=0.06, gt=-1, le=1)


class FuturePriceRequest(StrictNumbers):
    current_price: float = Field(gt=0)
    city_or_state: str = Field(min_length=1, max_length=100)
    years: int = Field(default=5, ge=1, le=50)


def _model_matrix(mode, rows):
    bundle = BUNDLES[mode]
    engineered = MARKETS[mode].engineer(pd.DataFrame(rows))
    return to_matrix(apply_encoding_map(engineered, bundle['encoding_map']),
                     bundle['features'], bundle['feature_medians'])


def _predict_matrix(mode, X):
    bundle = BUNDLES[mode]
    point, q10, q90 = predict_log(bundle, X)
    low, high = price_interval(point, q10, q90, bundle['interval_adjustment'])
    return np.maximum(0, np.expm1(point)), low, high


def _input_warnings(mode, row):
    """Say when a request is outside what the model has seen in training."""
    bundle = BUNDLES[mode]
    notes = []
    for column, mapping in bundle['encoding_map'].items():
        value = row.get(column)
        if category_key(column, value) not in mapping:
            notes.append(f"{column} '{value}' was not in the training data, "
                         'so an overall average is used for it')
    for column, (low, high) in bundle['feature_ranges'].items():
        value = row.get(column)
        if value is not None and not low <= value <= high:
            notes.append(f'{column} {value:g} is outside the trained range ({low:g} to {high:g})')
    return notes


def _explain(mode, X):
    explainer = EXPLAINERS.get(mode)
    if explainer is None:
        return [], 'unavailable'
    try:
        impacts = explainer.values(X)[0]
    except Exception:
        logger.exception('SHAP explanation failed for %s', mode)
        return [], 'unavailable'
    return [{'feature': name, 'impact': value, 'impact_pct': round(float(np.expm1(value)) * 100, 1)}
            for name, value in group_contributions(X.columns, impacts)[:10]], EXPLANATION_SCOPE


def _negotiation(listing, price, low, high):
    """Only call a listing over or underpriced when it is outside the model's own interval."""
    if listing <= 0 or price <= 0:
        return None
    result = {'diff_pct': round((listing - price) / price * 100, 1)}
    if listing > high:
        return {**result, 'status': 'Overpriced',
                'suggested_offer': round(min(listing, price * 1.03)),
                'advice': 'Above the model interval; compare local listings before negotiating.'}
    if listing < low:
        return {**result, 'status': 'Underpriced', 'suggested_offer': round(listing * .98),
                'advice': 'Below the model interval; verify condition and comparable sales.'}
    return {**result, 'status': 'Within Model Range', 'suggested_offer': round(listing * .97),
            'advice': 'Inside the model interval, so the model cannot call this over or '
                      'underpriced; verify with local comparable properties.'}


def _predict_one(mode, data):
    row = data.model_dump()
    try:
        X = _model_matrix(mode, [row])
        predictions, lows, highs = _predict_matrix(mode, X)
    except Exception as exc:
        logger.exception('Prediction failed for %s', mode)
        raise HTTPException(500, detail='Prediction failed; check server logs') from exc
    estimate, low, high = float(predictions[0]), float(lows[0]), float(highs[0])
    shap_values, scope = _explain(mode, X)
    return {
        'prediction': round(estimate, 2), 'range_low': round(low, 2), 'range_high': round(high, 2),
        'currency': CURRENCY[mode],
        'shap_values': shap_values, 'explanation_scope': scope,
        'data_source': BUNDLES[mode]['source'],
        'warnings': _input_warnings(mode, row),
        'negotiation': _negotiation(data.listing_price, estimate, low, high),
    }


# Endpoints are plain functions on purpose: FastAPI runs them in worker threads,
# so model inference does not block other requests.

@app.get('/', include_in_schema=False)
def serve_index():
    return FileResponse(BASE_DIR / 'index.html')


@app.get('/health')
def health():
    return {'status': 'ok', 'models': {k: v['source'] for k, v in BUNDLES.items()}}


@app.get('/models')
def model_info():
    """Training source, held-out metrics and known categories for each model."""
    return {mode: {key: bundle[key] for key in
                   ('source', 'quick', 'metrics', 'interval_target_coverage', 'known_labels')}
            for mode, bundle in BUNDLES.items()}


@app.get('/template/{mode}')
def csv_template(mode: Mode):
    """Example CSV with every column that bulk prediction accepts."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(EXAMPLES[mode]), lineterminator='\n')
    writer.writeheader()
    writer.writerow(EXAMPLES[mode])
    return Response(out.getvalue(), media_type='text/csv', headers={
        'Content-Disposition': f'attachment; filename="proppredict_{mode}_template.csv"'})


@app.post('/predict/india')
def predict_india(data: IndiaHouseRequest):
    return _predict_one('india', data)


@app.post('/predict/usa')
def predict_usa(data: USHouseRequest):
    return _predict_one('usa', data)


@app.post('/score/investment')
def calculate_investment_score(data: InvestmentScoreRequest):
    # These values are explicit user-supplied assumptions, NOT model-derived inputs.
    # Growth, yield and discounts are scored relative to illustrative caps.
    score = (min(data.locality_cagr / .15, 1) * 30 +
             min(data.rental_yield / .10, 1) * 25 +
             data.infrastructure_score * 25 +
             min(max(-data.price_vs_fair_value, 0) / .25, 1) * 20)
    score = round(min(100, max(0, score)), 1)
    verdict, color = (('Excellent', 'green') if score >= 80 else
                      ('Good', 'cyan') if score >= 60 else
                      ('Average', 'amber') if score >= 40 else ('Poor', 'red'))
    return {'investment_score': score, 'verdict': verdict, 'color': color,
            'disclaimer': 'Illustrative scenario score using user-entered assumptions; '
                          'not an investment recommendation.'}


@app.post('/calc/rent-vs-buy')
def rent_vs_buy(data: RentVsBuyRequest):
    """Net cost of owning against renting, assuming the home is valued each year.

    Buying:  upfront cash + loan payments + upkeep - equity.
    Renting: rent paid - growth on the upfront cash the renter kept invested.
    """
    upfront = data.property_price * (data.down_payment_pct + data.purchase_cost_pct)
    principal = data.property_price * (1 - data.down_payment_pct)
    monthly_rate = data.loan_interest_rate / 12
    periods = data.loan_tenure_years * 12
    growth_factor = (1 + monthly_rate) ** periods
    emi = (principal * monthly_rate * growth_factor / (growth_factor - 1)
           if monthly_rate > 0 else principal / periods)
    rent_total = upkeep_total = 0.0
    breakeven = None
    yearly = []
    for year in range(1, 31):
        elapsed = min(12 * year, periods)
        value = data.property_price * (1 + data.annual_price_growth) ** year
        rent_total += data.monthly_rent * 12 * (1 + data.annual_rent_growth) ** (year - 1)
        upkeep_total += (data.annual_upkeep_pct * data.property_price
                         * (1 + data.annual_price_growth) ** (year - 1))
        if monthly_rate == 0:
            balance = max(0, principal - emi * elapsed)
        else:
            acc = (1 + monthly_rate) ** elapsed
            balance = max(0, principal * acc - emi * (acc - 1) / monthly_rate)
        buy_net = upfront + emi * elapsed + upkeep_total - (value - balance)
        rent_net = rent_total - upfront * ((1 + data.investment_return) ** year - 1)
        yearly.append({'year': year, 'buy_net_cost': round(buy_net, 2),
                       'rent_net_cost': round(rent_net, 2), 'rent_cumulative': round(rent_total, 2)})
        # Breakeven = buying becomes cheaper AND stays cheaper to the end.
        if buy_net >= rent_net:
            breakeven = None
        elif breakeven is None:
            breakeven = year
    verdict = (f'Buying has the lower modeled net cost from year {breakeven} onwards.'
               if breakeven is not None else
               'Renting has the lower modeled net cost at year 30.')
    return {'monthly_emi': round(emi, 2), 'breakeven_year': breakeven,
            'verdict': verdict, 'yearly_data': yearly,
            'disclaimer': 'Illustrative only: income tax effects, selling costs and investing the '
                          'monthly difference are excluded.'}


ASSUMED_GROWTH = {'mumbai': .09, 'bengaluru': .11, 'delhi': .08, 'pune': .10, 'hyderabad': .12,
                  'chennai': .09, 'kolkata': .07, 'california': .06, 'new york': .05,
                  'texas': .07, 'florida': .08, 'washington': .06}


@app.post('/predict/future')
def future_price(data: FuturePriceRequest):
    place = category_key('city', data.city_or_state)
    cagr = ASSUMED_GROWTH.get(place, .06 if len(place) == 2 or place in ('usa', 'us') else .08)
    steps = [{'year': year, 'price': round(data.current_price * (1 + cagr) ** year, 2)}
             for year in range(1, data.years + 1)]
    return {'cagr_used': cagr, 'projections': steps, 'final_value': steps[-1]['price'],
            'total_growth_pct': round(((1 + cagr) ** data.years - 1) * 100, 1),
            'disclaimer': 'Illustrative assumed growth rate; not a learned forecast.'}


def _describe_error(exc):
    """'area: Field required' instead of an unexplained 'Field required'."""
    first = exc.errors()[0]
    field = '.'.join(str(part) for part in first['loc'])
    return f"{field}: {first['msg']}" if field else first['msg']


@app.post('/predict/bulk')
def predict_bulk(file: Annotated[UploadFile, File()], mode: Mode = 'india'):
    if not file.filename or not file.filename.lower().endswith('.csv'):
        raise HTTPException(400, detail='Please provide a .csv file')
    contents = file.file.read(MAX_CSV_BYTES + 1)
    if len(contents) > MAX_CSV_BYTES:
        raise HTTPException(413, detail='CSV exceeds 5 MB')
    try:
        # Text columns stay text, and blank cells fall back to the documented defaults.
        df = pd.read_csv(io.BytesIO(contents), encoding='utf-8-sig',
                         dtype={'city': str, 'facing': str, 'builder': str, 'zipcode': str})
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise HTTPException(400, detail=f'Invalid CSV: {exc}') from exc
    if df.empty or len(df) > MAX_CSV_ROWS:
        raise HTTPException(400, detail=f'CSV must contain between 1 and {MAX_CSV_ROWS} data rows')
    rows, errors = [], []
    for index, record in enumerate(df.to_dict('records'), 1):
        filled = {k: v for k, v in record.items() if not pd.isna(v)}
        try:
            rows.append(SCHEMAS[mode].model_validate(filled).model_dump())
        except ValidationError as exc:
            errors.append(f'CSV row {index}: {_describe_error(exc)}')
            if len(errors) == 5:
                break
    if errors:
        raise HTTPException(422, detail='; '.join(errors))
    try:
        preds, lows, highs = _predict_matrix(mode, _model_matrix(mode, rows))
    except Exception as exc:
        logger.exception('Bulk prediction failed for %s', mode)
        raise HTTPException(500, detail='Bulk prediction failed; check server logs') from exc
    return {'total_rows': len(rows), 'currency': CURRENCY[mode],
            'data_source': BUNDLES[mode]['source'],
            'predictions': [{'row_index': i, 'prediction': round(float(p), 2),
                             'range_low': round(float(lo), 2), 'range_high': round(float(hi), 2),
                             'warnings': _input_warnings(mode, row)}
                            for i, (row, p, lo, hi) in
                            enumerate(zip(rows, preds, lows, highs, strict=True), 1)]}
