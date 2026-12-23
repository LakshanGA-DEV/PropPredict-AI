"""Training pipeline shared by the India and US models.

model_india.py and model_usa.py only describe what differs between the two
markets (columns, loaders, file names). Everything that affects correctness -
splits, encoding, tuning, calibration, evaluation - lives here once.
"""
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from feature_engineering import (
    CatBoostAdapter,
    apply_encoding_map,
    apply_target_encoding,
    category_key,
    conformal_adjustment,
    price_interval,
)

BASE_DIR = Path(__file__).resolve().parent
SCHEMA_VERSION = 4
TARGET_COVERAGE = 0.80
SEED = 42

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True)
class Market:
    key: str                       # file prefix: 'india' or 'us'
    label: str
    csv_name: str
    categories: tuple
    location: str                  # category used by the simple baseline
    base_features: tuple           # allowlist: never includes price-derived columns
    engineered_features: tuple
    load: Callable[[], pd.DataFrame]
    engineer: Callable[[pd.DataFrame], pd.DataFrame]


def model_dir():
    """Where trained files live. Override with PROPPREDICT_MODEL_DIR."""
    return Path(os.getenv('PROPPREDICT_MODEL_DIR') or BASE_DIR)


def is_quick():
    return os.getenv('PROPPREDICT_QUICK_TRAIN') == '1'


def to_matrix(engineered, features, medians):
    """Numeric model input; identical for training rows, holdout rows and requests."""
    X = engineered.reindex(columns=features).apply(pd.to_numeric, errors='coerce')
    return X.replace([np.inf, -np.inf], np.nan).fillna(medians).fillna(0)


def predict_log(bundle, X):
    """Point, 10% and 90% predictions on the log1p(price) scale."""
    return tuple(np.asarray(bundle[name].predict(X), dtype=float)
                 for name in ('model', 'q10_model', 'q90_model'))


def _tune(build, space, X, y):
    def objective(trial):
        cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
        scores = cross_val_score(build(space(trial)), X, y, cv=cv,
                                 scoring='neg_root_mean_squared_error')
        return -scores.mean()

    study = optuna.create_study(direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=8, show_progress_bar=False)
    return study.best_params


def _shared_space(trial, deepest):
    return {
        'n_estimators': trial.suggest_int('n_estimators', 100, 300),
        'max_depth': trial.suggest_int('max_depth', 3, deepest),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
    }


def tune_xgb(X, y):
    return _tune(
        lambda p: XGBRegressor(**p, tree_method='hist', n_jobs=-1, random_state=SEED),
        lambda t: {**_shared_space(t, 8),
                   'subsample': t.suggest_float('subsample', 0.6, 1.0),
                   'min_child_weight': t.suggest_int('min_child_weight', 1, 10)}, X, y)


def tune_lgb(X, y):
    return _tune(
        lambda p: LGBMRegressor(**p, verbosity=-1, n_jobs=-1, random_state=SEED),
        lambda t: {**_shared_space(t, 10),
                   'num_leaves': t.suggest_int('num_leaves', 20, 100)}, X, y)


def _hyperparameters(market, X, y, quick):
    if quick:
        return ({'n_estimators': 30, 'max_depth': 3, 'learning_rate': .09},
                {'n_estimators': 30, 'max_depth': 4, 'learning_rate': .09, 'num_leaves': 15})
    # Saved parameters are only reused for the exact data they were tuned on.
    fingerprint = str(int(pd.util.hash_pandas_object(X.assign(_y=y), index=False).sum()))
    path = model_dir() / f'{market.key}_best_params.json'
    if path.exists() and not os.getenv('FORCE_TUNE'):
        saved = json.loads(path.read_text())
        if saved.get('data_fingerprint') == fingerprint:
            return saved['xgb'], saved['lgb']
        print(f'{path.name} was tuned on different data; tuning again.')
    print(f'Tuning XGBoost and LightGBM for {market.label}...')
    best = {'xgb': tune_xgb(X, y), 'lgb': tune_lgb(X, y)}
    path.write_text(json.dumps({'data_fingerprint': fingerprint, **best}, indent=2))
    return best['xgb'], best['lgb']


def _build_stack(xgb_params, lgb_params, quick):
    return StackingRegressor(
        estimators=[
            ('xgb', XGBRegressor(**xgb_params, tree_method='hist', n_jobs=1, random_state=SEED)),
            ('lgb', LGBMRegressor(**lgb_params, verbosity=-1, n_jobs=1, random_state=SEED)),
            ('cat', CatBoostAdapter(iterations=30 if quick else 200, random_state=SEED)),
            ('rf', RandomForestRegressor(n_estimators=25 if quick else 100,
                                         random_state=SEED, n_jobs=1)),
            ('ridge', make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        ],
        final_estimator=Lasso(alpha=.001),
        cv=KFold(n_splits=3 if quick else 5, shuffle=True, random_state=SEED), n_jobs=1)


def _build_quantile(alpha, quick):
    return GradientBoostingRegressor(
        loss='quantile', alpha=alpha, n_estimators=25 if quick else 100,
        max_depth=3 if quick else 5, learning_rate=.05, random_state=SEED)


def _baseline_predictions(market, train, test):
    """Area x median price per sq ft of the location: what a model has to beat."""
    keys = [frame[market.location].map(lambda v: category_key(market.location, v))
            if market.location in frame else pd.Series('all', index=frame.index)
            for frame in (train, test)]
    rate = train['price'] / train['area']
    return (test['area'] * keys[1].map(rate.groupby(keys[0]).median()).fillna(rate.median())).to_numpy()


def _scores(actual, predicted):
    return {'mae': float(mean_absolute_error(actual, predicted)),
            'rmse': float(mean_squared_error(actual, predicted) ** .5),
            'mape': float(mean_absolute_percentage_error(actual, predicted)),
            'r2': float(r2_score(actual, predicted))}


def _known_labels(train, categories):
    """Most common spelling of each trained category, for the form's suggestions."""
    known = {}
    for col in categories:
        if col in train:
            values = train[col].dropna()
            keys = values.map(lambda v, c=col: category_key(c, v))
            known[col] = sorted(str(group.mode().iloc[0]) for _, group in values.groupby(keys))[:500]
    return known


def train(market):
    """Train, calibrate, evaluate and save one market's model bundle."""
    quick = is_quick()  # small models for tests and demos only
    print(f'Loading and engineering {market.label} data...')
    raw = market.load()
    source = 'real CSV' if (BASE_DIR / 'data' / market.csv_name).exists() else 'synthetic demo'
    if quick:
        raw = raw.sample(n=min(len(raw), 180), random_state=SEED).reset_index(drop=True)

    # Three disjoint parts: fit the models, calibrate the interval, evaluate.
    fit_and_cal, test_raw = train_test_split(raw, test_size=0.2, random_state=SEED)
    train_raw, cal_raw = train_test_split(fit_and_cal, test_size=0.2, random_state=SEED + 1)

    # Category encoding learns from training rows only.
    engineered = market.engineer(train_raw).assign(price=train_raw['price'].to_numpy())
    engineered, encoding_map = apply_target_encoding(engineered, market.categories, 'price')
    requested = (market.base_features + market.engineered_features
                 + tuple(f'{c}_encoded' for c in market.categories))
    features = [col for col in requested if col in engineered]
    medians = (engineered[features].apply(pd.to_numeric, errors='coerce')
               .replace([np.inf, -np.inf], np.nan).median().fillna(0).to_dict())
    X_train = to_matrix(engineered, features, medians)
    y_train = np.log1p(train_raw['price'].to_numpy(dtype=float))

    def holdout_matrix(frame):
        return to_matrix(apply_encoding_map(market.engineer(frame), encoding_map), features, medians)

    xgb_params, lgb_params = _hyperparameters(market, X_train, y_train, quick)
    print(f'Training {market.label} stacked ensemble...')
    bundle = {
        'model': _build_stack(xgb_params, lgb_params, quick).fit(X_train, y_train),
        'q10_model': _build_quantile(.10, quick).fit(X_train, y_train),
        'q90_model': _build_quantile(.90, quick).fit(X_train, y_train),
    }

    adjustment = conformal_adjustment(np.log1p(cal_raw['price'].to_numpy(dtype=float)),
                                      *predict_log(bundle, holdout_matrix(cal_raw)),
                                      coverage=TARGET_COVERAGE)

    actual = test_raw['price'].to_numpy(dtype=float)
    point, q10, q90 = predict_log(bundle, holdout_matrix(test_raw))
    predicted = np.expm1(point)
    low, high = price_interval(point, q10, q90, adjustment)
    metrics = {
        **_scores(actual, predicted),
        'baseline': _scores(actual, _baseline_predictions(market, train_raw, test_raw)),
        'interval_coverage': float(np.mean((actual >= low) & (actual <= high))),
        'interval_median_width': float(np.median((high - low) / predicted)),
        'train_rows': len(train_raw), 'calibration_rows': len(cal_raw), 'holdout_rows': len(test_raw),
    }
    print(f'--- Held-out {market.label} metrics ({len(actual)} rows, {source}) ---')
    for name, row in (('Stacked model', metrics), ('Price-per-sq-ft baseline', metrics['baseline'])):
        print(f"{name}: MAE {row['mae']:,.0f} | RMSE {row['rmse']:,.0f} | "
              f"MAPE {row['mape']:.2%} | R2 {row['r2']:.4f}")
    print(f"Interval coverage: {metrics['interval_coverage']:.1%} (target {TARGET_COVERAGE:.0%}), "
          f"median width {metrics['interval_median_width']:.0%} of the estimate")

    bundle.update({
        'schema_version': SCHEMA_VERSION, 'features': features, 'encoding_map': encoding_map,
        'feature_medians': medians, 'interval_adjustment': adjustment,
        'interval_target_coverage': TARGET_COVERAGE, 'source': source, 'quick': quick,
        'metrics': metrics, 'known_labels': _known_labels(train_raw, market.categories),
        'feature_ranges': {c: (float(train_raw[c].min()), float(train_raw[c].max()))
                           for c in market.base_features if c in train_raw},
    })
    path = model_dir() / f'{market.key}_model.joblib'
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename, so an interrupted run never leaves a broken model file.
    partial = path.with_suffix('.partial')
    joblib.dump(bundle, partial)
    partial.replace(path)
    print(f'{market.label} model saved to {path} ({source})')
    return bundle
