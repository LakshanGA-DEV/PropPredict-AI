"""Fast checks for leakage, encoding, interval calibration and data loading.

Run from the project directory:
    python -m unittest discover -s tests -v
These tests don't train any models; see test_pipeline_api.py for that.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from feature_engineering import (
    GLOBAL_MEAN,
    INDIA_CATS,
    INDIA_REQUIRED,
    US_CATS,
    _generate_mock_india_data,
    _generate_mock_us_data,
    _load_csv,
    apply_encoding_map,
    apply_target_encoding,
    category_key,
    conformal_adjustment,
    engineer_india_features,
    engineer_us_features,
    price_interval,
)


class RegressionTests(unittest.TestCase):
    def test_price_never_becomes_an_india_feature(self):
        raw = _generate_mock_india_data(35)
        original = engineer_india_features(raw)
        modified = raw.copy()
        modified['price'] = modified['price'] * 100
        changed = engineer_india_features(modified)
        pd.testing.assert_frame_equal(original, changed)
        self.assertFalse({'price', 'emi_band', 'log_price'} & set(changed.columns))

    def test_price_never_becomes_a_us_feature(self):
        raw = _generate_mock_us_data(35)
        original = engineer_us_features(raw)
        modified = raw.copy()
        modified['price'] = modified['price'] * 100
        changed = engineer_us_features(modified)
        pd.testing.assert_frame_equal(original, changed)
        self.assertFalse({'price', 'price_rent_ratio', 'hoa_value_penalty', 'log_price'}
                         & set(changed.columns))

    def test_out_of_fold_does_not_see_its_own_label(self):
        raw = pd.DataFrame({'city': ['C'] * 30, 'price': np.arange(30) * 100 + 1000})
        encoded, _ = apply_target_encoding(raw, ['city'])
        changed = raw.copy()
        changed.loc[0, 'price'] += 100000
        recoded, _ = apply_target_encoding(changed, ['city'])
        self.assertAlmostEqual(float(encoded.loc[0, 'city_encoded']),
                               float(recoded.loc[0, 'city_encoded']))

    def test_inference_city_encoding_uses_training_map(self):
        raw = _generate_mock_india_data(90)
        engineered = engineer_india_features(raw)
        engineered['price'] = raw['price'].values
        _, maps = apply_target_encoding(engineered, INDIA_CATS)
        new = engineer_india_features(raw.drop(columns='price').iloc[:2])
        output = apply_encoding_map(new, maps)
        key = category_key('city', raw.iloc[0]['city'])
        self.assertEqual(output.loc[0, 'city_encoded'], maps['city'][key])
        self.assertNotIn('city', output.columns)
        self.assertIn('builder_encoded', output.columns)

    def test_zipcode_encoding_stable_between_single_and_batch(self):
        raw = _generate_mock_us_data(90)
        train = engineer_us_features(raw)
        train['price'] = raw['price'].to_numpy()
        _, maps = apply_target_encoding(train, US_CATS)
        batch = apply_encoding_map(engineer_us_features(raw.drop(columns='price').iloc[:2]), maps)
        single = apply_encoding_map(engineer_us_features(raw.drop(columns='price').iloc[:1]), maps)
        for col in single.select_dtypes(include='number').columns:
            self.assertAlmostEqual(float(batch.iloc[0][col]), float(single.iloc[0][col]), places=8)

    def test_category_spelling_does_not_change_the_encoding(self):
        raw = _generate_mock_india_data(200)
        train = engineer_india_features(raw).assign(price=raw['price'])
        _, maps = apply_target_encoding(train, INDIA_CATS)
        rows = pd.concat([raw.iloc[[0]]] * 5, ignore_index=True)
        rows['city'] = ['Bengaluru', 'bengaluru', ' BENGALURU ', 'Bangalore', 'bangalore']
        encoded = apply_encoding_map(engineer_india_features(rows), maps)
        self.assertEqual(encoded['city_encoded'].nunique(), 1)
        self.assertNotEqual(encoded['city_encoded'].iloc[0], maps['city'][GLOBAL_MEAN])

    def test_zipcode_formats_share_one_key(self):
        for value in (2139, 2139.0, '02139', '2139', '02139-4307', '2139.0'):
            self.assertEqual(category_key('zipcode', value), '02139')

    def test_blank_zip_in_training_csv_keeps_other_zips_usable(self):
        # One blank cell makes pandas read the column as 90210.0, 10001.0, ...
        raw = pd.DataFrame({'zipcode': [90210, 10001, None] * 10, 'price': np.arange(30) + 1000.})
        _, maps = apply_target_encoding(raw, US_CATS)
        self.assertIn('90210', maps['zipcode'])

    def test_rare_category_is_pulled_towards_the_overall_mean(self):
        raw = pd.DataFrame({'city': ['common'] * 99 + ['rare'], 'price': [1000.] * 99 + [1_000_000.]})
        _, maps = apply_target_encoding(raw, ['city'])
        prior = maps['city'][GLOBAL_MEAN]
        self.assertLess(maps['city']['rare'] - prior, 0.2 * (np.log1p(1_000_000) - prior))

    def test_unseen_city_gets_no_hidden_premium(self):
        rows = pd.concat([_generate_mock_india_data(1)] * 2, ignore_index=True)
        rows['city'] = ['Chennai', 'Kolkata']
        engineered = engineer_india_features(rows).drop(columns='city')
        pd.testing.assert_series_equal(engineered.iloc[0], engineered.iloc[1], check_names=False)

    def test_interval_always_includes_point_estimate(self):
        point = np.log1p([250000, 450000, 900000, 100000])
        q10 = np.log1p([300000, 200000, 700000, 120000])
        q90 = np.log1p([400000, 350000, 800000, 80000])
        for adjustment in (0.2, 0, -0.5):
            low, high = price_interval(point, q10, q90, adjustment)
            price = np.expm1(point)
            self.assertTrue((low <= price * (1 + 1e-12)).all())
            self.assertTrue((high >= price * (1 - 1e-12)).all())
            self.assertTrue((low >= 0).all())

    def test_interval_rejects_non_finite_input(self):
        with self.assertRaises(ValueError):
            price_interval([np.nan], [2], [3], 0)
        with self.assertRaises(ValueError):
            price_interval([2], [1], [3], float('inf'))

    def test_interval_width_scales_with_price(self):
        point = np.log1p([1e6, 1e8])
        low, high = price_interval(point, point - .1, point + .1, adjustment=.1)
        relative = (high - low) / np.expm1(point)
        self.assertAlmostEqual(relative[0], relative[1], places=4)

    def test_conformal_adjustment_reaches_target_coverage(self):
        # Averaged over many draws, coverage must reach the target even with 30 calibration rows.
        rng = np.random.default_rng(7)
        covered = []
        for _ in range(600):
            actual = rng.normal(15, .3, 130)
            point = actual + rng.normal(0, .2, 130)
            q10, q90 = point - .1, point + .1  # deliberately too narrow
            adjustment = conformal_adjustment(actual[:30], point[:30], q10[:30], q90[:30], .80)
            low, high = price_interval(point[30:], q10[30:], q90[30:], adjustment)
            truth = np.expm1(actual[30:])
            covered.append(np.mean((truth >= low) & (truth <= high)))
        self.assertAlmostEqual(np.mean(covered), 0.80, delta=0.02)

    def test_csv_loader_reports_missing_columns_and_drops_bad_rows(self):
        data = _generate_mock_india_data(40)
        data.loc[0, 'area'] = None
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'houses.csv'
            data.to_csv(path, index=False)
            loaded = _load_csv(path, INDIA_REQUIRED, {}, {}, 100_000, 500_000_000)
            self.assertEqual(len(loaded), 39)
            data.drop(columns='floor').to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'floor'):
                _load_csv(path, INDIA_REQUIRED, {}, {}, 100_000, 500_000_000)

    def test_synthetic_us_records_are_physically_consistent(self):
        raw = _generate_mock_us_data(400)
        self.assertTrue((raw['bsmt_finished_sqft'] <= raw['bsmt_total_sqft']).all())
        self.assertTrue((raw['year_remodeled'] >= raw['year_built']).all())


if __name__ == '__main__':
    unittest.main()
