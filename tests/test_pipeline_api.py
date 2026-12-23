"""End-to-end checks: train small synthetic models, then call the real API.

Models are written to a temporary folder, so your own .joblib files are untouched.
"""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import api
import feature_engineering
import training
from explain import GROUPS
from feature_engineering import engineer_india_features
from model_india import INDIA
from model_usa import USA

INDIA_ROW = {**api.EXAMPLES['india'], 'listing_price': 0}
US_ROW = {**api.EXAMPLES['usa'], 'listing_price': 0}


class PipelineApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        env = mock.patch.dict(os.environ, {'PROPPREDICT_QUICK_TRAIN': '1',
                                           'PROPPREDICT_MODEL_DIR': folder.name})
        env.start()
        cls.addClassCleanup(env.stop)
        for module in (feature_engineering, training):  # ignore any real CSVs in data/
            patch = mock.patch.object(module, 'BASE_DIR', Path(folder.name))
            patch.start()
            cls.addClassCleanup(patch.stop)
        cls.client = cls.enterClassContext(TestClient(api.app))

    def predict(self, mode='india', **changes):
        row = INDIA_ROW if mode == 'india' else US_ROW
        response = self.client.post(f'/predict/{mode}', json={**row, **changes})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def upload(self, frame, mode='india', name='rows.csv'):
        return self.client.post(f'/predict/bulk?mode={mode}',
                                files={'file': (name, frame.to_csv(index=False))})

    # --- predictions -----------------------------------------------------
    def test_prediction_sits_inside_its_interval(self):
        for mode in ('india', 'usa'):
            result = self.predict(mode)
            self.assertLessEqual(result['range_low'], result['prediction'])
            self.assertGreaterEqual(result['range_high'], result['prediction'])
            self.assertEqual(result['data_source'], 'synthetic demo')

    def test_city_spelling_gives_the_same_price(self):
        prices = {self.predict(city=c)['prediction'] for c in ('Mumbai', 'mumbai', ' MUMBAI ', 'Bombay')}
        self.assertEqual(len(prices), 1)

    def test_unknown_city_and_out_of_range_inputs_are_flagged(self):
        self.assertEqual(self.predict()['warnings'], [])
        notes = ' '.join(self.predict(city='Chennai', area=50000)['warnings'])
        self.assertIn("city 'Chennai' was not in the training data", notes)
        self.assertIn('area 50000 is outside the trained range', notes)

    def test_us_half_bathrooms_are_accepted(self):
        self.predict('usa', bathrooms=2.5)
        self.assertEqual(self.client.post('/predict/usa', json={**US_ROW, 'bathrooms': 2.3}).status_code, 422)

    def test_invalid_input_is_rejected(self):
        for changes in ({'area': 0}, {'floor': 20, 'total_floors': 5}, {'dist_metro': -1}, {'city': ''}):
            self.assertEqual(self.client.post('/predict/india', json={**INDIA_ROW, **changes}).status_code,
                             422, changes)
        body = '{"dist_metro": 1e999, ' + json.dumps(
            {k: v for k, v in INDIA_ROW.items() if k != 'dist_metro'})[1:]
        response = self.client.post('/predict/india', content=body,
                                    headers={'Content-Type': 'application/json'})
        self.assertEqual(response.status_code, 422)

    def test_failures_are_logged_but_not_leaked(self):
        with (mock.patch.object(api, '_model_matrix', side_effect=RuntimeError('secret detail')),
              self.assertLogs('uvicorn.error', 'ERROR') as logs):
            response = self.client.post('/predict/india', json=INDIA_ROW)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn('secret detail', response.text)
        self.assertIn('secret detail', ''.join(logs.output))

    # --- explanations ----------------------------------------------------
    def test_contributions_add_up_to_the_ensemble_prediction(self):
        for mode, market in (('india', INDIA), ('usa', USA)):
            rows = market.load().head(25).drop(columns='price').to_dict('records')
            X = api._model_matrix(mode, rows)
            explainer = api.EXPLAINERS[mode]
            np.testing.assert_allclose(explainer.base_value + explainer.values(X).sum(axis=1),
                                       api.BUNDLES[mode]['model'].predict(X), atol=1e-3)

    def test_every_model_feature_belongs_to_one_explanation_group(self):
        columns = [c for group in GROUPS.values() for c in group]
        self.assertEqual(len(columns), len(set(columns)))
        used = {f for bundle in api.BUNDLES.values() for f in bundle['features']}
        self.assertEqual(used, set(columns))

    def test_missing_explainer_never_invents_values(self):
        with mock.patch.dict(api.EXPLAINERS, {'india': None}):
            result = self.predict()
        self.assertEqual((result['shap_values'], result['explanation_scope']), ([], 'unavailable'))

    # --- negotiation -----------------------------------------------------
    def test_listing_inside_the_interval_is_not_called_mispriced(self):
        base = self.predict()
        cases = {'Overpriced': base['range_high'] * 1.1, 'Underpriced': base['range_low'] * .9,
                 'Within Model Range': (base['prediction'] + base['range_high']) / 2}
        for status, listing in cases.items():
            advice = self.predict(listing_price=listing)['negotiation']
            self.assertEqual(advice['status'], status)
            self.assertLessEqual(advice['suggested_offer'], listing)
        self.assertIsNone(base['negotiation'])

    # --- bulk ------------------------------------------------------------
    def test_templates_upload_cleanly_and_match_single_predictions(self):
        for mode in ('india', 'usa'):
            template = self.client.get(f'/template/{mode}')
            self.assertEqual(template.status_code, 200)
            frame = pd.read_csv(io.StringIO(template.text))
            result = self.upload(pd.concat([frame] * 3), mode).json()
            self.assertEqual(result['total_rows'], 3)
            self.assertEqual(result['predictions'][2]['prediction'], self.predict(mode)['prediction'])

    def test_blank_optional_cells_use_defaults(self):
        frame = pd.DataFrame([{**INDIA_ROW, 'builder': None}, {**INDIA_ROW, 'builder': 'DLF'}])
        self.assertEqual(self.upload(frame).status_code, 200)

    def test_bulk_errors_name_the_row_and_column(self):
        frame = pd.DataFrame([INDIA_ROW, {**INDIA_ROW, 'area': -5}])
        response = self.upload(frame)
        self.assertEqual(response.status_code, 422)
        self.assertIn('CSV row 2: area', response.json()['detail'])
        self.assertIn('area: Field required', self.upload(frame.drop(columns='area')).json()['detail'])

    def test_bulk_rejects_wrong_type_and_size(self):
        frame = pd.DataFrame([INDIA_ROW])
        self.assertEqual(self.upload(frame, name='rows.txt').status_code, 400)
        self.assertEqual(self.upload(frame.head(0)).status_code, 400)
        self.assertEqual(self.upload(pd.concat([frame] * (api.MAX_CSV_ROWS + 1))).status_code, 400)
        big = self.client.post('/predict/bulk', files={'file': ('a.csv', b'x' * (api.MAX_CSV_BYTES + 1))})
        self.assertEqual(big.status_code, 413)

    # --- calculators -----------------------------------------------------
    def rent_vs_buy(self, **changes):
        return self.client.post('/calc/rent-vs-buy', json={
            'property_price': 100, 'monthly_rent': 0.5, 'down_payment_pct': 0.2,
            'loan_interest_rate': 0, 'loan_tenure_years': 10, 'annual_price_growth': 0,
            'annual_rent_growth': 0, 'currency': 'USD', 'annual_upkeep_pct': 0,
            'purchase_cost_pct': 0, 'investment_return': 0, **changes}).json()

    def test_rent_vs_buy_matches_hand_calculation(self):
        # No interest, growth, upkeep or fees: owning costs nothing net, rent is 6 a year.
        first = self.rent_vs_buy()['yearly_data'][0]
        self.assertAlmostEqual(first['buy_net_cost'], 0, places=2)
        self.assertAlmostEqual(first['rent_net_cost'], 6, places=2)
        # 1% upkeep, 5% fees, 10% return on the 25 upfront: 5 + 1 against 6 - 2.5.
        first = self.rent_vs_buy(annual_upkeep_pct=.01, purchase_cost_pct=.05,
                                 investment_return=.1)['yearly_data'][0]
        self.assertAlmostEqual(first['buy_net_cost'], 6, places=2)
        self.assertAlmostEqual(first['rent_net_cost'], 3.5, places=2)

    def test_breakeven_year_holds_until_the_end(self):
        found = 0
        for growth in (-.05, 0, .02, .04, .07):
            for returns in (0, .06, .12):
                result = self.rent_vs_buy(loan_interest_rate=.08, annual_price_growth=growth,
                                          annual_upkeep_pct=.015, purchase_cost_pct=.05,
                                          investment_return=returns)
                year = result['breakeven_year']
                if year:
                    found += 1
                    self.assertTrue(all(r['buy_net_cost'] < r['rent_net_cost']
                                        for r in result['yearly_data'][year - 1:]))
        self.assertGreater(found, 0)

    def test_emi_matches_the_standard_formula(self):
        emi = self.rent_vs_buy(property_price=1_000_000, loan_interest_rate=.12,
                               loan_tenure_years=1)['monthly_emi']
        self.assertAlmostEqual(emi, 800_000 * .01 * 1.01 ** 12 / (1.01 ** 12 - 1), places=2)

    def test_projection_uses_the_same_city_aliases(self):
        def growth(place):
            return self.client.post('/predict/future', json={
                'current_price': 100, 'city_or_state': place}).json()['cagr_used']
        self.assertEqual(growth('Bangalore'), growth('Bengaluru'))

    # --- model files and pages -------------------------------------------
    def test_model_info_reports_metrics_and_baseline(self):
        info = self.client.get('/models').json()
        for mode in ('india', 'usa'):
            self.assertTrue(info[mode]['quick'])
            self.assertIn('mape', info[mode]['metrics']['baseline'])
        self.assertIn('Mumbai', info['india']['known_labels']['city'])

    def test_no_price_derived_column_is_a_model_feature(self):
        for bundle in api.BUNDLES.values():
            self.assertFalse([f for f in bundle['features'] if 'price' in f])

    def test_outdated_model_file_gives_a_clear_error(self):
        with mock.patch.object(api, 'SCHEMA_VERSION', 999), self.assertRaisesRegex(RuntimeError, 'Delete it'):
            api._load_bundle(INDIA)

    def test_dashboard_and_assets_are_served(self):
        for path in ('/', '/static/app.js', '/static/styles.css', '/static/vendor/chart.umd.js'):
            self.assertEqual(self.client.get(path).status_code, 200, path)


class TuningTests(unittest.TestCase):
    def test_saved_parameters_are_not_reused_for_different_data(self):
        X = engineer_india_features(INDIA.load().head(60)).select_dtypes('number')
        y = np.arange(60, dtype=float)
        params = {'n_estimators': 5}
        with (tempfile.TemporaryDirectory() as folder,
              mock.patch.dict(os.environ, {'PROPPREDICT_MODEL_DIR': folder}),
              mock.patch.object(training, 'tune_xgb', return_value=params) as tuner,
              mock.patch.object(training, 'tune_lgb', return_value=params)):
            for target in (y, y, y + 1):
                training._hyperparameters(INDIA, X, target, quick=False)
        self.assertEqual(tuner.call_count, 2)

    def test_real_tuners_return_usable_parameters(self):
        X = engineer_india_features(INDIA.load().head(60)).select_dtypes('number')
        y = np.linspace(1, 2, 60)
        for tuner in (training.tune_xgb, training.tune_lgb):
            self.assertIn('n_estimators', tuner(X, y))


if __name__ == '__main__':
    unittest.main()
