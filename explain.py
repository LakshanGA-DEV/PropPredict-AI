"""SHAP explanations for the complete stacked ensemble.

The stack's final estimator is linear, so its prediction is
    intercept + sum(weight_i * base_model_i(x)).
SHAP values are linear in the model, so the ensemble's contributions are the
same weighted sum of each base model's contributions. Explaining one base
learner alone would be misleading: the blender can give it a weight of zero.
"""
import numpy as np
import pandas as pd

# Derived features are shown under the input they come from. SHAP values are
# additive, so adding up a group gives that group's contribution.
GROUPS = {
    'area': ('area', 'log_area'),
    'rooms': ('bedrooms', 'bathrooms', 'beds_baths_interaction'),
    'city': ('city_encoded',),
    'builder': ('builder_score', 'builder_encoded'),
    'facing': ('vastu_score', 'facing_encoded'),
    'floor': ('floor', 'total_floors', 'floor_premium_idx'),
    'transport access': ('dist_metro', 'dist_bus', 'dist_railway', 'dist_highway', 'connectivity_index'),
    'IT park distance': ('dist_it_park', 'it_hub_prox_score'),
    'school distance': ('dist_school', 'school_zone_score'),
    'property age': ('age_years', 'age_curve'),
    'RERA approval': ('rera_approved',),
    'ZIP code': ('zipcode_encoded',),
    'lot size': ('lot_area', 'lot_to_home_ratio'),
    'year built / remodeled': ('year_built', 'year_remodeled', 'renovation_gap', 'renovation_potential'),
    'school rating': ('school_rating',),
    'walk / transit / bike': ('walk_score', 'transit_score', 'bike_score', 'livability_index'),
    'flood / fire risk': ('flood_zone', 'fire_zone', 'climate_risk'),
    'HOA fees': ('hoa_fees',),
    'commute': ('commute_time',),
    'basement': ('bsmt_total_sqft', 'bsmt_finished_sqft', 'bsmt_finish_ratio'),
    'HVAC age': ('hvac_age', 'energy_score'),
}
GROUP_OF = {column: group for group, columns in GROUPS.items() for column in columns}


def group_contributions(columns, impacts):
    """Total contribution per property input, largest effect first."""
    totals = {}
    for column, impact in zip(columns, impacts, strict=True):
        name = GROUP_OF.get(column, column)
        totals[name] = totals.get(name, 0.0) + float(impact)
    return sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)


class EnsembleExplainer:
    def __init__(self, stack, feature_names):
        import shap  # slow import, only needed when explanations are used

        self._parts = []
        for name, weight in zip(stack.named_estimators_, stack.final_estimator_.coef_, strict=True):
            if weight == 0:
                continue
            model = stack.named_estimators_[name]
            if name == 'ridge':
                scaler, linear = model[0], model[-1]
                # Exact SHAP values of a linear model on standardised inputs.
                coef, mean = linear.coef_ / scaler.scale_, scaler.mean_

                def values(X, coef=coef, mean=mean):
                    return (X.to_numpy(dtype=float) - mean) * coef
            else:
                values = shap.TreeExplainer(getattr(model, 'model_', model)).shap_values
            self._parts.append((float(weight), values))
        # Taken from the stack itself: TreeExplainer.expected_value is wrong for
        # CatBoost until shap_values() has been called once.
        reference = pd.DataFrame([[0.0] * len(feature_names)], columns=list(feature_names))
        self.base_value = float(stack.predict(reference)[0] - self.values(reference).sum())

    def values(self, X):
        """Contributions to log1p(price): one row per input, one column per feature."""
        total = np.zeros(X.shape, dtype=float)
        for weight, values in self._parts:
            part = np.asarray(values(X), dtype=float)
            if part.shape != total.shape:
                raise ValueError('Unexpected SHAP shape')
            total += weight * part
        return total
