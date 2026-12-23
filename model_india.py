"""India market definition. Train directly with: python model_india.py"""
from feature_engineering import INDIA_CATS, engineer_india_features, load_india_data
from training import Market, train

INDIA = Market(
    key='india', label='India', csv_name='india_houses.csv',
    categories=INDIA_CATS, location='city',
    base_features=('area', 'bedrooms', 'bathrooms', 'floor', 'total_floors', 'dist_metro',
                   'dist_bus', 'dist_railway', 'dist_highway', 'dist_it_park', 'dist_school',
                   'age_years', 'rera_approved'),
    engineered_features=('vastu_score', 'connectivity_index', 'builder_score',
                         'floor_premium_idx', 'school_zone_score', 'it_hub_prox_score',
                         'age_curve', 'log_area', 'beds_baths_interaction'),
    load=load_india_data, engineer=engineer_india_features,
)


def train_india_model():
    return train(INDIA)


if __name__ == '__main__':
    train_india_model()
