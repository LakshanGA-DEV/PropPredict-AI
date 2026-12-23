"""US market definition. Train directly with: python model_usa.py"""
from feature_engineering import US_CATS, engineer_us_features, load_us_data
from training import Market, train

USA = Market(
    key='us', label='USA', csv_name='us_houses.csv',
    categories=US_CATS, location='zipcode',
    base_features=('area', 'lot_area', 'bedrooms', 'bathrooms', 'year_built', 'year_remodeled',
                   'school_rating', 'walk_score', 'transit_score', 'bike_score', 'flood_zone',
                   'fire_zone', 'hoa_fees', 'commute_time', 'bsmt_total_sqft',
                   'bsmt_finished_sqft', 'hvac_age'),
    engineered_features=('livability_index', 'climate_risk', 'renovation_gap',
                         'renovation_potential', 'lot_to_home_ratio', 'bsmt_finish_ratio',
                         'energy_score', 'log_area', 'beds_baths_interaction'),
    load=load_us_data, engineer=engineer_us_features,
)


def train_us_model():
    return train(USA)


if __name__ == '__main__':
    train_us_model()
