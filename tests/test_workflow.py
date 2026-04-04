import numpy as np
import pandas as pd

from car_sales.workflow import ENGINEERED_CAT_COLS, add_features, realized_profit, split_feature_types


def test_add_features_creates_expected_columns() -> None:
    frame = pd.DataFrame(
        {
            "productID": [1, 2],
            "brandID": [10, 11],
            "attribute1": [1, 1],
            "attribute2": [2, 2],
            "attribute3": [3, 4],
            "weekday": [6, 2],
            "clickVolume": [100, 25],
            "avgOriginalUnitPrice": [12.0, 10.0],
            "avgFinalUnitPrice": [9.0, 8.0],
            "ma14SalesVolume": [4.0, 3.0],
            "attribute4": [0, 1],
            "meanAge": [30, 31],
            "gender": [0, 1],
            "meanEducation": [2, 3],
            "maritalStatus": [1, 0],
            "plus": [0, 1],
            "meanPurchasePower": [1.1, 1.2],
            "meanUserLevel": [2.3, 2.4],
            "meanCityLevel": [3.0, 2.0],
        }
    )

    featured = add_features(frame, "eng")

    for column in (
        "discount_amount",
        "discount_rate",
        "price_ratio",
        "clicks_per_ma14",
        "weekend",
        "price_x_logclicks",
        "sales_velocity_gap",
    ):
        assert column in featured.columns

    assert np.isfinite(featured.select_dtypes(include=["number"]).to_numpy()).all()


def test_split_feature_types_marks_weekend_as_categorical() -> None:
    frame = pd.DataFrame(
        {
            "productID": [1],
            "brandID": [2],
            "attribute1": [3],
            "attribute2": [4],
            "attribute3": [5],
            "weekday": [1],
            "weekend": [0],
            "clickVolume": [100],
        }
    )

    cat_cols, num_cols = split_feature_types(frame)

    assert ENGINEERED_CAT_COLS[0] in cat_cols
    assert "clickVolume" in num_cols


def test_realized_profit_matches_manual_calculation() -> None:
    demand = np.array([10, 5])
    inventory = np.array([12, 4])

    expected = (20 * 10 + 8 * 2 - 12 * 12) + (20 * 4 + 8 * 0 - 12 * 4)

    assert realized_profit(demand, inventory) == expected

