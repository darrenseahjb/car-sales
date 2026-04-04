from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASELINE_MODEL_NAME = "baseline_ridge_raw"
FINAL_MODEL_NAME = "final_ridge_engineered"
PRICE = 20
COST = 12
SALVAGE = 8
TRAIN_FILENAME = "train.csv"
TEST_FILENAME = "test.csv"
BASE_CAT_COLS = ["productID", "brandID", "attribute1", "attribute2", "attribute3", "weekday"]
ENGINEERED_CAT_COLS = ["weekend"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    mode: str
    alpha: float


MODEL_SPECS = (
    ModelSpec(
        name=BASELINE_MODEL_NAME,
        label="Baseline ridge on raw fields",
        mode="raw",
        alpha=30.0,
    ),
    ModelSpec(
        name=FINAL_MODEL_NAME,
        label="Final ridge with engineered retail features",
        mode="eng",
        alpha=30.0,
    ),
)


def locate_project_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "data" / TRAIN_FILENAME).exists() and (candidate / "data" / TEST_FILENAME).exists():
            return candidate
    raise FileNotFoundError("Could not find data/train.csv and data/test.csv from the current working directory.")


def add_features(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "raw":
        return df.copy()
    if mode != "eng":
        raise ValueError(f"Unsupported feature mode: {mode}")

    enriched = df.copy()
    enriched["discount_amount"] = enriched["avgOriginalUnitPrice"] - enriched["avgFinalUnitPrice"]
    enriched["discount_rate"] = np.where(
        enriched["avgOriginalUnitPrice"] > 0,
        1 - enriched["avgFinalUnitPrice"] / enriched["avgOriginalUnitPrice"],
        0.0,
    )
    enriched["price_ratio"] = np.where(
        enriched["avgOriginalUnitPrice"] > 0,
        enriched["avgFinalUnitPrice"] / enriched["avgOriginalUnitPrice"],
        1.0,
    )
    enriched["clicks_per_ma14"] = enriched["clickVolume"] / (enriched["ma14SalesVolume"] + 1.0)
    enriched["weekend"] = enriched["weekday"].isin([6, 7]).astype(int)
    enriched["price_x_logclicks"] = enriched["avgFinalUnitPrice"] * np.log1p(enriched["clickVolume"])
    enriched["sales_velocity_gap"] = enriched["clickVolume"] - 14.0 * enriched["ma14SalesVolume"]
    return enriched


def split_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat_candidates = set(BASE_CAT_COLS + ENGINEERED_CAT_COLS)
    cat_cols = [column for column in df.columns if column in cat_candidates]
    num_cols = [column for column in df.columns if column not in cat_cols]
    return cat_cols, num_cols


def build_model(df: pd.DataFrame, spec: ModelSpec) -> Pipeline:
    cat_cols, num_cols = split_feature_types(df)
    transformer = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return Pipeline([("prep", transformer), ("model", Ridge(alpha=spec.alpha))])


def clip_predictions(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0, None)


def realized_profit(demand: np.ndarray, inventory: np.ndarray) -> float:
    sold = np.minimum(demand, inventory)
    leftover = np.maximum(inventory - demand, 0)
    return float((PRICE * sold + SALVAGE * leftover - COST * inventory).sum())


def inventory_sensitivity(
    demand: np.ndarray,
    oof_prediction: np.ndarray,
    model_name: str,
    multipliers: np.ndarray | None = None,
) -> pd.DataFrame:
    multipliers = multipliers if multipliers is not None else np.arange(0.90, 1.251, 0.01)
    rows: list[dict[str, float | str]] = []
    for multiplier in multipliers:
        inventory = np.ceil(clip_predictions(oof_prediction) * multiplier).astype(int)
        rows.append(
            {
                "model": model_name,
                "multiplier": round(float(multiplier), 4),
                "train_profit": round(realized_profit(demand, inventory), 2),
                "mean_inventory": round(float(inventory.mean()), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("train_profit", ascending=False).reset_index(drop=True)


def grouped_oof_predictions(
    feature_frame: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    spec: ModelSpec,
) -> tuple[np.ndarray, pd.DataFrame]:
    splitter = GroupKFold(n_splits=5)
    oof_prediction = np.zeros(len(feature_frame))
    fold_rows: list[dict[str, int | float | str]] = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(feature_frame, target, groups=groups), start=1):
        model = build_model(feature_frame, spec)
        model.fit(feature_frame.iloc[train_idx], target.iloc[train_idx])
        prediction = clip_predictions(model.predict(feature_frame.iloc[valid_idx]))
        oof_prediction[valid_idx] = prediction

        actual = target.iloc[valid_idx].to_numpy()
        fold_rows.append(
            {
                "model": spec.name,
                "fold": fold,
                "rows": len(valid_idx),
                "products": int(groups.iloc[valid_idx].nunique()),
                "mse": round(float(mean_squared_error(actual, prediction)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(actual, prediction))), 4),
                "mae": round(float(mean_absolute_error(actual, prediction)), 4),
            }
        )

    return oof_prediction, pd.DataFrame(fold_rows)


def make_error_slices(
    actual: pd.Series,
    prediction: np.ndarray,
    feature_frame: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "actual": actual.to_numpy(),
            "prediction": prediction,
            "weekday": feature_frame["weekday"].to_numpy(),
        }
    )
    result["abs_error"] = np.abs(result["actual"] - result["prediction"])
    result["demand_band"] = pd.qcut(
        result["actual"],
        q=4,
        labels=["low", "medium", "high", "spike"],
        duplicates="drop",
    )

    rows: list[dict[str, str | float | int]] = []
    for slice_type, column in (("weekday", "weekday"), ("demand_band", "demand_band")):
        grouped = result.groupby(column, observed=False)
        for slice_value, group in grouped:
            rows.append(
                {
                    "model": model_name,
                    "slice_type": slice_type,
                    "slice_value": str(slice_value),
                    "rows": int(len(group)),
                    "actual_mean": round(float(group["actual"].mean()), 4),
                    "prediction_mean": round(float(group["prediction"].mean()), 4),
                    "mae": round(float(group["abs_error"].mean()), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(group["actual"], group["prediction"]))), 4),
                }
            )
    return pd.DataFrame(rows)


def export_predictions(
    train_features: pd.DataFrame,
    train_target: pd.Series,
    test_features: pd.DataFrame,
    test_raw: pd.DataFrame,
    spec: ModelSpec,
    multiplier: float,
    output_path: Path,
) -> None:
    model = build_model(train_features, spec)
    model.fit(train_features, train_target)
    sales_prediction = clip_predictions(model.predict(test_features))
    inventory = np.ceil(sales_prediction * multiplier).astype(int)

    submission = test_raw.copy()
    submission["sales"] = sales_prediction
    submission["inventory"] = inventory
    submission.to_csv(output_path, index=True)


def make_summary_payload(
    project_root: Path,
    comparison_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    selected_model: str,
) -> dict[str, object]:
    winning_row = comparison_df.loc[comparison_df["model"] == selected_model].iloc[0]
    highest_profit_row = comparison_df.sort_values("train_side_profit", ascending=False).iloc[0]
    worst_fold = fold_df.sort_values("mse", ascending=False).iloc[0]
    return {
        "python_version": "3.11",
        "project_root": str(project_root),
        "primary_validation": "GroupKFold over productID",
        "selected_model": selected_model,
        "selected_model_reason": "lowest grouped CV MSE",
        "selected_model_mse": float(winning_row["grouped_cv_mse"]),
        "selected_model_rmse": float(winning_row["grouped_cv_rmse"]),
        "selected_inventory_multiplier": float(winning_row["selected_inventory_multiplier"]),
        "selected_train_profit": float(winning_row["train_side_profit"]),
        "highest_profit_model": str(highest_profit_row["model"]),
        "highest_profit_value": float(highest_profit_row["train_side_profit"]),
        "worst_validation_fold": {
            "model": str(worst_fold["model"]),
            "fold": int(worst_fold["fold"]),
            "mse": float(worst_fold["mse"]),
            "products": int(worst_fold["products"]),
        },
        "limitations": [
            "The dataset does not expose a true timestamp, so this repo uses grouped validation by product instead of a time-based backtest.",
            "The hidden test set is unlabeled, so every metric is still an internal estimate.",
            "Inventory tuning is optimized against a simple unit-economics rule rather than a full replenishment system.",
        ],
    }


def run(project_root: Path | None = None) -> dict[str, object]:
    project_root = locate_project_root(project_root)
    train_path = project_root / "data" / TRAIN_FILENAME
    test_path = project_root / "data" / TEST_FILENAME
    artifacts_dir = project_root / "artifacts"
    predictions_dir = project_root / "predictions"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(train_path, index_col="Unnamed: 0")
    test = pd.read_csv(test_path, index_col="Unnamed: 0")

    target = train["sales"]
    groups = train["productID"]
    train_raw = train.drop(columns=["sales"])
    test_raw = test.copy()

    comparison_rows: list[dict[str, float | str]] = []
    all_fold_metrics: list[pd.DataFrame] = []
    all_inventory_rows: list[pd.DataFrame] = []
    all_error_slices: list[pd.DataFrame] = []

    for spec in MODEL_SPECS:
        train_features = add_features(train_raw, spec.mode)
        test_features = add_features(test_raw, spec.mode)
        oof_prediction, fold_metrics = grouped_oof_predictions(train_features, target, groups, spec)
        sensitivity = inventory_sensitivity(target.to_numpy(), oof_prediction, spec.name)
        best_inventory_row = sensitivity.iloc[0]

        comparison_rows.append(
            {
                "model": spec.name,
                "label": spec.label,
                "feature_mode": spec.mode,
                "grouped_cv_mse": round(float(fold_metrics["mse"].mean()), 4),
                "grouped_cv_rmse": round(float(np.sqrt(fold_metrics["mse"].mean())), 4),
                "grouped_cv_mae": round(float(fold_metrics["mae"].mean()), 4),
                "selected_inventory_multiplier": float(best_inventory_row["multiplier"]),
                "train_side_profit": float(best_inventory_row["train_profit"]),
                "mean_inventory": float(best_inventory_row["mean_inventory"]),
            }
        )
        all_fold_metrics.append(fold_metrics)
        all_inventory_rows.append(sensitivity)
        all_error_slices.append(make_error_slices(target, oof_prediction, train_features, spec.name))

        export_predictions(
            train_features=train_features,
            train_target=target,
            test_features=test_features,
            test_raw=test_raw,
            spec=spec,
            multiplier=float(best_inventory_row["multiplier"]),
            output_path=predictions_dir / f"{spec.name}.csv",
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("grouped_cv_mse").reset_index(drop=True)
    fold_df = pd.concat(all_fold_metrics, ignore_index=True)
    inventory_df = pd.concat(all_inventory_rows, ignore_index=True)
    error_slices_df = pd.concat(all_error_slices, ignore_index=True)

    selected_model = str(comparison_df.iloc[0]["model"])
    summary = make_summary_payload(project_root, comparison_df, fold_df, selected_model)

    comparison_df.to_csv(artifacts_dir / "model_comparison.csv", index=False)
    fold_df.to_csv(artifacts_dir / "fold_metrics.csv", index=False)
    inventory_df.to_csv(artifacts_dir / "inventory_sensitivity.csv", index=False)
    error_slices_df.to_csv(artifacts_dir / "error_slices.csv", index=False)
    (artifacts_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    summary = run()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
