# Retail Demand Forecasting Experiment

This repository evaluates a retail demand forecasting workflow and converts forecasts into inventory recommendations.

## Problem

The dataset contains product-day level retail features and a `sales` target.

- Training rows: `2128`
- Test rows: `1420`
- Unique products in train: `78`
- Target median: `10`
- Target mean: `30.42`
- Target max: `1246`

Inventory rule:

- selling price = `20`
- purchase cost = `12`
- salvage value = `8`

Forecast error and inventory policy are evaluated separately. Models are selected on forecast performance first, then inventory multipliers are tuned on out-of-fold predictions.

## Validation design

The dataset has repeated rows per `productID` but no true timestamp. Shuffled cross-validation would leak product-specific behaviour across folds, so the primary validation uses `GroupKFold` over `productID`.

This is still weaker than a true time-based backtest, but it is more credible than random folds for this dataset.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_experiment.py
```

This run:

- loads the train and test CSVs
- evaluates a ridge baseline and an engineered ridge model
- applies grouped validation by `productID`
- tunes inventory multipliers on out-of-fold predictions
- writes prediction files and summary artefacts

## Models

### Ridge baseline

Ridge regression on the raw fields.

### Engineered ridge

Ridge regression with a compact engineered feature set:

- `discount_amount`
- `discount_rate`
- `price_ratio`
- `clicks_per_ma14`
- `weekend`
- `price_x_logclicks`
- `sales_velocity_gap`

The earlier polynomial SVR path was dropped from the main workflow because it was unstable under grouped validation.

## Results

Primary validation: `GroupKFold(n_splits=5)` over `productID`

| Model | Grouped CV MSE | Grouped CV RMSE | Best inventory multiplier | Train-side profit |
| --- | ---: | ---: | ---: | ---: |
| Ridge baseline | 749.2727 | 27.3728 | 1.00 | 367864.00 |
| Engineered ridge | 742.7661 | 27.2537 | 1.01 | 366504.00 |

The engineered ridge model improves forecast error slightly. The baseline still produces slightly higher training-side profit under this simple inventory rule. The result is an incremental forecasting improvement, not a step-change.

## Decision takeaway

- If forecast error is the main criterion, the engineered ridge is the better model.
- If this simple in-sample profit proxy is the main criterion, the baseline still holds up.
- One grouped fold is materially worse than the others, which suggests the global model still misses some product-specific behaviour.

## Outputs

Generated artefacts:

- `artifacts/model_comparison.csv`
- `artifacts/fold_metrics.csv`
- `artifacts/inventory_sensitivity.csv`
- `artifacts/error_slices.csv`
- `artifacts/run_summary.json`

Prediction files:

- `predictions/baseline_ridge_raw.csv`
- `predictions/final_ridge_engineered.csv`

## Notes

The notebooks are retained as exploratory working, but the scripted workflow is the source of truth for the reported metrics.

## Limitations

- There is no true date column, so this repository cannot run a proper time-series backtest.
- The hidden test set is unlabelled, so all reported scores are internal estimates.
- The inventory rule does not model lead times, service levels, or replenishment constraints.
- This is a modelling experiment, not a production demand-planning system.
