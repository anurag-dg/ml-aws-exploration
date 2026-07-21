# Demand Forecasting Project — Phase 0 Progress (Pre-AWS)

## Dataset
**Rossmann Store Sales** — daily sales for 1,115 European drug stores, 2013-01-01 to 2015-07-31 (~1M rows).
Features: store, promo, state/school holidays, store type, assortment, competition distance, Promo2 (recurring promotions).

- `data/train.csv` — raw daily sales per store
- `data/store.csv` — store metadata
- `data/merged.parquet` — cleaned, joined dataset
- `data/sagemaker_automl_ready.csv` — formatted for SageMaker AutoML V2 (time-series schema: `item_id`, `timestamp`, `target_value` + related features)

## EDA highlights
- No missing values in train.csv; store.csv has some missing `CompetitionDistance`/`Promo2` fields (handled via imputation)
- Closed stores (`Open=0`) always have `Sales=0` — no data quality issues there
- Promo days show ~39% higher average sales (8,228 vs 5,929)
- Store type B stores sell ~48% more on average than other types
- Clear day-of-week seasonality (Mondays and Sundays highest, Saturdays lowest)

## Baseline model (local, XGBoost)
Trained on data through 2015-06-19, validated on the last 6 weeks (2015-06-20 to 2015-07-31) — mirrors the real Kaggle test window length.

| Metric | Value |
|---|---|
| MAE | 746.80 |
| MAPE | 12.02% |
| RMSPE | 0.1725 |

(For reference, top Kaggle leaderboard solutions with heavy feature engineering reached ~0.10–0.12 RMSPE — this is a solid, quick baseline without hyperparameter tuning.)

Top predictive features: `Promo`, `Promo2SinceYear`, `Promo2`, `CompetitionDistance`, `Assortment`.

See `actual_vs_predicted.png` for total-sales and single-store forecast plots.

## What this sets up for AWS phase
Once SageMaker access is granted:
1. Upload `sagemaker_automl_ready.csv` to S3
2. Run SageMaker Autopilot / AutoML V2 (time-series forecasting) on the same data
3. Compare Autopilot's leaderboard models against this XGBoost baseline (746 MAE / 0.17 RMSPE)
4. Deploy best model to a SageMaker endpoint
5. Expose via API Gateway + add basic request logging/tracing

## Files in this project
```
demand_forecast/
├── data/
│   ├── train.csv, store.csv          # raw data
│   ├── merged.parquet                # cleaned & joined
│   └── sagemaker_automl_ready.csv    # AWS-upload-ready format
├── notebooks/
│   ├── 01_eda.py
│   └── 02_baseline_model.py
└── outputs/
    ├── baseline_results.json
    ├── xgb_baseline_model.json
    ├── actual_vs_predicted.png
    └── PROGRESS_SUMMARY.md
```
