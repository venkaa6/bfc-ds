# Dakota Outcomes SageMaker Project

This document describes the high-level architecture of the SageMaker project that predicts operational outcomes (returns, mispicks, shorts, throughput) using data sourced from the Dakota Redshift cluster.

## Data Sources
- **Redshift** – The `dakota.selections_orders_returns` table is queried to build customer-level aggregates for picks, returns, mispicks, and shorts. Timestamp parameters control the time window.

## Processing & Feature Engineering
- Data extraction runs in a SageMaker Processing job (see `src/processing.py`).
- Aggregations are combined into a modeling table and augmented with ratio features such as mispick rate and short rate.

## Modeling
- Supports linear regression and random forest regressors implemented with scikit-learn.
- Feature importance is computed using the model's coefficients or feature importances.
- Artifacts are stored locally (during development) or uploaded to S3 as part of pipeline execution.

## Automation
- `scripts/create_sagemaker_pipeline.py` defines a minimal SageMaker Pipeline that orchestrates the processing/training step.
- Configuration defaults live in `config/pipeline_config.yaml` and can be overridden via CLI arguments.

## Repository Layout
- `src/bfcds/` – Python package with data, feature, model, and utility modules.
- `scripts/` – Command-line helpers for local experimentation and pipeline creation.
- `config/` – YAML configuration for pipeline defaults.
- `docs/` – Project documentation.
- `notebooks/` – (Reserved) Jupyter notebooks for exploratory analysis.
