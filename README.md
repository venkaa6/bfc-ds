# Dakota Outcomes SageMaker Project

This repository scaffolds an AWS SageMaker project for analyzing Dakota warehouse outcomes (returns, mispicks, shorts, throughput) using linear regression or random forest models. It provides repeatable data ingestion, feature engineering, and model training utilities that work both locally and within SageMaker.

## Project Structure

```
.
├── config/                 # Pipeline configuration defaults
├── docs/                   # Project documentation
├── notebooks/              # Reserved for exploratory notebooks
├── scripts/                # CLI entrypoints for local dev & pipeline creation
├── src/                    # Python package (bfcds) + SageMaker processing script
└── requirements.txt        # Python dependencies
```

## Getting Started

1. **Install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Set environment variables** for Redshift credentials (used locally and in SageMaker Processing jobs):
   ```bash
   export REDSHIFT_HOST=example.redshift.amazonaws.com
   export REDSHIFT_PORT=5439
   export REDSHIFT_DATABASE=dakota
   export REDSHIFT_USER=analytics
   export REDSHIFT_PASSWORD=super-secret
   ```

3. **Run local training** to validate the end-to-end workflow:
   ```bash
   python scripts/run_local_training.py mispicked_pieces --algorithm random_forest --output-dir artifacts
   ```

   The script pulls aggregates from Redshift, builds features, trains the model, and writes metrics, feature importance, and the trained pipeline to `artifacts/`.

4. **Generate a SageMaker pipeline definition** (optional):
   ```bash
   python scripts/create_sagemaker_pipeline.py \
     --role arn:aws:iam::123456789012:role/SageMakerExecutionRole \
     --job-prefix dakota-outcomes \
     --code-location s3://my-bucket/dakota-outcomes/code
   ```

   Upload the generated `pipeline_definition.json` through the SageMaker SDK or console to create/update the pipeline.

## Modeling Notes

- The project currently supports predicting any of the aggregated outcome columns (mispicks, shorts, returns, etc.).
- Feature importance is computed directly from the scikit-learn estimator and saved as `feature_importance.csv`.
- Use the ratio features (`mispick_rate`, `short_rate`, `return_rate`) to evaluate relative performance per customer.

## Extending the Project

- Add new SQL aggregations in `src/bfcds/data/redshift.py` and update `build_outcome_features` as needed.
- Customize model hyperparameters via the `TrainingConfig` dataclass in `src/bfcds/models/training.py`.
- Integrate additional SageMaker steps (model training, batch transform, etc.) by expanding `scripts/create_sagemaker_pipeline.py`.
