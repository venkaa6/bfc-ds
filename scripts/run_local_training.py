#!/usr/bin/env python
"""Run the full training workflow locally."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from bfcds.data.redshift import RedshiftConfig, load_outcome_datasets
from bfcds.features.outcomes import build_outcome_features
from bfcds.models.training import TrainingConfig, compute_feature_importance, save_artifacts, train_model
from bfcds.utils.logging import configure_logging


DEFAULT_START = "2025-08-12 00:00:00"
DEFAULT_END = "2025-10-07 00:00:00"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "outcome",
        choices=[
            "mispicked_pieces",
            "shorted_pieces",
            "total_normal_pieces_returned",
            "total_pieces_picked",
            "mispick_rate",
            "short_rate",
            "return_rate",
        ],
        help="Target column",
    )
    parser.add_argument("--algorithm", default="random_forest", choices=["random_forest", "linear_regression"], help="Model algorithm")
    parser.add_argument("--output-dir", default="artifacts", help="Directory to store model artifacts")
    parser.add_argument("--start", default=DEFAULT_START, help="Start timestamp for queries")
    parser.add_argument("--end", default=DEFAULT_END, help="End timestamp for queries")
    parser.add_argument("--host", default=os.getenv("REDSHIFT_HOST"))
    parser.add_argument("--port", type=int, default=int(os.getenv("REDSHIFT_PORT", "5439")))
    parser.add_argument("--database", default=os.getenv("REDSHIFT_DATABASE"))
    parser.add_argument("--user", default=os.getenv("REDSHIFT_USER"))
    parser.add_argument("--password", default=os.getenv("REDSHIFT_PASSWORD"))
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()

    config = RedshiftConfig(
        host=args.host,
        port=args.port,
        database=args.database,
        user=args.user,
        password=args.password,
    )

    datasets = load_outcome_datasets(
        config,
        start_timestamp=args.start,
        end_timestamp=args.end,
    )

    feature_table = build_outcome_features(datasets)
    training_data = feature_table.dropna()

    training_config = TrainingConfig(outcome_column=args.outcome, algorithm=args.algorithm)
    results = train_model(training_data, training_config)
    importance_df = compute_feature_importance(results["pipeline"])

    save_artifacts(Path(args.output_dir), results["pipeline"], results["metrics"], importance_df)

    metrics_df = pd.DataFrame([results["metrics"]])
    print(metrics_df.to_markdown(index=False))


if __name__ == "__main__":
    main()
