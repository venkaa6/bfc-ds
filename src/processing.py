#!/usr/bin/env python
"""Entry point for SageMaker Processing jobs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from bfcds.data.redshift import RedshiftConfig, load_outcome_datasets
from bfcds.features.outcomes import build_outcome_features
from bfcds.models.training import TrainingConfig, compute_feature_importance, save_artifacts, train_model
from bfcds.utils.logging import configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument(
        "--outcome",
        default="mispicked_pieces",
        choices=[
            "mispicked_pieces",
            "shorted_pieces",
            "total_normal_pieces_returned",
            "total_pieces_picked",
            "mispick_rate",
            "short_rate",
            "return_rate",
        ],
    )
    parser.add_argument("--algorithm", default="random_forest")
    parser.add_argument("--output-dir", default="/opt/ml/processing/output")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()

    config = RedshiftConfig(
        host=os.environ["REDSHIFT_HOST"],
        port=int(os.environ.get("REDSHIFT_PORT", "5439")),
        database=os.environ["REDSHIFT_DATABASE"],
        user=os.environ["REDSHIFT_USER"],
        password=os.environ["REDSHIFT_PASSWORD"],
    )

    datasets = load_outcome_datasets(
        config,
        start_timestamp=args.start,
        end_timestamp=args.end,
    )

    feature_table = build_outcome_features(datasets)
    training_config = TrainingConfig(outcome_column=args.outcome, algorithm=args.algorithm)
    results = train_model(feature_table, training_config)
    feature_importance = compute_feature_importance(results["pipeline"])

    save_artifacts(Path(args.output_dir), results["pipeline"], results["metrics"], feature_importance)


if __name__ == "__main__":
    main()
