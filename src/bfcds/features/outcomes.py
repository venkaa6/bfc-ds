"""Feature engineering for Dakota outcomes."""
from __future__ import annotations

import logging
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)


def build_outcome_features(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Combine aggregate outcome datasets into a modeling table.

    Parameters
    ----------
    datasets:
        Dictionary returned by :func:`bfcds.data.redshift.load_outcome_datasets`.
        Each value must contain a ``customer_id`` column and the metric column
        defined for that outcome.
    """

    if "picks" not in datasets:
        raise ValueError("The picks dataset is required to build outcome features.")

    feature_table = datasets["picks"].rename(columns={"total_pieces_picked": "total_pieces_picked"})
    feature_table = feature_table.set_index("customer_id")

    returns_df = datasets.get("returns")
    if returns_df is not None and not returns_df.empty:
        feature_table = feature_table.join(
            returns_df.set_index("customer_id").rename(
                columns={"total_normal_pieces_returned": "total_normal_pieces_returned"}
            ),
            how="left",
        )

    mispicks_df = datasets.get("mispicks")
    if mispicks_df is not None and not mispicks_df.empty:
        feature_table = feature_table.join(
            mispicks_df.set_index("customer_id").rename(columns={"mispicked_pieces": "mispicked_pieces"}),
            how="left",
        )

    shorts_df = datasets.get("shorts")
    if shorts_df is not None and not shorts_df.empty:
        feature_table = feature_table.join(
            shorts_df.set_index("customer_id").rename(columns={"shorted_pieces": "shorted_pieces"}),
            how="left",
        )

    feature_table.fillna(0, inplace=True)

    if "total_pieces_picked" in feature_table.columns and "mispicked_pieces" in feature_table.columns:
        feature_table["mispick_rate"] = (
            feature_table["mispicked_pieces"] / feature_table["total_pieces_picked"].replace({0: pd.NA})
        ).fillna(0)

    if "total_pieces_picked" in feature_table.columns and "total_normal_pieces_returned" in feature_table.columns:
        feature_table["return_rate"] = (
            feature_table["total_normal_pieces_returned"]
            / feature_table["total_pieces_picked"].replace({0: pd.NA})
        ).fillna(0)

    if "total_pieces_picked" in feature_table.columns and "shorted_pieces" in feature_table.columns:
        feature_table["short_rate"] = (
            feature_table["shorted_pieces"] / feature_table["total_pieces_picked"].replace({0: pd.NA})
        ).fillna(0)

    logger.info("Constructed feature table with %d customers and %d features", *feature_table.shape)
    return feature_table.reset_index()
