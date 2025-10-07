"""Utilities for extracting data from Redshift for the Dakota outcomes project.

The module exposes a thin wrapper around :mod:`psycopg2` that returns
:class:`pandas.DataFrame` objects.  It is designed to be imported by both
standalone scripts (e.g. local experimentation) and SageMaker Processing
scripts.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

import pandas as pd
import psycopg2
from psycopg2.extras import RealDictCursor

logger = logging.getLogger(__name__)


@dataclass
class RedshiftConfig:
    """Connection information for the Redshift cluster."""

    host: str
    port: int
    database: str
    user: str
    password: str
    sslmode: str = "require"

    def as_kwargs(self) -> Dict[str, Any]:
        """Return a ``psycopg2`` compatible dictionary."""

        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.database,
            "user": self.user,
            "password": self.password,
            "sslmode": self.sslmode,
        }


def execute_query(query: str, config: RedshiftConfig, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Execute a SQL query and return the results as a DataFrame.

    Parameters
    ----------
    query:
        The SQL query to execute.  Parameter placeholders must follow the
        ``psycopg2`` ``%(name)s`` convention.
    config:
        The :class:`RedshiftConfig` defining the cluster connection.
    params:
        Optional dictionary of query parameters.
    """

    logger.info("Executing query against Redshift", extra={"query": query})
    with psycopg2.connect(**config.as_kwargs()) as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(query, params or {})
            records = cursor.fetchall()

    df = pd.DataFrame.from_records(records)
    logger.debug("Query returned %d rows", len(df))
    return df


def _date_params(start_timestamp: str, end_timestamp: str) -> Dict[str, str]:
    return {"start_ts": start_timestamp, "end_ts": end_timestamp}


PICKS_QUERY = """
SELECT
    customer_id,
    SUM(pick_quantity) AS total_pieces_picked
FROM dakota.selections_orders_returns
WHERE
    merge_label_flag IS FALSE
    AND date >= %(start_ts)s
    AND date < %(end_ts)s
GROUP BY customer_id
"""

RETURNS_QUERY = """
SELECT
    customer_id,
    SUM(return_normal_pieces) AS total_normal_pieces_returned
FROM dakota.selections_orders_returns
WHERE
    merge_label_flag IS FALSE
    AND date >= %(start_ts)s
    AND date < %(end_ts)s
GROUP BY customer_id
"""

MISPICKS_QUERY = """
SELECT
    customer_id,
    SUM(
        CASE
            WHEN (
                return_description ILIKE '%%mis%%pick%%'
                OR return_description ILIKE 'wrong%% ship%%'
                OR return_description ILIKE '%%pick%%err%%'
                OR return_description ILIKE '%%wrong%%item%%'
                OR return_description ILIKE 'mis%%pull%%'
            )
            THEN CAST(return_normal_pieces AS INTEGER)
            ELSE 0
        END
    ) AS mispicked_pieces
FROM dakota.selections_orders_returns
WHERE
    merge_label_flag IS FALSE
    AND date >= %(start_ts)s
    AND date < %(end_ts)s
GROUP BY customer_id
"""

SHORTS_QUERY = """
SELECT
    customer_id,
    SUM(
        CASE
            WHEN (
                return_description ILIKE '%%short%%'
                OR return_description ILIKE '%%missing%%'
            )
            THEN CAST(return_normal_pieces AS INTEGER)
            ELSE 0
        END
    ) AS shorted_pieces
FROM dakota.selections_orders_returns
WHERE
    merge_label_flag IS FALSE
    AND date >= %(start_ts)s
    AND date < %(end_ts)s
GROUP BY customer_id
"""


def load_outcome_datasets(
    config: RedshiftConfig,
    *,
    start_timestamp: str,
    end_timestamp: str,
    outcomes: Optional[Iterable[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Load outcome-specific aggregates from Redshift.

    Parameters
    ----------
    config:
        Cluster connection information.
    start_timestamp, end_timestamp:
        ISO formatted timestamps bounding the query window (inclusive of the
        start, exclusive of the end).
    outcomes:
        Optional iterable with a subset of ``{"picks", "returns", "mispicks"}``.
        If omitted, all known outcomes are returned.
    """

    available_queries = {
        "picks": (PICKS_QUERY, "total_pieces_picked"),
        "returns": (RETURNS_QUERY, "total_normal_pieces_returned"),
        "mispicks": (MISPICKS_QUERY, "mispicked_pieces"),
        "shorts": (SHORTS_QUERY, "shorted_pieces"),
    }

    selected = set(outcomes or available_queries)
    unknown = selected - set(available_queries)
    if unknown:
        raise ValueError(f"Unsupported outcomes requested: {unknown}")

    params = _date_params(start_timestamp, end_timestamp)
    datasets: Dict[str, pd.DataFrame] = {}
    for outcome, (query, metric_name) in available_queries.items():
        if outcome not in selected:
            continue
        df = execute_query(query, config=config, params=params)
        if not df.empty:
            df[metric_name] = pd.to_numeric(df[metric_name], errors="coerce").fillna(0)
        datasets[outcome] = df
        logger.info("Loaded %s dataset with %d rows", outcome, len(df))

    return datasets
