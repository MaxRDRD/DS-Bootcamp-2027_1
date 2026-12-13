"""Temporal leak-free train/validation split builder mirroring the test setup in DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from i2i_recsys.config import ANCHOR_WINDOW_US, DAY_US


def build_temporal_split(
    con: duckdb.DuckDBPyConnection,
    data_dir: str | Path,
    cutoff_us: int,
    max_queries: int | None = 35000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, set[int]]]:
    """Simulate test requests and 24h ground-truth first_text_message targets at `cutoff_us`.

    How this mirrors the real test problem without data leakage:
    - Anchor requests: unique (user_id, item_id) pairs with `view` in [cutoff_us - 6h, cutoff_us),
      where `item_id` is active in `catalog.parquet`.
    - Ground truth R_q: active items in `catalog.parquet` of the same `(microcat_id, region_id)`
      as anchor_item_id where the user sent `first_text_message` in [cutoff_us, cutoff_us + 24h),
      excluding `anchor_item_id` and any item the user already messaged BEFORE `cutoff_us`.
    - Only queries with |R_q| >= 1 are kept (NDCG=0/IDCG=0 otherwise), sampled deterministically
      by `user_id` hash when `max_queries` is set so a user never splits across sets.
    """
    data_path = Path(data_dir).resolve()
    catalog_pq = (data_path / "catalog.parquet").as_posix()
    history_pq = (data_path / "history.parquet").as_posix()

    # Mirror test setup: anchor views come from [cutoff - 6h, cutoff) and targets from [cutoff, cutoff + 24h)
    anchor_start = int(cutoff_us - ANCHOR_WINDOW_US)
    target_end = int(cutoff_us + DAY_US)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE split_anchors AS
        SELECT
            'r_' || CAST(h.user_id AS VARCHAR) || '_' || CAST(h.item_id AS VARCHAR) AS request_id,
            h.user_id,
            h.item_id AS anchor_item_id,
            MAX(h.event_time_offset_us) AS anchor_view_offset_us,
            c.microcat_id,
            c.region_id,
            c.location_id
        FROM read_parquet('{history_pq}') h
        INNER JOIN read_parquet('{catalog_pq}') c
            ON h.item_id = c.item_id
        WHERE h.event_type = 'view'
          AND h.event_time_offset_us >= {anchor_start}
          AND h.event_time_offset_us < {int(cutoff_us)}
        GROUP BY h.user_id, h.item_id, c.microcat_id, c.region_id, c.location_id;
        """
    )

    # Users who produced anchor views in [cutoff - 6h, cutoff)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE split_prev_msgs AS
        SELECT DISTINCT h.user_id, h.item_id
        FROM read_parquet('{history_pq}') h
        INNER JOIN (SELECT DISTINCT user_id FROM split_anchors) u
            ON h.user_id = u.user_id
        WHERE h.event_type = 'first_text_message'
          AND h.event_time_offset_us < {int(cutoff_us)};
        """
    )

    # Future valid first_text_message targets in [cutoff, cutoff + 24h)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE split_future_msgs AS
        SELECT DISTINCT
            h.user_id,
            h.item_id AS target_item_id,
            c.microcat_id,
            c.region_id
        FROM read_parquet('{history_pq}') h
        INNER JOIN (SELECT DISTINCT user_id FROM split_anchors) u
            ON h.user_id = u.user_id
        INNER JOIN read_parquet('{catalog_pq}') c
            ON h.item_id = c.item_id
        LEFT JOIN split_prev_msgs pm
            ON h.user_id = pm.user_id AND h.item_id = pm.item_id
        WHERE h.event_type = 'first_text_message'
          AND h.event_time_offset_us >= {int(cutoff_us)}
          AND h.event_time_offset_us < {target_end}
          AND pm.item_id IS NULL;
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE split_pairs AS
        SELECT
            a.request_id,
            a.user_id,
            a.anchor_item_id,
            a.anchor_view_offset_us,
            a.microcat_id,
            a.region_id,
            a.location_id,
            m.target_item_id
        FROM split_anchors a
        INNER JOIN split_future_msgs m
            ON a.user_id = m.user_id
           AND a.microcat_id = m.microcat_id
           AND a.region_id = m.region_id
        WHERE a.anchor_item_id != m.target_item_id;
        """
    )

    # Explicit ORDER BY ensures deterministic row order even when preserve_insertion_order=false
    pairs_df = con.execute(
        "SELECT * FROM split_pairs ORDER BY request_id ASC, target_item_id ASC;"
    ).df()
    # Cleanup temporary split tables
    con.execute("DROP TABLE IF EXISTS split_anchors;")
    con.execute("DROP TABLE IF EXISTS split_prev_msgs;")
    con.execute("DROP TABLE IF EXISTS split_future_msgs;")
    con.execute("DROP TABLE IF EXISTS split_pairs;")

    if pairs_df.empty:
        return pd.DataFrame(), {}

    req_cols = [
        "request_id",
        "user_id",
        "anchor_item_id",
        "anchor_view_offset_us",
        "microcat_id",
        "region_id",
        "location_id",
    ]
    requests_df = pairs_df[req_cols].drop_duplicates(subset=["request_id"]).reset_index(drop=True)

    # Deterministic user-grouped sampling so all requests of a given user stay together
    if max_queries is not None and len(requests_df) > max_queries:
        user_order = (
            requests_df[["user_id"]]
            .drop_duplicates()
            .assign(
                _h=lambda d: pd.util.hash_pandas_object(
                    d["user_id"].astype("int64") ^ int(seed), index=False
                )
            )
            .sort_values(["_h", "user_id"])
        )
        # Estimate cumulative queries per user and take prefix up to max_queries
        q_per_user = requests_df.groupby("user_id").size()
        user_order["q_cnt"] = user_order["user_id"].map(q_per_user)
        user_order["cum_q"] = user_order["q_cnt"].cumsum()
        keep_users = set(user_order[user_order["cum_q"] <= max_queries]["user_id"].tolist())
        if not keep_users:
            keep_users = {int(user_order.iloc[0]["user_id"])}
        requests_df = requests_df[requests_df["user_id"].isin(keep_users)].reset_index(drop=True)
        pairs_df = pairs_df[pairs_df["user_id"].isin(keep_users)].reset_index(drop=True)

    ground_truth: dict[str, set[int]] = (
        pairs_df.groupby("request_id")["target_item_id"]
        .apply(lambda s: set(int(x) for x in s))
        .to_dict()
    )
    return requests_df, ground_truth
