"""Stage-2 feature engineering inside DuckDB producing leak-free float32 matrices."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

FEATURE_COLS: tuple[str, ...] = (
    # Candidate source flags & retrieval heuristic
    "from_user_hist",
    "from_i2i_anchor",
    "from_i2i_user_recent",
    "from_pop_loc",
    "from_pop_reg",
    "num_sources",
    "retrieval_score",
    # Item-to-Item co-visitation with anchor_item_id
    "i2i_anchor_score",
    "i2i_anchor_cosine",
    "i2i_anchor_msg_score",
    "i2i_anchor_dir_score",
    "i2i_anchor_cnt",
    "i2i_anchor_rank",
    # Item-to-Item co-visitation with user's recent items
    "i2i_user_recent_score",
    "i2i_user_recent_hits",
    # User personal history with candidate
    "user_viewed_cand",
    "user_view_cnt_cand",
    "user_favorited_cand",
    "user_hist_score",
    "user_last_event_age_h",
    "user_cand_dt_to_anchor_h",
    # Geo signals
    "same_location",
    "user_loc_share",
    # Candidate popularity, conversion rates & freshness
    "cand_views_24h",
    "cand_views_7d",
    "cand_views_28d",
    "cand_favs_7d",
    "cand_msgs_7d",
    "cand_msgs_28d",
    "cand_msg_rate_7d",
    "cand_fav_rate_7d",
    "cand_trend_24h_vs_7d",
    "cand_last_seen_age_h",
    "cand_first_seen_age_h",
    "cand_pop_loc_rank",
    "cand_pop_reg_rank",
    # Anchor & User context
    "anchor_views_7d",
    "anchor_msgs_7d",
    "cand_to_anchor_views_ratio",
    "user_total_events_7d",
    "user_total_msgs_28d",
    "anchor_view_age_h",
)


def build_features_for_chunk(
    con: duckdb.DuckDBPyConnection,
    candidates_table: str,
    cutoff_us: int,
) -> pd.DataFrame:
    """Build Stage-2 ranking features for a candidates DuckDB table strictly prior to cutoff_us."""
    c_us = int(cutoff_us)
    query = f"""
        SELECT
            c.request_id,
            c.cand_item_id::INTEGER AS cand_item_id,
            c.from_user_hist::FLOAT AS from_user_hist,
            c.from_i2i_anchor::FLOAT AS from_i2i_anchor,
            c.from_i2i_user_recent::FLOAT AS from_i2i_user_recent,
            c.from_pop_loc::FLOAT AS from_pop_loc,
            c.from_pop_reg::FLOAT AS from_pop_reg,
            (
                c.from_user_hist + c.from_i2i_anchor + c.from_i2i_user_recent
                + c.from_pop_loc + c.from_pop_reg
            )::FLOAT AS num_sources,
            c.retrieval_score::FLOAT AS retrieval_score,

            COALESCE(p.co_score, 0.0)::FLOAT AS i2i_anchor_score,
            COALESCE(p.co_cosine, 0.0)::FLOAT AS i2i_anchor_cosine,
            COALESCE(p.co_msg_score, 0.0)::FLOAT AS i2i_anchor_msg_score,
            COALESCE(p.co_dir_score, 0.0)::FLOAT AS i2i_anchor_dir_score,
            COALESCE(p.co_cnt, 0)::FLOAT AS i2i_anchor_cnt,
            -- Missing ranks/ages use sentinel 999.0 so GBDT cleanly separates "absent" from rank 1
            COALESCE(p.i2i_rank, 999)::FLOAT AS i2i_anchor_rank,

            COALESCE(c.i2i_user_recent_score, 0.0)::FLOAT AS i2i_user_recent_score,
            COALESCE(c.i2i_user_recent_hits, 0)::FLOAT AS i2i_user_recent_hits,

            CASE WHEN uh.item_id IS NOT NULL THEN 1.0 ELSE 0.0 END::FLOAT AS user_viewed_cand,
            COALESCE(uh.user_view_cnt, 0)::FLOAT AS user_view_cnt_cand,
            CASE WHEN COALESCE(uh.user_fav_cnt, 0) > 0 THEN 1.0 ELSE 0.0 END::FLOAT AS user_favorited_cand,
            COALESCE(uh.user_hist_score, 0.0)::FLOAT AS user_hist_score,
            CASE WHEN uh.user_last_ts IS NULL THEN 999.0
                 ELSE GREATEST(({c_us} - uh.user_last_ts) / 3600000000.0, 0.0) END::FLOAT AS user_last_event_age_h,
            -- Session proximity: small delta means user compared candidate and anchor in the same session
            CASE WHEN uh.user_last_ts IS NULL THEN 999.0
                 ELSE ABS(r.anchor_view_offset_us - uh.user_last_ts) / 3600000000.0 END::FLOAT AS user_cand_dt_to_anchor_h,

            CASE WHEN sc.location_id = r.location_id THEN 1.0 ELSE 0.0 END::FLOAT AS same_location,
            COALESCE(uls.user_loc_share, 0.0)::FLOAT AS user_loc_share,

            COALESCE(sc.views_24h, 0)::FLOAT AS cand_views_24h,
            COALESCE(sc.views_7d, 0)::FLOAT AS cand_views_7d,
            COALESCE(sc.views_28d, 0)::FLOAT AS cand_views_28d,
            COALESCE(sc.favs_7d, 0)::FLOAT AS cand_favs_7d,
            COALESCE(sc.msgs_7d, 0)::FLOAT AS cand_msgs_7d,
            COALESCE(sc.msgs_28d, 0)::FLOAT AS cand_msgs_28d,
            -- Laplace-smoothed conversion rates (+10 views) prevent noisy 1/1 = 1.0 spikes on rare ads
            (COALESCE(sc.msgs_7d, 0)::DOUBLE / (COALESCE(sc.views_7d, 0) + 10.0))::FLOAT AS cand_msg_rate_7d,
            (COALESCE(sc.favs_7d, 0)::DOUBLE / (COALESCE(sc.views_7d, 0) + 10.0))::FLOAT AS cand_fav_rate_7d,
            -- Momentum ratio (>1 means accelerating interest over the last 24h vs 7d daily average)
            (COALESCE(sc.views_24h, 0)::DOUBLE * 7.0 / (COALESCE(sc.views_7d, 0) + 5.0))::FLOAT AS cand_trend_24h_vs_7d,
            COALESCE(sc.last_seen_age_h, 672.0)::FLOAT AS cand_last_seen_age_h,
            COALESCE(sc.first_seen_age_h, 672.0)::FLOAT AS cand_first_seen_age_h,
            COALESCE(pl.pop_loc_rank, 999)::FLOAT AS cand_pop_loc_rank,
            COALESCE(pr.pop_reg_rank, 999)::FLOAT AS cand_pop_reg_rank,

            COALESCE(sa.views_7d, 0)::FLOAT AS anchor_views_7d,
            COALESCE(sa.msgs_7d, 0)::FLOAT AS anchor_msgs_7d,
            ((COALESCE(sc.views_7d, 0) + 1.0)::DOUBLE / (COALESCE(sa.views_7d, 0) + 1.0))::FLOAT AS cand_to_anchor_views_ratio,
            COALESCE(us.user_total_events_7d, 0)::FLOAT AS user_total_events_7d,
            COALESCE(us.user_total_msgs_28d, 0)::FLOAT AS user_total_msgs_28d,
            GREATEST(({c_us} - r.anchor_view_offset_us) / 3600000000.0, 0.0)::FLOAT AS anchor_view_age_h
        FROM {candidates_table} c
        INNER JOIN req_enriched r
            ON c.request_id = r.request_id
        INNER JOIN item_stats sc
            ON c.cand_item_id = sc.item_id
        LEFT JOIN item_stats sa
            ON r.anchor_item_id = sa.item_id
        LEFT JOIN i2i_pairs p
            ON r.anchor_item_id = p.seed_item_id
           AND c.cand_item_id = p.cand_item_id
        LEFT JOIN user_item_hist uh
            ON r.user_id = uh.user_id
           AND c.cand_item_id = uh.item_id
        LEFT JOIN user_stats us
            ON r.user_id = us.user_id
        LEFT JOIN user_loc_share uls
            ON r.user_id = uls.user_id
           AND sc.location_id = uls.location_id
        LEFT JOIN pop_loc_top pl
            ON c.cand_item_id = pl.item_id
           AND r.microcat_id = pl.microcat_id
           AND r.region_id = pl.region_id
           AND r.location_id = pl.location_id
        LEFT JOIN pop_reg_top pr
            ON c.cand_item_id = pr.item_id
           AND r.microcat_id = pr.microcat_id
           AND r.region_id = pr.region_id
        ORDER BY c.request_id ASC, c.cand_item_id ASC;
    """
    df = con.execute(query).df()
    for col in FEATURE_COLS:
        df[col] = df[col].astype(np.float32)
    return df
