"""Stage-1 multi-source candidate generation and Recall@K diagnostics in DuckDB."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd

from i2i_recsys.config import CandidatesConfig, DAY_US, HOUR_US

logger = logging.getLogger(__name__)


def drop_cutoff_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Clean up temporary cutoff tables if reusing the same DuckDB connection."""
    for tbl in (
        "active_catalog",
        "req_enriched",
        "req_users",
        "user_messaged",
        "item_stats",
        "pop_loc_top",
        "pop_reg_top",
        "user_item_hist",
        "user_stats",
        "user_loc_share",
        "i2i_pairs",
        "chunk_candidates",
    ):
        con.execute(f"DROP TABLE IF EXISTS {tbl};")


def prepare_cutoff_tables(
    con: duckdb.DuckDBPyConnection,
    data_dir: str | Path,
    cutoff_us: int,
    requests_df: pd.DataFrame,
    cfg: CandidatesConfig,
    cache_dir: str | Path | None = None,
) -> None:
    """Materialize leak-free historical tables (< cutoff_us) in DuckDB for candidate retrieval & features."""
    drop_cutoff_tables(con)

    data_path = Path(data_dir).resolve()
    catalog_pq = (data_path / "catalog.parquet").as_posix()
    history_pq = (data_path / "history.parquet").as_posix()
    cache_path = Path(cache_dir).resolve() if cache_dir is not None else (data_path / "artifacts" / "cache")
    cache_path.mkdir(parents=True, exist_ok=True)
    user_hist_pq = (cache_path / f"user_item_hist_{int(cutoff_us)}.parquet").as_posix()
    i2i_raw_pq = (cache_path / f"i2i_raw_{int(cutoff_us)}.parquet").as_posix()

    c_us = int(cutoff_us)
    w_24h = c_us - DAY_US
    w_7d = c_us - 7 * DAY_US
    w_28d = c_us - 28 * DAY_US
    w_i2i = c_us - int(cfg.i2i_window_days) * DAY_US
    covisit_us = int(cfg.co_visit_window_hours) * HOUR_US

    logger.info("Loading active catalog into DuckDB...")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE active_catalog AS
        SELECT
            item_id::INTEGER AS item_id,
            microcat_id::INTEGER AS microcat_id,
            location_id::INTEGER AS location_id,
            region_id::INTEGER AS region_id
        FROM read_parquet('{catalog_pq}');
        """
    )

    # Register incoming requests and enrich with anchor metadata from active_catalog
    req_base = requests_df[
        ["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]
    ].copy()
    con.register("_req_input_view", req_base)
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE req_enriched AS
        SELECT
            r.request_id::VARCHAR AS request_id,
            r.user_id::INTEGER AS user_id,
            r.anchor_item_id::INTEGER AS anchor_item_id,
            r.anchor_view_offset_us::BIGINT AS anchor_view_offset_us,
            c.microcat_id,
            c.region_id,
            c.location_id
        FROM _req_input_view r
        INNER JOIN active_catalog c
            ON r.anchor_item_id = c.item_id;
        """
    )
    con.unregister("_req_input_view")

    con.execute("CREATE OR REPLACE TEMP TABLE req_users AS SELECT DISTINCT user_id FROM req_enriched;")

    # 1. Blacklist of (user_id, item_id) pairs where user already sent first_text_message < cutoff
    logger.info("Extracting user_messaged blacklist (< %d)...", c_us)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE user_messaged AS
        SELECT DISTINCT
            h.user_id::INTEGER AS user_id,
            h.item_id::INTEGER AS item_id
        FROM read_parquet('{history_pq}') h
        SEMI JOIN req_users u
            ON h.user_id = u.user_id
        WHERE h.event_type = 'first_text_message'
          AND h.event_time_offset_us < {c_us};
        """
    )

    # 2. User-level and (user, item) history strictly for target request users (computed FIRST to keep RAM low)
    logger.info("Computing user_item_hist and user_stats...")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _user_events_raw AS
        SELECT
            h.user_id::INTEGER AS user_id,
            h.item_id::INTEGER AS item_id,
            h.event_type,
            h.event_time_offset_us::BIGINT AS ts,
            c.microcat_id,
            c.region_id,
            c.location_id
        FROM read_parquet('{history_pq}') h
        SEMI JOIN req_users u
            ON h.user_id = u.user_id
        INNER JOIN active_catalog c
            ON h.item_id = c.item_id
        WHERE h.event_time_offset_us < {c_us};
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE user_item_hist AS
        SELECT
            user_id,
            item_id,
            microcat_id,
            region_id,
            location_id,
            SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END)::INTEGER AS user_view_cnt,
            SUM(CASE WHEN event_type = 'favorite' THEN 1 ELSE 0 END)::INTEGER AS user_fav_cnt,
            MAX(ts)::BIGINT AS user_last_ts,
            MIN(ts)::BIGINT AS user_first_ts,
            -- Exponential 7-day decay weights recent views/favorites higher (favorite = 5x view);
            -- rounding DOUBLE sum to 5 decimals eliminates multi-threaded float addition drift
            ROUND(
                SUM(
                    (CASE WHEN event_type = 'favorite' THEN 5.0
                          WHEN event_type = 'view' THEN 1.0
                          ELSE 0.0 END)
                    * EXP(-GREATEST({c_us} - ts, 0) / (7.0 * 86400000000.0))
                )::DOUBLE,
                5
            )::FLOAT AS user_hist_score
        FROM _user_events_raw
        WHERE event_type IN ('view', 'favorite')
        GROUP BY user_id, item_id, microcat_id, region_id, location_id;
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE user_stats AS
        SELECT
            user_id,
            SUM(CASE WHEN ts >= {w_7d} THEN 1 ELSE 0 END)::INTEGER AS user_total_events_7d,
            SUM(CASE WHEN event_type = 'first_text_message' THEN 1 ELSE 0 END)::INTEGER AS user_total_msgs_28d,
            COUNT(*)::INTEGER AS user_total_events_28d
        FROM _user_events_raw
        GROUP BY user_id;
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE user_loc_share AS
        SELECT
            e.user_id,
            e.location_id,
            (COUNT(*)::DOUBLE / GREATEST(MAX(s.user_total_events_28d), 1))::FLOAT AS user_loc_share
        FROM _user_events_raw e
        INNER JOIN user_stats s
            ON e.user_id = s.user_id
        GROUP BY e.user_id, e.location_id;
        """
    )
    con.execute("DROP TABLE IF EXISTS _user_events_raw;")

    # Build target seeds now and spill user_item_hist to Parquet temporarily so i2i has maximal RAM headroom
    # (prevents OOM on 16GB RAM when holding 18.7M item_stats + 103M-row co-visitation simultaneously)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _target_seeds AS
        SELECT DISTINCT anchor_item_id AS seed_item_id FROM req_enriched
        UNION
        SELECT DISTINCT item_id AS seed_item_id
        FROM (
            SELECT
                user_id,
                item_id,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id, microcat_id, region_id
                    ORDER BY user_last_ts DESC, item_id ASC
                ) AS rn
            FROM user_item_hist
        ) t
        -- +1 guarantees every G3 seed after excluding anchor_item_id is covered regardless of batch size
        WHERE rn <= {int(cfg.g3_recent_seeds) + 1};
        """
    )
    con.execute(f"COPY user_item_hist TO '{user_hist_pq}' (FORMAT PARQUET);")
    con.execute("DROP TABLE IF EXISTS user_item_hist;")

    # 3. Item-to-Item Co-visitation graph (run while item_stats & user_item_hist are NOT in RAM).
    # Pre-filtering to only (user, catalog microcat, catalog region) tuples that touched a target seed cuts the
    # subsequent 103M-row self-join by >20x without losing any valid neighbor of our seeds.
    # Using canonical active_catalog (c.microcat_id, c.region_id) avoids ~480K history-vs-catalog region drift rows.
    logger.info("Building i2i_pairs co-visitation graph over %d-day window...", cfg.i2i_window_days)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _seed_user_cats AS
        SELECT DISTINCT
            h.user_id::INTEGER AS user_id,
            c.microcat_id::INTEGER AS microcat_id,
            c.region_id::INTEGER AS region_id
        FROM read_parquet('{history_pq}') h
        SEMI JOIN _target_seeds s
            ON h.item_id = s.seed_item_id
        INNER JOIN active_catalog c
            ON h.item_id = c.item_id
        WHERE h.event_time_offset_us >= {w_i2i}
          AND h.event_time_offset_us < {c_us};
        """
    )

    con.execute("CREATE OR REPLACE TEMP TABLE _seed_users AS SELECT DISTINCT user_id FROM _seed_user_cats;")

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _user_cat_events AS
        SELECT
            h.user_id::INTEGER AS user_id,
            c.microcat_id,
            c.region_id,
            h.item_id::INTEGER AS item_id,
            MAX(
                CASE h.event_type
                    WHEN 'first_text_message' THEN 4.0
                    WHEN 'favorite' THEN 2.5
                    ELSE 1.0
                END
            )::FLOAT AS item_weight,
            MAX(CASE WHEN h.event_type IN ('first_text_message', 'favorite') THEN 1 ELSE 0 END)::TINYINT AS has_msg_or_fav,
            MAX(h.event_time_offset_us)::BIGINT AS last_ts
        FROM read_parquet('{history_pq}') h
        SEMI JOIN _seed_users su
            ON h.user_id = su.user_id
        INNER JOIN active_catalog c
            ON h.item_id = c.item_id
        SEMI JOIN _seed_user_cats suc
            ON h.user_id = suc.user_id
           AND c.microcat_id = suc.microcat_id
           AND c.region_id = suc.region_id
        WHERE h.event_time_offset_us >= {w_i2i}
          AND h.event_time_offset_us < {c_us}
        GROUP BY h.user_id, c.microcat_id, c.region_id, h.item_id
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY h.user_id, c.microcat_id, c.region_id
            ORDER BY MAX(h.event_time_offset_us) DESC, h.item_id ASC
        ) <= {int(cfg.max_items_per_user_cat)};
        """
    )
    con.execute("DROP TABLE IF EXISTS _seed_users;")
    con.execute("DROP TABLE IF EXISTS _seed_user_cats;")

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _user_cat_counts AS
        SELECT
            user_id,
            microcat_id,
            region_id,
            COUNT(*)::INTEGER AS user_cat_cnt
        FROM _user_cat_events
        GROUP BY user_id, microcat_id, region_id;
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _seed_events AS
        SELECT u.*
        FROM _user_cat_events u
        SEMI JOIN _target_seeds s
            ON u.item_id = s.seed_item_id;
        """
    )
    con.execute("DROP TABLE IF EXISTS _target_seeds;")

    con.execute(
        f"""
        COPY (
            SELECT
                a.item_id AS seed_item_id,
                b.item_id AS cand_item_id,
                COUNT(*)::INTEGER AS co_cnt,
                -- IUF (1 / ln(2 + user_cat_cnt)) down-weights power-users/bots; 6h decay rewards same-session pairs
                ROUND(
                    SUM(
                        (1.0 / LN(2.0 + uc.user_cat_cnt))
                        * b.item_weight
                        * SQRT(a.item_weight)
                        * (1.0 / (1.0 + ABS(a.last_ts - b.last_ts) / (6.0 * 3600000000.0)))
                    )::DOUBLE,
                    5
                )::FLOAT AS co_score,
                ROUND(
                    SUM(
                        CASE WHEN b.has_msg_or_fav = 1
                             THEN (1.0 / LN(2.0 + uc.user_cat_cnt)) * b.item_weight
                             ELSE 0.0 END
                    )::DOUBLE,
                    5
                )::FLOAT AS co_msg_score,
                ROUND(
                    SUM(
                        CASE WHEN b.last_ts > a.last_ts
                             THEN (1.0 / LN(2.0 + uc.user_cat_cnt)) * b.item_weight
                             ELSE 0.0 END
                    )::DOUBLE,
                    5
                )::FLOAT AS co_dir_score
            FROM _seed_events a
            INNER JOIN _user_cat_events b
                ON a.user_id = b.user_id
               AND a.microcat_id = b.microcat_id
               AND a.region_id = b.region_id
               AND a.item_id != b.item_id
               AND ABS(a.last_ts - b.last_ts) <= {covisit_us}
            INNER JOIN _user_cat_counts uc
                ON a.user_id = uc.user_id
               AND a.microcat_id = uc.microcat_id
               AND a.region_id = uc.region_id
            GROUP BY a.item_id, b.item_id
        ) TO '{i2i_raw_pq}' (FORMAT PARQUET);
        """
    )
    for tmp in ("_user_cat_events", "_user_cat_counts", "_seed_events"):
        con.execute(f"DROP TABLE IF EXISTS {tmp};")

    # 4. Active item statistics strictly before cutoff_us
    logger.info("Computing active item_stats (< %d)...", c_us)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _item_agg AS
        SELECT
            h.item_id::INTEGER AS item_id,
            SUM(CASE WHEN h.event_type = 'view' AND h.event_time_offset_us >= {w_24h} THEN 1 ELSE 0 END)::INTEGER AS views_24h,
            SUM(CASE WHEN h.event_type = 'view' AND h.event_time_offset_us >= {w_7d} THEN 1 ELSE 0 END)::INTEGER AS views_7d,
            SUM(CASE WHEN h.event_type = 'view' AND h.event_time_offset_us >= {w_28d} THEN 1 ELSE 0 END)::INTEGER AS views_28d,
            SUM(CASE WHEN h.event_type = 'favorite' AND h.event_time_offset_us >= {w_7d} THEN 1 ELSE 0 END)::INTEGER AS favs_7d,
            SUM(CASE WHEN h.event_type = 'favorite' AND h.event_time_offset_us >= {w_28d} THEN 1 ELSE 0 END)::INTEGER AS favs_28d,
            SUM(CASE WHEN h.event_type = 'first_text_message' AND h.event_time_offset_us >= {w_7d} THEN 1 ELSE 0 END)::INTEGER AS msgs_7d,
            SUM(CASE WHEN h.event_type = 'first_text_message' AND h.event_time_offset_us >= {w_28d} THEN 1 ELSE 0 END)::INTEGER AS msgs_28d,
            MAX(h.event_time_offset_us)::BIGINT AS last_seen_ts,
            MIN(h.event_time_offset_us)::BIGINT AS first_seen_ts
        FROM read_parquet('{history_pq}') h
        SEMI JOIN active_catalog c
            ON h.item_id = c.item_id
        WHERE h.event_time_offset_us < {c_us}
        GROUP BY h.item_id;
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE item_stats AS
        SELECT
            c.item_id,
            c.microcat_id,
            c.location_id,
            c.region_id,
            COALESCE(a.views_24h, 0) AS views_24h,
            COALESCE(a.views_7d, 0) AS views_7d,
            COALESCE(a.views_28d, 0) AS views_28d,
            COALESCE(a.favs_7d, 0) AS favs_7d,
            COALESCE(a.favs_28d, 0) AS favs_28d,
            COALESCE(a.msgs_7d, 0) AS msgs_7d,
            COALESCE(a.msgs_28d, 0) AS msgs_28d,
            CASE WHEN a.last_seen_ts IS NULL THEN 672.0
                 ELSE ({c_us} - a.last_seen_ts) / 3600000000.0 END::FLOAT AS last_seen_age_h,
            CASE WHEN a.first_seen_ts IS NULL THEN 672.0
                 ELSE ({c_us} - a.first_seen_ts) / 3600000000.0 END::FLOAT AS first_seen_age_h,
            (
                COALESCE(a.msgs_7d, 0) * 5.0
                + COALESCE(a.favs_7d, 0) * 2.0
                + COALESCE(a.views_24h, 0) * 0.8
                + COALESCE(a.views_7d, 0) * 0.25
            )::FLOAT AS pop_score
        FROM active_catalog c
        LEFT JOIN _item_agg a
            ON c.item_id = a.item_id;
        """
    )
    con.execute("DROP TABLE IF EXISTS _item_agg;")

    # 5. Top popular active items per (microcat, region, location) and (microcat, region)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE pop_loc_top AS
        SELECT
            item_id,
            microcat_id,
            region_id,
            location_id,
            pop_score,
            ROW_NUMBER() OVER (
                PARTITION BY microcat_id, region_id, location_id
                ORDER BY pop_score DESC, views_28d DESC, item_id ASC
            )::INTEGER AS pop_loc_rank
        FROM item_stats
        QUALIFY pop_loc_rank <= {int(cfg.top_pop_loc)};
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE pop_reg_top AS
        SELECT
            item_id,
            microcat_id,
            region_id,
            location_id,
            pop_score,
            ROW_NUMBER() OVER (
                PARTITION BY microcat_id, region_id
                ORDER BY pop_score DESC, views_28d DESC, item_id ASC
            )::INTEGER AS pop_reg_rank
        FROM item_stats
        QUALIFY pop_reg_rank <= {int(cfg.top_pop_reg)};
        """
    )

    # 6. Finalize cosine-normalized i2i_pairs and restore user_item_hist
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE i2i_pairs AS
        SELECT
            r.seed_item_id,
            r.cand_item_id,
            r.co_cnt,
            r.co_score,
            r.co_msg_score,
            r.co_dir_score,
            -- Cosine normalization penalizes ultra-popular items that co-occur with everything by chance
            ROUND(
                (r.co_score / SQRT((COALESCE(sa.views_28d, 0) + 5.0) * (COALESCE(sb.views_28d, 0) + 5.0)))::DOUBLE,
                6
            )::FLOAT AS co_cosine,
            ROW_NUMBER() OVER (
                PARTITION BY r.seed_item_id
                ORDER BY
                    ROUND(
                        (r.co_score / SQRT((COALESCE(sa.views_28d, 0) + 5.0) * (COALESCE(sb.views_28d, 0) + 5.0)))::DOUBLE,
                        6
                    ) DESC,
                    r.co_cnt DESC,
                    r.cand_item_id ASC
            )::INTEGER AS i2i_rank
        FROM read_parquet('{i2i_raw_pq}') r
        LEFT JOIN item_stats sa
            ON r.seed_item_id = sa.item_id
        LEFT JOIN item_stats sb
            ON r.cand_item_id = sb.item_id
        QUALIFY i2i_rank <= {int(cfg.top_i2i_neighbors)};
        """
    )
    con.execute(f"CREATE OR REPLACE TEMP TABLE user_item_hist AS SELECT * FROM read_parquet('{user_hist_pq}');")

    for p_str in (user_hist_pq, i2i_raw_pq):
        try:
            Path(p_str).unlink(missing_ok=True)
        except OSError:
            pass

    n_pairs = con.execute("SELECT COUNT(*) FROM i2i_pairs;").fetchall()[0][0]
    logger.info("Prepared cutoff tables cleanly. i2i_pairs count=%s", f"{n_pairs:,}")


def generate_candidates_for_chunk(
    con: duckdb.DuckDBPyConnection,
    req_chunk_df: pd.DataFrame,
    cfg: CandidatesConfig,
    table_name: str = "chunk_candidates",
) -> None:
    """Generate top-K valid candidates for a chunk of requests into a DuckDB TEMP TABLE."""
    req_base = req_chunk_df[["request_id"]].copy()
    con.register("_chunk_req_ids", req_base)
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _chunk_req AS
        SELECT r.*
        FROM req_enriched r
        INNER JOIN _chunk_req_ids cr
            ON r.request_id = cr.request_id;
        """
    )
    con.unregister("_chunk_req_ids")

    # G1: User's own recent viewed/favorited items in the same (microcat_id, region_id)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _cand_g1 AS
        SELECT
            r.request_id,
            uh.item_id AS cand_item_id,
            uh.user_hist_score AS g1_score,
            1 AS from_user_hist
        FROM _chunk_req r
        INNER JOIN user_item_hist uh
            ON r.user_id = uh.user_id
           AND r.microcat_id = uh.microcat_id
           AND r.region_id = uh.region_id
           AND uh.item_id != r.anchor_item_id
        LEFT JOIN user_messaged um
            ON r.user_id = um.user_id AND uh.item_id = um.item_id
        WHERE um.item_id IS NULL
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY r.request_id
            ORDER BY uh.user_hist_score DESC, uh.item_id ASC
        ) <= {int(cfg.g1_user_hist_limit)};
        """
    )

    # G2: i2i co-visitation neighbors of anchor_item_id
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _cand_g2 AS
        SELECT
            r.request_id,
            p.cand_item_id,
            p.co_cosine AS g2_score,
            1 AS from_i2i_anchor
        FROM _chunk_req r
        INNER JOIN i2i_pairs p
            ON r.anchor_item_id = p.seed_item_id
        INNER JOIN active_catalog c
            ON p.cand_item_id = c.item_id
           AND c.microcat_id = r.microcat_id
           AND c.region_id = r.region_id
        LEFT JOIN user_messaged um
            ON r.user_id = um.user_id AND p.cand_item_id = um.item_id
        WHERE p.cand_item_id != r.anchor_item_id
          AND um.item_id IS NULL
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY r.request_id
            ORDER BY p.co_cosine DESC, p.cand_item_id ASC
        ) <= {int(cfg.g2_i2i_anchor_limit)};
        """
    )

    # G3: i2i neighbors of user's top-3 recent items in the same (microcat_id, region_id)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _user_recent_seeds AS
        SELECT
            r.request_id,
            r.user_id,
            r.anchor_item_id,
            r.microcat_id,
            r.region_id,
            uh.item_id AS seed_item_id
        FROM _chunk_req r
        INNER JOIN user_item_hist uh
            ON r.user_id = uh.user_id
           AND r.microcat_id = uh.microcat_id
           AND r.region_id = uh.region_id
           AND uh.item_id != r.anchor_item_id
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY r.request_id
            ORDER BY uh.user_last_ts DESC, uh.item_id ASC
        ) <= {int(cfg.g3_recent_seeds)};
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _cand_g3 AS
        SELECT
            s.request_id,
            p.cand_item_id,
            ROUND(SUM(p.co_cosine)::DOUBLE, 6)::DOUBLE AS i2i_user_recent_score,
            COUNT(*)::INTEGER AS i2i_user_recent_hits,
            1 AS from_i2i_user_recent
        FROM _user_recent_seeds s
        INNER JOIN i2i_pairs p
            ON s.seed_item_id = p.seed_item_id
        INNER JOIN active_catalog c
            ON p.cand_item_id = c.item_id
           AND c.microcat_id = s.microcat_id
           AND c.region_id = s.region_id
        LEFT JOIN user_messaged um
            ON s.user_id = um.user_id AND p.cand_item_id = um.item_id
        WHERE p.cand_item_id != s.anchor_item_id
          AND um.item_id IS NULL
        GROUP BY s.request_id, p.cand_item_id
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY s.request_id
            ORDER BY ROUND(SUM(p.co_cosine)::DOUBLE, 6) DESC, COUNT(*) DESC, p.cand_item_id ASC
        ) <= {int(cfg.g3_i2i_recent_limit)};
        """
    )

    # G4a: Top popular in same location_id (83.8% of future messages share anchor's location!)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _cand_g4_loc AS
        SELECT
            r.request_id,
            pl.item_id AS cand_item_id,
            pl.pop_score AS g4_pop_score,
            1 AS from_pop_loc
        FROM _chunk_req r
        INNER JOIN pop_loc_top pl
            ON r.microcat_id = pl.microcat_id
           AND r.region_id = pl.region_id
           AND r.location_id = pl.location_id
        LEFT JOIN user_messaged um
            ON r.user_id = um.user_id AND pl.item_id = um.item_id
        WHERE pl.item_id != r.anchor_item_id
          AND um.item_id IS NULL
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY r.request_id
            ORDER BY pl.pop_loc_rank ASC
        ) <= {int(cfg.g4_pop_loc_limit)};
        """
    )

    # G4b: Top popular in same region_id (fallback)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _cand_g4_reg AS
        SELECT
            r.request_id,
            pr.item_id AS cand_item_id,
            pr.pop_score AS g4_pop_score,
            1 AS from_pop_reg
        FROM _chunk_req r
        INNER JOIN pop_reg_top pr
            ON r.microcat_id = pr.microcat_id
           AND r.region_id = pr.region_id
        LEFT JOIN user_messaged um
            ON r.user_id = um.user_id AND pr.item_id = um.item_id
        WHERE pr.item_id != r.anchor_item_id
          AND um.item_id IS NULL
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY r.request_id
            ORDER BY pr.pop_reg_rank ASC
        ) <= {int(cfg.g4_pop_reg_limit)};
        """
    )

    # Union all sources, deduplicate per (request_id, cand_item_id), compute heuristic retrieval_score
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _cand_union AS
        SELECT request_id, cand_item_id,
               g1_score, 0.0::DOUBLE AS g2_score, 0.0::DOUBLE AS g3_score, 0 AS g3_hits,
               from_user_hist, 0 AS from_i2i_anchor, 0 AS from_i2i_user_recent, 0 AS from_pop_loc, 0 AS from_pop_reg
        FROM _cand_g1
        UNION ALL
        SELECT request_id, cand_item_id,
               0.0::DOUBLE, g2_score, 0.0::DOUBLE, 0,
               0, from_i2i_anchor, 0, 0, 0
        FROM _cand_g2
        UNION ALL
        SELECT request_id, cand_item_id,
               0.0::DOUBLE, 0.0::DOUBLE, i2i_user_recent_score, i2i_user_recent_hits,
               0, 0, from_i2i_user_recent, 0, 0
        FROM _cand_g3
        UNION ALL
        SELECT request_id, cand_item_id,
               0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0,
               0, 0, 0, from_pop_loc, 0
        FROM _cand_g4_loc
        UNION ALL
        SELECT request_id, cand_item_id,
               0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0,
               0, 0, 0, 0, from_pop_reg
        FROM _cand_g4_reg;
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {table_name} AS
        SELECT
            u.request_id,
            u.cand_item_id,
            MAX(u.from_user_hist)::INTEGER AS from_user_hist,
            MAX(u.from_i2i_anchor)::INTEGER AS from_i2i_anchor,
            MAX(u.from_i2i_user_recent)::INTEGER AS from_i2i_user_recent,
            MAX(u.from_pop_loc)::INTEGER AS from_pop_loc,
            MAX(u.from_pop_reg)::INTEGER AS from_pop_reg,
            MAX(u.g3_score)::DOUBLE AS i2i_user_recent_score,
            MAX(u.g3_hits)::INTEGER AS i2i_user_recent_hits,
            (
                1.5 * MAX(u.g1_score)
                + 6.0 * MAX(u.g2_score)
                + 2.5 * MAX(u.g3_score)
                + 0.35 * CASE WHEN st.location_id = r.location_id THEN 1.0 ELSE 0.0 END
                + 0.05 * LN(1.0 + GREATEST(COALESCE(st.pop_score, 0.0), 0.0))
            )::DOUBLE AS retrieval_score
        FROM _cand_union u
        INNER JOIN _chunk_req r
            ON u.request_id = r.request_id
        INNER JOIN item_stats st
            ON u.cand_item_id = st.item_id
        GROUP BY u.request_id, u.cand_item_id, st.location_id, r.location_id, st.pop_score
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY u.request_id
            ORDER BY
                (
                    1.5 * MAX(u.g1_score)
                    + 6.0 * MAX(u.g2_score)
                    + 2.5 * MAX(u.g3_score)
                    + 0.35 * CASE WHEN st.location_id = r.location_id THEN 1.0 ELSE 0.0 END
                    + 0.05 * LN(1.0 + GREATEST(COALESCE(st.pop_score, 0.0), 0.0))
                ) DESC,
                u.cand_item_id ASC
        ) <= {int(cfg.top_k_candidates)};
        """
    )

    for tmp in (
        "_chunk_req",
        "_cand_g1",
        "_cand_g2",
        "_user_recent_seeds",
        "_cand_g3",
        "_cand_g4_loc",
        "_cand_g4_reg",
        "_cand_union",
    ):
        con.execute(f"DROP TABLE IF EXISTS {tmp};")


def compute_generator_recall_breakdown(
    con: duckdb.DuckDBPyConnection,
    candidates_table: str,
    ground_truth: dict[str, set[int]],
) -> dict[str, float]:
    """Compute Recall@100 overall and per individual candidate generator."""
    cand_df = con.execute(
        f"""
        SELECT
            request_id,
            cand_item_id,
            from_user_hist,
            from_i2i_anchor,
            from_i2i_user_recent,
            from_pop_loc,
            from_pop_reg
        FROM {candidates_table}
        ORDER BY request_id ASC, retrieval_score DESC, cand_item_id ASC;
        """
    ).df()

    n_q = max(len(ground_truth), 1)
    hits_all: dict[str, int] = {}
    hits_g1: dict[str, int] = {}
    hits_g2: dict[str, int] = {}
    hits_g3: dict[str, int] = {}
    hits_g4_loc: dict[str, int] = {}
    hits_g4_reg: dict[str, int] = {}

    for row in cand_df.itertuples(index=False):
        req_id = row.request_id
        rel_set = ground_truth.get(req_id)
        if not rel_set or row.cand_item_id not in rel_set:
            continue
        hits_all[req_id] = hits_all.get(req_id, 0) + 1
        if row.from_user_hist:
            hits_g1[req_id] = hits_g1.get(req_id, 0) + 1
        if row.from_i2i_anchor:
            hits_g2[req_id] = hits_g2.get(req_id, 0) + 1
        if row.from_i2i_user_recent:
            hits_g3[req_id] = hits_g3.get(req_id, 0) + 1
        if row.from_pop_loc:
            hits_g4_loc[req_id] = hits_g4_loc.get(req_id, 0) + 1
        if row.from_pop_reg:
            hits_g4_reg[req_id] = hits_g4_reg.get(req_id, 0) + 1

    def _avg_recall(hits_map: dict[str, int]) -> float:
        total = sum(hits_map.get(req_id, 0) / len(rel) for req_id, rel in ground_truth.items())
        return round(total / n_q, 6)

    avg_cands = float(len(cand_df) / n_q) if len(cand_df) else 0.0
    return {
        "avg_candidates_per_query": round(avg_cands, 2),
        "recall@100_total": _avg_recall(hits_all),
        "recall_g1_user_hist": _avg_recall(hits_g1),
        "recall_g2_i2i_anchor": _avg_recall(hits_g2),
        "recall_g3_i2i_user_recent": _avg_recall(hits_g3),
        "recall_g4_pop_location": _avg_recall(hits_g4_loc),
        "recall_g4_pop_region": _avg_recall(hits_g4_reg),
    }
