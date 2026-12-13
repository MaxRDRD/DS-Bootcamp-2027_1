"""Chunked production-style inference generating answer_extra.csv and answer.csv."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from i2i_recsys.candidates import generate_candidates_for_chunk, prepare_cutoff_tables
from i2i_recsys.config import Config, HOUR_US, create_duckdb_connection
from i2i_recsys.features import build_features_for_chunk

logger = logging.getLogger(__name__)


def _score_and_select_top10(
    feats_df: pd.DataFrame,
    req_ids_chunk: list[str],
    lambdarank: Any,
    binary_clf: Any,
    metadata: dict[str, Any],
    top_k: int = 10,
) -> dict[str, list[int]]:
    """Score Stage-2 candidates and keep top-K unique items per request."""
    if feats_df.empty:
        return {req_id: [] for req_id in req_ids_chunk}

    feature_cols = metadata["feature_cols"]
    w = float(metadata["best_blend_weight_lambdarank"])
    z = metadata["zscore"]

    X = feats_df[feature_cols]
    # Skip scoring unused model when blend weight selects a single model (saves ~30% inference time)
    if w >= 1.0:
        final_score = lambdarank.predict(X)
    elif w <= 0.0:
        final_score = binary_clf.predict_proba(X)[:, 1]
    else:
        s_rank = lambdarank.predict(X)
        s_bin = binary_clf.predict_proba(X)[:, 1]
        s_rank_z = (s_rank - float(z["rank_mean"])) / float(z["rank_std"])
        s_bin_z = (s_bin - float(z["bin_mean"])) / float(z["bin_std"])
        final_score = w * s_rank_z + (1.0 - w) * s_bin_z

    scored = pd.DataFrame(
        {
            "request_id": feats_df["request_id"].to_numpy(),
            "cand_item_id": feats_df["cand_item_id"].to_numpy(dtype=np.int64),
            "score": final_score,
        }
    )
    scored = scored.sort_values(
        ["request_id", "score", "cand_item_id"],
        ascending=[True, False, True],
    )
    top_df = scored.groupby("request_id", sort=False).head(top_k)

    recs_map: dict[str, list[int]] = (
        top_df.groupby("request_id", sort=False)["cand_item_id"]
        .apply(lambda s: [int(x) for x in s])
        .to_dict()
    )
    for req_id in req_ids_chunk:
        if req_id not in recs_map:
            recs_map[req_id] = []
    return recs_map


def _fill_short_recommendations_from_catalog(
    con: duckdb.DuckDBPyConnection,
    recs_map: dict[str, list[int]],
    top_k: int = 10,
) -> None:
    """For rare requests with < top_k items, top up from active catalog (same microcat/region)."""
    short_reqs = [req_id for req_id, items in recs_map.items() if len(items) < top_k]
    if not short_reqs:
        return

    logger.info("Topping up %d rare requests with < %d items from active catalog...", len(short_reqs), top_k)
    short_df = pd.DataFrame({"request_id": short_reqs})
    con.register("_short_req_ids", short_df)
    fallback_df = con.execute(
        f"""
        SELECT
            r.request_id,
            st.item_id AS cand_item_id,
            st.pop_score
        FROM req_enriched r
        INNER JOIN _short_req_ids sr
            ON r.request_id = sr.request_id
        INNER JOIN item_stats st
            ON r.microcat_id = st.microcat_id
           AND r.region_id = st.region_id
        LEFT JOIN user_messaged um
            ON r.user_id = um.user_id AND st.item_id = um.item_id
        WHERE st.item_id != r.anchor_item_id
          AND um.item_id IS NULL
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY r.request_id
            ORDER BY CASE WHEN st.location_id = r.location_id THEN 1 ELSE 0 END DESC,
                     st.pop_score DESC,
                     st.item_id ASC
        ) <= {int(top_k) + 15};
        """
    ).df()
    con.unregister("_short_req_ids")

    for req_id, grp in fallback_df.groupby("request_id", sort=False):
        existing = recs_map[req_id]
        existing_set = set(existing)
        for item_id in grp["cand_item_id"].tolist():
            iid = int(item_id)
            if iid not in existing_set:
                existing.append(iid)
                existing_set.add(iid)
                if len(existing) >= top_k:
                    break


def run_inference(cfg: Config) -> dict[str, Any]:
    """Generate answer_extra.csv (539,098 requests) and answer.csv (31,038 requests)."""
    data_dir = Path(cfg.paths.data_dir).resolve()
    models_dir = Path(cfg.paths.models_dir)

    lambdarank = joblib.load(models_dir / "lgbm_lambdarank.joblib")
    binary_clf = joblib.load(models_dir / "lgbm_binary.joblib")
    metadata = json.loads((models_dir / "ranker_metadata.json").read_text(encoding="utf-8"))

    requests_extra_df = pd.read_parquet(data_dir / "requests_extra.parquet")
    requests_df = pd.read_parquet(data_dir / "requests.parquet")

    cutoff_us = int(cfg.splits.test_cutoff_hours) * HOUR_US
    con = create_duckdb_connection(
        tmp_dir=cfg.paths.duckdb_tmp_dir,
        memory_limit=cfg.duckdb.memory_limit,
        threads=cfg.duckdb.threads,
        preserve_insertion_order=cfg.duckdb.preserve_insertion_order,
    )

    all_predictions: dict[str, str] = {}
    chunk_size = int(cfg.inference.chunk_size)
    top_k_out = int(cfg.inference.top_k_output)

    try:
        logger.info(
            "Preparing full 28-day cutoff=0 tables for %s test requests...",
            f"{len(requests_extra_df):,}",
        )
        prepare_cutoff_tables(
            con=con,
            data_dir=data_dir,
            cutoff_us=cutoff_us,
            requests_df=requests_extra_df,
            cfg=cfg.candidates,
        )

        total_rows = len(requests_extra_df)
        for start in range(0, total_rows, chunk_size):
            end = min(start + chunk_size, total_rows)
            req_chunk = requests_extra_df.iloc[start:end]
            logger.info("Inferring chunk %s..%s / %s...", f"{start:,}", f"{end:,}", f"{total_rows:,}")

            generate_candidates_for_chunk(
                con=con,
                req_chunk_df=req_chunk,
                cfg=cfg.candidates,
                table_name="chunk_candidates",
            )
            feats_df = build_features_for_chunk(
                con=con,
                candidates_table="chunk_candidates",
                cutoff_us=cutoff_us,
            )
            chunk_recs = _score_and_select_top10(
                feats_df=feats_df,
                req_ids_chunk=req_chunk["request_id"].tolist(),
                lambdarank=lambdarank,
                binary_clf=binary_clf,
                metadata=metadata,
                top_k=top_k_out,
            )
            _fill_short_recommendations_from_catalog(con=con, recs_map=chunk_recs, top_k=top_k_out)

            for req_id, items in chunk_recs.items():
                all_predictions[req_id] = " ".join(str(x) for x in items[:top_k_out])
    finally:
        con.close()

    # Write answer_extra.csv strictly in requests_extra.parquet order
    answer_extra_path = data_dir / cfg.paths.answer_extra_path
    extra_out = pd.DataFrame(
        {
            "request_id": requests_extra_df["request_id"],
            "item_ids": requests_extra_df["request_id"].map(all_predictions),
        }
    )
    extra_out.to_csv(answer_extra_path, index=False, encoding="utf-8", lineterminator="\n")

    # Write answer.csv strictly in requests.parquet order (exact subset consistency)
    answer_path = data_dir / cfg.paths.answer_path
    main_out = pd.DataFrame(
        {
            "request_id": requests_df["request_id"],
            "item_ids": requests_df["request_id"].map(all_predictions),
        }
    )
    main_out.to_csv(answer_path, index=False, encoding="utf-8", lineterminator="\n")

    size_answer_mb = answer_path.stat().st_size / (1024 * 1024)
    size_extra_mb = answer_extra_path.stat().st_size / (1024 * 1024)
    logger.info(
        "Saved %s (%.2f MB, %s rows) and %s (%.2f MB, %s rows).",
        answer_path.name,
        size_answer_mb,
        f"{len(main_out):,}",
        answer_extra_path.name,
        size_extra_mb,
        f"{len(extra_out):,}",
    )

    return {
        "answer_path": str(answer_path),
        "answer_rows": len(main_out),
        "answer_size_mb": round(size_answer_mb, 4),
        "answer_extra_path": str(answer_extra_path),
        "answer_extra_rows": len(extra_out),
        "answer_extra_size_mb": round(size_extra_mb, 4),
    }
