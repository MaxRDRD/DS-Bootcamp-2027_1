"""Stage-2 Learning-to-Rank training, baseline comparisons, blending, and offline evaluation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from i2i_recsys.candidates import (
    compute_generator_recall_breakdown,
    generate_candidates_for_chunk,
    prepare_cutoff_tables,
)
from i2i_recsys.config import Config, HOUR_US, create_duckdb_connection, set_seed
from i2i_recsys.features import FEATURE_COLS, build_features_for_chunk
from i2i_recsys.metrics import evaluate_predictions
from i2i_recsys.splits import build_temporal_split

logger = logging.getLogger(__name__)


def _build_split_dataset(
    cfg: Config,
    cutoff_hours: int,
    max_queries: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, set[int]], dict[str, float]]:
    """Build candidates + Stage-2 features + binary labels for a temporal cutoff."""
    cutoff_us = int(cutoff_hours) * HOUR_US
    con = create_duckdb_connection(
        tmp_dir=cfg.paths.duckdb_tmp_dir,
        memory_limit=cfg.duckdb.memory_limit,
        threads=cfg.duckdb.threads,
        preserve_insertion_order=cfg.duckdb.preserve_insertion_order,
    )
    try:
        logger.info("Building temporal split at cutoff=%dh...", cutoff_hours)
        requests_df, ground_truth = build_temporal_split(
            con=con,
            data_dir=cfg.paths.data_dir,
            cutoff_us=cutoff_us,
            max_queries=max_queries,
            seed=cfg.seed,
        )
        logger.info(
            "Split cutoff=%dh -> %s queries, %s total target pairs.",
            cutoff_hours,
            f"{len(requests_df):,}",
            f"{sum(len(v) for v in ground_truth.values()):,}",
        )

        prepare_cutoff_tables(
            con=con,
            data_dir=cfg.paths.data_dir,
            cutoff_us=cutoff_us,
            requests_df=requests_df,
            cfg=cfg.candidates,
        )

        chunk_size = int(cfg.inference.chunk_size)
        feat_chunks: list[pd.DataFrame] = []
        all_hits_tbl = "_eval_all_cands"
        con.execute(f"DROP TABLE IF EXISTS {all_hits_tbl};")

        for start in range(0, len(requests_df), chunk_size):
            req_chunk = requests_df.iloc[start : start + chunk_size]
            generate_candidates_for_chunk(
                con=con,
                req_chunk_df=req_chunk,
                cfg=cfg.candidates,
                table_name="chunk_candidates",
            )
            if start == 0:
                con.execute(f"CREATE OR REPLACE TEMP TABLE {all_hits_tbl} AS SELECT * FROM chunk_candidates;")
            else:
                con.execute(f"INSERT INTO {all_hits_tbl} SELECT * FROM chunk_candidates;")

            feats_chunk = build_features_for_chunk(
                con=con,
                candidates_table="chunk_candidates",
                cutoff_us=cutoff_us,
            )
            feat_chunks.append(feats_chunk)

        recall_stats = compute_generator_recall_breakdown(
            con=con,
            candidates_table=all_hits_tbl,
            ground_truth=ground_truth,
        )
        con.execute(f"DROP TABLE IF EXISTS {all_hits_tbl};")
    finally:
        con.close()

    feats_df = pd.concat(feat_chunks, ignore_index=True)
    # Sort strictly by (request_id, cand_item_id) so group counts align 1:1 with LGBMRanker
    feats_df = feats_df.sort_values(["request_id", "cand_item_id"]).reset_index(drop=True)

    labels = np.fromiter(
        (
            1 if int(item_id) in ground_truth.get(req_id, set()) else 0
            for req_id, item_id in zip(feats_df["request_id"], feats_df["cand_item_id"])
        ),
        dtype=np.int32,
        count=len(feats_df),
    )
    feats_df["label"] = labels
    return requests_df, feats_df, ground_truth, recall_stats


def _top_k_dict_from_scores(
    df: pd.DataFrame,
    scores: np.ndarray,
    k: int = 100,
) -> dict[str, list[int]]:
    """Convert candidate scores DataFrame into sorted {request_id: [item_ids]} mapping."""
    scored = pd.DataFrame(
        {
            "request_id": df["request_id"].to_numpy(),
            "cand_item_id": df["cand_item_id"].to_numpy(dtype=np.int64),
            "score": scores,
        }
    )
    scored = scored.sort_values(["request_id", "score", "cand_item_id"], ascending=[True, False, True])
    # Take top-k per group cleanly
    top_df = scored.groupby("request_id", sort=False).head(k)
    return top_df.groupby("request_id", sort=False)["cand_item_id"].apply(list).to_dict()


def _filter_queries_with_positives(df: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Keep only query groups containing >= 1 positive label (required for meaningful LambdaRank gradients)."""
    pos_reqs = df.loc[df["label"] == 1, "request_id"].unique()
    filtered = df[df["request_id"].isin(pos_reqs)].reset_index(drop=True)
    groups = filtered.groupby("request_id", sort=False).size().tolist()
    return filtered, groups


def train_and_evaluate(cfg: Config) -> dict[str, Any]:
    """Run temporal split construction, baseline comparisons, LightGBM ranking, and save artifacts."""
    set_seed(cfg.seed)
    models_dir = Path(cfg.paths.models_dir)
    reports_dir = Path(cfg.paths.reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build Train (-48h) and Validation (-24h) splits leak-free
    _, train_df, train_gt, train_recall = _build_split_dataset(
        cfg=cfg,
        cutoff_hours=cfg.splits.train_cutoff_hours,
        max_queries=cfg.splits.max_train_queries,
    )
    _, val_df, val_gt, val_recall = _build_split_dataset(
        cfg=cfg,
        cutoff_hours=cfg.splits.val_cutoff_hours,
        max_queries=cfg.splits.max_val_queries,
    )
    logger.info("Stage-1 Validation Recall Breakdown: %s", val_recall)

    # 2. Evaluate Stage-1 / Heuristic Baselines on full Validation set
    # Baseline 1: Popularity (location-prioritized + region fallback)
    pop_scores = np.where(
        val_df["cand_pop_loc_rank"].to_numpy() < 900,
        1000.0 - val_df["cand_pop_loc_rank"].to_numpy(),
        100.0 - val_df["cand_pop_reg_rank"].to_numpy(),
    )
    b1_metrics = evaluate_predictions(_top_k_dict_from_scores(val_df, pop_scores), val_gt)

    # Baseline 2: Pure Anchor i2i cosine + popularity tie-break
    pure_i2i_scores = (
        val_df["i2i_anchor_cosine"].to_numpy() * 1000.0
        + 0.01 * np.log1p(np.maximum(val_df["cand_views_7d"].to_numpy(), 0.0))
    )
    b2_metrics = evaluate_predictions(_top_k_dict_from_scores(val_df, pure_i2i_scores), val_gt)

    # Baseline 3: Multi-source Retrieval Heuristic (user_hist + anchor_i2i + recent_i2i + geo + pop)
    b3_metrics = evaluate_predictions(
        _top_k_dict_from_scores(val_df, val_df["retrieval_score"].to_numpy()),
        val_gt,
    )

    # 3. Prepare Ranking Datasets:
    # Filter out all-zero query groups ONLY for training/early-stopping (LambdaRank pairwise gradients
    # are identically 0 when a group has no positives), while final offline metrics are always
    # evaluated on ALL 35k validation queries (`X_va_full`, `val_gt`) for an unbiased NDCG@10.
    tr_rank_df, tr_groups = _filter_queries_with_positives(train_df)
    va_rank_df, va_groups = _filter_queries_with_positives(val_df)

    feature_list = list(FEATURE_COLS)
    X_tr = tr_rank_df[feature_list]
    y_tr = tr_rank_df["label"].to_numpy(dtype=np.int32)
    X_va_rank = va_rank_df[feature_list]
    y_va_rank = va_rank_df["label"].to_numpy(dtype=np.int32)
    X_va_full = val_df[feature_list]

    logger.info(
        "Training LightGBM LambdaRank on %s rows (%s groups with positives)...",
        f"{len(tr_rank_df):,}",
        f"{len(tr_groups):,}",
    )
    lambdarank = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        learning_rate=cfg.training.learning_rate,
        num_leaves=cfg.training.num_leaves,
        min_child_samples=cfg.training.min_child_samples,
        n_estimators=cfg.training.n_estimators,
        subsample=cfg.training.subsample,
        subsample_freq=1,
        colsample_bytree=cfg.training.colsample_bytree,
        reg_alpha=cfg.training.reg_alpha,
        reg_lambda=cfg.training.reg_lambda,
        deterministic=True,
        force_col_wise=True,
        random_state=cfg.seed,
        n_jobs=cfg.duckdb.threads,
        verbose=-1,
    )
    lambdarank.fit(
        X_tr,
        y_tr,
        group=tr_groups,
        eval_X=X_va_rank,
        eval_y=y_va_rank,
        eval_group=[va_groups],
        eval_at=[10],
        callbacks=[lgb.early_stopping(cfg.training.early_stopping_rounds, verbose=False)],
    )
    val_rank_preds = lambdarank.predict(X_va_full)
    m_lambdarank = evaluate_predictions(_top_k_dict_from_scores(val_df, val_rank_preds), val_gt)

    logger.info("Training LightGBM Binary Classifier on %s rows...", f"{len(tr_rank_df):,}")
    binary_clf = lgb.LGBMClassifier(
        objective="binary",
        metric="binary_logloss",
        learning_rate=cfg.training.learning_rate,
        num_leaves=cfg.training.num_leaves,
        min_child_samples=cfg.training.min_child_samples,
        n_estimators=cfg.training.n_estimators,
        subsample=cfg.training.subsample,
        subsample_freq=1,
        colsample_bytree=cfg.training.colsample_bytree,
        reg_alpha=cfg.training.reg_alpha,
        reg_lambda=cfg.training.reg_lambda,
        deterministic=True,
        force_col_wise=True,
        random_state=cfg.seed,
        n_jobs=cfg.duckdb.threads,
        verbose=-1,
    )
    binary_clf.fit(
        X_tr,
        y_tr,
        eval_X=X_va_rank,
        eval_y=y_va_rank,
        callbacks=[lgb.early_stopping(cfg.training.early_stopping_rounds, verbose=False)],
    )
    val_bin_preds = binary_clf.predict_proba(X_va_full)[:, 1]
    m_binary = evaluate_predictions(_top_k_dict_from_scores(val_df, val_bin_preds), val_gt)

    # 4. Z-score scale parameters computed strictly on train ranking rows for clean blending
    tr_rank_raw = lambdarank.predict(X_tr)
    tr_bin_raw = binary_clf.predict_proba(X_tr)[:, 1]
    rank_mean, rank_std = float(np.mean(tr_rank_raw)), max(float(np.std(tr_rank_raw)), 1e-6)
    bin_mean, bin_std = float(np.mean(tr_bin_raw)), max(float(np.std(tr_bin_raw)), 1e-6)

    val_rank_z = (val_rank_preds - rank_mean) / rank_std
    val_bin_z = (val_bin_preds - bin_mean) / bin_std

    best_weight = 1.0
    best_ndcg = -1.0
    best_blend_metrics = m_lambdarank
    blend_results: dict[str, dict[str, float]] = {}

    for w in cfg.training.blend_weights:
        w_f = float(w)
        blend_score = w_f * val_rank_z + (1.0 - w_f) * val_bin_z
        m_w = evaluate_predictions(_top_k_dict_from_scores(val_df, blend_score), val_gt)
        blend_results[f"w_{w_f:.2f}"] = m_w
        if m_w["ndcg@10"] > best_ndcg:
            best_ndcg = m_w["ndcg@10"]
            best_weight = w_f
            best_blend_metrics = m_w

    # 5. Feature importances (gain)
    gains = lambdarank.booster_.feature_importance(importance_type="gain")
    feat_imp = sorted(
        [{"feature": f, "gain": round(float(g), 2)} for f, g in zip(feature_list, gains)],
        key=lambda x: x["gain"],
        reverse=True,
    )

    # 6. Persist models & metadata
    joblib.dump(lambdarank, models_dir / "lgbm_lambdarank.joblib")
    joblib.dump(binary_clf, models_dir / "lgbm_binary.joblib")

    metadata = {
        "feature_cols": feature_list,
        "best_blend_weight_lambdarank": best_weight,
        "zscore": {
            "rank_mean": rank_mean,
            "rank_std": rank_std,
            "bin_mean": bin_mean,
            "bin_std": bin_std,
        },
        "lambdarank_best_iteration": int(lambdarank.best_iteration_ or cfg.training.n_estimators),
        "binary_best_iteration": int(binary_clf.best_iteration_ or cfg.training.n_estimators),
        "top_features_gain": feat_imp[:20],
    }
    (models_dir / "ranker_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report = {
        "splits": {
            "train_cutoff_hours": cfg.splits.train_cutoff_hours,
            "val_cutoff_hours": cfg.splits.val_cutoff_hours,
            "train_queries_total": len(train_gt),
            "train_rows_with_pos": len(tr_rank_df),
            "train_groups_with_pos": len(tr_groups),
            "val_queries_total": len(val_gt),
            "val_rows_total": len(val_df),
        },
        "stage1_recall_train": train_recall,
        "stage1_recall_val": val_recall,
        "baselines_val": {
            "popularity_loc_reg": b1_metrics,
            "pure_anchor_i2i": b2_metrics,
            "multi_source_heuristic": b3_metrics,
        },
        "models_val": {
            "lgbm_lambdarank": m_lambdarank,
            "lgbm_binary": m_binary,
            "blend_sweep": blend_results,
            "best_ensemble": {
                "weight_lambdarank": best_weight,
                **best_blend_metrics,
            },
        },
        "top_features_gain": feat_imp[:15],
    }
    (reports_dir / "offline_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report
