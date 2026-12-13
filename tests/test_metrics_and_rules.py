"""Unit tests for NDCG@K / Recall@K math, DuckDB candidate filtering, and CSV validation."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from i2i_recsys.candidates import generate_candidates_for_chunk, prepare_cutoff_tables
from i2i_recsys.config import CandidatesConfig, create_duckdb_connection
from i2i_recsys.metrics import evaluate_predictions, ndcg_at_k, recall_at_k
from i2i_recsys.validator import validate_submission


def test_ndcg_and_recall_exact_math() -> None:
    rel = {10, 20}
    # Hit at pos 1 and pos 3 -> DCG = 1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5
    # IDCG(|R|=2) = 1/log2(2) + 1/log2(3) = 1.0 + 0.63092975...
    recs = [10, 99, 20, 88]
    expected_ndcg = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
    assert math.isclose(ndcg_at_k(recs, rel, k=10), expected_ndcg, rel_tol=1e-7)
    assert math.isclose(recall_at_k(recs, rel, k=2), 0.5, rel_tol=1e-7)
    assert math.isclose(recall_at_k(recs, rel, k=3), 1.0, rel_tol=1e-7)
    assert ndcg_at_k([], rel, k=10) == 0.0
    assert ndcg_at_k([10], set(), k=10) == 0.0

    agg = evaluate_predictions({"q1": recs, "q2": []}, {"q1": rel, "q2": {5}}, ks=(10, 100))
    assert agg["n_queries"] == 2.0
    assert math.isclose(agg["ndcg@10"], expected_ndcg / 2.0, rel_tol=1e-6)


def test_candidate_rules_and_validator_on_tiny_parquet(tmp_path: Path) -> None:
    # Build tiny synthetic parquet fixtures mimicking real schemas (including negative IDs)
    catalog_df = pd.DataFrame(
        {
            "item_id": pd.Series([-100, -200, -300, -400, -500], dtype="int32"),
            "microcat_id": pd.Series([1, 1, 1, 2, 1], dtype="int32"),
            "location_id": pd.Series([10, 10, 20, 10, 10], dtype="int32"),
            "region_id": pd.Series([77, 77, 77, 77, 88], dtype="int32"),
        }
    )
    # -100 is anchor; -200 was viewed (allowed!), -300 was messaged (MUST exclude!),
    # -400 is wrong microcat, -500 is wrong region.
    history_df = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 1, 2, 2], dtype="int32"),
            "item_id": pd.Series([-100, -200, -300, -100, -200], dtype="int32"),
            "event_type": ["view", "view", "first_text_message", "view", "favorite"],
            "event_time_offset_us": pd.Series(
                [-5_000_000_000, -4_000_000_000, -3_000_000_000, -6_000_000_000, -5_500_000_000],
                dtype="int64",
            ),
            "microcat_id": pd.Series([1, 1, 1, 1, 1], dtype="int32"),
            "location_id": pd.Series([10, 10, 20, 10, 10], dtype="int32"),
            "region_id": pd.Series([77, 77, 77, 77, 77], dtype="int32"),
        }
    )
    requests_df = pd.DataFrame(
        {
            "request_id": ["r_1_-100"],
            "user_id": pd.Series([1], dtype="int32"),
            "anchor_item_id": pd.Series([-100], dtype="int32"),
            "anchor_view_offset_us": pd.Series([-5_000_000_000], dtype="int64"),
        }
    )

    cat_p = tmp_path / "catalog.parquet"
    hist_p = tmp_path / "history.parquet"
    req_p = tmp_path / "requests.parquet"
    catalog_df.to_parquet(cat_p, index=False)
    history_df.to_parquet(hist_p, index=False)
    requests_df.to_parquet(req_p, index=False)

    con = create_duckdb_connection(tmp_dir=tmp_path / "duck_tmp", memory_limit="1GB", threads=2)
    try:
        cfg = CandidatesConfig()
        prepare_cutoff_tables(
            con,
            data_dir=tmp_path,
            cutoff_us=0,
            requests_df=requests_df,
            cfg=cfg,
            cache_dir=tmp_path / "cache",
        )
        generate_candidates_for_chunk(con, requests_df, cfg=cfg, table_name="test_cands")
        cands = con.execute("SELECT cand_item_id FROM test_cands;").df()["cand_item_id"].tolist()
    finally:
        con.close()

    # Only -200 is valid (active, same microcat=1 & region=77, != anchor -100, not messaged)
    assert cands == [-200]

    # Validator passes on valid CSV
    good_csv = tmp_path / "good.csv"
    good_csv.write_text("request_id,item_ids\nr_1_-100,-200\n", encoding="utf-8")
    res = validate_submission(good_csv, req_p, cat_p, hist_p, max_size_mb=5.0, tmp_dir=tmp_path / "vtmp")
    assert res["passed"] is True

    # Validator fails if messaged item -300 or anchor -100 is recommended
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("request_id,item_ids\nr_1_-100,-200 -300\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="messaged_violations"):
        validate_submission(bad_csv, req_p, cat_p, hist_p, tmp_dir=tmp_path / "vtmp2")

    bad_self = tmp_path / "bad_self.csv"
    bad_self.write_text("request_id,item_ids\nr_1_-100,-100\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="anchor_self"):
        validate_submission(bad_self, req_p, cat_p, hist_p, tmp_dir=tmp_path / "vtmp3")
