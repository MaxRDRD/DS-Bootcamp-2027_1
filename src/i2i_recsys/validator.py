"""Exhaustive submission validator verifying UTF-8 format, file size, and 100% business rules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from i2i_recsys.config import create_duckdb_connection


def validate_submission(
    csv_path: str | Path,
    requests_path: str | Path,
    catalog_path: str | Path,
    history_path: str | Path,
    max_size_mb: float | None = None,
    tmp_dir: str | Path = "artifacts/duckdb_tmp",
) -> dict[str, Any]:
    """Validate 100% of rows and predicted items in a submission CSV against task constraints."""
    sub_file = Path(csv_path)
    req_file = Path(requests_path)
    cat_file = Path(catalog_path)
    hist_file = Path(history_path)

    if not sub_file.exists():
        raise FileNotFoundError(f"Submission file not found: {sub_file}")

    size_bytes = sub_file.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    if max_size_mb is not None and size_mb > max_size_mb:
        raise AssertionError(
            f"{sub_file.name} size {size_mb:.3f} MB exceeds limit {max_size_mb:.3f} MB."
        )

    # Check UTF-8 & exact header
    with sub_file.open("r", encoding="utf-8", newline="") as fh:
        header = fh.readline().rstrip("\r\n")
        if header != "request_id,item_ids":
            raise AssertionError(f"Invalid header in {sub_file.name}: {header!r}")

    req_df = pd.read_parquet(req_file)
    expected_req_ids = set(req_df["request_id"].tolist())

    seen_reqs: set[str] = set()
    pair_req_ids: list[str] = []
    pair_item_ids: list[int] = []
    empty_count = 0
    total_rows = 0

    with sub_file.open("r", encoding="utf-8", newline="") as fh:
        _ = fh.readline()  # skip header
        for line_no, raw_line in enumerate(fh, start=2):
            line = raw_line.rstrip("\r\n")
            if "," not in line:
                raise AssertionError(f"Malformed line {line_no} in {sub_file.name}: {line!r}")
            req_id, items_str = line.split(",", 1)
            if req_id in seen_reqs:
                raise AssertionError(f"Duplicate request_id at line {line_no}: {req_id}")
            seen_reqs.add(req_id)
            total_rows += 1

            if items_str == "":
                empty_count += 1
                continue

            if items_str != items_str.strip() or "  " in items_str:
                raise AssertionError(
                    f"Extra whitespace in item_ids at line {line_no} ({req_id}): {items_str!r}"
                )

            tokens = items_str.split(" ")
            if len(tokens) > 10:
                raise AssertionError(
                    f"More than 10 recommendations ({len(tokens)}) at line {line_no} ({req_id})"
                )
            parsed_items: list[int] = []
            for tok in tokens:
                try:
                    val = int(tok)
                except ValueError as exc:
                    raise AssertionError(
                        f"Non-integer item_id {tok!r} at line {line_no} ({req_id})"
                    ) from exc
                parsed_items.append(val)

            if len(set(parsed_items)) != len(parsed_items):
                raise AssertionError(
                    f"Duplicate item_ids within request {req_id} at line {line_no}: {parsed_items}"
                )

            for iid in parsed_items:
                pair_req_ids.append(req_id)
                pair_item_ids.append(iid)

    if seen_reqs != expected_req_ids:
        missing = len(expected_req_ids - seen_reqs)
        extra = len(seen_reqs - expected_req_ids)
        raise AssertionError(
            f"request_id mismatch in {sub_file.name}: missing={missing}, extra={extra}"
        )

    # Exhaustive DuckDB check on 100% of recommended (request_id, item_id) pairs
    pairs_df = pd.DataFrame(
        {
            "request_id": pair_req_ids,
            "cand_item_id": pd.Series(pair_item_ids, dtype="int32"),
        }
    )

    con = create_duckdb_connection(tmp_dir=tmp_dir, memory_limit="6GB", threads=4)
    try:
        con.register("_sub_pairs", pairs_df)
        con.register("_req_check", req_df[["request_id", "user_id", "anchor_item_id"]])

        cat_pq = cat_file.resolve().as_posix()
        hist_pq = hist_file.resolve().as_posix()

        violations = con.execute(
            f"""
            WITH req_meta AS (
                SELECT
                    r.request_id,
                    r.user_id::INTEGER AS user_id,
                    r.anchor_item_id::INTEGER AS anchor_item_id,
                    c.microcat_id AS anchor_microcat,
                    c.region_id AS anchor_region
                FROM _req_check r
                INNER JOIN read_parquet('{cat_pq}') c
                    ON r.anchor_item_id = c.item_id
            ),
            joined AS (
                SELECT
                    p.request_id,
                    p.cand_item_id,
                    rm.user_id,
                    rm.anchor_item_id,
                    rm.anchor_microcat,
                    rm.anchor_region,
                    cc.item_id AS active_id,
                    cc.microcat_id AS cand_microcat,
                    cc.region_id AS cand_region
                FROM _sub_pairs p
                INNER JOIN req_meta rm
                    ON p.request_id = rm.request_id
                LEFT JOIN read_parquet('{cat_pq}') cc
                    ON p.cand_item_id = cc.item_id
            )
            SELECT
                SUM(CASE WHEN active_id IS NULL THEN 1 ELSE 0 END) AS non_catalog,
                SUM(CASE WHEN active_id IS NOT NULL
                          AND (cand_microcat != anchor_microcat OR cand_region != anchor_region)
                         THEN 1 ELSE 0 END) AS microcat_region_mismatch,
                SUM(CASE WHEN cand_item_id = anchor_item_id THEN 1 ELSE 0 END) AS anchor_self
            FROM joined;
            """
        ).fetchall()[0]

        non_catalog = int(violations[0] or 0)
        microcat_region_mismatch = int(violations[1] or 0)
        anchor_self = int(violations[2] or 0)

        messaged_violations = int(
            con.execute(
                f"""
                SELECT COUNT(*)
                FROM _sub_pairs p
                INNER JOIN _req_check r
                    ON p.request_id = r.request_id
                INNER JOIN (
                    SELECT DISTINCT user_id::INTEGER AS user_id, item_id::INTEGER AS item_id
                    FROM read_parquet('{hist_pq}')
                    WHERE event_type = 'first_text_message'
                ) m
                    ON r.user_id = m.user_id
                   AND p.cand_item_id = m.item_id;
                """
            ).fetchall()[0][0]
        )
    finally:
        con.close()

    if non_catalog > 0 or microcat_region_mismatch > 0 or anchor_self > 0 or messaged_violations > 0:
        raise AssertionError(
            f"Business rule violations in {sub_file.name}: "
            f"non_catalog={non_catalog}, microcat_region_mismatch={microcat_region_mismatch}, "
            f"anchor_self={anchor_self}, messaged_violations={messaged_violations}"
        )

    total_recs = len(pair_item_ids)
    return {
        "file": str(sub_file.name),
        "n_requests": total_rows,
        "size_bytes": size_bytes,
        "size_mb": round(size_mb, 4),
        "total_recommended_items": total_recs,
        "avg_items_per_request": round(total_recs / max(total_rows, 1), 4),
        "empty_requests": empty_count,
        "non_catalog_violations": non_catalog,
        "microcat_region_violations": microcat_region_mismatch,
        "anchor_self_violations": anchor_self,
        "messaged_violations": messaged_violations,
        "passed": True,
    }


def check_answer_subset_consistency(
    answer_path: str | Path,
    answer_extra_path: str | Path,
) -> bool:
    """Verify every row in answer.csv exactly matches answer_extra.csv."""
    ans = pd.read_csv(answer_path, dtype=str, keep_default_na=False)
    extra = pd.read_csv(answer_extra_path, dtype=str, keep_default_na=False)
    merged = ans.merge(extra, on="request_id", how="left", suffixes=("_ans", "_extra"))
    if merged["item_ids_extra"].isna().any():
        raise AssertionError("Some request_ids from answer.csv are missing in answer_extra.csv.")
    mismatch = merged[merged["item_ids_ans"] != merged["item_ids_extra"]]
    if not mismatch.empty:
        raise AssertionError(
            f"Found {len(mismatch)} rows where answer.csv differs from answer_extra.csv."
        )
    return True
