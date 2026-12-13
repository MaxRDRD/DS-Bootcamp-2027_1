"""Validate answer.csv and answer_extra.csv against every rule in the task specification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from i2i_recsys.config import load_config  # noqa: E402
from i2i_recsys.validator import check_answer_subset_consistency, validate_submission  # noqa: E402


def main() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    data_dir = Path(cfg.paths.data_dir).resolve()
    reports_dir = Path(cfg.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    res_main = validate_submission(
        csv_path=data_dir / cfg.paths.answer_path,
        requests_path=data_dir / "requests.parquet",
        catalog_path=data_dir / "catalog.parquet",
        history_path=data_dir / "history.parquet",
        max_size_mb=cfg.inference.max_answer_mb,
        tmp_dir=cfg.paths.duckdb_tmp_dir,
    )
    res_extra = validate_submission(
        csv_path=data_dir / cfg.paths.answer_extra_path,
        requests_path=data_dir / "requests_extra.parquet",
        catalog_path=data_dir / "catalog.parquet",
        history_path=data_dir / "history.parquet",
        max_size_mb=None,
        tmp_dir=cfg.paths.duckdb_tmp_dir,
    )
    consistent = check_answer_subset_consistency(
        answer_path=data_dir / cfg.paths.answer_path,
        answer_extra_path=data_dir / cfg.paths.answer_extra_path,
    )

    summary = {
        "answer_csv": res_main,
        "answer_extra_csv": res_extra,
        "subset_exact_match": consistent,
    }
    (reports_dir / "submission_validation.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
