"""Configuration, time constants, seed helpers, and DuckDB connection factory."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import yaml

HOUR_US: int = 3_600_000_000
DAY_US: int = 86_400_000_000
ANCHOR_WINDOW_US: int = 6 * HOUR_US


@dataclass
class PathsConfig:
    data_dir: str = "."
    artifacts_dir: str = "artifacts"
    models_dir: str = "artifacts/models"
    reports_dir: str = "artifacts/reports"
    duckdb_tmp_dir: str = "artifacts/duckdb_tmp"
    answer_path: str = "answer.csv"
    answer_extra_path: str = "answer_extra.csv"


@dataclass
class DuckDBConfig:
    memory_limit: str = "8GB"
    threads: int = 4
    preserve_insertion_order: bool = False


@dataclass
class SplitsConfig:
    train_cutoff_hours: int = -48
    val_cutoff_hours: int = -24
    test_cutoff_hours: int = 0
    max_train_queries: int = 35000
    max_val_queries: int = 35000


@dataclass
class CandidatesConfig:
    i2i_window_days: int = 14
    max_items_per_user_cat: int = 25
    co_visit_window_hours: int = 48
    top_i2i_neighbors: int = 60
    top_pop_loc: int = 50
    top_pop_reg: int = 60
    g1_user_hist_limit: int = 25
    g2_i2i_anchor_limit: int = 60
    g3_recent_seeds: int = 3
    g3_i2i_recent_limit: int = 25
    g4_pop_loc_limit: int = 35
    g4_pop_reg_limit: int = 25
    top_k_candidates: int = 100


@dataclass
class TrainingConfig:
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 50
    n_estimators: int = 1200
    early_stopping_rounds: int = 50
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0
    blend_weights: list[float] = field(default_factory=lambda: [0.0, 0.5, 0.7, 0.85, 1.0])


@dataclass
class InferenceConfig:
    chunk_size: int = 50000
    top_k_output: int = 10
    max_answer_mb: float = 5.0


@dataclass
class Config:
    seed: int = 42
    paths: PathsConfig = field(default_factory=PathsConfig)
    duckdb: DuckDBConfig = field(default_factory=DuckDBConfig)
    splits: SplitsConfig = field(default_factory=SplitsConfig)
    candidates: CandidatesConfig = field(default_factory=CandidatesConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


def _merge_dataclass(cls: type[Any], data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def _resolve_path(raw_path: str, project_root: Path) -> str:
    p = Path(raw_path)
    return str(p if p.is_absolute() else (project_root / p).resolve())


def load_config(config_path: str | Path = "configs/config.yaml") -> Config:
    """Load YAML configuration into typed Config dataclasses.

    Relative directory paths in `paths` are resolved against the repository root
    (parent of `configs/`), so CLI scripts work regardless of current working directory.
    """
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    project_root = path.parents[1]
    paths_cfg: PathsConfig = _merge_dataclass(PathsConfig, raw.get("paths"))
    paths_cfg.data_dir = _resolve_path(paths_cfg.data_dir, project_root)
    paths_cfg.artifacts_dir = _resolve_path(paths_cfg.artifacts_dir, project_root)
    paths_cfg.models_dir = _resolve_path(paths_cfg.models_dir, project_root)
    paths_cfg.reports_dir = _resolve_path(paths_cfg.reports_dir, project_root)
    paths_cfg.duckdb_tmp_dir = _resolve_path(paths_cfg.duckdb_tmp_dir, project_root)

    return Config(
        seed=int(raw.get("seed", 42)),
        paths=paths_cfg,
        duckdb=_merge_dataclass(DuckDBConfig, raw.get("duckdb")),
        splits=_merge_dataclass(SplitsConfig, raw.get("splits")),
        candidates=_merge_dataclass(CandidatesConfig, raw.get("candidates")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        inference=_merge_dataclass(InferenceConfig, raw.get("inference")),
    )


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python stdlib and NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def create_duckdb_connection(
    tmp_dir: str | Path = "artifacts/duckdb_tmp",
    memory_limit: str = "8GB",
    threads: int = 4,
    preserve_insertion_order: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection configured for out-of-core spilling."""
    tmp_path = Path(tmp_dir)
    tmp_path.mkdir(parents=True, exist_ok=True)
    for leftover in tmp_path.iterdir():
        try:
            if leftover.is_file():
                leftover.unlink()
        except OSError:
            pass
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{memory_limit}';")
    con.execute(f"SET threads={int(threads)};")
    con.execute(
        f"SET preserve_insertion_order={'true' if preserve_insertion_order else 'false'};"
    )
    con.execute(f"SET temp_directory='{tmp_path.resolve().as_posix()}';")
    return con
