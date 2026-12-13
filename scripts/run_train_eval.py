"""Run Stage-1/Stage-2 temporal validation and train LightGBM rankers."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from i2i_recsys.config import load_config  # noqa: E402
from i2i_recsys.ranker import train_and_evaluate  # noqa: E402


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    report = train_and_evaluate(cfg)

    print("\n" + "=" * 72)
    print("OFFLINE EVALUATION SUMMARY (TEMPORAL VALIDATION AT T = -24h)")
    print("=" * 72)
    print("Stage-1 Retrieval Recall@100:", json.dumps(report["stage1_recall_val"], indent=2))
    print("\nBaselines vs Rankers on Validation:")
    for name, m in {**report["baselines_val"], **report["models_val"]}.items():
        if name == "blend_sweep":
            continue
        print(
            f"  {name:<25} | NDCG@10={m['ndcg@10']:.5f} "
            f"| HitRate@10={m['hit_rate@10']:.5f} | Recall@10={m['recall@10']:.5f}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
