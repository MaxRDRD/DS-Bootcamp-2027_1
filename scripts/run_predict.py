"""Generate answer_extra.csv (539,098 requests) and answer.csv (31,038 requests)."""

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
from i2i_recsys.inference import run_inference  # noqa: E402


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    summary = run_inference(cfg)
    print("\nInference Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
