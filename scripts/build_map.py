from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semanchor.cli import main as semanchor_main


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a SemAnchor token-to-segment map.")
    parser.add_argument("--config", default="configs/build_map.yaml")
    args = parser.parse_args()
    semanchor_main(["build-map", "--config", args.config])


if __name__ == "__main__":
    main()
