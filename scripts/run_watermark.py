from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semanchor.watermark.system import SemAnchorWatermarkSystem


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SemAnchor watermark generation and extraction.")
    parser.add_argument("--config", default="configs/semanchor.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved engine command without loading the model.")
    args = parser.parse_args()

    system = SemAnchorWatermarkSystem.from_yaml(args.config)
    try:
        raise_code = system.run(dry_run=args.dry_run)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if raise_code:
        raise SystemExit(raise_code)


if __name__ == "__main__":
    main()
