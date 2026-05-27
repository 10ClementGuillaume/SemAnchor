from __future__ import annotations

from pathlib import Path


def packaged_grs_path(repo_root: str | Path) -> Path:
    path = Path(repo_root) / "semanchor" / "watermark" / "engine" / "generalizedReedSolomon"
    if not path.exists():
        raise FileNotFoundError(f"generalizedReedSolomon directory not found: {path}")
    return path
