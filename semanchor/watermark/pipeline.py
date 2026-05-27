from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def default_backend_root() -> Path:
    return Path(__file__).resolve().parent / "engine"


def run_backend_main(backend_root: str | Path | None, args: list[str]) -> int:
    """Run the packaged segment-based watermark backend."""

    backend_root = Path(backend_root) if backend_root is not None else default_backend_root()
    main_py = backend_root / "main.py"
    if not main_py.exists():
        raise FileNotFoundError(f"watermark engine entrypoint not found: {main_py}")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(backend_root) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.call([sys.executable, str(main_py), *args], env=env)
