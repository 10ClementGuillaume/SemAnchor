from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from semanchor.watermark.pipeline import default_backend_root, run_backend_main


@dataclass(frozen=True)
class SegmentWatermarkBackend:
    """Wrapper around the packaged SemAnchor watermark engine."""

    root: Path = default_backend_root()

    def run(self, args: list[str]) -> int:
        return run_backend_main(self.root, args)

    @property
    def entrypoint(self) -> Path:
        return self.root / "main.py"

    def validate(self) -> None:
        if not self.entrypoint.exists():
            raise FileNotFoundError(f"backend entrypoint not found: {self.entrypoint}")
