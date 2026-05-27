from __future__ import annotations

from semanchor.watermark import SegmentWatermarkBackend


def test_packaged_backend_entrypoint_exists() -> None:
    backend = SegmentWatermarkBackend()
    backend.validate()
    assert backend.entrypoint.name == "main.py"
