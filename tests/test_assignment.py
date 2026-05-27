from __future__ import annotations

from pathlib import Path

import numpy as np

from semanchor.assignment.frequency_packing import build_semantic_mapping
from semanchor.assignment.table import SemanticAssignmentTable


ROOT = Path(__file__).resolve().parents[1]


def test_precomputed_map_loads() -> None:
    table = SemanticAssignmentTable.load(ROOT / "artifacts" / "maps" / "semanchor_freq.pkl")
    summary = table.summary()
    assert summary["entries"] == 32000
    assert summary["num_segments"] == 6


def test_frequency_packing_returns_all_tokens() -> None:
    clusters = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    freq = np.array([10, 10, 5, 5, 1, 1], dtype=np.float64)
    mapping, loads = build_semantic_mapping(clusters, freq, n_segments=2, key=42)
    assert sorted(mapping) == [0, 1, 2, 3, 4, 5]
    assert len(loads) == 2
