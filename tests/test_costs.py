from __future__ import annotations

from pathlib import Path

from semanchor.eval.costs import measure_map_costs


ROOT = Path(__file__).resolve().parents[1]


def test_measure_map_costs_smoke() -> None:
    result = measure_map_costs(
        ROOT / "artifacts" / "maps" / "semanchor_freq.pkl",
        load_reps=1,
        lookup_reps=1,
        lookups=100,
    )
    assert result["entries"] == 32000
    assert result["segments"] == 6
    assert result["lookup_ns_mean"] > 0
