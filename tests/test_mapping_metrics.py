from __future__ import annotations

from semanchor.assignment.metrics import segment_balance, semantic_stability_score


def test_segment_balance_cv() -> None:
    mapping = {0: 0, 1: 0, 2: 1, 3: 1}
    freq = [1, 1, 1, 1]
    stats = segment_balance(mapping, freq, n_segments=2)
    assert stats["segment_counts"] == [2, 2]
    assert stats["segment_mass_cv"] == 0.0


def test_semantic_stability_score() -> None:
    mapping = {0: 0, 1: 0, 2: 1}
    stats = semantic_stability_score(mapping, [(0, 1), (0, 2)])
    assert stats["synonym_pairs"] == 2
    assert stats["same_segment_pairs"] == 1
    assert stats["ssc"] == 0.5
