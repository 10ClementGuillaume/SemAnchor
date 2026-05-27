from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np


def segment_balance(
    mapping: Mapping[int, int],
    token_freqs: Iterable[float],
    n_segments: int | None = None,
) -> dict[str, float | list[float] | list[int]]:
    freq = np.asarray(list(token_freqs), dtype=np.float64)
    if n_segments is None:
        n_segments = max(int(seg) for seg in mapping.values()) + 1

    loads = np.zeros(n_segments, dtype=np.float64)
    counts = np.zeros(n_segments, dtype=np.int64)
    for token_id, segment_id in mapping.items():
        token_id = int(token_id)
        segment_id = int(segment_id)
        if token_id >= len(freq) or segment_id >= n_segments:
            continue
        loads[segment_id] += float(freq[token_id])
        counts[segment_id] += 1

    total = float(loads.sum())
    masses = loads / total if total else loads
    entropy = -sum(float(p) * math.log(float(p)) for p in masses if p > 0)
    min_mass = float(np.min(masses)) if len(masses) else 0.0
    return {
        "segment_counts": counts.tolist(),
        "segment_loads": loads.tolist(),
        "segment_masses": masses.tolist(),
        "segment_mass_cv": float(np.std(masses) / np.mean(masses)) if np.mean(masses) else 0.0,
        "segment_mass_entropy_norm": float(entropy / math.log(n_segments)) if n_segments > 1 else 1.0,
        "segment_mass_max_min_ratio": float(np.max(masses) / min_mass) if min_mass > 0 else float("inf"),
    }


def semantic_stability_score(mapping: Mapping[int, int], synonym_pairs: Iterable[tuple[int, int]]) -> dict[str, float | int]:
    pairs = [(int(a), int(b)) for a, b in synonym_pairs]
    if not pairs:
        return {"ssc": float("nan"), "synonym_pairs": 0, "same_segment_pairs": 0}
    same = sum(int(mapping[a] == mapping[b]) for a, b in pairs if a in mapping and b in mapping)
    return {
        "ssc": same / len(pairs),
        "synonym_pairs": len(pairs),
        "same_segment_pairs": same,
    }
