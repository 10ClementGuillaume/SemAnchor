from __future__ import annotations

import pickle
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from semanchor.assignment.frequency_packing import build_semantic_mapping, load_clusters, load_frequency_array


def file_kib(path: str | Path) -> float:
    return Path(path).stat().st_size / 1024


def load_pickle(path: str | Path) -> Any:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def measure_map_costs(path: str | Path, load_reps: int = 10, lookup_reps: int = 3, lookups: int = 100_000) -> dict[str, Any]:
    path = Path(path)
    loads_ms = []
    mapping = None
    for _ in range(load_reps):
        start = time.perf_counter()
        mapping = load_pickle(path)
        loads_ms.append((time.perf_counter() - start) * 1000)

    if not isinstance(mapping, dict):
        raise TypeError(f"expected mapping dict in {path}")

    rng = random.Random(42)
    keys = list(mapping.keys())
    queries = [rng.choice(keys) for _ in range(lookups)]
    lookup_ns = []
    for _ in range(lookup_reps):
        total = 0
        start = time.perf_counter()
        for key in queries:
            total += mapping[key]
        elapsed = time.perf_counter() - start
        if total < 0:
            raise RuntimeError("unreachable guard")
        lookup_ns.append(elapsed * 1e9 / lookups)

    load_mean, load_std = mean_std(loads_ms)
    lookup_mean, lookup_std = mean_std(lookup_ns)
    return {
        "path": str(path),
        "entries": len(mapping),
        "segments": len(set(mapping.values())),
        "file_size_kib": file_kib(path),
        "load_ms_mean": load_mean,
        "load_ms_std": load_std,
        "lookup_ns_mean": lookup_mean,
        "lookup_ns_std": lookup_std,
        "load_reps": load_reps,
        "lookup_reps": lookup_reps,
        "lookup_count_per_rep": lookups,
    }


def measure_stage2_rebuild(
    cluster_path: str | Path,
    freq_path: str | Path,
    n_segments: int = 6,
    key: int = 42,
    reps: int = 3,
) -> dict[str, Any]:
    clusters = load_clusters(cluster_path)
    freq = load_frequency_array(freq_path)
    build_ms = []
    last_mapping = None
    for _ in range(reps):
        start = time.perf_counter()
        last_mapping, _ = build_semantic_mapping(clusters, freq, n_segments=n_segments, key=key)
        build_ms.append((time.perf_counter() - start) * 1000)
    mean, std = mean_std(build_ms)
    return {
        "cluster_path": str(cluster_path),
        "freq_path": str(freq_path),
        "num_cluster_labels": int(len(clusters)),
        "num_semantic_anchors": int(np.max(clusters)) + 1,
        "rebuilt_entries": len(last_mapping or {}),
        "semantic_balance_ms_mean": mean,
        "semantic_balance_ms_std": std,
        "reps": reps,
    }
