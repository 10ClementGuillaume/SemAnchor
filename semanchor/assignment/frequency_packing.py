from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np


def load_frequency_array(path: str | Path, smooth_zeros: bool = True) -> np.ndarray:
    with Path(path).open("rb") as f:
        freq = pickle.load(f)
    freq = np.asarray(freq, dtype=np.float64)
    if smooth_zeros:
        freq = freq + (freq == 0)
    return freq


def greedy_balance_assignment(
    cluster_labels: np.ndarray,
    token_freqs: np.ndarray,
    n_segments: int,
    split_factor: float = 1.5,
) -> tuple[dict[int, int], np.ndarray]:
    """Pack semantic atoms into frequency-balanced segments.

    Small and medium atoms remain intact. Extremely large atoms are split by
    token because otherwise one atom could dominate a segment.
    """

    if n_segments <= 0:
        raise ValueError("n_segments must be positive")

    labels = np.asarray(cluster_labels, dtype=np.int64)
    freqs = np.asarray(token_freqs, dtype=np.float64)
    if len(labels) != len(freqs):
        limit = min(len(labels), len(freqs))
        labels = labels[:limit]
        freqs = freqs[:limit]

    n_clusters = int(labels.max()) + 1
    cluster_freqs = np.zeros(n_clusters, dtype=np.float64)
    cluster_to_tokens: list[list[int]] = [[] for _ in range(n_clusters)]
    for token_id, cluster_id in enumerate(labels):
        cluster_id = int(cluster_id)
        cluster_freqs[cluster_id] += freqs[token_id]
        cluster_to_tokens[cluster_id].append(token_id)

    ideal_load = float(freqs.sum()) / n_segments
    segment_loads = np.zeros(n_segments, dtype=np.float64)
    mapping: dict[int, int] = {}

    for cluster_id in np.argsort(-cluster_freqs):
        cluster_id = int(cluster_id)
        atom_freq = float(cluster_freqs[cluster_id])
        tokens = cluster_to_tokens[cluster_id]
        if atom_freq > ideal_load * split_factor:
            for token_id in tokens:
                target = int(np.argmin(segment_loads))
                mapping[int(token_id)] = target
                segment_loads[target] += freqs[token_id]
        else:
            target = int(np.argmin(segment_loads))
            for token_id in tokens:
                mapping[int(token_id)] = target
            segment_loads[target] += atom_freq

    return mapping, segment_loads


def apply_security_permutation(mapping: dict[int, int], n_segments: int, key: int | None) -> dict[int, int]:
    if key is None:
        return dict(mapping)
    rng = random.Random(key)
    perm = list(range(n_segments))
    rng.shuffle(perm)
    return {int(token_id): int(perm[segment_id]) for token_id, segment_id in mapping.items()}


def build_semantic_mapping(
    cluster_labels: np.ndarray,
    token_freqs: np.ndarray,
    n_segments: int,
    key: int | None = 42,
    split_factor: float = 1.5,
) -> tuple[dict[int, int], np.ndarray]:
    mapping, loads = greedy_balance_assignment(cluster_labels, token_freqs, n_segments, split_factor)
    return apply_security_permutation(mapping, n_segments, key), loads


def load_clusters(path: str | Path) -> np.ndarray:
    with Path(path).open("rb") as f:
        return np.asarray(pickle.load(f))


def save_mapping(mapping: dict[int, int], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_mapping = dict(sorted(mapping.items(), key=lambda item: (item[1], item[0])))
    with path.open("wb") as f:
        pickle.dump(sorted_mapping, f)
