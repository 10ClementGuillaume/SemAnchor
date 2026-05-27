from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def cluster_embeddings(
    embeddings: np.ndarray,
    n_clusters: int = 3200,
    pca_dim: int = 512,
    seed: int = 42,
    batch_size: int = 2048,
) -> np.ndarray:
    """Build semantic atoms from token embeddings.

    This function requires scikit-learn. The large embedding matrix is not
    shipped in this package; use the placeholder link in the README or
    regenerate it from the target model.
    """

    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA

    normalized = l2_normalize(embeddings)
    if pca_dim and pca_dim < normalized.shape[1]:
        normalized = PCA(n_components=pca_dim, random_state=seed).fit_transform(normalized)
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=batch_size,
        random_state=seed,
        n_init=10,
        reassignment_ratio=0.01,
    )
    return kmeans.fit_predict(normalized).astype(np.int32)


def save_atom_labels(labels: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(np.asarray(labels, dtype=np.int32), f)


def load_atom_labels(path: str | Path) -> np.ndarray:
    with Path(path).open("rb") as f:
        return np.asarray(pickle.load(f), dtype=np.int32)
