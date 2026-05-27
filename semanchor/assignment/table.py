from __future__ import annotations

import hashlib
import pickle
from collections.abc import Mapping
from pathlib import Path


class SemanticAssignmentTable:
    """Payload-independent token-to-segment assignment table."""

    def __init__(self, mapping: Mapping[int, int]):
        self.mapping = {int(token_id): int(segment_id) for token_id, segment_id in mapping.items()}
        if not self.mapping:
            raise ValueError("assignment table is empty")

    @classmethod
    def load(cls, path: str | Path, sha256: str | None = None) -> "SemanticAssignmentTable":
        path = Path(path)
        if sha256 is not None:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != sha256:
                raise ValueError(f"checksum mismatch for {path}: expected {sha256}, got {digest}")
        with path.open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, Mapping):
            raise TypeError(f"expected a mapping in {path}, got {type(obj).__name__}")
        return cls(obj)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(dict(sorted(self.mapping.items())), f)

    def __getitem__(self, token_id: int) -> int:
        return self.mapping[int(token_id)]

    def get(self, token_id: int, default: int | None = None) -> int | None:
        return self.mapping.get(int(token_id), default)

    def __len__(self) -> int:
        return len(self.mapping)

    @property
    def segments(self) -> list[int]:
        return sorted(set(self.mapping.values()))

    def summary(self) -> dict[str, int | list[int]]:
        return {
            "entries": len(self.mapping),
            "num_segments": len(self.segments),
            "segments": self.segments,
        }
