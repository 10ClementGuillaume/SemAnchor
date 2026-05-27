from __future__ import annotations


def require_quality_dependencies() -> None:
    try:
        import bert_score  # noqa: F401
    except ImportError as exc:
        raise ImportError("Install the 'full' dependencies to run BERTScore quality evaluation.") from exc
