from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SynonymAttackConfig:
    ratio: float
    min_cos_sim: float = 0.95
    transformations_per_example: int = 1


def synonym_substitute(text: str, config: SynonymAttackConfig) -> str:
    """Apply the TextAttack WordNet synonym substitution used in the paper."""

    try:
        from textattack.constraints.semantics import WordEmbeddingDistance
        from textattack.shared import AttackedText
        from textattack.transformations import CompositeTransformation, WordSwapWordNet
    except ImportError as exc:
        raise ImportError("Install the 'full' dependencies to run synonym substitution.") from exc

    transformation = CompositeTransformation([WordSwapWordNet()])
    constraint = WordEmbeddingDistance(min_cos_sim=config.min_cos_sim)
    attacked = AttackedText(text)
    candidates = []
    for candidate in transformation(attacked, indices_to_modify=None):
        if constraint.check_compatibility(transformation) and constraint(candidate, attacked):
            candidates.append(candidate.text)
        if len(candidates) >= config.transformations_per_example:
            break

    if not candidates:
        return text
    return candidates[0]
