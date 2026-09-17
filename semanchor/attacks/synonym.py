from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SynonymAttackConfig:
    ratio: float
    min_cos_sim: float = 0.95
    transformations_per_example: int = 1
    seed: int = 42


def synonym_substitute(text: str, config: SynonymAttackConfig) -> str:
    """Apply seeded WordNet substitution with the paper's cosine constraint.

    The ratio is TextAttack's requested word replacement fraction, not a
    guarantee of the realized edit rate. Each call starts from config.seed.
    """

    if not 0 <= config.ratio <= 1:
        raise ValueError("synonym ratio must be between 0 and 1")
    if config.transformations_per_example < 1:
        raise ValueError("transformations_per_example must be positive")
    if config.ratio == 0 or not text.strip():
        return text

    try:
        from textattack.augmentation import Augmenter
        from textattack.constraints.semantics import WordEmbeddingDistance
        from textattack.shared.utils import set_seed
        from textattack.transformations import WordSwapWordNet
    except ImportError as exc:
        raise ImportError("Install requirements.txt and TextAttack resources to run synonym substitution.") from exc

    set_seed(config.seed)
    augmenter = Augmenter(
        transformation=WordSwapWordNet(),
        constraints=[WordEmbeddingDistance(min_cos_sim=config.min_cos_sim)],
        pct_words_to_swap=config.ratio,
        transformations_per_example=config.transformations_per_example,
    )
    candidates = augmenter.augment(text)
    return candidates[0] if candidates else text
