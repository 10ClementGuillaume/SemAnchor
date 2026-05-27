from __future__ import annotations

import random

from semanchor.attacks.lexical import apply_attack


def test_deletion_attack_is_deterministic() -> None:
    text = "Semantic anchors make lexical edits easier to handle."
    attacked_1, meta_1 = apply_attack(text, "deletion", 0.25, random.Random(42))
    attacked_2, meta_2 = apply_attack(text, "deletion", 0.25, random.Random(42))
    assert attacked_1 == attacked_2
    assert meta_1 == meta_2
    assert meta_1["num_modified_words"] > 0
