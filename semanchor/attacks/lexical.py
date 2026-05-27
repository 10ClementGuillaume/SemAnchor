from __future__ import annotations

import random
import re
from typing import Any

COMMON_INSERT_WORDS = [
    "also",
    "however",
    "therefore",
    "really",
    "just",
    "simply",
    "generally",
    "often",
    "sometimes",
    "perhaps",
    "indeed",
]

TOKEN_RE = re.compile(r"\s+|[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\w\s]", re.UNICODE)
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?$")


def split_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def is_eligible_word(token: str) -> bool:
    return WORD_RE.fullmatch(token) is not None and len(token) > 1


def word_indices(tokens: list[str]) -> list[int]:
    return [idx for idx, token in enumerate(tokens) if is_eligible_word(token)]


def count_words(text: str) -> int:
    return len(word_indices(split_tokens(text)))


def _metadata(attack_name: str, ratio: float, original_text: str, attacked_text: str, num_modified: int) -> dict[str, Any]:
    return {
        "attack": attack_name,
        "ratio": ratio,
        "num_original_words": count_words(original_text),
        "num_modified_words": num_modified,
        "num_attacked_words": count_words(attacked_text),
    }


def _cleanup(text: str) -> str:
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def delete_words(text: str, ratio: float, rng: random.Random) -> tuple[str, dict[str, Any]]:
    tokens = split_tokens(text)
    eligible = word_indices(tokens)
    if not text or ratio <= 0 or not eligible:
        return text, _metadata("deletion", ratio, text, text, 0)

    n_delete = min(len(eligible), round(ratio * len(eligible)))
    if n_delete <= 0:
        return text, _metadata("deletion", ratio, text, text, 0)

    delete_set = set(rng.sample(eligible, n_delete))
    attacked = "".join(token for idx, token in enumerate(tokens) if idx not in delete_set)
    attacked = _cleanup(attacked)
    return attacked, _metadata("deletion", ratio, text, attacked, n_delete)


def insert_words(text: str, ratio: float, rng: random.Random) -> tuple[str, dict[str, Any]]:
    tokens = split_tokens(text)
    eligible = word_indices(tokens)
    if not text or ratio <= 0 or not eligible:
        return text, _metadata("insertion", ratio, text, text, 0)

    n_insert = round(ratio * len(eligible))
    if n_insert <= 0:
        return text, _metadata("insertion", ratio, text, text, 0)

    insertion_points = [idx + 1 for idx in eligible]
    inserts_by_pos: dict[int, list[str]] = {}
    for _ in range(n_insert):
        pos = rng.choice(insertion_points)
        inserts_by_pos.setdefault(pos, []).append(rng.choice(COMMON_INSERT_WORDS))

    out: list[str] = []
    for idx, token in enumerate(tokens):
        out.append(token)
        for inserted in inserts_by_pos.get(idx + 1, []):
            out.extend([" ", inserted])

    attacked = _cleanup("".join(out))
    return attacked, _metadata("insertion", ratio, text, attacked, n_insert)


def copy_paste_splice(
    text: str,
    source_pool: list[str],
    ratio: float,
    rng: random.Random,
    sample_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    tokens = split_tokens(text)
    eligible = word_indices(tokens)
    if not text or ratio <= 0 or not eligible or not source_pool:
        return text, _metadata("copy_paste", ratio, text, text, 0)

    span_len = max(1, round(ratio * len(eligible)))
    source_indices = list(range(len(source_pool)))
    if sample_id is not None:
        try:
            current = int(sample_id)
            if len(source_indices) > 1 and current in source_indices:
                source_indices.remove(current)
        except ValueError:
            pass

    span_words: list[str] = []
    for _ in range(20):
        source = source_pool[rng.choice(source_indices)]
        source_words = [tok for tok in split_tokens(source) if is_eligible_word(tok)]
        if len(source_words) >= span_len:
            start = rng.randint(0, len(source_words) - span_len)
            span_words = source_words[start : start + span_len]
            break
    if not span_words:
        return text, _metadata("copy_paste", ratio, text, text, 0)

    insert_after = rng.choice(eligible) + 1
    attacked = "".join(tokens[:insert_after] + [" ", " ".join(span_words), " "] + tokens[insert_after:])
    attacked = _cleanup(attacked)
    return attacked, _metadata("copy_paste", ratio, text, attacked, len(span_words))


def apply_attack(
    text: str,
    attack_name: str,
    ratio: float,
    rng: random.Random,
    source_pool: list[str] | None = None,
    sample_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    normalized = attack_name.replace("-", "_")
    if normalized == "none" or ratio <= 0:
        return text, _metadata(normalized, ratio, text, text, 0)
    if normalized == "deletion":
        return delete_words(text, ratio, rng)
    if normalized == "insertion":
        return insert_words(text, ratio, rng)
    if normalized in {"copy_paste", "copy_paste_splice", "splicing"}:
        return copy_paste_splice(text, source_pool or [], ratio, rng, sample_id=sample_id)
    raise ValueError(f"Unknown attack: {attack_name}")
