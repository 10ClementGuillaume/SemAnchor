from __future__ import annotations

import itertools
import json
import pickle
import re
from pathlib import Path

import numpy as np

from semanchor.assignment.metrics import segment_balance, semantic_stability_score


def load_pickle(path: str | Path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def word_to_single_token(tokenizer, word: str) -> int | None:
    bare_ids = tokenizer.encode(word, add_special_tokens=False)
    if len(bare_ids) == 1:
        return int(bare_ids[0])
    prefixed_ids = tokenizer.encode(" " + word, add_special_tokens=False)
    space_ids = tokenizer.encode(" ", add_special_tokens=False)
    if len(prefixed_ids) == len(space_ids) + 1 and prefixed_ids[: len(space_ids)] == space_ids:
        return int(prefixed_ids[-1])
    return None


def build_wordnet_synonym_pairs(tokenizer, freq: np.ndarray, freq_min: float = 1.0) -> list[tuple[int, int]]:
    try:
        from nltk.corpus import wordnet as wn
    except ImportError as exc:
        raise ImportError("Install nltk and WordNet data to build SSC pairs.") from exc

    word_to_tid: dict[str, int | None] = {}
    raw_pairs: set[tuple[int, int]] = set()
    alpha = re.compile(r"^[A-Za-z]+$")

    for synset in wn.all_synsets():
        words = []
        for lemma in synset.lemmas():
            word = lemma.name().replace("_", " ").strip().lower()
            if " " in word or not alpha.match(word):
                continue
            if word not in word_to_tid:
                tid = word_to_single_token(tokenizer, word)
                if tid is None or tid >= len(freq) or float(freq[tid]) < freq_min:
                    word_to_tid[word] = None
                else:
                    word_to_tid[word] = tid
            tid = word_to_tid[word]
            if tid is not None:
                words.append((word, tid))
        for (_, t1), (_, t2) in itertools.combinations(sorted(set(words)), 2):
            if t1 != t2:
                raw_pairs.add((min(t1, t2), max(t1, t2)))
    return sorted(raw_pairs)


def evaluate_mappings(
    manifest_path: str | Path,
    freq_path: str | Path,
    synonym_pairs: list[tuple[int, int]] | None = None,
) -> dict:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    freq = np.asarray(load_pickle(freq_path), dtype=np.float64)
    freq = freq + (freq == 0)
    n_segments = int(manifest["n_segments"])
    variants = {}
    for name, path in manifest["variants"].items():
        mapping = load_pickle(path)
        item = segment_balance(mapping, freq, n_segments)
        if synonym_pairs is not None:
            item.update(semantic_stability_score(mapping, synonym_pairs))
        variants[name] = item
    return {
        "config": {
            "manifest": str(manifest_path),
            "freq_path": str(freq_path),
            "n_segments": n_segments,
            "ssc_definition": "fraction of single-token WordNet synonym pairs assigned to the same segment",
        },
        "variants": variants,
    }
