from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationConfig:
    model_name: str
    prompt_path: str
    map_path: str
    output_dir: str
    payload_bits: int
    nsamples: int = 100
    temperature: float = 1.0
    top_p: float = 0.95
    max_gen_len: int = 200
    gamma: float = 0.5
    delta: float = 6.0
    ngram: int = 1
    scoring_method: str = "none"
    segments_num: int = 4
    gf_segments_num: int = 6
    segment_bit: int = 8
