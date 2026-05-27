from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semanchor.assignment.metrics import segment_balance
from semanchor.eval.costs import measure_map_costs


def load_pickle(path: str | Path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SemAnchor map balance and lookup cost.")
    parser.add_argument("--map", default="artifacts/maps/semanchor_freq.pkl")
    parser.add_argument("--freq", default="artifacts/maps/token_freq_llama.pkl")
    parser.add_argument("--segments", type=int, default=6)
    parser.add_argument("--output", default="outputs/map_eval.json")
    args = parser.parse_args()

    mapping = load_pickle(args.map)
    freq = np.asarray(load_pickle(args.freq), dtype=np.float64)
    freq = freq + (freq == 0)
    result = {
        "balance": segment_balance(mapping, freq, args.segments),
        "cost": measure_map_costs(args.map, load_reps=5, lookup_reps=2, lookups=100000),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
