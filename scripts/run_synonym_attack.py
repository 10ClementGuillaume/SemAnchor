from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semanchor.attacks.synonym import SynonymAttackConfig, synonym_substitute
from semanchor.data.loaders import get_text, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply WordNet synonym substitution to generated outputs.")
    parser.add_argument("--config", default="configs/synonym.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    attack_cfg = SynonymAttackConfig(
        ratio=float(cfg["ratio"]),
        min_cos_sim=float(cfg.get("min_cos_sim", 0.95)),
        transformations_per_example=int(cfg.get("transformations_per_example", 1)),
        seed=int(cfg["seed"]),
    )
    rows = read_jsonl(cfg["input_path"], limit=cfg.get("limit"))
    out = []
    for row in rows:
        attacked = synonym_substitute(get_text(row), attack_cfg)
        item = dict(row)
        item["original_text"] = get_text(row)
        item["result"] = attacked
        item["attacked_text"] = attacked
        item["attack"] = "synonym"
        item["ratio"] = attack_cfg.ratio
        item["seed"] = attack_cfg.seed
        out.append(item)
    write_jsonl(cfg.get("output_path", "outputs/synonym.jsonl"), out)
    print(json.dumps({"samples": len(out), "output": cfg.get("output_path", "outputs/synonym.jsonl")}, indent=2))


if __name__ == "__main__":
    main()
