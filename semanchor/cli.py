from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path

import numpy as np
import yaml

from semanchor.assignment.frequency_packing import (
    build_semantic_mapping,
    load_clusters,
    load_frequency_array,
    save_mapping,
)
from semanchor.assignment.table import SemanticAssignmentTable
from semanchor.attacks.lexical import apply_attack
from semanchor.data.loaders import get_text, read_jsonl, write_jsonl
from semanchor.eval.costs import measure_map_costs, measure_stage2_rebuild
from semanchor.eval.mapping_diagnostics import evaluate_mappings
from semanchor.watermark.system import SemAnchorWatermarkSystem


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_json(path: str | Path, obj: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_inspect_map(args: argparse.Namespace) -> None:
    table = SemanticAssignmentTable.load(args.map, sha256=args.sha256)
    print(json.dumps(table.summary(), indent=2))


def cmd_build_map(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    clusters = load_clusters(cfg["cluster_path"])
    freq = load_frequency_array(cfg["freq_path"])
    mapping, loads = build_semantic_mapping(
        clusters,
        freq,
        n_segments=int(cfg.get("n_segments", 6)),
        key=cfg.get("key", 42),
        split_factor=float(cfg.get("split_factor", 1.5)),
    )
    save_mapping(mapping, cfg["output_path"])
    write_json(
        cfg.get("summary_path", str(Path(cfg["output_path"]).with_suffix(".summary.json"))),
        {
            "output_path": cfg["output_path"],
            "entries": len(mapping),
            "segment_loads": [float(x) for x in loads],
        },
    )


def cmd_eval_costs(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    rows = []
    for item in cfg["maps"]:
        result = measure_map_costs(
            item["path"],
            load_reps=int(cfg.get("load_reps", 10)),
            lookup_reps=int(cfg.get("lookup_reps", 3)),
            lookups=int(cfg.get("lookups", 100000)),
        )
        result["name"] = item["name"]
        rows.append(result)

    output = {"maps": rows}
    if "stage2" in cfg:
        output["stage2"] = measure_stage2_rebuild(
            cfg["stage2"]["cluster_path"],
            cfg["stage2"]["freq_path"],
            n_segments=int(cfg["stage2"].get("n_segments", 6)),
            key=int(cfg["stage2"].get("key", 42)),
            reps=int(cfg["stage2"].get("reps", 3)),
        )
    write_json(cfg.get("output_path", "outputs/costs.json"), output)
    print(json.dumps(output, indent=2))


def cmd_eval_mapping(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    result = evaluate_mappings(cfg["manifest_path"], cfg["freq_path"])
    write_json(cfg.get("output_path", "outputs/mapping_diagnostics.json"), result)
    print(json.dumps(result, indent=2))


def cmd_attack_lexical(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    rows = read_jsonl(cfg["input_path"], limit=cfg.get("limit"))
    source_pool = []
    if cfg.get("source_pool"):
        source_pool = [get_text(row) for row in read_jsonl(cfg["source_pool"], limit=cfg.get("source_limit"))]
    rng = random.Random(int(cfg.get("seed", 42)))
    attacked_rows = []
    for idx, row in enumerate(rows):
        text = get_text(row)
        attacked, meta = apply_attack(
            text,
            cfg.get("attack", "deletion"),
            float(cfg.get("ratio", 0.05)),
            rng,
            source_pool=source_pool,
            sample_id=str(row.get("id", idx)),
        )
        out = dict(row)
        out["original_text"] = text
        out["attacked_text"] = attacked
        out["attack_metadata"] = meta
        attacked_rows.append(out)
    write_jsonl(cfg.get("output_path", "outputs/attacked.jsonl"), attacked_rows)


def cmd_run_watermark(args: argparse.Namespace) -> None:
    system = SemAnchorWatermarkSystem.from_yaml(args.config)
    raise_code = system.run(dry_run=args.dry_run)
    if raise_code:
        raise SystemExit(raise_code)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="semanchor", description="SemAnchor multi-bit watermarking CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_map = sub.add_parser("inspect-map", help="Inspect a precomputed assignment map")
    inspect_map.add_argument("--map", required=True)
    inspect_map.add_argument("--sha256")
    inspect_map.set_defaults(func=cmd_inspect_map)

    build_map = sub.add_parser("build-map", help="Build a SemAnchor map from atom labels and token frequencies")
    build_map.add_argument("--config", required=True)
    build_map.set_defaults(func=cmd_build_map)

    costs = sub.add_parser("eval-costs", help="Measure assignment table costs")
    costs.add_argument("--config", required=True)
    costs.set_defaults(func=cmd_eval_costs)

    mapping = sub.add_parser("eval-mapping", help="Compute segment mass diagnostics")
    mapping.add_argument("--config", required=True)
    mapping.set_defaults(func=cmd_eval_mapping)

    attack = sub.add_parser("attack-lexical", help="Apply lexical perturbations to JSONL text")
    attack.add_argument("--config", required=True)
    attack.set_defaults(func=cmd_attack_lexical)

    run_wm = sub.add_parser("run-watermark", help="Run the full SemAnchor watermark generation and extraction workflow")
    run_wm.add_argument("--config", required=True)
    run_wm.add_argument("--dry-run", action="store_true", help="Print backend arguments without loading the model")
    run_wm.set_defaults(func=cmd_run_watermark)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
