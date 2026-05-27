from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from semanchor.watermark.pipeline import run_backend_main


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


@dataclass(frozen=True)
class SemAnchorWatermarkSystem:
    """Complete SemAnchor multi-bit watermarking workflow.

    The system uses SemAnchor's precomputed semantic assignment map for both
    embedding and extraction. The underlying engine performs generation,
    segment-level scoring, and RS-based payload decoding.
    """

    config: dict[str, Any]
    root: Path = _repo_root()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SemAnchorWatermarkSystem":
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        root = config_path.resolve().parents[1]
        return cls(config=config, root=root)

    @property
    def assignment_map(self) -> Path:
        return _resolve_path(self.config["assignment"]["map_path"], self.root)

    @property
    def output_dir(self) -> Path:
        return _resolve_path(self.config["output"]["dir"], self.root)

    def validate(self, require_prompt: bool = True) -> None:
        if not self.assignment_map.exists():
            raise FileNotFoundError(f"SemAnchor map not found: {self.assignment_map}")
        prompt_path = self.config["data"].get("prompt_path")
        if require_prompt and prompt_path and not str(prompt_path).startswith("["):
            resolved = _resolve_path(prompt_path, self.root)
            if not resolved.exists():
                raise FileNotFoundError(f"prompt file not found: {resolved}")

    def backend_args(self) -> list[str]:
        model = self.config["model"]
        data = self.config["data"]
        generation = self.config["generation"]
        watermark = self.config["watermark"]
        ecc = self.config["ecc"]
        payload = self.config["payload"]
        output = self.config["output"]

        payload_bits = int(payload["bits"])
        payload_max = int(payload.get("max", 2**payload_bits))
        output_dir = self.output_dir

        args = [
            "--model_name",
            str(model["name"]),
            "--prompt_path",
            str(data["prompt_path"]),
            "--method",
            "rsbh",
            "--method_detect",
            "same",
            "--bh_map_load_path",
            str(self.assignment_map),
            "--payload_mode",
            str(payload.get("mode", "random")),
            "--payload_max",
            str(payload_max),
            "--nsamples",
            str(data.get("nsamples", 100)),
            "--batch_size",
            str(generation.get("batch_size", 1)),
            "--temperature",
            str(generation.get("temperature", 1.0)),
            "--top_p",
            str(generation.get("top_p", 0.95)),
            "--max_gen_len",
            str(generation.get("max_gen_len", 200)),
            "--gamma",
            str(watermark.get("gamma", 0.5)),
            "--delta",
            str(watermark.get("delta", 6.0)),
            "--ngram",
            str(watermark.get("ngram", 1)),
            "--scoring_method",
            str(watermark.get("scoring_method", "none")),
            "--seeding",
            str(watermark.get("seeding", "hash")),
            "--hash_key",
            str(watermark.get("hash_key", 35317)),
            "--segments_num",
            str(ecc.get("segments_num", 4)),
            "--gf_segments_num",
            str(ecc.get("gf_segments_num", 6)),
            "--segment_bit",
            str(ecc.get("segment_bit", 8)),
            "--seed",
            str(self.config.get("seed", 42)),
            "--output_dir",
            str(output_dir),
            "--output_log_path",
            str(output_dir / "output_log.txt"),
            "--do_eval",
            str(output.get("do_eval", True)),
        ]
        if float(self.config.get("attack", {}).get("synonym_rate", 0.0)) > 0:
            args.extend(["--synonym_rate", str(self.config["attack"]["synonym_rate"])])
        return args

    def describe(self) -> dict[str, Any]:
        return {
            "method": "SemAnchor RSBH multi-bit watermarking",
            "map": str(self.assignment_map),
            "payload_bits": int(self.config["payload"]["bits"]),
            "output_dir": str(self.output_dir),
            "backend_args": self.backend_args(),
        }

    def run(self, dry_run: bool = False) -> int:
        self.validate(require_prompt=not dry_run)
        if dry_run:
            print(json.dumps(self.describe(), indent=2))
            return 0
        return run_backend_main(None, self.backend_args())
