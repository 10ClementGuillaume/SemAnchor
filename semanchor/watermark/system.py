from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from semanchor.watermark.pipeline import run_backend_main
from semanchor.assignment.table import SemanticAssignmentTable


REQUIRED_FIELDS = (
    "seed", "model.name", "model.path", "data.prompt_path", "data.nsamples",
    "assignment.map_path", "payload.bits", "payload.mode", "watermark.gamma",
    "watermark.delta", "watermark.ngram", "watermark.seeding", "watermark.hash_key",
    "watermark.scoring_method", "ecc.segments_num", "ecc.gf_segments_num",
    "ecc.segment_bit", "generation.temperature", "generation.top_p",
    "generation.max_gen_len", "generation.batch_size", "attack.synonym_rate",
    "output.dir", "output.do_eval",
)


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
        return cls(config=config)

    def missing_fields(self) -> list[str]:
        fields = list(REQUIRED_FIELDS)
        if (self.config.get("payload") or {}).get("mode") == "fixed":
            fields.append("payload.value")
        missing = []
        for field in fields:
            value = self.config
            for part in field.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if value is None or (isinstance(value, str) and
                                 (not value.strip() or value.strip().startswith("["))):
                missing.append(field)
        return missing

    def _require_fields(self) -> None:
        missing = self.missing_fields()
        if missing:
            raise ValueError("Missing required configuration fields: " + ", ".join(missing))

    @property
    def assignment_map(self) -> Path:
        return _resolve_path(self.config["assignment"]["map_path"], self.root)

    @property
    def output_dir(self) -> Path:
        return _resolve_path(self.config["output"]["dir"], self.root)

    def validate(self, require_prompt: bool = True) -> None:
        self._require_fields()
        cfg = self.config
        if cfg["generation"]["batch_size"] != 1:
            raise ValueError("generation.batch_size must be 1 for the packaged engine")
        if cfg["watermark"]["ngram"] != 1:
            raise ValueError("watermark.ngram must be 1 for the documented assignment interface")
        if cfg["payload"]["mode"] not in ("random", "fixed"):
            raise ValueError("payload.mode must be random or fixed")
        k, n, m = (cfg["ecc"][key] for key in ("segments_num", "gf_segments_num", "segment_bit"))
        if not all(type(x) is int and x > 0 for x in (k, n, m, cfg["payload"]["bits"])):
            raise ValueError("ECC parameters and payload.bits must be positive integers")
        if not k <= n <= 2**m - 1 or cfg["payload"]["bits"] != k * m:
            raise ValueError("Require payload.bits = segments_num * segment_bit and k <= n <= 2**m - 1")
        if cfg["payload"]["mode"] == "fixed" and not 0 <= cfg["payload"]["value"] < 2**cfg["payload"]["bits"]:
            raise ValueError("payload.value must fit payload.bits")
        if not 0 <= cfg["attack"]["synonym_rate"] <= 1:
            raise ValueError("attack.synonym_rate must be between 0 and 1")
        if not isinstance(cfg["output"]["do_eval"], bool):
            raise ValueError("output.do_eval must be a YAML boolean (true or false)")
        if not self.assignment_map.is_file():
            raise FileNotFoundError(f"SemAnchor map not found: {self.assignment_map}")
        table = SemanticAssignmentTable.load(self.assignment_map)
        if table.segments != list(range(n)):
            raise ValueError("assignment.map_path segment IDs must match ecc.gf_segments_num (0 through n-1)")
        if require_prompt:
            resolved = _resolve_path(cfg["data"]["prompt_path"], self.root)
            if not resolved.is_file():
                raise FileNotFoundError(f"prompt file not found: {resolved}")

    def backend_args(self) -> list[str]:
        self._require_fields()
        model = self.config["model"]
        data = self.config["data"]
        generation = self.config["generation"]
        watermark = self.config["watermark"]
        ecc = self.config["ecc"]
        payload = self.config["payload"]
        output = self.config["output"]

        payload_bits = int(payload["bits"])
        payload_max = 2**payload_bits
        output_dir = self.output_dir

        args = [
            "--model_name",
            str(model["name"]),
            "--model_path",
            str(_resolve_path(model["path"], self.root)) if _resolve_path(model["path"], self.root).exists() else str(model["path"]),
            "--prompt_path",
            str(_resolve_path(data["prompt_path"], self.root)),
            "--method",
            "rsbh",
            "--method_detect",
            "same",
            "--bh_map_load_path",
            str(self.assignment_map),
            "--payload_mode",
            str(payload["mode"]),
            "--payload_max",
            str(payload_max),
            "--nsamples",
            str(data["nsamples"]),
            "--batch_size",
            str(generation["batch_size"]),
            "--temperature",
            str(generation["temperature"]),
            "--top_p",
            str(generation["top_p"]),
            "--max_gen_len",
            str(generation["max_gen_len"]),
            "--gamma",
            str(watermark["gamma"]),
            "--delta",
            str(watermark["delta"]),
            "--ngram",
            str(watermark["ngram"]),
            "--scoring_method",
            str(watermark["scoring_method"]),
            "--seeding",
            str(watermark["seeding"]),
            "--hash_key",
            str(watermark["hash_key"]),
            "--segments_num",
            str(ecc["segments_num"]),
            "--gf_segments_num",
            str(ecc["gf_segments_num"]),
            "--segment_bit",
            str(ecc["segment_bit"]),
            "--seed",
            str(self.config["seed"]),
            "--output_dir",
            str(output_dir),
            "--output_log_path",
            str(output_dir / "output_log.txt"),
            "--do_eval",
            str(output["do_eval"]),
            "--synonym_rate",
            str(self.config["attack"]["synonym_rate"]),
        ]
        if payload["mode"] == "fixed":
            args.extend(["--payload", str(payload["value"])])
        return args

    def describe(self) -> dict[str, Any]:
        return {
            "method": "SemAnchor semantic segment assignment with RSBH",
            "map": str(self.assignment_map),
            "payload_bits": int(self.config["payload"]["bits"]),
            "output_dir": str(self.output_dir),
            "backend_args": self.backend_args(),
        }

    def run(self, dry_run: bool = False) -> int:
        if dry_run:
            missing = self.missing_fields()
            if missing:
                print(json.dumps({"status": "incomplete", "missing_fields": missing}, indent=2))
                return 0
            self.validate(require_prompt=False)
            print(json.dumps({"status": "configured", **self.describe()}, indent=2))
            return 0
        self.validate()
        return run_backend_main(None, self.backend_args())
