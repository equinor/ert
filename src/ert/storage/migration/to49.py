from __future__ import annotations

import json
from pathlib import Path

info = "Move finalized response keys from experiments to their ensembles"

_RESPONSE_TYPES_FINALIZED_BY_RESPONSES = {"summary", "rft", "seismic"}


def _has_response_data(ensemble_path: Path, response_type: str) -> bool:
    return any(ensemble_path.glob(f"realization-*/{response_type}.parquet"))


def migrate(path: Path) -> None:
    ensembles_by_experiment: dict[str, list[Path]] = {}
    for index_file in path.glob("ensembles/*/index.json"):
        experiment_id = json.loads(index_file.read_text(encoding="utf-8"))[
            "experiment_id"
        ]
        ensembles_by_experiment.setdefault(experiment_id, []).append(index_file.parent)

    for index_file in path.glob("experiments/*/index.json"):
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        finalized_configs = [
            config
            for config in index_data.get("experiment", {}).get(
                "response_configuration", []
            )
            if config.get("type") in _RESPONSE_TYPES_FINALIZED_BY_RESPONSES
            and config.get("has_finalized_keys")
        ]
        if not finalized_configs:
            continue
        for config in finalized_configs:
            for ensemble_path in ensembles_by_experiment.get(index_data["id"], []):
                if _has_response_data(ensemble_path, config["type"]):
                    (
                        ensemble_path / f"finalized_keys_{config['type']}.json"
                    ).write_text(json.dumps(config.get("keys", [])), encoding="utf-8")
            config["has_finalized_keys"] = False
        index_file.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
