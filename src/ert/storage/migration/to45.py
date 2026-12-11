from __future__ import annotations

import json
from pathlib import Path

info = "Add the everest_batch_success flag to Everest batches"


def _batch_succeeded(
    ensemble_dir: Path, realization_info: dict[str, dict[str, int]]
) -> bool:
    perturbations = {entry["perturbation"] for entry in realization_info.values()}
    required = set()
    if -1 in perturbations:
        required.add("batch_objectives")
    if perturbations - {-1}:
        required.add("batch_objective_gradient")
    names = set()
    for metadata_file in (ensemble_dir / "blobs").glob("*.blob.json"):
        blob_info = json.loads(metadata_file.read_text(encoding="utf-8"))["blob_info"]
        if blob_info["blob_type"] == "everest_batch_data":
            names.add(blob_info["dataframe_name"])
    return required <= names


def migrate(path: Path) -> None:
    for index_file in path.glob("ensembles/*/index.json"):
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        realization_info = index_data.get("everest_realization_info")
        if realization_info:
            index_data["everest_batch_success"] = _batch_succeeded(
                index_file.parent, realization_info
            )
            index_file.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
