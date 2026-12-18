from __future__ import annotations

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

info = "Group blobs by type"

_BLOB_TYPES = {
    "observation_report",
    "update_data_table",
    "matrix",
    "scaling_factors",
    "rho_matrix",
    "everest_batch_data",
    "scalars",
}


def _group_blobs_by_type(collection_dir: Path) -> None:
    if not collection_dir.exists():
        return

    for owner_dir in collection_dir.iterdir():
        blob_dir = owner_dir / "blobs"
        if not blob_dir.is_dir():
            continue

        for sidecar in blob_dir.glob("*.json"):
            try:
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                uri = metadata["uri"]
                blob_type = metadata["blob_info"]["blob_type"]
            except (json.JSONDecodeError, UnicodeError, KeyError, TypeError) as err:
                logger.warning(
                    "Skipping malformed blob metadata %s: %s", sidecar, err
                )
                continue
            if (
                not isinstance(uri, str)
                or not re.fullmatch(r"[0-9a-f]{8}\.blob", uri)
                or sidecar.name != f"{uri}.json"
            ):
                raise ValueError(
                    f"Blob URI does not match metadata filename: {sidecar}"
                )
            if not isinstance(blob_type, str) or blob_type not in _BLOB_TYPES:
                raise ValueError(f"Unknown blob type in {sidecar}: {blob_type!r}")
            destination = blob_dir / blob_type
            destination.mkdir(parents=True, exist_ok=True)
            blob = blob_dir / uri
            target_blob = destination / uri
            target_sidecar = destination / sidecar.name
            if target_sidecar.exists() or (blob.exists() and target_blob.exists()):
                raise FileExistsError(f"Conflicting blob while migrating {sidecar}")
            if blob.exists():
                blob.rename(target_blob)
            sidecar.rename(target_sidecar)
            logger.info("Moved blob %s into %s", uri, destination)


def migrate(path: Path) -> None:
    _group_blobs_by_type(path / "ensembles")
    _group_blobs_by_type(path / "experiments")
