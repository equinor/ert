from __future__ import annotations

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

info = (
    "Convert observation reports stored as <id>.parquet with <id>.json metadata "
    "into ensemble blobs. Reports with unreadable metadata or without data "
    "are removed"
)

_LEGACY_METADATA_NAME = re.compile(r"[0-9a-f]{8}\.json")


def _read_legacy_metadata(metadata_file: Path) -> object:
    try:
        return json.loads(metadata_file.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _convert_observation_reports_into_blobs(path: Path) -> None:
    for legacy_metadata_file in path.glob("ensembles/*/blobs/*.json"):
        if not _LEGACY_METADATA_NAME.fullmatch(legacy_metadata_file.name):
            continue

        blob_dir = legacy_metadata_file.parent
        report_id = legacy_metadata_file.stem
        parquet_file = blob_dir / f"{report_id}.parquet"
        uri = f"{report_id}.blob"
        blob_file = blob_dir / uri

        metadata = _read_legacy_metadata(legacy_metadata_file)
        if not isinstance(metadata, dict):
            legacy_metadata_file.unlink()
            parquet_file.unlink(missing_ok=True)
            logger.warning(
                "Removed observation report with unreadable metadata: %s",
                legacy_metadata_file,
            )
            continue
        if metadata.get("blob_type") != "observation_report":
            legacy_metadata_file.unlink()
            parquet_file.unlink(missing_ok=True)
            logger.warning(
                "Removed legacy blob that is not an observation report: %s",
                legacy_metadata_file,
            )
            continue

        metadata_file = blob_dir / f"{uri}.json"
        if parquet_file.exists() and (blob_file.exists() or metadata_file.exists()):
            logger.warning(
                "Kept observation report %s unconverted, since blob %s exists",
                parquet_file,
                blob_file,
            )
            continue
        if metadata_file.exists():
            legacy_metadata_file.unlink()
            logger.info(
                "Removed legacy metadata %s, since blob metadata %s exists",
                legacy_metadata_file,
                metadata_file,
            )
            continue

        if parquet_file.exists():
            parquet_file.replace(blob_file)
        if not blob_file.exists():
            legacy_metadata_file.unlink()
            logger.warning(
                "Removed metadata of observation report without data: %s",
                legacy_metadata_file,
            )
            continue

        blob_data = {
            "uri": uri,
            "file_size": blob_file.stat().st_size,
            "file_type": "application/parquet",
            "name": "observation_report",
            "blob_info": {
                "blob_type": "observation_report",
                "update_algorithm": "unknown",
            },
        }
        temporary_file = metadata_file.with_suffix(".tmp")
        temporary_file.write_text(json.dumps(blob_data, indent=2), encoding="utf-8")
        temporary_file.replace(metadata_file)
        legacy_metadata_file.unlink()
        logger.info("Converted observation report %s into blob %s", parquet_file, uri)


def migrate(path: Path) -> None:
    _convert_observation_reports_into_blobs(path)
