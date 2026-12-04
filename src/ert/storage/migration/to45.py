from __future__ import annotations

import io
import json
import logging
import os
import re
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

logger = logging.getLogger(__name__)

info = "Migrate legacy observation reports into ensemble blobs"

_LEGACY_PARQUET = re.compile(r"[0-9a-f]{8}\.parquet")
_LEGACY_SIDECAR = re.compile(r"[0-9a-f]{8}\.json")
_TRANSITION_REPORT = re.compile(r"AnalysisCompleteEvent_([0-9a-f]{8})\.json")


def _report_metadata(
    uri: str, data: bytes, summary: dict[str, str]
) -> dict[str, object]:
    return {
        "uri": uri,
        "file_size": len(data),
        "file_type": "application/parquet",
        "name": "observation_report",
        "blob_info": {
            "blob_type": "observation_report",
            "update_algorithm": "unknown",
            "summary": summary,
        },
    }


def _report_paths(blob_dir: Path, uri: str) -> tuple[Path, Path]:
    payload = blob_dir / uri
    sidecar = blob_dir / f"{uri}.json"
    if payload.is_symlink() or sidecar.is_symlink():
        raise ValueError(f"Observation report destination is a symlink: {uri}")
    return payload, sidecar


def _read_parquet_report(
    sidecar: Path, metadata: dict[str, object]
) -> tuple[str, bytes, dict[str, str], list[Path]]:
    filename = metadata["uri"]
    if (
        not isinstance(filename, str)
        or not _LEGACY_PARQUET.fullmatch(filename)
        or sidecar.name != f"{Path(filename).stem}.json"
        or metadata.get("ensemble_id") != sidecar.parent.parent.name
    ):
        raise ValueError(f"Invalid legacy observation report metadata in {sidecar}")
    payload = sidecar.parent / filename
    if not payload.resolve().is_relative_to(sidecar.parent.resolve()):
        raise ValueError(
            f"Observation report resolves outside blob directory: {payload}"
        )
    uri = f"{Path(filename).stem}.blob"
    new_payload, new_sidecar = _report_paths(sidecar.parent, uri)
    if payload.exists():
        data = payload.read_bytes()
    elif new_payload.exists() and new_sidecar.exists():
        data = new_payload.read_bytes()
        if json.loads(new_sidecar.read_text(encoding="utf-8")) != _report_metadata(
            uri, data, {}
        ):
            raise FileNotFoundError(f"Legacy observation report is missing: {payload}")
    else:
        raise FileNotFoundError(f"Legacy observation report is missing: {payload}")
    if metadata.get("file_size") != len(data):
        raise ValueError(f"Invalid legacy observation report size in {sidecar}")
    pl.read_parquet(io.BytesIO(data))
    return uri, data, {}, [payload, sidecar]


def _read_transition_report(
    path: Path,
) -> tuple[str, bytes, dict[str, str], list[Path]]:
    match = _TRANSITION_REPORT.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Invalid transition report name: {path}")
    event = json.loads(path.read_text(encoding="utf-8"))
    if (
        event["event_type"] != "AnalysisCompleteEvent"
        or event["posterior_id"] != path.parent.parent.name
    ):
        raise ValueError(f"Invalid transition observation report: {path}")
    section = event["data"]
    summary = section.get("extra") or {}
    if not isinstance(summary, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in summary.items()
    ):
        raise ValueError(f"Invalid transition observation report summary: {path}")
    table = pl.DataFrame(
        section["data"],
        schema=section["header"],
        orient="row",
        infer_schema_length=None,
    )
    buffer = io.BytesIO()
    table.write_parquet(buffer)
    return f"{match[1]}.blob", buffer.getvalue(), summary, [path]


def _write_transaction(destination: Path, data: bytes, source: Path) -> None:
    mode = stat.S_IMODE(source.stat().st_mode)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.flush()
            os.fchmod(file.fileno(), mode)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def _migrate_ensemble(ensemble_dir: Path) -> None:
    blob_dir = ensemble_dir / "blobs"
    legacy_sidecars: list[tuple[Path, dict[str, object]]] = []
    for sidecar in blob_dir.glob("*.json"):
        if not _LEGACY_SIDECAR.fullmatch(sidecar.name):
            continue
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("blob_type") == "observation_report":
            legacy_sidecars.append((sidecar, metadata))

    transition_reports = list(
        (ensemble_dir / "transition").glob("AnalysisCompleteEvent_*.json")
    )
    if len(legacy_sidecars) + len(transition_reports) > 1:
        raise ValueError(f"Found multiple legacy observation reports in {ensemble_dir}")
    if legacy_sidecars:
        uri, data, summary, source_files = _read_parquet_report(*legacy_sidecars[0])
    elif transition_reports:
        uri, data, summary, source_files = _read_transition_report(
            transition_reports[0]
        )
    else:
        return

    expected_sidecar = blob_dir / f"{uri}.json"
    for sidecar in blob_dir.glob("*.blob.json"):
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if (
            metadata.get("blob_info", {}).get("blob_type") == "observation_report"
            and sidecar != expected_sidecar
        ):
            raise ValueError(f"Found multiple observation reports in {ensemble_dir}")

    blob_dir.mkdir(parents=True, exist_ok=True)
    blob_file, metadata_file = _report_paths(blob_dir, uri)
    blob_metadata = _report_metadata(uri, data, summary)
    if blob_file.exists():
        if blob_file.read_bytes() != data:
            raise ValueError(f"Observation report blob already exists: {blob_file}")
    else:
        _write_transaction(blob_file, data, source_files[0])
    if metadata_file.exists():
        if json.loads(metadata_file.read_text(encoding="utf-8")) != blob_metadata:
            raise ValueError(
                f"Observation report metadata already exists: {metadata_file}"
            )
    else:
        _write_transaction(
            metadata_file,
            json.dumps(blob_metadata, indent=2).encode("utf-8"),
            source_files[-1],
        )

    for source in source_files:
        source.unlink(missing_ok=True)
    logger.info("Migrated observation report to %s", blob_file)


def _migrate_observation_reports(path: Path) -> None:
    ensembles_dir = path / "ensembles"
    if not ensembles_dir.exists():
        return
    for ensemble_dir in ensembles_dir.iterdir():
        if ensemble_dir.is_dir():
            _migrate_ensemble(ensemble_dir)


def migrate(path: Path) -> None:
    _migrate_observation_reports(path)
