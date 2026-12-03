import io
import json
from pathlib import Path

import polars as pl
import pytest

from ert.storage import open_storage
from ert.storage.blob_data import BlobType, ObservationReportData
from ert.storage.local_storage import LocalStorage


def _create_storage(root, version):
    with open_storage(root, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=1, name="posterior"
        )
        ensemble_id = ensemble.id
        ensemble_dir = ensemble._path

    index_path = root / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["version"] = version
    index_path.write_text(json.dumps(index), encoding="utf-8")
    return ensemble_id, ensemble_dir


def _write_legacy_report(ensemble_dir, ensemble_id, report_format):
    table = pl.DataFrame(
        {"observation_key": ["OBS_1"], "status": ["Active"], "value": [1.5]}
    )
    if report_format == "parquet":
        blob_dir = ensemble_dir / "blobs"
        blob_dir.mkdir(exist_ok=True)
        payload = blob_dir / "1234abcd.parquet"
        table.write_parquet(payload)
        sidecar = blob_dir / "1234abcd.json"
        sidecar.write_text(
            json.dumps(
                {
                    "blob_type": "observation_report",
                    "uri": payload.name,
                    "file_size": payload.stat().st_size,
                    "ensemble_id": str(ensemble_id),
                }
            ),
            encoding="utf-8",
        )
        return table, [payload, sidecar]

    transition_dir = ensemble_dir / "transition"
    transition_dir.mkdir(exist_ok=True)
    report = transition_dir / "AnalysisCompleteEvent_1234abcd.json"
    report.write_text(
        json.dumps(
            {
                "event_type": "AnalysisCompleteEvent",
                "posterior_id": str(ensemble_id),
                "data": {
                    "header": table.columns,
                    "data": table.rows(),
                    "extra": {"Parent ensemble": "prior"},
                },
            }
        ),
        encoding="utf-8",
    )
    return table, [report]


@pytest.mark.parametrize("version", [31, 44])
@pytest.mark.parametrize("report_format", ["parquet", "transition"])
def test_that_migration_restores_legacy_observation_report(
    tmp_path, version, report_format
):
    ensemble_id, ensemble_dir = _create_storage(tmp_path, version)
    table, old_files = _write_legacy_report(ensemble_dir, ensemble_id, report_format)

    LocalStorage.perform_migration(tmp_path)

    with open_storage(tmp_path) as storage:
        ensemble = storage.get_ensemble(ensemble_id)
        (report,) = ensemble.load_blob_metadata(BlobType.OBSERVATION_REPORT)
        assert isinstance(report.blob_info, ObservationReportData)
        assert report.blob_info.update_algorithm == "unknown"
        assert report.blob_info.summary == (
            {"Parent ensemble": "prior"} if report_format == "transition" else {}
        )
        assert pl.read_parquet(io.BytesIO(ensemble.load_blob(report.uri))).equals(table)
    assert all(not old_file.exists() for old_file in old_files)


def test_that_migration_stops_without_removing_multiple_reports(tmp_path):
    ensemble_id, ensemble_dir = _create_storage(tmp_path, 44)
    _, parquet_files = _write_legacy_report(ensemble_dir, ensemble_id, "parquet")
    _, transition_files = _write_legacy_report(ensemble_dir, ensemble_id, "transition")

    with pytest.raises(ValueError, match=r"multiple.*observation reports"):
        LocalStorage.perform_migration(tmp_path)

    assert all(path.exists() for path in parquet_files + transition_files)
    assert json.loads((tmp_path / "index.json").read_text())["version"] == 44


def test_that_migration_stops_without_removing_metadata_for_missing_report(tmp_path):
    ensemble_id, ensemble_dir = _create_storage(tmp_path, 44)
    _, (payload, sidecar) = _write_legacy_report(ensemble_dir, ensemble_id, "parquet")
    payload.unlink()

    with pytest.raises(FileNotFoundError):
        LocalStorage.perform_migration(tmp_path)

    assert sidecar.exists()
    assert json.loads((tmp_path / "index.json").read_text())["version"] == 44


def test_that_migration_stops_when_legacy_and_current_reports_coexist(tmp_path):
    ensemble_id, ensemble_dir = _create_storage(tmp_path, 44)
    _, old_files = _write_legacy_report(ensemble_dir, ensemble_id, "parquet")
    current_sidecar = ensemble_dir / "blobs" / "abcd1234.blob.json"
    current_sidecar.write_text(
        json.dumps(
            {
                "uri": "abcd1234.blob",
                "file_size": 0,
                "file_type": "application/parquet",
                "name": "observation_report",
                "blob_info": {
                    "blob_type": "observation_report",
                    "update_algorithm": "ensemble_smoother",
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="multiple observation reports"):
        LocalStorage.perform_migration(tmp_path)

    assert current_sidecar.exists()
    assert all(path.exists() for path in old_files)
    assert json.loads((tmp_path / "index.json").read_text())["version"] == 44


def test_that_migration_does_not_read_unrelated_invalid_blob_metadata(tmp_path):
    _, ensemble_dir = _create_storage(tmp_path, 44)
    blob_dir = ensemble_dir / "blobs"
    blob_dir.mkdir()
    sidecar = blob_dir / "abcd1234.blob.json"
    sidecar.write_text("nothing here", encoding="utf-8")

    LocalStorage.perform_migration(tmp_path)

    assert sidecar.read_text(encoding="utf-8") == "nothing here"


@pytest.mark.parametrize("report_format", ["parquet", "transition"])
def test_that_migration_resumes_after_old_report_removal_fails(
    tmp_path, monkeypatch, report_format
):
    ensemble_id, ensemble_dir = _create_storage(tmp_path, 44)
    table, old_files = _write_legacy_report(ensemble_dir, ensemble_id, report_format)
    old_metadata = old_files[-1]
    original_unlink = Path.unlink

    def fail_once(path, *args, **kwargs):
        if path == old_metadata:
            raise OSError("Could not remove old report")
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_once)
        with pytest.raises(OSError, match="Could not remove old report"):
            LocalStorage.perform_migration(tmp_path)

    LocalStorage.perform_migration(tmp_path)

    with open_storage(tmp_path) as storage:
        ensemble = storage.get_ensemble(ensemble_id)
        (report,) = ensemble.load_blob_metadata(BlobType.OBSERVATION_REPORT)
        assert pl.read_parquet(io.BytesIO(ensemble.load_blob(report.uri))).equals(table)
    assert all(not old_file.exists() for old_file in old_files)


def test_that_migration_preserves_native_version_31_report(tmp_path):
    ensemble_id, ensemble_dir = _create_storage(tmp_path, 31)
    blob_dir = ensemble_dir / "blobs"
    blob_dir.mkdir()
    payload = blob_dir / "abcd1234.blob"
    table = pl.DataFrame({"observation_key": ["OBS_1"]})
    table.write_parquet(payload)
    metadata = {
        "uri": payload.name,
        "file_size": payload.stat().st_size,
        "file_type": "application/parquet",
        "name": "observation_report",
        "blob_info": {
            "blob_type": "observation_report",
            "update_algorithm": "ensemble_smoother",
        },
    }
    sidecar = blob_dir / "abcd1234.blob.json"
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")

    LocalStorage.perform_migration(tmp_path)

    with open_storage(tmp_path) as storage:
        ensemble = storage.get_ensemble(ensemble_id)
        (report,) = ensemble.load_blob_metadata(BlobType.OBSERVATION_REPORT)
        assert report.blob_info.update_algorithm == "ensemble_smoother"
        assert pl.read_parquet(io.BytesIO(ensemble.load_blob(report.uri))).equals(table)
    assert json.loads(sidecar.read_text()) == metadata
