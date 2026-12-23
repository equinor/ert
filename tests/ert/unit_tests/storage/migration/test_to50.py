import json
import logging

import polars as pl
import pytest

from ert.storage.blob_data import BlobStorageData, ObservationReportData
from ert.storage.migration.to50 import migrate

LEGACY_METADATA = {
    "blob_type": "observation_report",
    "uri": "1234abcd.parquet",
    "file_size": 0,
    "ensemble_id": "6ec3d3f0-8b5b-4a3f-9c1a-3f6a3b0f1c11",
}


@pytest.mark.parametrize(
    "report_file_name",
    [
        pytest.param("1234abcd.parquet", id="legacy_report"),
        pytest.param("1234abcd.blob", id="report_renamed_by_interrupted_migration"),
    ],
)
def test_that_migration_converts_legacy_observation_report_into_blob(
    tmp_path, report_file_name
):
    blob_dir = tmp_path / "ensembles" / "posterior" / "blobs"
    blob_dir.mkdir(parents=True)
    report = pl.DataFrame({"observation_key": ["OBS_1"], "status": ["Active"]})
    report.write_parquet(blob_dir / report_file_name)
    (blob_dir / "1234abcd.json").write_text(
        json.dumps(LEGACY_METADATA), encoding="utf-8"
    )

    migrate(tmp_path)

    assert {file.name for file in blob_dir.iterdir()} == {
        "1234abcd.blob",
        "1234abcd.blob.json",
    }
    meta = BlobStorageData.model_validate_json(
        (blob_dir / "1234abcd.blob.json").read_text(encoding="utf-8")
    )
    assert isinstance(meta.blob_info, ObservationReportData)
    assert meta.blob_info.update_algorithm == "unknown"
    assert meta.file_size == (blob_dir / meta.uri).stat().st_size
    assert pl.read_parquet(blob_dir / meta.uri).equals(report)


@pytest.mark.parametrize(
    ("legacy_files", "expected_warning"),
    [
        pytest.param(
            {"1234abcd.json": json.dumps(LEGACY_METADATA)},
            "Removed metadata of observation report without data",
            id="report_without_data",
        ),
        pytest.param(
            {"1234abcd.json": "{", "1234abcd.parquet": "report"},
            "Removed observation report with unreadable metadata",
            id="unreadable_metadata",
        ),
    ],
)
def test_that_migration_removes_legacy_observation_report_it_cannot_convert(
    tmp_path, caplog, legacy_files, expected_warning
):
    blob_dir = tmp_path / "ensembles" / "posterior" / "blobs"
    blob_dir.mkdir(parents=True)
    for name, content in legacy_files.items():
        (blob_dir / name).write_text(content, encoding="utf-8")
    current_metadata = '{"uri": "abcd1234.blob"}'
    (blob_dir / "abcd1234.blob.json").write_text(current_metadata, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        migrate(tmp_path)

    assert {file.name for file in blob_dir.iterdir()} == {"abcd1234.blob.json"}
    assert (blob_dir / "abcd1234.blob.json").read_text() == current_metadata
    assert expected_warning in caplog.text


def test_that_migration_leaves_legacy_blob_of_other_type_untouched(tmp_path, caplog):
    blob_dir = tmp_path / "ensembles" / "posterior" / "blobs"
    blob_dir.mkdir(parents=True)
    legacy_metadata = json.dumps({"blob_type": "matrix"})
    (blob_dir / "1234abcd.json").write_text(legacy_metadata, encoding="utf-8")
    (blob_dir / "1234abcd.parquet").write_text("matrix", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        migrate(tmp_path)

    assert (blob_dir / "1234abcd.json").read_text() == legacy_metadata
    assert (blob_dir / "1234abcd.parquet").read_text() == "matrix"
    assert "Left legacy blob that is not an observation report" in caplog.text


@pytest.mark.parametrize(
    ("legacy_files", "expected_files"),
    [
        pytest.param(
            {
                "1234abcd.json": json.dumps(LEGACY_METADATA),
                "1234abcd.parquet": "report",
            },
            {
                "1234abcd.json",
                "1234abcd.parquet",
                "1234abcd.blob",
                "1234abcd.blob.json",
            },
            id="legacy_report_with_data",
        ),
        pytest.param(
            {"1234abcd.json": json.dumps(LEGACY_METADATA)},
            {"1234abcd.blob", "1234abcd.blob.json"},
            id="legacy_report_without_data",
        ),
    ],
)
def test_that_migration_keeps_existing_blob_with_same_id_as_legacy_report(
    tmp_path, legacy_files, expected_files
):
    blob_dir = tmp_path / "ensembles" / "posterior" / "blobs"
    blob_dir.mkdir(parents=True)
    for name, content in legacy_files.items():
        (blob_dir / name).write_text(content, encoding="utf-8")
    (blob_dir / "1234abcd.blob").write_text("scalars", encoding="utf-8")
    current_metadata = '{"uri": "1234abcd.blob"}'
    (blob_dir / "1234abcd.blob.json").write_text(current_metadata, encoding="utf-8")

    migrate(tmp_path)

    assert {file.name for file in blob_dir.iterdir()} == expected_files
    assert (blob_dir / "1234abcd.blob").read_text() == "scalars"
    assert (blob_dir / "1234abcd.blob.json").read_text() == current_metadata
