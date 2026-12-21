import json
import logging

import polars as pl
import pytest

from ert.storage import open_storage
from ert.storage.blob_data import BlobStorageData, EverestBatchData, RhoStorageData
from ert.storage.local_storage import LocalStorage
from ert.storage.migration.to50 import migrate


@pytest.mark.parametrize(
    ("source_dir", "blob_info"),
    [
        ("ensembles", EverestBatchData(dataframe_name="batch_objectives")),
        (
            "experiments",
            RhoStorageData(
                update_algorithm="distance",
                data_type="float64",
                param_name="PORO",
            ),
        ),
    ],
)
@pytest.mark.parametrize("data_already_moved", [False, True])
def test_that_migration_groups_blobs_without_changing_uris(
    tmp_path, source_dir, blob_info, data_already_moved
):
    blob_dir = tmp_path / source_dir / "id" / "blobs"
    blob_dir.mkdir(parents=True)
    uri = "1234abcd.blob"
    metadata = BlobStorageData(
        uri=uri,
        file_size=4,
        file_type="application/octet-stream",
        name="blob",
        blob_info=blob_info,
    )
    sidecar = blob_dir / f"{uri}.json"
    sidecar.write_text(metadata.model_dump_json(), encoding="utf-8")
    target_dir = blob_dir / blob_info.blob_type
    if data_already_moved:
        target_dir.mkdir()
        (target_dir / uri).write_bytes(b"data")
    else:
        (blob_dir / uri).write_bytes(b"data")

    migrate(tmp_path)
    # Verify that rerunning the migration leaves migrated blobs unchanged.
    migrate(tmp_path)

    assert not sidecar.exists()
    assert not (blob_dir / uri).exists()
    assert (target_dir / uri).read_bytes() == b"data"
    assert json.loads((target_dir / f"{uri}.json").read_text()) == (
        metadata.model_dump(mode="json")
    )


def test_that_migration_rejects_mismatched_metadata_uri(tmp_path):
    blob_dir = tmp_path / "ensembles" / "id" / "blobs"
    blob_dir.mkdir(parents=True)
    metadata = BlobStorageData(
        uri="1234abcd.blob",
        file_size=4,
        file_type="application/octet-stream",
        name="blob",
        blob_info=EverestBatchData(dataframe_name="batch_objectives"),
    )
    sidecar = blob_dir / "abcd1234.blob.json"
    sidecar.write_text(metadata.model_dump_json(), encoding="utf-8")

    with pytest.raises(ValueError, match="Blob URI does not match"):
        migrate(tmp_path)

    assert sidecar.exists()


@pytest.mark.parametrize(
    "malformed_metadata",
    [
        pytest.param(b"{", id="invalid-json"),
        pytest.param(b"\xff", id="invalid-utf8"),
        pytest.param(b'{"uri": "1234abcd.blob"}', id="missing-blob-info"),
        pytest.param(b'{"uri": "1234abcd.blob", "blob_info": null}', id="null-info"),
    ],
)
def test_that_migration_skips_malformed_metadata_and_migrates_other_blobs(
    tmp_path, caplog, malformed_metadata
):
    blob_dir = tmp_path / "ensembles" / "id" / "blobs"
    blob_dir.mkdir(parents=True)
    malformed_sidecar = blob_dir / "1234abcd.blob.json"
    malformed_sidecar.write_bytes(malformed_metadata)
    malformed_blob = blob_dir / "1234abcd.blob"
    malformed_blob.write_bytes(b"untouched")
    valid_blob = blob_dir / "abcd1234.blob"
    valid_blob.write_bytes(b"valid")
    valid_sidecar = blob_dir / "abcd1234.blob.json"
    metadata = BlobStorageData(
        uri=valid_blob.name,
        file_size=5,
        file_type="application/octet-stream",
        name="blob",
        blob_info=EverestBatchData(dataframe_name="batch_objectives"),
    )
    valid_sidecar.write_text(metadata.model_dump_json(), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="ert.storage.migration.to50"):
        migrate(tmp_path)

    assert malformed_sidecar.read_bytes() == malformed_metadata
    assert malformed_blob.read_bytes() == b"untouched"
    assert f"Skipping malformed blob metadata {malformed_sidecar}" in caplog.text
    target_dir = blob_dir / "everest_batch_data"
    assert (target_dir / valid_blob.name).read_bytes() == b"valid"
    assert (target_dir / valid_sidecar.name).exists()
    assert not valid_sidecar.exists()


def test_that_storage_migration_preserves_ensemble_and_experiment_blob_reads(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="batch_0"
        )
        objectives = pl.DataFrame({"value": [1.0]})
        ensemble.save_batch_dataframes({"batch_objectives": objectives})
        [ensemble_blob] = ensemble.load_blob_metadata()
        experiment_blob = storage.save_blob(
            name="PORO",
            data=b"rho",
            blob_info=RhoStorageData(
                update_algorithm="distance", data_type="float64", param_name="PORO"
            ),
            file_type="application/octet-stream",
            blob_dir=experiment._path / "blobs",
        )
        ensemble_id = ensemble.id
        experiment_id = experiment.id
        for owner, blob in [(ensemble, ensemble_blob), (experiment, experiment_blob)]:
            blob_dir = owner._path / "blobs"
            type_dir = blob_dir / blob.blob_info.blob_type
            for file in type_dir.iterdir():
                file.rename(blob_dir / file.name)
            type_dir.rmdir()
        storage._index.version = 49
        storage._save_index()

    LocalStorage.perform_migration(tmp_path)

    with open_storage(tmp_path) as storage:
        ensemble = storage.get_ensemble(ensemble_id)
        experiment = storage.get_experiment(experiment_id)
        assert ensemble.batch_objectives.equals(objectives)
        assert ensemble.load_blob(ensemble_blob.uri)
        assert experiment.load_blob(experiment_blob.uri) == b"rho"
