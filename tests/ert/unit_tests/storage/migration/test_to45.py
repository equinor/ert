import json

import pytest

from ert.storage.migration.to45 import migrate


@pytest.mark.parametrize(
    ("stored_dataframes", "expected"),
    [
        pytest.param(["batch_objectives", "batch_objective_gradient"], True),
        pytest.param(["batch_objectives"], False, id="gradient_missing"),
    ],
)
def test_that_migration_sets_batch_success_from_the_stored_batch_results(
    tmp_path, stored_dataframes, expected
):
    ensemble_dir = tmp_path / "ensembles" / "ens-1"
    (ensemble_dir / "blobs").mkdir(parents=True)
    for name in stored_dataframes:
        blob_info = {"blob_type": "everest_batch_data", "dataframe_name": name}
        (ensemble_dir / "blobs" / f"{name}.blob.json").write_text(
            json.dumps({"blob_info": blob_info}), encoding="utf-8"
        )
    realization_info = {
        "0": {"model_realization": 0, "perturbation": -1},
        "1": {"model_realization": 0, "perturbation": 0},
    }
    index_file = ensemble_dir / "index.json"
    index_file.write_text(
        json.dumps({"everest_realization_info": realization_info}), encoding="utf-8"
    )

    migrate(tmp_path)

    migrated = json.loads(index_file.read_text(encoding="utf-8"))
    assert migrated["everest_batch_success"] is expected


def test_that_migration_ignores_legacy_observation_report_metadata(tmp_path):
    ensemble_dir = tmp_path / "ensembles" / "ens-1"
    (ensemble_dir / "blobs").mkdir(parents=True)
    (ensemble_dir / "blobs" / "1234abcd.json").write_text(
        json.dumps({"blob_type": "observation_report", "uri": "1234abcd.parquet"}),
        encoding="utf-8",
    )
    index_file = ensemble_dir / "index.json"
    index_file.write_text(
        json.dumps(
            {
                "everest_realization_info": {
                    "0": {"model_realization": 0, "perturbation": -1}
                }
            }
        ),
        encoding="utf-8",
    )

    migrate(tmp_path)

    migrated = json.loads(index_file.read_text(encoding="utf-8"))
    assert migrated["everest_batch_success"] is False
