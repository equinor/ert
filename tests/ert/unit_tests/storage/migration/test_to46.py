import json

from ert.storage.migration.to46 import migrate


def test_that_migration_removes_ensemble_ids_from_experiment_index(tmp_path):
    index_file = tmp_path / "experiments" / "exp-1" / "index.json"
    index_file.parent.mkdir(parents=True)
    index_file.write_text(
        json.dumps({"id": "exp-1", "name": "experiment", "ensembles": ["ens-1"]}),
        encoding="utf-8",
    )

    migrate(tmp_path)

    assert json.loads(index_file.read_text(encoding="utf-8")) == {
        "id": "exp-1",
        "name": "experiment",
    }
