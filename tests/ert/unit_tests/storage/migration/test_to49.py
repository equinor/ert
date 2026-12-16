import json

from ert.storage.migration.to49 import migrate


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _experiment_index(experiment_id, response_configuration):
    return {
        "id": experiment_id,
        "name": "experiment",
        "experiment": {"response_configuration": response_configuration},
    }


def test_that_migration_moves_finalized_keys_to_each_ensemble_of_the_experiment(
    tmp_path,
):
    experiment_index = tmp_path / "experiments" / "exp-1" / "index.json"
    _write_json(
        experiment_index,
        _experiment_index(
            "exp-1",
            [
                {"type": "summary", "keys": ["FOPR"], "has_finalized_keys": True},
                {"type": "rft", "keys": ["*"], "has_finalized_keys": False},
                {"type": "gen_data", "keys": ["GEN"], "has_finalized_keys": True},
            ],
        ),
    )
    _write_json(
        tmp_path / "experiments" / "exp-2" / "index.json",
        _experiment_index(
            "exp-2",
            [{"type": "summary", "keys": ["WOPR:*"], "has_finalized_keys": False}],
        ),
    )
    for ensemble, experiment_id in [
        ("ens-1", "exp-1"),
        ("ens-2", "exp-1"),
        ("ens-3", "exp-2"),
    ]:
        _write_json(
            tmp_path / "ensembles" / ensemble / "index.json",
            {"id": ensemble, "experiment_id": experiment_id},
        )

    migrate(tmp_path)

    assert {
        str(path.relative_to(tmp_path / "ensembles")): json.loads(
            path.read_text(encoding="utf-8")
        )
        for path in tmp_path.glob("ensembles/*/finalized_keys_*.json")
    } == {
        "ens-1/finalized_keys_summary.json": ["FOPR"],
        "ens-2/finalized_keys_summary.json": ["FOPR"],
    }
    assert json.loads(experiment_index.read_text(encoding="utf-8"))["experiment"][
        "response_configuration"
    ] == [
        {"type": "summary", "keys": ["FOPR"], "has_finalized_keys": False},
        {"type": "rft", "keys": ["*"], "has_finalized_keys": False},
        {"type": "gen_data", "keys": ["GEN"], "has_finalized_keys": True},
    ]
