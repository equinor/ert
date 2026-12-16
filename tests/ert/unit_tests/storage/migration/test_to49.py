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


def _write_ensemble(storage_path, ensemble, experiment_id, response_files):
    ensemble_path = storage_path / "ensembles" / ensemble
    _write_json(
        ensemble_path / "index.json",
        {"id": ensemble, "experiment_id": experiment_id},
    )
    for response_file in response_files:
        (ensemble_path / response_file).parent.mkdir(exist_ok=True)
        (ensemble_path / response_file).touch()


def test_that_migration_moves_finalized_keys_to_ensembles_with_responses_of_the_type(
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
    for ensemble, experiment_id, response_file in [
        ("ens-1", "exp-1", "realization-0/summary.parquet"),
        ("ens-2", "exp-1", "realization-3/summary.parquet"),
        ("ens-3", "exp-2", "realization-0/summary.parquet"),
    ]:
        _write_ensemble(tmp_path, ensemble, experiment_id, [response_file])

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


def test_that_migration_finalizes_keys_only_in_ensembles_holding_responses_of_the_type(
    tmp_path,
):
    experiment_index = tmp_path / "experiments" / "exp-1" / "index.json"
    _write_json(
        experiment_index,
        _experiment_index(
            "exp-1",
            [
                {"type": "summary", "keys": ["FOPR"], "has_finalized_keys": True},
                {"type": "rft", "keys": ["WELL"], "has_finalized_keys": True},
            ],
        ),
    )
    _write_ensemble(tmp_path, "without-responses", "exp-1", [])
    _write_ensemble(tmp_path, "with-rft-only", "exp-1", ["realization-0/rft.parquet"])

    migrate(tmp_path)

    assert [
        str(path.relative_to(tmp_path / "ensembles"))
        for path in tmp_path.glob("ensembles/*/finalized_keys_*.json")
    ] == ["with-rft-only/finalized_keys_rft.json"]
    assert json.loads(experiment_index.read_text(encoding="utf-8"))["experiment"][
        "response_configuration"
    ] == [
        {"type": "summary", "keys": ["FOPR"], "has_finalized_keys": False},
        {"type": "rft", "keys": ["WELL"], "has_finalized_keys": False},
    ]
