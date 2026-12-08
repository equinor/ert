from pathlib import Path
from queue import SimpleQueue

import pytest
import yaml

from ert.base_model_context import use_runtime_plugins
from ert.config import ConfigWarning
from ert.ensemble_evaluator import WarningEvent
from ert.ensemble_evaluator.config import EvaluatorServerConfig
from ert.plugins import get_site_plugins
from ert.run_models.event import EverestBatchResultEvent, StatusEvents
from ert.run_models.everest_run_model import EverestRunModel
from ert.storage import open_storage
from ert.utils import makedirs_if_needed
from everest.config import EverestConfig
from tests.everest.utils import get_optimal_result

CONFIG_FILE_MULTIOBJ = "config_multiobj.yml"
CONFIG_FILE_ADVANCED = "config_advanced.yml"


@pytest.mark.xdist_group("math_func/config_multiobj.yml")
@pytest.mark.slow
def test_math_func_multiobj(cached_example):
    config_path, config_file, _, _ = cached_example("math_func/config_multiobj.yml")

    config = EverestConfig.load_file(Path(config_path) / config_file)

    result = get_optimal_result(config.storage_dir)

    # Check resulting points
    x, y, z = (result.controls["point." + p] for p in ("x", "y", "z"))
    assert x == pytest.approx(0.0, abs=0.05)
    assert y == pytest.approx(0.0, abs=0.05)
    assert z == pytest.approx(0.5, abs=0.05)

    # Check objectives
    assert result.objectives["distance_p"] == pytest.approx(-2 * 0.5**2, abs=0.05)
    assert result.objectives["distance_q"] == pytest.approx(-2 * 1.5**2, abs=0.05)


@pytest.mark.xdist_group("math_func/config_advanced.yml")
@pytest.mark.slow
def test_math_func_advanced(cached_example):
    config_path, config_file, _, _ = cached_example("math_func/config_advanced.yml")

    config = EverestConfig.load_file(Path(config_path) / config_file)
    result = get_optimal_result(config.storage_dir)

    point_names = ["x.0", "x.1", "x.2"]

    # Check resulting points
    x0, x1, x2 = (result.controls["point." + p] for p in point_names)
    assert x0 == pytest.approx(0.1, abs=0.05)
    assert x1 == pytest.approx(0.0, abs=0.05)
    assert x2 == pytest.approx(0.4, abs=0.05)

    # Check optimum value
    assert pytest.approx(result.objectives["distance"], abs=0.1) == -(
        0.25 * (1.6**2 + 1.5**2 + 0.1**2) + 0.75 * (0.4**2 + 0.5**2 + 0.1**2)
    )
    # Expected distance is the weighted average of the (squared) distances
    #  from (x, y, z) to (-1.5, -1.5, 0.5) and (0.5, 0.5, 0.5)
    w = config.model.realizations_weights
    assert w == [0.25, 0.75]
    dist_0 = (x0 + 1.5) ** 2 + (x1 + 1.5) ** 2 + (x2 - 0.5) ** 2
    dist_1 = (x0 - 0.5) ** 2 + (x1 - 0.5) ** 2 + (x2 - 0.5) ** 2
    expected_opt = -(w[0] * (dist_0) + w[1] * (dist_1))
    assert expected_opt == pytest.approx(result.objectives["distance"], abs=0.001)


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_remove_run_path(copy_math_func_test_data_to_tmp):
    with Path("config_minimal.yml").open(encoding="utf-8") as file:
        config_yaml = yaml.safe_load(file)
        config_yaml["simulator"] = {"delete_run_path": True}
        config_yaml["install_jobs"].append(
            {"name": "toggle_failure", "executable": "jobs/fail_simulation.py"}
        )
        config_yaml["forward_model"].append("toggle_failure --fail perturbation_1")
    with Path("config.yml").open("w", encoding="utf-8") as fout:
        yaml.dump(config_yaml, fout)
    config = EverestConfig.load_file("config.yml")

    simulation_dir = config.simulation_dir

    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)

    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)

    # Check the failed simulation folder still exists
    assert (Path(simulation_dir) / "batch_0/realization-0/perturbation_1").exists(), (
        "Simulation folder should be there, something went wrong and was removed!"
    )

    # Check the successful simulation folders do not exist
    assert not (Path(simulation_dir) / "batch_0/realization-0/evaluation_0").exists(), (
        "Simulation folder should not be there, something went wrong!"
    )

    assert not (Path(simulation_dir) / "batch_0/realization-0/simulation_1").exists(), (
        "Simulation folder should not be there, something went wrong!"
    )

    # Manually rolling the output folder between two runs
    makedirs_if_needed(Path(config.output_dir), roll_if_exists=True)

    config.simulator.delete_run_path = False
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)

    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)

    # Check the all simulation folder exist when delete_run_path is set to False
    assert (Path(simulation_dir) / "batch_0/realization-0/perturbation_1").exists(), (
        "Simulation folder should be there, something went wrong and was removed!"
    )

    assert (Path(simulation_dir) / "batch_0/realization-0/evaluation_0").exists(), (
        "Simulation folder should be there, something went wrong and was removed"
    )

    assert (Path(simulation_dir) / "batch_0/realization-0/perturbation_0").exists(), (
        "Simulation folder should be there, something went wrong and was removed"
    )


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_math_func_auto_scaled_controls(copy_math_func_test_data_to_tmp):
    # Arrange
    config = EverestConfig.load_file("config_minimal.yml")
    config.controls[0].scaled_range = (0.3, 0.7)

    # Convergence is slower that's why more batches and start closer to final solution?
    config.controls[0].initial_guess = 0.2
    config.optimization.max_batch_num = 8
    config_dict = {
        **config.model_dump(exclude_none=True),
        "input_constraints": [
            {
                "weights": {"point.x": 1.0, "point.y": 1.0},
                "lower_bound": 0.2,
                "upper_bound": 0.5,
            }
        ],
        "simulator": {"queue_system": {"name": "local", "max_running": 2}},
    }
    with pytest.warns(ConfigWarning, match="The `controls.type` field is deprecated"):
        config = EverestConfig.model_validate(config_dict)

    # Act
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)
    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)

    optimal_result = get_optimal_result(config.storage_dir)

    # Assert
    x, y, z = (optimal_result.controls["point." + p] for p in ("x", "y", "z"))

    assert x == pytest.approx(0.25, abs=0.05)
    assert y == pytest.approx(0.25, abs=0.05)
    assert z == pytest.approx(0.5, abs=0.05)

    # Check optimum value
    optim = -optimal_result.objectives["distance"]  # distance is provided as -distance
    expected_dist = 0.25**2 + 0.25**2
    assert expected_dist == pytest.approx(optim, abs=0.05)


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_math_func_auto_scaled_objectives(copy_math_func_test_data_to_tmp):
    config = EverestConfig.load_file("config_multiobj.yml")
    config_dict = config.model_dump(exclude_none=True)

    config_dict["simulator"] = {"queue_system": {"name": "local", "max_running": 2}}
    del config_dict["objective_functions"][0]["scale"]

    config_dict["environment"]["output_folder"] = "output_no_auto_scale"
    with pytest.warns(ConfigWarning, match="The `controls.type` field is deprecated"):
        config = EverestConfig.model_validate(config_dict)
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)
    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)
    optim1_p = get_optimal_result(config.storage_dir).objectives["distance_p"]
    optim1_q = get_optimal_result(config.storage_dir).objectives["distance_q"]

    config_dict["environment"]["output_folder"] = "output_auto_scale"
    config_dict["optimization"]["auto_scale"] = True
    with pytest.warns(ConfigWarning, match="The `controls.type` field is deprecated"):
        config = EverestConfig.model_validate(config_dict)
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)
    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)
    optim2_p = get_optimal_result(config.storage_dir).objectives["distance_p"]
    optim2_q = get_optimal_result(config.storage_dir).objectives["distance_q"]

    assert optim1_p != optim2_p
    assert optim1_p == pytest.approx(optim2_p, abs=0.05)
    assert optim1_q != optim2_q
    assert optim1_q == pytest.approx(optim2_q, abs=0.05)


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_math_func_auto_scaled_constraints(copy_math_func_test_data_to_tmp):
    config = EverestConfig.load_file("config_advanced.yml")
    config_dict = config.model_dump(exclude_none=True)

    config_dict["simulator"] = {"queue_system": {"name": "local", "max_running": 2}}
    del config_dict["output_constraints"][0]["scale"]

    config_dict["environment"]["output_folder"] = "output_no_auto_scale"
    with pytest.warns(ConfigWarning, match="The `controls.type` field is deprecated"):
        config = EverestConfig.model_validate(config_dict)
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)
    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)
    optim1 = get_optimal_result(config.storage_dir).objectives["distance"]

    config_dict["environment"]["output_folder"] = "output_auto_scale"
    config_dict["optimization"]["auto_scale"] = True
    with pytest.warns(ConfigWarning, match="The `controls.type` field is deprecated"):
        config = EverestConfig.model_validate(config_dict)
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)
    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)
    optim2 = get_optimal_result(config.storage_dir).objectives["distance"]

    assert optim1 != optim2
    assert optim1 == pytest.approx(optim2, abs=0.01)


@pytest.mark.xdist_group("math_func/config_advanced.yml")
@pytest.mark.slow
def test_ensemble_creation(cached_example):
    cached_example("math_func/config_advanced.yml")
    with open_storage("everest_output/simulation_results", "r") as storage:
        ensembles = storage.ensembles
        assert sorted(ensemble.iteration for ensemble in ensembles) == sorted(range(5))


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_math_func_violating_output_constraints_has_no_result(
    copy_math_func_test_data_to_tmp,
):
    config = EverestConfig.load_file("config_advanced.yml")
    config_dict = config.model_dump(exclude_none=True)

    config_dict["simulator"] = {"queue_system": {"name": "local", "max_running": 2}}

    # The first batch violates the output constraint:
    config_dict["optimization"]["max_batch_num"] = 1
    config_dict["controls"][0]["initial_guess"] = 0.05

    with pytest.warns(ConfigWarning, match="The `controls.type` field is deprecated"):
        config = EverestConfig.model_validate(config_dict)
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)
    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)
    optimal_result = get_optimal_result(config.storage_dir)
    assert optimal_result is None  # No feasible result


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_math_func_violating_output_constraints_has_a_result(
    copy_math_func_test_data_to_tmp,
):
    config = EverestConfig.load_file("config_advanced.yml")
    config_dict = config.model_dump(exclude_none=True)

    config_dict["simulator"] = {"queue_system": {"name": "local", "max_running": 2}}

    # The second batch does not violate the output constraint:
    config_dict["optimization"]["max_batch_num"] = 2
    config_dict["controls"][0]["initial_guess"] = 0.05

    with pytest.warns(ConfigWarning, match="The `controls.type` field is deprecated"):
        config = EverestConfig.model_validate(config_dict)
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)
    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)
    optimal_result = get_optimal_result(config.storage_dir)
    assert optimal_result is not None  # Feasible result


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_math_func_violating_input_constraints_has_no_result(
    copy_math_func_test_data_to_tmp,
):
    config = EverestConfig.load_file("config_advanced.yml")
    config_dict = config.model_dump(exclude_none=True)

    config_dict["simulator"] = {"queue_system": {"name": "local", "max_running": 2}}

    # The first batch violates the input constraint:
    config_dict["optimization"]["max_batch_num"] = 1
    config_dict["controls"][0]["initial_guess"] = 0.5

    with pytest.warns(ConfigWarning, match="The `controls.type` field is deprecated"):
        config = EverestConfig.model_validate(config_dict)
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)
    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)
    optimal_result = get_optimal_result(config.storage_dir)
    assert optimal_result is None  # No feasible result


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_math_func_violating_input_constraints_has_a_result(
    copy_math_func_test_data_to_tmp,
):
    config = EverestConfig.load_file("config_advanced.yml")
    config_dict = config.model_dump(exclude_none=True)

    config_dict["simulator"] = {"queue_system": {"name": "local", "max_running": 2}}

    # The second batch does not violate the input constraint:
    config_dict["optimization"]["max_batch_num"] = 2
    config_dict["controls"][0]["initial_guess"] = 0.5

    with pytest.warns(ConfigWarning, match="The `controls.type` field is deprecated"):
        config = EverestConfig.model_validate(config_dict)
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=site_plugins)
    evaluator_server_config = EvaluatorServerConfig()
    run_model.run_experiment(evaluator_server_config)
    optimal_result = get_optimal_result(config.storage_dir)
    assert optimal_result is not None  # Feasible result


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.xdist_group("math_func/config_minimal.yml")
@pytest.mark.parametrize(
    ("unsuccessful_batch", "expected_simulations", "expected_replayed"),
    [
        (None, [], {(0, True), (1, True), (2, True)}),
        (1, ["batch_1", "batch_2"], {(0, True), (1, False), (2, False)}),
    ],
)
def test_that_continue_from_replays_the_leading_successful_batches(
    unsuccessful_batch, expected_simulations, expected_replayed, cached_example
):
    cached_path, config_file, _, _ = cached_example("math_func/config_minimal.yml")
    config_yaml = yaml.safe_load(Path(config_file).read_text("utf-8"))
    old_config = EverestConfig.load_file(Path(cached_path) / config_file)
    with open_storage(old_config.storage_dir, mode="r") as storage:
        old_objectives = {
            ensemble.iteration: ensemble.batch_objectives["distance"].to_list()
            for ensemble in next(storage.experiments).ensembles
            if ensemble.batch_objectives is not None
        }
    assert {0, 1, 2}.issubset(old_objectives)
    if unsuccessful_batch is not None:
        with open_storage(old_config.storage_dir, mode="w") as storage:
            for ensemble in next(storage.experiments).ensembles:
                if ensemble.iteration == unsuccessful_batch:
                    ensemble.save_everest_batch_success(False)

    new_config_dict = config_yaml | {
        "optimization": {**config_yaml["optimization"], "max_batch_num": 3},
        "environment": {
            **config_yaml["environment"],
            "output_folder": "new_output",
            "continue_from": old_config.output_dir,
        },
    }
    Path("config.yml").write_text(yaml.dump(new_config_dict), encoding="utf-8")
    new_config = EverestConfig.load_file("config.yml")
    site_plugins = get_site_plugins()
    status_queue: SimpleQueue[StatusEvents] = SimpleQueue()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(
            new_config, runtime_plugins=site_plugins, status_queue=status_queue
        )
    try:
        run_model.run_experiment(EvaluatorServerConfig())
    finally:
        run_model._storage.close()

    events = []
    while not status_queue.empty():
        events.append(status_queue.get_nowait())
    assert not any(isinstance(event, WarningEvent) for event in events)
    assert {
        (event.batch, event.replayed)
        for event in events
        if isinstance(event, EverestBatchResultEvent)
    } == expected_replayed

    with open_storage(new_config.storage_dir, mode="r") as storage:
        new_objectives = {
            ensemble.iteration: ensemble.batch_objectives["distance"].to_list()
            for ensemble in next(storage.experiments).ensembles
            if ensemble.batch_objectives is not None
        }
    assert sorted(new_objectives) == [0, 1, 2]
    assert new_objectives[0] == old_objectives[0]
    assert new_objectives[1] == old_objectives[1]

    simulation_dir = Path(new_config.simulation_dir)
    new_simulations = (
        sorted(path.name for path in simulation_dir.iterdir())
        if simulation_dir.exists()
        else []
    )
    assert new_simulations == expected_simulations


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.xdist_group("math_func/config_minimal.yml")
def test_that_continue_from_evaluates_batches_when_replay_data_differs(
    cached_example, caplog
):
    cached_path, config_file, _, _ = cached_example("math_func/config_minimal.yml")
    config_yaml = yaml.safe_load(Path(config_file).read_text("utf-8"))
    old_config = EverestConfig.load_file(Path(cached_path) / config_file)
    with open_storage(old_config.storage_dir, mode="w") as storage:
        source_experiment = next(storage.experiments)
        source_ensemble = source_experiment.get_ensemble_by_name("batch_0")
        realization_info = source_ensemble.everest_realization_info
        assert realization_info is not None
        realization_info[0]["model_realization"] += 1
        source_ensemble.save_everest_realization_info(realization_info)

    new_config_dict = config_yaml | {
        "optimization": {**config_yaml["optimization"], "max_batch_num": 3},
        "environment": {
            **config_yaml["environment"],
            "output_folder": "new_output",
            "continue_from": old_config.output_dir,
        },
    }
    Path("config.yml").write_text(yaml.dump(new_config_dict), encoding="utf-8")
    new_config = EverestConfig.load_file("config.yml")
    site_plugins = get_site_plugins()
    status_queue: SimpleQueue[StatusEvents] = SimpleQueue()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(
            new_config, runtime_plugins=site_plugins, status_queue=status_queue
        )
    try:
        run_model.run_experiment(EvaluatorServerConfig())
    finally:
        run_model._storage.close()

    warning = "the requested model realizations differ from the stored batch"
    assert warning in caplog.text
    warnings = []
    while not status_queue.empty():
        event = status_queue.get_nowait()
        if isinstance(event, WarningEvent):
            warnings.append(event.msg)
    assert len(warnings) == 1
    assert warning in warnings[0]
    simulation_dir = Path(new_config.simulation_dir)
    assert sorted(path.name for path in simulation_dir.iterdir()) == [
        "batch_0",
        "batch_1",
        "batch_2",
    ]
    with open_storage(new_config.storage_dir, mode="r") as storage:
        assert sorted(
            ensemble.iteration for ensemble in next(storage.experiments).ensembles
        ) == [0, 1, 2]


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.xdist_group("math_func/config_minimal.yml")
def test_that_continue_from_discards_the_replayed_batches_that_are_not_used(
    cached_example,
):
    cached_path, config_file, _, _ = cached_example("math_func/config_minimal.yml")
    config_yaml = yaml.safe_load(Path(config_file).read_text("utf-8"))
    old_config = EverestConfig.load_file(Path(cached_path) / config_file)
    new_config_dict = config_yaml | {
        "optimization": {**config_yaml["optimization"], "max_batch_num": 1},
        "environment": {
            **config_yaml["environment"],
            "output_folder": "new_output",
            "continue_from": old_config.output_dir,
        },
    }
    Path("config.yml").write_text(yaml.dump(new_config_dict), encoding="utf-8")
    new_config = EverestConfig.load_file("config.yml")
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(new_config, runtime_plugins=site_plugins)
    try:
        run_model.run_experiment(EvaluatorServerConfig())
    finally:
        run_model._storage.close()

    with open_storage(new_config.storage_dir, mode="r") as storage:
        assert sorted(
            ensemble.iteration for ensemble in next(storage.experiments).ensembles
        ) == [0]


@pytest.mark.slow
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.xdist_group("math_func/config_minimal.yml")
def test_that_continue_from_discards_the_replayed_batches_after_a_failure(
    cached_example, monkeypatch
):
    cached_path, config_file, _, _ = cached_example("math_func/config_minimal.yml")
    config_yaml = yaml.safe_load(Path(config_file).read_text("utf-8"))
    old_config = EverestConfig.load_file(Path(cached_path) / config_file)

    replay_batch = EverestRunModel._replay_batch

    def failing_replay_batch(self):
        if self._batch_id == 1:
            raise RuntimeError("failure in batch 1")
        return replay_batch(self)

    monkeypatch.setattr(EverestRunModel, "_replay_batch", failing_replay_batch)
    new_config_dict = config_yaml | {
        "optimization": {**config_yaml["optimization"], "max_batch_num": 2},
        "environment": {
            **config_yaml["environment"],
            "output_folder": "new_output",
            "continue_from": old_config.output_dir,
        },
    }
    Path("config.yml").write_text(yaml.dump(new_config_dict), encoding="utf-8")
    new_config = EverestConfig.load_file("config.yml")
    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(new_config, runtime_plugins=site_plugins)
    try:
        with pytest.raises(RuntimeError, match="failure in batch 1"):
            run_model.run_experiment(EvaluatorServerConfig())
    finally:
        run_model._storage.close()

    with open_storage(new_config.storage_dir, mode="r") as storage:
        assert sorted(
            ensemble.iteration for ensemble in next(storage.experiments).ensembles
        ) == [0]
