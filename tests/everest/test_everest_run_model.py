import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock
from unittest.mock import Mock, patch

import numpy as np
import pytest
from ropt.results import FunctionResults, GradientResults
from ropt.workflow import EvaluationBatchContext

from ert.base_model_context import use_runtime_plugins
from ert.config.queue_config import (
    LocalQueueOptions,
    LsfQueueOptions,
    QueueOptions,
    SlurmQueueOptions,
    TorqueQueueOptions,
    parse_string_to_bytes,
)
from ert.ensemble_evaluator import WarningEvent
from ert.plugins import ErtRuntimePlugins, get_site_plugins
from ert.run_models.everest_run_model import EverestRunModel
from ert.storage import open_storage
from ert.storage.local_experiment import ExperimentType
from ert.storage.realization_storage_state import RealizationStorageState
from everest.config import EverestConfig
from everest.strings import STORAGE_DIR
from tests.everest.utils import everest_config_with_defaults


@pytest.fixture
def create_runmodel(
    min_config: dict, monkeypatch: pytest.MonkeyPatch, use_tmpdir: None
) -> Callable:
    monkeypatch.setattr("ert.run_models.run_model.open_storage", Mock())
    monkeypatch.setattr(
        "ert.run_models.everest_run_model._get_internal_files", lambda _: {}
    )

    def _create_runmodel(
        simulator: dict[str, Any] | None = None,
        environment: dict[str, str] | None = None,
        config_path: str | None = None,
        config: dict | None = None,
    ) -> EverestRunModel:
        site_plugins = get_site_plugins()
        with use_runtime_plugins(site_plugins):
            return EverestRunModel.create(
                EverestConfig(
                    **(
                        min_config
                        | ({"simulator": simulator} if simulator else {})
                        | ({"environment": environment} if environment else {})
                        | (
                            {"config_path": config_path}
                            if config_path is not None
                            else {}
                        )
                        | (config if config is not None else {})
                    ),
                ),
                runtime_plugins=site_plugins,
            )

    return _create_runmodel


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.parametrize("queue_system", ["lsf", "local", "torque", "slurm"])
def test_that_queue_system_name_passes_through_create(
    create_runmodel: Callable, queue_system: str
):
    runmodel = create_runmodel(simulator={"queue_system": {"name": queue_system}})
    assert runmodel.queue_config.queue_system == queue_system


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_general_queue_options_properties_pass_through_create(
    create_runmodel: Callable,
):
    properties = {
        "name": "lsf",
        "max_running": 11,
        "submit_sleep": 22,
        "num_cpu": 33,
        "realization_memory": 44,
        "project_code": "foo_code",
        "activate_script": "foo_activate",
    }
    runmodel = create_runmodel(simulator={"queue_system": properties})
    for property_name, value in properties.items():
        assert getattr(runmodel.queue_config.queue_options, property_name) == value


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.parametrize(
    ("config", "config_class"),
    [
        (
            {
                "name": "local",
                "max_running": 0,
                "submit_sleep": 0.0,
                "project_code": "foo",
                "activate_script": "activate_script",
            },
            LocalQueueOptions,
        ),
        (
            {
                "name": "torque",
                "qsub_cmd": "qsub",
                "qstat_cmd": "qstat",
                "qdel_cmd": "qdel",
                "queue": "queue",
                "cluster_label": "cluster_label",
                "job_prefix": "job_prefix",
                "keep_qsub_output": False,
            },
            TorqueQueueOptions,
        ),
        (
            {
                "name": "slurm",
                "sbatch": "sbatch",
                "scancel": "scancel",
                "scontrol": "scontrol",
                "sacct": "sacct",
                "squeue": "squeue",
                "exclude_host": "exclude_host",
                "include_host": "include_host",
                "partition": "some_partition",
                "squeue_timeout": 2.0,
                "max_runtime": 10,
            },
            SlurmQueueOptions,
        ),
        (
            {
                "name": "lsf",
                "bhist_cmd": "bhist",
                "bjobs_cmd": "bjobs",
                "bkill_cmd": "bkill",
                "bsub_cmd": "bsub",
                "exclude_host": "hosts",
                "lsf_queue": "lsf_queue",
                "lsf_resource": "some_resource",
            },
            LsfQueueOptions,
        ),
    ],
)
def test_queue_options_properties_pass_through_create(
    create_runmodel: Callable,
    config: dict[str, str | int | float | bool],
    config_class: QueueOptions,
):
    runmodel = create_runmodel(simulator={"queue_system": config})
    assert runmodel.queue_config.queue_options == config_class(**config)


def test_substitutions_from_everest_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, create_runmodel: Callable
):
    monkeypatch.chdir(tmp_path)
    config_path = Path("./hello/world/strong_optimizer.yml")
    config_dir = config_path.parent
    config_dir.mkdir(parents=True)
    config_path.touch()
    runmodel = create_runmodel(
        simulator={"queue_system": {"name": "lsf", "num_cpu": 1337}},
        config_path=str(config_path),
        environment={
            "simulation_folder": "the_simulations_dir",
            "output_folder": "custom_output_folder",
        },
    )

    assert runmodel.substitutions == {
        "<RUNPATH_FILE>": "hello/world/custom_output_folder/.res_runpath_list",
        "<RUNPATH>": (
            f"{config_dir}"
            "/custom_output_folder"
            "/the_simulations_dir/"
            "batch_<ITER>/realization-<REALIZATION_ID>/<SIM_DIR>"
        ),
        "<ECL_BASE>": "ECLBASE<IENS>",
        "<ECLBASE>": "ECLBASE<IENS>",
        "<NUM_CPU>": "1337",
        "<CONFIG_PATH>": str(config_dir),
        "<CONFIG_FILE>": "strong_optimizer",
    }


@pytest.mark.parametrize("random_seed", [None, 1234])
def test_that_random_seed_passes_through_create(
    create_runmodel: Callable, random_seed: int | None
):
    runmodel = create_runmodel(
        environment={"random_seed": random_seed} if random_seed is not None else None
    )

    if random_seed is None:
        assert runmodel.random_seed > 0
    else:
        assert runmodel.random_seed == random_seed


def _write_continue_from_source(
    output_dir: Path, config: EverestConfig | None = None
) -> None:
    with open_storage(output_dir / STORAGE_DIR, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "experiment_type": ExperimentType.EVEREST,
                "random_seed": 1234,
            }
        )
        experiment.create_ensemble(ensemble_size=1, name="batch_0")
        if config is not None:
            experiment.save_everest_config(config.model_dump(mode="json"))


def test_that_the_experiment_records_the_everest_config(create_runmodel: Callable):
    runmodel = create_runmodel()

    with open_storage(runmodel.storage_path, mode="w") as storage:
        runmodel._storage = storage
        experiment = runmodel._create_experiment_storage()

        config = experiment.load_everest_config()
    assert config["environment"]["random_seed"] == runmodel.random_seed
    assert config["controls"][0]["name"] == "my_control"


def test_that_continue_from_reuses_the_recorded_random_seed(
    create_runmodel: Callable, min_config: dict, tmp_path: Path
):
    source_config = EverestConfig(
        **(min_config | {"environment": {"random_seed": 1234}})
    )
    _write_continue_from_source(tmp_path / "source", source_config)

    runmodel = create_runmodel(
        environment={
            "continue_from": str(tmp_path / "source"),
            "output_folder": "continued",
        },
        config={"optimization": {"max_iterations": 42}},
    )

    assert runmodel.random_seed == 1234


@pytest.mark.parametrize(
    ("environment", "config", "difference"),
    [
        ({"random_seed": 5678}, {}, "environment.random_seed"),
        (
            {},
            {"optimization": {"convergence_tolerance": 0.2}},
            "optimization.convergence_tolerance",
        ),
    ],
)
def test_that_continue_from_rejects_a_changed_config(
    create_runmodel: Callable,
    min_config: dict,
    tmp_path: Path,
    environment: dict[str, int],
    config: dict[str, object],
    difference: str,
):
    source_config = EverestConfig(
        **(min_config | {"environment": {"random_seed": 1234}})
    )
    _write_continue_from_source(tmp_path / "source", source_config)

    with pytest.raises(ValueError, match=rf"settings differ: {re.escape(difference)}$"):
        create_runmodel(
            environment={"continue_from": str(tmp_path / "source"), **environment},
            config=config,
        )


def test_that_continue_from_requires_a_recorded_everest_config(
    create_runmodel: Callable, tmp_path: Path
):
    _write_continue_from_source(tmp_path / "source")

    with pytest.raises(ValueError, match="no recorded Everest configuration"):
        create_runmodel(environment={"continue_from": str(tmp_path / "source")})


@pytest.mark.parametrize("environment", [{}, {"random_seed": 1234}])
def test_that_continue_from_rejects_multiple_everest_experiments(
    create_runmodel: Callable,
    min_config: dict,
    tmp_path: Path,
    environment: dict[str, int],
):
    source = tmp_path / "source"
    config = EverestConfig(**(min_config | {"environment": {"random_seed": 1234}}))
    _write_continue_from_source(source, config)
    _write_continue_from_source(source, config)

    with pytest.raises(ValueError, match="Multiple Everest experiments found"):
        create_runmodel(environment={"continue_from": str(source), **environment})


def test_cores_per_node_is_used_over_defaulted_num_cpu(create_runmodel: Callable):
    with pytest.warns(UserWarning, match="Ignoring cores_per_node as num_cpu was set"):
        runmodel = create_runmodel(config={"simulator": {"cores_per_node": 88}})
    assert runmodel.queue_config.queue_options.num_cpu == 88


def test_cores_per_node_is_ignored_num_cpu_is_set(create_runmodel: Callable):
    with pytest.warns(UserWarning, match="Ignoring cores_per_node.*"):
        runmodel = create_runmodel(
            config={
                "simulator": {
                    "cores_per_node": 88,
                    "queue_system": {"name": "lsf", "num_cpu": 99},
                }
            },
        )
    assert runmodel.queue_config.queue_options.num_cpu == 99


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.parametrize(
    ("config", "config_class"),
    [
        (
            {
                "name": "local",
                "max_running": 0,
                "submit_sleep": 0.0,
                "project_code": "",
                "activate_script": "activate_script",
            },
            LocalQueueOptions,
        ),
        (
            {
                "name": "torque",
                "qsub_cmd": "qsub",
                "qstat_cmd": "qstat",
                "qdel_cmd": "qdel",
                "queue": "queue",
                "cluster_label": "cluster_label",
                "job_prefix": "job_prefix",
                "keep_qsub_output": False,
            },
            TorqueQueueOptions,
        ),
        (
            {
                "name": "slurm",
                "sbatch": "sbatch",
                "scancel": "scancel",
                "scontrol": "scontrol",
                "sacct": "sacct",
                "squeue": "squeue",
                "exclude_host": "exclude_host",
                "include_host": "include_host",
                "partition": "some_partition",
                "squeue_timeout": 2.0,
                "max_runtime": 10,
            },
            SlurmQueueOptions,
        ),
        (
            {
                "name": "lsf",
                "bhist_cmd": "bhist",
                "bjobs_cmd": "bjobs",
                "bkill_cmd": "bkill",
                "bsub_cmd": "bsub",
                "exclude_host": "",
                "lsf_queue": "lsf_queue",
                "lsf_resource": "",
            },
            LsfQueueOptions,
        ),
    ],
)
def test_everest_to_ert_queue_config(config, config_class, create_runmodel):
    """Note that these objects are used directly in the EVEREST
    config, and if you have to make changes to this test, it is likely
    that it is a breaking change to EVEREST
    """
    general_queue_options = {"max_running": 10}
    general_options = {"resubmit_limit": 7}

    runmodel = create_runmodel(
        simulator={"queue_system": config | general_queue_options} | general_options,
    )

    assert runmodel.queue_config.queue_options == config_class(
        **(config | general_queue_options)
    )


@pytest.mark.usefixtures("use_site_configurations_with_lsf_queue_options")
def test_that_site_config_queue_options_do_not_override_user_queue_config(
    min_config, use_tmpdir
):
    ever_config = everest_config_with_defaults(
        simulator={"queue_system": {"name": "local"}}, model={"realizations": [0]}
    )

    site_plugins = get_site_plugins()
    with use_runtime_plugins(site_plugins):
        run_model = EverestRunModel.create(
            ever_config, "some_exp_name", "batch", runtime_plugins=site_plugins
        )
        assert run_model.queue_config.queue_system == "local"


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_queue_settings_are_taken_from_site_config(
    create_runmodel, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    site_plugins = get_site_plugins()
    site_plugins.queue_options = LsfQueueOptions(
        name="lsf", lsf_resource="my_resource", lsf_queue="my_queue"
    )

    with mock.patch(
        "ert.plugins.plugin_manager.ErtRuntimePlugins",
        return_value=site_plugins,
    ):
        runmodel = create_runmodel()

        assert runmodel.queue_config.queue_options == LsfQueueOptions(
            lsf_queue="my_queue", lsf_resource="my_resource"
        )


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.parametrize(
    "max_memory",
    [0, 1, "0", "1", "1b", "1k", "1m", "1g", "1t", "1p", "1G", "1 G", "1Gb", "1 Gb"],
)
def test_that_max_memory_is_passed_to_ert_unchanged(create_runmodel, max_memory):
    runmodel = create_runmodel(simulator={"max_memory": max_memory})

    assert runmodel.queue_config.queue_options.realization_memory == (
        parse_string_to_bytes(max_memory) if isinstance(max_memory, str) else max_memory
    )


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_max_memory_none_is_not_passed_to_ert(create_runmodel):
    runmodel = create_runmodel()
    assert runmodel.queue_config.queue_options.realization_memory == 0


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_resubmit_limit_is_set(create_runmodel):
    runmodel = create_runmodel(simulator={"resubmit_limit": 2})
    assert runmodel.queue_config.max_submit == 3


def test_that_general_user_queue_options_overrides_site_queue_options_via_runmodel(
    min_config, use_tmpdir
):
    local_queue_options = LocalQueueOptions(realization_memory="1110Gb", num_cpu=10)

    def ErtRuntimePluginsWithCustomQueueOptions(**kwargs):
        return ErtRuntimePlugins(**(kwargs | {"queue_options": local_queue_options}))

    with (
        patch(
            "ert.plugins.plugin_manager.ErtRuntimePlugins",
            ErtRuntimePluginsWithCustomQueueOptions,
        ),
    ):
        site_plugins = get_site_plugins()

    ever_config = EverestConfig(
        **(
            min_config
            | {
                "simulator": {
                    "cores_per_node": 2,
                    "max_memory": "2Gb",
                }
            }
        )
    )
    with (
        use_runtime_plugins(site_plugins),
        pytest.warns(UserWarning, match="Ignoring cores_per_node as num_cpu was set"),
    ):
        run_model = EverestRunModel.create(
            everest_config=ever_config, runtime_plugins=site_plugins
        )
    assert (
        run_model.queue_config.queue_options.realization_memory
        == parse_string_to_bytes("2Gb")
    )
    assert run_model.queue_config.queue_options.num_cpu == 2


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.parametrize(
    ("result_specs", "expected_success"),
    [
        ([(FunctionResults, True)], True),
        ([(FunctionResults, False)], False),
        ([(GradientResults, True)], True),
        ([(GradientResults, False)], False),
        ([(FunctionResults, True), (GradientResults, False)], False),
        ([(FunctionResults, False), (GradientResults, True)], False),
        ([(FunctionResults, True), (GradientResults, True)], True),
        ([(FunctionResults, False), (GradientResults, False)], False),
    ],
)
def test_that_optimizer_results_mark_batch_success(
    create_runmodel, monkeypatch, tmp_path, result_specs, expected_success
):
    results = []
    for result_type, is_available in result_specs:
        result = Mock(spec=result_type)
        result.batch_id = 0
        attribute = "functions" if result_type is FunctionResults else "gradients"
        setattr(result, attribute, object() if is_available else None)
        results.append(result)

    monkeypatch.setattr(
        "ert.run_models.everest_run_model.unpack_ropt_results", lambda _: {}
    )
    runmodel = create_runmodel()
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = experiment.create_ensemble(
            name="batch_0", ensemble_size=1, iteration=0
        )
        runmodel._experiment = experiment

        runmodel._handle_optimizer_results(tuple(results))

        assert ensemble.everest_batch_success is expected_success


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_copy_batches_to_replay_stops_at_the_first_unsuccessful_batch(
    create_runmodel, tmp_path
):
    runmodel = create_runmodel()
    experiment_config = runmodel.to_experiment_config()
    source_path = tmp_path / "source"
    with open_storage(source_path, mode="w") as storage:
        source = storage.create_experiment(
            experiment_config=experiment_config, name="source"
        )
        for iteration, successful in [(2, True), (1, False), (0, True)]:
            ensemble = source.create_ensemble(
                name=f"batch_{iteration}", ensemble_size=1, iteration=iteration
            )
            ensemble.save_everest_batch_success(successful)

    with open_storage(tmp_path / "target", mode="w") as storage:
        runmodel._experiment = storage.create_experiment(
            experiment_config=experiment_config, name="target"
        )
        runmodel._copy_batches_to_replay(str(source_path))

        assert runmodel._replayed_batch_ids == {0}
        assert [ensemble.iteration for ensemble in runmodel._experiment.ensembles] == [
            0
        ]
    assert runmodel.status_queue.empty()


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_copy_batches_to_replay_warns_when_no_batch_can_be_replayed(
    create_runmodel, tmp_path
):
    runmodel = create_runmodel()
    experiment_config = runmodel.to_experiment_config()
    source_path = tmp_path / "source"
    with open_storage(source_path, mode="w") as storage:
        source = storage.create_experiment(
            experiment_config=experiment_config, name="source"
        )
        ensemble = source.create_ensemble(name="batch_0", ensemble_size=1, iteration=0)
        ensemble.save_everest_batch_success(False)

    with open_storage(tmp_path / "target", mode="w") as storage:
        runmodel._experiment = storage.create_experiment(
            experiment_config=experiment_config, name="target"
        )
        runmodel._copy_batches_to_replay(str(source_path))

    event = runmodel.status_queue.get_nowait()
    assert isinstance(event, WarningEvent)
    assert event.msg == (
        f"Found no batches to reuse in {source_path}. All batches are evaluated."
    )


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_replay_batch_restores_failures_and_returns_gathered_results(
    create_runmodel, monkeypatch, tmp_path
):
    runmodel = create_runmodel()
    experiment_config = runmodel.to_experiment_config()
    source_path = tmp_path / "source"
    with open_storage(source_path, mode="w") as storage:
        source = storage.create_experiment(
            experiment_config=experiment_config, name="source"
        )
        ensemble = source.create_ensemble(name="batch_0", ensemble_size=2, iteration=0)
        ensemble.set_failure(1, RealizationStorageState.FAILURE_IN_CURRENT)
        ensemble.save_everest_batch_success(True)

    expected_results = (Mock(), Mock())
    gather_results = Mock(return_value=expected_results)

    def gather_simulation_results(self, ensemble):
        return gather_results(ensemble)

    monkeypatch.setattr(
        EverestRunModel, "_gather_simulation_results", gather_simulation_results
    )

    with open_storage(tmp_path / "target", mode="w") as storage:
        runmodel._experiment = storage.create_experiment(
            experiment_config=experiment_config, name="target"
        )
        runmodel._copy_batches_to_replay(str(source_path))

        assert runmodel._replay_batch() == expected_results
        assert runmodel.active_realizations == [True, False]
        gather_results.assert_called_once()


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_replay_validation_detects_different_perturbations(
    create_runmodel, tmp_path
):
    runmodel = create_runmodel()
    with open_storage(tmp_path / "source", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config=runmodel.to_experiment_config(), name="source"
        )
        ensemble = experiment.create_ensemble(
            name="batch_0", ensemble_size=1, iteration=0
        )
        ensemble.save_everest_realization_info(
            {0: {"model_realization": 0, "perturbation": 0}}
        )

        assert (
            runmodel._replay_batch_mismatch(ensemble, np.empty((1, 0)), [0], [-1])
            == "the requested perturbations differ from the stored batch"
        )


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_replay_stops_with_a_warning_when_the_request_has_no_simulations(
    create_runmodel, tmp_path
):
    runmodel = create_runmodel()
    with open_storage(tmp_path / "target", mode="w") as storage:
        runmodel._experiment = storage.create_experiment(
            experiment_config=runmodel.to_experiment_config(), name="target"
        )
        for iteration in range(2):
            runmodel._experiment.create_ensemble(
                name=f"batch_{iteration}", ensemble_size=1, iteration=iteration
            )
        runmodel._replayed_batch_ids = {0, 1}

        runmodel._forward_model_evaluator(
            np.zeros((1, 1)),
            EvaluationBatchContext(
                context=Mock(),
                active=np.array([False]),
                realizations=np.array([0], dtype=np.intc),
                perturbations=np.array([-1], dtype=np.intc),
                function_ids=np.array([0], dtype=np.intc),
            ),
        )

        assert list(runmodel._experiment.ensembles) == []
    event = runmodel.status_queue.get_nowait()
    assert isinstance(event, WarningEvent)
    assert event.msg == (
        "Cannot reuse batch 0 because the request has no simulations. "
        "Evaluating this and later batches."
    )


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_replay_stops_with_a_warning_when_the_stored_run_lacks_the_batch(
    create_runmodel, monkeypatch, tmp_path
):
    monkeypatch.setattr(EverestRunModel, "_get_run_args", Mock(return_value=[]))
    monkeypatch.setattr(EverestRunModel, "_evaluate_and_postprocess", Mock())
    monkeypatch.setattr(EverestRunModel, "_delete_run_path", Mock())
    monkeypatch.setattr(
        EverestRunModel, "_gather_simulation_results", Mock(return_value=(None, None))
    )
    runmodel = create_runmodel()
    runmodel._eval_server_cfg = Mock()
    num_controls = sum(
        len(control.parameter_keys) for control in runmodel._everest_control_configs
    )
    with open_storage(tmp_path / "target", mode="w") as storage:
        runmodel._experiment = storage.create_experiment(
            experiment_config=runmodel.to_experiment_config(), name="target"
        )
        runmodel._experiment.create_ensemble(
            name="batch_1", ensemble_size=1, iteration=1
        )
        runmodel._replayed_batch_ids = {1}

        runmodel._run_forward_model(np.zeros((1, num_controls)), [0], [-1])

        assert [ensemble.iteration for ensemble in runmodel._experiment.ensembles] == [
            0
        ]
    event = runmodel.status_queue.get_nowait()
    assert isinstance(event, WarningEvent)
    assert event.msg == (
        "Cannot reuse batch 0 because the run in continue_from has no simulations "
        "for it. Evaluating this and later batches."
    )


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_discard_replayed_batches_preserves_consumed_and_new_batches(
    create_runmodel, tmp_path
):
    runmodel = create_runmodel()
    with open_storage(tmp_path / "target", mode="w") as storage:
        runmodel._experiment = storage.create_experiment(
            experiment_config=runmodel.to_experiment_config(), name="target"
        )
        for iteration in range(4):
            runmodel._experiment.create_ensemble(
                name=f"batch_{iteration}", ensemble_size=1, iteration=iteration
            )
        runmodel._replayed_batch_ids = {0, 2, 3}

        runmodel._discard_replayed_batches(from_batch=2)

        assert {ensemble.iteration for ensemble in runmodel._experiment.ensembles} == {
            0,
            1,
        }
        assert runmodel._replayed_batch_ids == {0}
