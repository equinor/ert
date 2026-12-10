import datetime as dt
import re
from pathlib import Path
from textwrap import dedent

import pytest
import yaml

from ert.base_model_context import use_runtime_plugins
from ert.config import LocalQueueOptions
from ert.config.queue_config import parse_string_to_bytes
from ert.plugins import ErtRuntimePlugins
from ert.storage import open_storage
from ert.storage.local_experiment import ExperimentType
from everest.config import (
    EverestConfig,
    EverestValidationError,
    ServerConfig,
    SimulatorConfig,
)
from everest.config.control_config import ControlConfig
from everest.config.control_variable_config import ControlVariableConfig
from everest.config.cvar_config import CVaRConfig
from everest.config.optimization_config import OptimizationConfig
from everest.strings import STORAGE_DIR
from tests.everest.utils import MIN_CONFIG, everest_config_with_defaults


@pytest.mark.usefixtures("use_tmpdir")
def test_that_default_test_config_directory_is_the_tests_tmp_path(tmp_path):
    config = everest_config_with_defaults()
    assert Path(config.config_path).resolve() == tmp_path.resolve()


def _write_source_storage(output_dir: Path, random_seed: int) -> None:
    with open_storage(output_dir / STORAGE_DIR, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "experiment_type": ExperimentType.EVEREST,
                "random_seed": random_seed,
            }
        )
        experiment.create_ensemble(ensemble_size=1, name="batch_0")


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.parametrize(
    ("environment", "expected"), [({}, 1234), ({"random_seed": 5678}, 5678)]
)
def test_that_continue_from_uses_the_recorded_random_seed_if_none_is_given(
    environment: dict[str, int], expected: int
) -> None:
    _write_source_storage(Path("source"), random_seed=1234)

    config = everest_config_with_defaults(
        environment={"continue_from": "source", **environment}
    )

    assert config.environment.random_seed == expected


@pytest.mark.usefixtures("use_tmpdir")
def test_that_continue_from_without_recorded_results_generates_a_random_seed() -> None:
    config = everest_config_with_defaults(environment={"continue_from": "missing"})

    assert config.environment.random_seed > 0


def test_that_the_config_dict_includes_the_random_seed_without_environment_input():
    config = everest_config_with_defaults()

    assert config.to_dict()["environment"] == {
        "random_seed": config.environment.random_seed
    }


@pytest.mark.usefixtures("use_tmpdir")
def test_that_validate_continuation_allows_the_listed_changes() -> None:
    source_config = everest_config_with_defaults(
        environment={"random_seed": 1234}
    ).model_dump(mode="json")
    config = everest_config_with_defaults(
        environment={
            "continue_from": "source",
            "output_folder": "continued",
            "simulation_folder": "continued_simulations",
            "random_seed": 1234,
        },
        optimization={
            "max_batch_num": 3,
            "max_function_evaluations": 4,
            "max_iterations": 5,
        },
        simulator={"delete_run_path": True},
        server={"max_runtime": 123},
    )

    config.validate_continuation(source_config)


@pytest.mark.parametrize(
    ("changes", "difference"),
    [
        ({"environment": {"random_seed": 5678}}, "environment.random_seed"),
        (
            {"optimization": {"convergence_tolerance": 0.2}},
            "optimization.convergence_tolerance",
        ),
        (
            {"controls": [yaml.safe_load(MIN_CONFIG)["controls"][0] | {"max": 0.2}]},
            "controls",
        ),
    ],
)
def test_that_validate_continuation_rejects_other_changes(
    changes: dict[str, object], difference: str
) -> None:
    source_config = everest_config_with_defaults(
        environment={"random_seed": 1234}
    ).model_dump(mode="json")
    config = everest_config_with_defaults(
        **({"environment": {"random_seed": 1234}} | changes)
    )

    with pytest.raises(ValueError, match=rf"settings differ: {re.escape(difference)}$"):
        config.validate_continuation(source_config)


def test_that_str_type_failures_are_propagated(tmp_path, monkeypatch):
    monkeypatch.chdir(str(tmp_path))
    Path("everest_config.yml").write_text(
        dedent("""
        objective_functions:
            - name:
                job: distance
    """),
        encoding="utf-8",
    )

    with pytest.raises(EverestValidationError) as err:
        EverestConfig.load_file("everest_config.yml")

    assert any(
        e for e in err.value.errors if "Input should be a valid string" in e["msg"]
    )


@pytest.mark.parametrize(
    "key",
    [
        (12),
        (True),
        (dt.date(2024, 1, 1)),
    ],
)
def test_that_non_string_keys_are_caught_in_config(tmp_path, monkeypatch, key):
    monkeypatch.chdir(str(tmp_path))
    Path("everest_config.yml").write_text(
        dedent(f"""
        objective_functions:
            - name:
                job: distance
                {key}:
        """),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=re.escape(f"Invalid key: `{key!r}`")):
        EverestConfig.load_file("everest_config.yml")


@pytest.mark.parametrize(
    "key",
    [
        ("definitions"),
        ("forward_model"),
    ],
)
def test_that_top_level_key_with_null_values_are_caught_in_config(
    tmp_path, monkeypatch, key
):
    monkeypatch.chdir(str(tmp_path))
    Path("everest_config.yml").write_text(
        dedent(f"""
        objective_functions:
            - name:
                job: distance
        {key}:
        """),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=re.escape(f"Null value for key: '{key}'")):
        EverestConfig.load_file("everest_config.yml")


def test_that_nested_keys_with_null_values_are_caught_in_config(tmp_path, monkeypatch):
    monkeypatch.chdir(str(tmp_path))
    Path("everest_config.yml").write_text(
        dedent("""
        objective_functions:
            - name:
                job: distance
                parameters:
        """),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Null value for key: 'parameters' in 'objective_functions[0].name'"
        ),
    ):
        EverestConfig.load_file("everest_config.yml")


def test_that_control_config_is_initialized_with_control_variables():
    controls_dict = {
        "name": "hello",
        "min": 0,
        "max": 1,
        "perturbation_magnitude": 0.01,
        "variables": [
            {
                "name": "var1",
                "initial_guess": 0.6,
            },
            {
                "name": "var2",
                "initial_guess": 0.6,
            },
        ],
    }

    parsed_config = ControlConfig(**controls_dict)
    assert isinstance(parsed_config.variables, list)

    [v1, v2] = parsed_config.variables

    assert isinstance(v1, ControlVariableConfig)
    assert isinstance(v2, ControlVariableConfig)

    assert v1.name == "var1"
    assert v2.name == "var2"


def test_that_optimization_config_is_initialized_with_cvar_config():
    optimization_dict = {
        "algorithm": "mesh_adaptive_search",
        "cvar": {"percentile": 0.3},
    }

    parsed_config = OptimizationConfig(**optimization_dict)
    cvar_config = parsed_config.cvar

    assert isinstance(cvar_config, CVaRConfig)

    assert cvar_config.percentile == pytest.approx(0.3)


@pytest.mark.usefixtures("use_tmpdir")
def test_that_get_output_dir_returns_same_for_old_and_new():
    config_src = {
        "controls": [
            {
                "name": "group_0",
                "min": 0,
                "max": 0.1,
                "perturbation_magnitude": 0.01,
                "variables": [
                    {"name": "w00", "initial_guess": 0.0626},
                ],
            }
        ],
        "objective_functions": [{"name": "npv_function"}],
        "optimization": {
            "algorithm": "optpp_q_newton",
            "max_iterations": 2,
            "max_function_evaluations": 2,
            "perturbation_num": 2,
        },
        "model": {"realizations": [0, 1]},
        "environment": {
            "output_folder": "everezt_output",
            "simulation_folder": "tutorial_simulations",
            "random_seed": 999,
        },
    }

    config = everest_config_with_defaults(**config_src)

    assert Path(config.output_dir) == Path(config_src["environment"]["output_folder"])


def test_that_invalid_keys_are_linted():
    config_src = {
        "wells": [
            {"name": "w00"},
            {"naim": "w00", "dirll_date": ""},
        ],
        "welz": [],
        "controls": [
            {
                "name": "group_0",
                "inital_guss": "foo",
                "min": 0,
                "max": 0.1,
                "perturbation_magnitude": 0.01,
                "variables": [
                    {"name": "w00"},
                ],
            },
            {
                "name": "group_0",
                "initial_guess": "bar",
                "min": 0,
                "max": 0.1,
                "perturbation_magnitude": 0.01,
                "variables": [
                    {"name": "w00", "inital_guess": 0.0626},
                    {"name": "w01", "sampler": {"bakkend": "#DYSNEKTIC"}},
                ],
            },
        ],
        "controllers": [],
        "objective_functions": [{"allias": "ss", "name": "npv_function"}],
        "obejctive_fucctions": [],
        "optimisation": {
            "algorithm": "optpp_q_newton",
            "max_iterations": 2,
            "max_function_evaluations": 2,
            "perturbation_num": 2,
        },
        "optimization": {
            "allgorithm": "optpp_q_newton",
            "max_iterations": 2,
            "max_functions": 2,
            "perturbation_num": 2,
        },
        "model": {"Realizations": [0, 1], "reprot_setps,": []},
        "moddel": {"realizations": [0, 1]},
        "environment": {
            "output_folder": "everezt_output",
            "input_folder": "whatisthis",
            "simulation_folder": "tutorial_simulations",
            "random_seed": 999,
        },
        "envairånment": {
            "output_folder": "everezt_output",
            "simulation_folder": "tutorial_simulations",
            "random_seed": 999,
        },
        "export": {"dicsard_rejjecteded": "Tru"},
        "server": {"extrude_host": 49},
        "simulator": {"core_per_node": 49},
        "output_constraints": [{"name": "oc", "nam": 2, "target": 2}],
        "input_constraints": [{"nom": 3}],
        "install_data": [{"datta": "durr"}],
        "install_jobs": [{"jerb": "jebr"}],
        "install_workflow_jobs": [{"nm": "foo"}],
        "install_templates": [{"timplat": 2}],
        "config_path": "tmpz",
        "workflows": {"presimulation": ["job"]},
        "wrkflows": {"pre_simulation": ["job"]},
    }

    lint_result = EverestConfig.lint_config_dict(config_src)
    extra_errors_locs = [
        x["loc"] for x in lint_result if x["type"] == "extra_forbidden"
    ]

    assert set(extra_errors_locs) == {
        ("wells", 1, "dirll_date"),
        ("controls", 0, "inital_guss"),
        ("controls", 1, "variables", "list[ControlVariableConfig]", 0, "inital_guess"),
        (
            "controls",
            1,
            "variables",
            "list[ControlVariableGuessListConfig]",
            0,
            "inital_guess",
        ),
        (
            "controls",
            1,
            "variables",
            "list[ControlVariableConfig]",
            1,
            "sampler",
            "bakkend",
        ),
        (
            "controls",
            1,
            "variables",
            "list[ControlVariableGuessListConfig]",
            1,
            "sampler",
            "bakkend",
        ),
        ("objective_functions", 0, "allias"),
        ("optimization", "allgorithm"),
        ("optimization", "max_functions"),
        ("model", "Realizations"),
        ("model", "reprot_setps,"),
        ("environment", "input_folder"),
        ("input_constraints", 0, "nom"),
        ("output_constraints", 0, "nam"),
        ("install_jobs", 0, "jerb"),
        ("install_workflow_jobs", 0, "nm"),
        ("install_data", 0, "datta"),
        ("install_templates", 0, "timplat"),
        ("server", "extrude_host"),
        ("simulator", "core_per_node"),
        ("export", "dicsard_rejjecteded"),
        ("controllers",),
        ("envairånment",),
        ("moddel",),
        ("obejctive_fucctions",),
        ("optimisation",),
        ("wells", 1, "naim"),
        ("welz",),
        ("workflows", "presimulation"),
        ("wrkflows",),
    }


@pytest.mark.parametrize("config_class", [SimulatorConfig, ServerConfig])
@pytest.mark.parametrize("queue_system", ["lsf", "torque", "slurm", "local"])
def test_removed_queue_options_init(queue_system, config_class):
    config = {"queue_system": queue_system}
    with pytest.raises(ValueError, match=f"valid options for {queue_system} are"):
        config_class(**config)


def test_that_general_user_queue_options_overrides_site_queue_options():
    with use_runtime_plugins(
        ErtRuntimePlugins(
            queue_options=LocalQueueOptions(realization_memory="10Gb", num_cpu=10)
        )
    ):
        sc = SimulatorConfig.model_validate({"max_memory": "2Gb", "cores_per_node": 2})
        assert sc.queue_system.realization_memory == parse_string_to_bytes("2Gb")
        assert sc.queue_system.num_cpu == 2


@pytest.mark.usefixtures("use_tmpdir")
def test_that_general_user_queue_options_overrides_site_queue_options_via_everconf(
    min_config,
):
    with use_runtime_plugins(
        ErtRuntimePlugins(
            queue_options=LocalQueueOptions(realization_memory="10Gb", num_cpu=10)
        )
    ):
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

        assert (
            ever_config.simulator.queue_system.realization_memory
            == parse_string_to_bytes("2Gb")
        )
        assert ever_config.simulator.queue_system.num_cpu == 2
