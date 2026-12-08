from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

import ert.run_models.everest_run_model
from ert.base_model_context import use_runtime_plugins
from ert.config import ConfigWarning
from ert.plugins import get_site_plugins
from ert.run_models.everest_run_model import EverestRunModel
from everest.config import EverestConfig
from tests.everest.utils import everest_config_with_defaults


@pytest.mark.usefixtures("use_tmpdir")
def test_that_default_everestconfig_lints():
    config = everest_config_with_defaults()
    assert len(EverestConfig.lint_config_dict(config.to_dict())) == 0


@pytest.mark.parametrize("iteration", [0, 1, 2])
def test_that_runpath_strings_are_generated_correctly(
    tmp_path, min_config, iteration, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ert.run_models.run_model, "open_storage", MagicMock())

    model_realizations = [0, 2]
    perturbations = [-1, -1]
    config = EverestConfig(**min_config)

    runtime_plugins = get_site_plugins()
    with use_runtime_plugins(runtime_plugins):
        run_model = EverestRunModel.create(config, runtime_plugins=runtime_plugins)

    ensemble_mock = MagicMock()
    ensemble_mock.iteration = iteration
    run_args = run_model._get_run_args(ensemble_mock, model_realizations, perturbations)
    assert [
        str(Path(run_arg.runpath).relative_to(Path().absolute()))
        for run_arg in run_args
    ] == [
        f"everest_output/simulation_folder/batch_{iteration}/realization-0/evaluation_0",
        f"everest_output/simulation_folder/batch_{iteration}/realization-2/evaluation_0",
    ]


@pytest.mark.usefixtures("use_tmpdir")
def test_that_log_level_in_environment_gives_deprecation_warning():
    with pytest.warns(ConfigWarning, match="`environment: log_level` is deprecated"):
        everest_config_with_defaults(environment={"log_level": "debug"})


@pytest.mark.usefixtures("use_tmpdir")
def test_that_none_environment_raises_validation_error():
    with pytest.raises(ValidationError):
        everest_config_with_defaults(environment=None)
