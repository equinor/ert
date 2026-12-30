import queue
import shutil
import stat
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock, patch

import pytest
import yaml

from ert.base_model_context import use_runtime_plugins
from ert.config.queue_config import LocalQueueOptions, LsfQueueOptions
from ert.ensemble_evaluator import EvaluatorServerConfig
from ert.plugins import ErtRuntimePlugins, get_site_plugins
from ert.run_models import StatusEvents
from ert.run_models.event import status_event_from_json
from ert.run_models.everest_run_model import EverestRunModel
from ert.services import SharedClient
from ert.storage import open_storage
from ert.storage.local_experiment import ExperimentType
from everest.config import (
    EverestConfig,
)
from everest.config.control_config import ControlConfig
from everest.everserver import server as everserver
from tests.everest.utils import MIN_CONFIG, get_optimal_result, relpath


@pytest.fixture(autouse=True)
def reset_ert_api_client():
    # The client is process-wide and bound to one project, but each test has its own.
    # Background threads may rebind it after teardown, so reset on the way in too.
    SharedClient.close_client()
    yield
    SharedClient.close_client()


@pytest.fixture
def min_config():
    return yaml.safe_load(MIN_CONFIG)


@pytest.fixture(scope="session")
def testdata() -> Path:
    return Path(__file__).parent / "test_data"


@pytest.fixture
def copy_testdata_tmpdir(
    testdata: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str | None], Path]:
    def _copy_tree(path: str | None = None):
        path_ = testdata if path is None else testdata / path
        shutil.copytree(path_, tmp_path, dirs_exist_ok=True)
        return path_

    monkeypatch.chdir(tmp_path)
    return _copy_tree


@pytest.fixture(scope="module")
def control_data_no_variables() -> dict[str, str | float]:
    return {
        "name": "group_0",
        "min": 0.0,
        "max": 0.1,
        "perturbation_magnitude": 0.005,
    }


@pytest.fixture
def setup_minimal_everest_case(use_tmpdir) -> AbstractContextManager[str]:
    @contextmanager
    def make_config(forward_model_sleep_time: int = 1) -> Generator[str, None, None]:
        job_path = Path("dummy_job.py")
        job_path.write_text(
            dedent(
                f"""\
                #!/usr/bin/env python3
                import sys
                import os
                import time
                from pathlib import Path

                def main(argv):
                    time.sleep({forward_model_sleep_time})
                    Path('my_objective').write_text('0.5')

                if __name__ == '__main__':
                    main(sys.argv)
            """
            ),
            encoding="utf-8",
        )

        Path(job_path).chmod(job_path.stat().st_mode | stat.S_IEXEC)

        config = EverestConfig.with_plugins(
            {
                "controls": [
                    {
                        "name": "the_control",
                        "min": -1,
                        "max": 1,
                        "initial_guess": 0,
                        "perturbation_magnitude": 0.01,
                        "variables": [{"name": "x"}],
                    }
                ],
                "config_path": ".",
                "model": {"realizations": [0], "realizations_weights": [1]},
                "objective_functions": [{"name": "my_objective"}],
                "forward_model": [{"job": "dummy_job"}],
                "install_jobs": [{"name": "dummy_job", "executable": str(job_path)}],
            }
        )
        Path("config.yml").touch()
        config.write_to_file("config.yml")

        yield "config.yml"

    return make_config


@pytest.fixture(
    scope="module",
    params=(
        pytest.param(
            [
                {"name": "w00", "initial_guess": 0.0626, "index": 0},
                {"name": "w00", "initial_guess": 0.063, "index": 1},
                {"name": "w00", "initial_guess": 0.0617, "index": 2},
                {"name": "w00", "initial_guess": 0.0621, "index": 3},
                {"name": "w01", "initial_guess": 0.0627, "index": 0},
                {"name": "w01", "initial_guess": 0.0631, "index": 1},
                {"name": "w01", "initial_guess": 0.0618, "index": 2},
                {"name": "w01", "initial_guess": 0.0622, "index": 3},
                {"name": "w02", "initial_guess": 0.0628, "index": 0},
                {"name": "w02", "initial_guess": 0.0632, "index": 1},
                {"name": "w02", "initial_guess": 0.0619, "index": 2},
                {"name": "w02", "initial_guess": 0.0623, "index": 3},
                {"name": "w03", "initial_guess": 0.0629, "index": 0},
                {"name": "w03", "initial_guess": 0.0633, "index": 1},
                {"name": "w03", "initial_guess": 0.062, "index": 2},
                {"name": "w03", "initial_guess": 0.0624, "index": 3},
            ],
            id="indexed variables",
        ),
        pytest.param(
            [
                {"name": "w00", "initial_guess": [0.0626, 0.063, 0.0617, 0.0621]},
                {"name": "w01", "initial_guess": [0.0627, 0.0631, 0.0618, 0.0622]},
                {"name": "w02", "initial_guess": [0.0628, 0.0632, 0.0619, 0.0623]},
                {"name": "w03", "initial_guess": [0.0629, 0.0633, 0.062, 0.0624]},
            ],
            id="vectored variables",
        ),
    ),
)
def control_config(
    request,
    control_data_no_variables: dict[str, str | float],
) -> ControlConfig:
    config = deepcopy(control_data_no_variables)
    config["variables"] = request.param
    return ControlConfig.model_validate(config)


@pytest.fixture
def copy_math_func_test_data_to_tmp(tmp_path, monkeypatch):
    path = relpath("..", "..", "test-data", "everest", "math_func")
    shutil.copytree(path, tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def cached_example(pytestconfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cache = pytestconfig.cache
    copy_index = 0

    def run_config(test_data_case: str):
        nonlocal copy_index
        test_data_name = test_data_case.replace("/", ".")
        if cache.get(f"cached_example:{test_data_case}", None) is None:
            my_tmpdir = cache.mkdir("cached_example_case" + test_data_name)
            config_path = (
                Path(__file__) / f"../../../test-data/everest/{test_data_case}"
            ).resolve()
            config_file = config_path.name

            # This assumes no parallel runs for the same example,
            # which must be ensured by using xdist loadgroups
            if (my_tmpdir / "everest").exists():
                # Last run managed to create the folder
                # but failed to populate the cache due to
                # some failure in running the experiment
                shutil.rmtree(my_tmpdir / "everest")

            shutil.copytree(config_path.parent, my_tmpdir / "everest")
            monkeypatch.chdir(my_tmpdir / "everest")
            config = EverestConfig.load_file(my_tmpdir / "everest" / config_file)
            config.simulator.queue_system = LocalQueueOptions(max_running=2)
            status_queue: queue.SimpleQueue[StatusEvents] = queue.SimpleQueue()

            site_plugins = get_site_plugins()
            with use_runtime_plugins(site_plugins):
                run_model = EverestRunModel.create(
                    config, status_queue=status_queue, runtime_plugins=site_plugins
                )
            evaluator_server_config = EvaluatorServerConfig()
            try:
                run_model.run_experiment(evaluator_server_config)
            except Exception as e:
                raise Exception(f"Failed running {config_path} with error: {e}") from e

            result_path = my_tmpdir / "everest"

            optimal_result = get_optimal_result(config.storage_dir)
            optimal_result_json = {
                "batch": optimal_result.batch,
                "controls": optimal_result.controls,
                "objectives": optimal_result.objectives,
            }

            events_list = []
            while not status_queue.empty():
                event = status_queue.get()
                events_list.append(event.model_dump_json())

            cache.set(
                f"cached_example:{test_data_case}",
                (str(result_path), config_file, optimal_result_json, events_list),
            )

        result_path, config_file, optimal_result_json, events_list_json = cache.get(
            f"cached_example:{test_data_case}", (None, None, None, None)
        )

        copied_path = tmp_path / f"everest-{copy_index}"
        copy_index += 1
        shutil.copytree(result_path, copied_path)
        monkeypatch.chdir(copied_path)
        cached_config = EverestConfig.load_file(str(copied_path / config_file))
        with open_storage(cached_config.storage_dir, mode="w") as storage:
            for experiment in storage.experiments:
                if (
                    experiment.experiment_type == ExperimentType.EVEREST
                    and not (experiment.mount_point / "everest_config.json").exists()
                ):
                    recorded_config = cached_config.model_dump(mode="json")
                    random_seed = experiment.experiment_config.get("random_seed")
                    assert random_seed is not None
                    recorded_config["environment"]["random_seed"] = random_seed
                    experiment.save_everest_config(recorded_config)

        return (
            str(copied_path),
            config_file,
            optimal_result_json,
            [status_event_from_json(e) for e in events_list_json],
        )

    return run_config


@pytest.fixture
def mock_server(monkeypatch):
    monkeypatch.setattr(everserver, "_configure_loggers", MagicMock())
    monkeypatch.setattr(everserver, "_generate_authentication", MagicMock())
    monkeypatch.setattr(
        everserver, "_generate_certificate", lambda *args: (None, None, None)
    )
    monkeypatch.setattr(everserver, "_find_open_port", lambda *args, **kwargs: 42)
    monkeypatch.setattr(everserver, "_write_hostfile", MagicMock())
    monkeypatch.setattr(everserver, "_everserver_thread", MagicMock())


@pytest.fixture
def use_site_configurations_with_lsf_queue_options():
    """Mimic site config"""

    lsf_queue_options = LsfQueueOptions(
        name="lsf",
        max_running="1",
        submit_sleep="1",
    )

    def ErtRuntimePluginsWithLSFQueueOptions(**kwargs):
        return ErtRuntimePlugins(**(kwargs | {"queue_options": lsf_queue_options}))

    with (
        patch(
            "ert.plugins.plugin_manager.ErtRuntimePlugins",
            ErtRuntimePluginsWithLSFQueueOptions,
        ),
    ):
        yield
