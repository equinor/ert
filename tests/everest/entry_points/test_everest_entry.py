import logging
import tempfile
from pathlib import Path
from unittest.mock import DEFAULT, patch

import pytest
import yaml

from ert.config import QueueSystem
from ert.ensemble_evaluator import EndEvent
from ert.run_models.everest_run_model import ExperimentStatus
from ert.storage import ExperimentState, open_storage
from ert.storage.local_experiment import ExperimentType
from everest.bin.everest_script import everest_entry
from everest.bin.kill_script import kill_entry
from everest.bin.monitor_script import monitor_entry
from tests.everest.utils import (
    MIN_CONFIG,
    capture_streams,
    everest_config_with_defaults,
)

CONFIG_FILE_MINIMAL = "config_minimal.yml"


def raise_system_error(*args, **kwargs):
    raise SystemError("Reality was ripped to shreds!")


@patch("everest.bin.everest_script.run_server_monitor_async")
@patch("everest.bin.everest_script.start_server")
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
)
def test_everest_entry_debug(
    everest_script_api_mock,
    get_server_context_from_conn_info_mock,
    start_server_mock,
    start_monitor_mock,
    caplog,
    use_tmpdir,
):
    """Test running everest with --debug"""

    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")

    # Need to deactivate the logging.config.dictConfig() statement in the entry
    # point for the caplog fixture to be able to catch logs:
    logger_conf = Path("dummy_logger.conf")
    logger_conf.write_text("", encoding="utf-8")
    with (
        patch("everest.bin.utils.LOGGING_CONFIG", logger_conf),
        caplog.at_level(logging.DEBUG),
    ):
        everest_entry(["config.yml", "--debug"])
    logstream = "\n".join(caplog.messages)
    start_server_mock.assert_called_once()
    everest_script_api_mock.get_client.return_value.wait_for_server.assert_called_once_with(
        timeout=600
    )
    start_monitor_mock.assert_awaited_once_with(
        client=everest_script_api_mock.get_client.return_value,
        experiment_id=everest_script_api_mock.get_client.return_value.start_experiment.return_value,
        disable_monitoring=False,
    )
    assert everest_script_api_mock.get_client.call_count == 2
    get_server_context_from_conn_info_mock.assert_not_called()

    # the config file itself is dumped at DEBUG level
    assert '"controls"' in logstream
    assert '"objective_functions"' in logstream
    assert '"name": "my_control"' in logstream
    assert f'"config_path": "{Path.cwd()}/config.yml"' in logstream
    assert "everest command used: run" in caplog.messages
    assert "everest flag used: run --debug" in caplog.messages
    assert "everest flag used: run --gui" not in caplog.messages


@patch("everest.bin.everest_script.run_server_monitor_async")
@patch("everest.bin.everest_script.start_server")
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
)
def test_everest_entry(
    everest_script_api_mock,
    get_server_context_from_conn_info_mock,
    start_server_mock,
    start_monitor_mock,
    use_tmpdir,
):
    """Test running everest in detached mode"""

    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")
    everest_entry(["config.yml"])
    start_server_mock.assert_called_once()
    everest_script_api_mock.get_client.return_value.start_experiment.assert_called_once_with(
        start_server_mock.call_args.args[0].to_dict()
    )
    everest_script_api_mock.get_client.return_value.wait_for_server.assert_called_once_with(
        timeout=600
    )
    start_monitor_mock.assert_awaited_once_with(
        client=everest_script_api_mock.get_client.return_value,
        experiment_id=everest_script_api_mock.get_client.return_value.start_experiment.return_value,
        disable_monitoring=False,
    )
    assert everest_script_api_mock.get_client.call_count == 2
    get_server_context_from_conn_info_mock.assert_not_called()


@patch("everest.bin.everest_script.run_server_monitor_async")
@patch("everest.bin.everest_script.start_server")
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{
        "get_client.side_effect": [
            TimeoutError(),
            DEFAULT,
            TimeoutError(),
            DEFAULT,
        ]
    },
)
@patch(
    "everest.bin.kill_script.ErtClient",
    **{"get_client.side_effect": TimeoutError()},
)
@pytest.mark.slow
def test_everest_entry_detached_already_run(
    kill_script_api_mock,
    everest_script_api_mock,
    get_server_context_from_conn_info_mock,
    start_server_mock,
    start_monitor_mock,
    use_tmpdir,
):
    """Test everest detached, when an optimization has already run
    In this case we should just start a new run
    """

    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")
    start_experiment_mock = (
        everest_script_api_mock.get_client.return_value.start_experiment
    )

    # start a new run
    everest_entry(["config.yml"])
    start_server_mock.assert_called_once()
    start_monitor_mock.assert_awaited_once()
    start_experiment_mock.assert_called_once()
    assert everest_script_api_mock.get_client.call_count == 2

    start_server_mock.reset_mock()
    start_monitor_mock.reset_mock()
    start_experiment_mock.reset_mock()

    # stopping the server has no effect (not running)
    kill_entry(["config.yml"])
    assert everest_script_api_mock.get_client.call_count == 2
    assert kill_script_api_mock.get_client.call_count == 1

    # run again, should start a new run like above
    everest_entry(["config.yml"])
    start_server_mock.assert_called_once()
    start_monitor_mock.assert_awaited_once()
    start_experiment_mock.assert_called_once()
    assert everest_script_api_mock.get_client.call_count == 4


@patch("everest.bin.monitor_script.run_server_monitor")
@patch(
    "everest.bin.monitor_script.get_experiment_status",
    return_value=ExperimentStatus(status=ExperimentState.completed, message=""),
)
@patch(
    "everest.bin.monitor_script.ErtClient",
    **{"get_client.side_effect": TimeoutError()},
)
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
def test_everest_entry_detached_already_run_monitor(
    get_server_context_from_conn_info_mock,
    monitor_script_api_mock,
    get_experiment_status_mock,
    start_monitor_mock,
    use_tmpdir,
):
    """Test everest detached, when an optimization has already run"""

    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")

    # optimization already run, notify the user
    monitor_entry(["config.yml"])
    start_monitor_mock.assert_not_called()
    get_experiment_status_mock.assert_called()
    get_server_context_from_conn_info_mock.assert_not_called()
    monitor_script_api_mock.get_client.assert_called_once()


@patch("everest.bin.everest_script.ErtClient")
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch("everest.bin.everest_script.run_server_monitor_async")
@patch("everest.bin.everest_script.start_server")
@patch(
    "everest.bin.kill_script.ErtClient",
    **{"get_client.return_value.stop_server.return_value": True},
)
@pytest.mark.slow
def test_everest_entry_detached_running(
    kill_api_mock,
    start_server_mock,
    start_monitor_mock,
    get_server_context_from_conn_info_mock,
    everest_script_api_mock,
    use_tmpdir,
):
    """Test everest detached, optimization is running"""

    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")
    stop_server_mock = kill_api_mock.get_client.return_value.stop_server

    # can't start a new run if one is already running
    with capture_streams() as (out, _):
        everest_entry(["config.yml"])
    assert "everest kill" in out.getvalue()
    assert "everest monitor" in out.getvalue()
    start_server_mock.assert_not_called()
    start_monitor_mock.assert_not_called()
    everest_script_api_mock.get_client.return_value.wait_for_server.assert_not_called()
    everest_script_api_mock.get_client.assert_called_once()
    everest_script_api_mock.reset_mock()
    get_server_context_from_conn_info_mock.assert_not_called()

    # stop the server
    kill_entry(["config.yml"])
    stop_server_mock.assert_called_once()
    kill_api_mock.get_client.return_value.wait_for_server_to_stop.assert_called_once_with(
        timeout=60
    )
    kill_api_mock.get_client.assert_called_once()
    kill_api_mock.reset_mock()
    get_server_context_from_conn_info_mock.assert_not_called()
    everest_script_api_mock.get_client.return_value.wait_for_server.assert_not_called()

    # if already running, nothing happens
    assert "everest kill" in out.getvalue()
    assert "everest monitor" in out.getvalue()
    everest_entry(["config.yml"])
    everest_script_api_mock.get_client.assert_called_once()
    start_server_mock.assert_not_called()


@patch("everest.bin.monitor_script.run_server_monitor")
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.monitor_script.ErtClient",
    **{"get_client.return_value.experiment_ids.return_value": ["test-experiment-id"]},
)
def test_everest_entry_detached_running_monitor(
    monitor_script_api_mock,
    get_server_context_from_conn_info_mock,
    start_monitor_mock,
    use_tmpdir,
):
    """Test everest detached, optimization is running, monitoring"""

    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")

    # Attach to a running optimization.
    with capture_streams():
        monitor_entry(["config.yml"])
    start_monitor_mock.assert_called_once_with(
        client=monitor_script_api_mock.get_client.return_value,
        experiment_id="test-experiment-id",
    )
    monitor_script_api_mock.get_client.assert_called_once()
    get_server_context_from_conn_info_mock.assert_not_called()
    monitor_script_api_mock.get_client.return_value.experiment_ids.assert_called_once()


@patch("everest.bin.monitor_script.run_server_monitor")
@patch(
    "everest.bin.monitor_script.get_experiment_status",
    return_value=ExperimentStatus(status=ExperimentState.completed),
)
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.monitor_script.ErtClient",
    **{"get_client.side_effect": TimeoutError()},
)
def test_everest_entry_monitor_already_run(
    monitor_script_api_mock,
    get_server_context_from_conn_info_mock,
    get_experiment_status_mock,
    start_monitor_mock,
    use_tmpdir,
):
    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")

    with capture_streams() as (out, _):
        monitor_entry(["config.yml"])
    assert "Optimization already completed." in out.getvalue()
    start_monitor_mock.assert_not_called()
    get_experiment_status_mock.assert_called()
    monitor_script_api_mock.get_client.assert_called_once()
    get_server_context_from_conn_info_mock.assert_not_called()


@patch(
    "everest.bin.everest_script.run_server_monitor_async",
    side_effect=raise_system_error,
)
@patch("everest.bin.everest_script.start_server")
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
)
def test_exception_raised_when_server_run_fails(
    everest_script_api_mock,
    get_server_context_from_conn_info_mock,
    start_server_mock,
    start_monitor_mock,
    use_tmpdir,
):
    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")

    with pytest.raises(SystemError, match="Reality was ripped to shreds!"):
        everest_entry(["config.yml"])

    start_monitor_mock.assert_awaited_once()


@patch(
    "everest.bin.monitor_script.run_server_monitor",
    side_effect=raise_system_error,
)
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.monitor_script.ErtClient",
    **{"get_client.return_value.experiment_ids.return_value": ["test-experiment-id"]},
)
def test_exception_raised_when_server_run_fails_monitor(
    monitor_script_api_mock,
    get_server_context_from_conn_info_mock,
    start_monitor_mock,
    use_tmpdir,
):
    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")

    with pytest.raises(SystemError, match="Reality was ripped to shreds!"):
        monitor_entry(["config.yml"])


@patch("everest.bin.everest_script.get_experiment_status", return_value=None)
@patch(
    "everest.bin.everest_script.run_server_monitor_async",
    return_value=EndEvent(failed=True, msg="Configuration mismatch"),
)
@patch("everest.bin.everest_script.start_server")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
)
def test_that_everest_run_reports_a_failed_end_event_if_storage_has_no_status(
    everest_script_api_mock,
    start_server_mock,
    start_monitor_mock,
    get_experiment_status_mock,
    use_tmpdir,
):
    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")

    with pytest.raises(
        SystemExit, match=r"^EVEREST run failed with: Configuration mismatch$"
    ):
        everest_entry(["config.yml"])

    start_monitor_mock.assert_awaited_once()


@pytest.mark.parametrize(
    ("disable_monitoring", "monitor"),
    [(False, "run_server_monitor"), (True, "run_empty_server_monitor")],
)
@patch("everest.gui.main.run_gui")
@patch("everest.bin.everest_script.get_experiment_status", return_value=None)
@patch("everest.bin.everest_script.start_server")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
)
def test_that_everest_run_with_gui_reports_a_failed_end_event(
    everest_script_api_mock,
    start_server_mock,
    get_experiment_status_mock,
    run_gui_mock,
    disable_monitoring,
    monitor,
    use_tmpdir,
):
    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")
    args = ["config.yml", "--gui"]
    if disable_monitoring:
        args.append("--disable-monitoring")

    with (
        patch(
            f"everest.bin.everest_script.{monitor}",
            return_value=EndEvent(failed=True, msg="Configuration mismatch"),
        ) as monitor_mock,
        pytest.raises(
            SystemExit, match=r"^EVEREST run failed with: Configuration mismatch$"
        ),
    ):
        everest_entry(args)

    monitor_mock.assert_called_once()
    run_gui_mock.assert_called_once()


@patch(
    "everest.bin.everest_script.get_experiment_status",
    return_value=ExperimentStatus(
        status=ExperimentState.stopped, message="Optimization aborted."
    ),
)
@patch(
    "everest.bin.everest_script.run_server_monitor_async",
    return_value=EndEvent(failed=True, msg="Optimization aborted"),
)
@patch("everest.bin.everest_script.start_server")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
)
def test_that_everest_run_reports_the_stored_status_instead_of_the_end_event(
    everest_script_api_mock,
    start_server_mock,
    start_monitor_mock,
    get_experiment_status_mock,
    use_tmpdir,
):
    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")

    with capture_streams() as (out, _):
        everest_entry(["config.yml"])

    assert "EVEREST run finished with: Optimization aborted." in out.getvalue()


@patch(
    "everest.bin.monitor_script.run_server_monitor",
    return_value=EndEvent(failed=True, msg="Configuration mismatch"),
)
@patch("everest.bin.monitor_script.get_experiment_status", return_value=None)
@patch(
    "everest.bin.monitor_script.ErtClient",
    **{"get_client.return_value.experiment_ids.return_value": ["test-experiment-id"]},
)
def test_that_everest_monitor_reports_a_failed_end_event_if_storage_has_no_status(
    monitor_script_api_mock,
    get_experiment_status_mock,
    start_monitor_mock,
    use_tmpdir,
):
    Path("config.yml").touch()
    config = everest_config_with_defaults(config_path="./config.yml")
    config.write_to_file("config.yml")

    with pytest.raises(SystemExit, match=r"^Configuration mismatch$"):
        monitor_entry(["config.yml"])

    start_monitor_mock.assert_called_once()


class ServerStatus:
    pass


@patch(
    "everest.bin.everest_script.warn_user_that_runpath_is_nonempty",
    side_effect=RuntimeError("runpath is nonempty"),
)
@pytest.mark.slow
def test_that_everest_run_warns_on_nonempty_runpath(
    # injected by @patch above; mock params must precede fixtures
    mock_warn_user_that_runpath_is_nonempty,
    use_tmpdir,
):
    existing_runpath = tempfile.TemporaryDirectory()
    (Path(existing_runpath.name) / "somefile").touch()
    assert Path(existing_runpath.name).is_absolute(), (
        "Warning from everest can only be triggered on absolute paths in config"
    )
    everest_config_with_defaults(
        environment={"simulation_folder": existing_runpath.name},
    ).write_to_file("config.yml")

    with pytest.raises(RuntimeError, match="runpath is nonempty"):
        everest_entry(["config.yml"])

    existing_runpath.cleanup()


@pytest.mark.parametrize(
    ("server_queue_system", "simulator_queue_system"),
    [
        (QueueSystem.LSF, QueueSystem.LSF),
        (QueueSystem.SLURM, QueueSystem.LSF),
        (QueueSystem.LOCAL, QueueSystem.LSF),
        (QueueSystem.LSF, QueueSystem.SLURM),
        (QueueSystem.SLURM, QueueSystem.SLURM),
        (QueueSystem.LOCAL, QueueSystem.SLURM),
        (QueueSystem.LOCAL, QueueSystem.LOCAL),
    ],
)
@pytest.mark.slow
def test_that_run_everest_prints_where_it_runs(
    server_queue_system, simulator_queue_system, capsys, use_tmpdir
):
    everest_config_with_defaults(
        simulator={"queue_system": {"name": simulator_queue_system}},
        server={"queue_system": {"name": server_queue_system}},
    ).write_to_file("config.yml")

    with (
        patch(
            "everest.bin.everest_script.ErtClient",
            **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
        ),
        patch(
            "everest.config.ServerConfig.get_server_context_from_conn_info",
            return_value=("a", "b", ("c", "d")),
        ),
        patch("everest.bin.everest_script.start_server"),
        patch("everest.bin.everest_script.run_server_monitor_async"),
    ):
        everest_entry(["config.yml"])

        captured = capsys.readouterr().out

        server_loc_str = (
            "this machine"
            if server_queue_system == QueueSystem.LOCAL
            else "the " + server_queue_system + " queue."
        )
        expected_server_str = (
            f"* The optimization will be run by an experiment "
            f"server on {server_loc_str}"
        )

        expected_simulator_str = (
            "The experiment server will submit the forward model to run on "
        ) + (
            "this machine"
            if simulator_queue_system == QueueSystem.LOCAL
            else f"the {simulator_queue_system} queue."
        )

        assert "=======You are now running everest=======" in captured
        assert "* Monitoring from this machine:" in captured
        assert expected_server_str in captured
        assert expected_simulator_str in captured


def _write_everest_storage(output_dir: Path, simulation_dir: Path) -> None:
    with open_storage(output_dir / "simulation_results", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "experiment_type": ExperimentType.EVEREST,
                "simulation_dir": str(simulation_dir),
                "random_seed": 1234,
            }
        )
        experiment.create_ensemble(ensemble_size=1, name="batch_0")


def test_that_everest_run_rejects_a_missing_continue_from_folder(capsys, use_tmpdir):
    everest_config_with_defaults(
        environment={"output_folder": "new", "continue_from": "old"}
    ).write_to_file("config.yml")

    with pytest.raises(SystemExit):
        everest_entry(["config.yml"])

    assert "The continue_from folder does not exist" in capsys.readouterr().err
    assert not Path("new").exists()


def test_that_everest_run_rejects_a_continue_from_folder_without_everest_results(
    capsys, use_tmpdir
):
    Path("old").mkdir()
    everest_config_with_defaults(
        environment={"output_folder": "new", "continue_from": "old"}
    ).write_to_file("config.yml")

    with pytest.raises(SystemExit):
        everest_entry(["config.yml"])

    assert "No Everest results found" in capsys.readouterr().err
    assert not Path("new").exists()


@pytest.mark.parametrize(
    ("continue_from", "environment", "old_simulation_dir", "message"),
    [
        pytest.param(
            "everest_output",
            {},
            "everest_output/simulation_folder",
            "Set environment.output_folder to a new folder",
            id="default_output_folder",
        ),
        pytest.param(
            "old",
            {"output_folder": "link"},
            "old/simulation_folder",
            "Set environment.output_folder to a new folder",
            id="symlink_to_old_output_folder",
        ),
        pytest.param(
            "old",
            {"output_folder": "old/new"},
            "old/simulation_folder",
            "overlaps",
            id="new_output_folder_inside_old",
        ),
        pytest.param(
            "old",
            {"output_folder": "new", "simulation_folder": "../sims"},
            "sims",
            "overlaps",
            id="shared_simulation_folder",
        ),
        pytest.param(
            "old",
            {"output_folder": "new"},
            "new/simulation_folder",
            "overlaps",
            id="old_simulation_folder_inside_new_output_folder",
        ),
    ],
)
def test_that_everest_run_rejects_continue_from_with_overlapping_folders(
    continue_from, environment, old_simulation_dir, message, capsys, use_tmpdir
):
    _write_everest_storage(Path(continue_from), Path.cwd() / old_simulation_dir)
    Path("link").symlink_to("old")
    everest_config_with_defaults(
        environment={**environment, "continue_from": continue_from}
    ).write_to_file("config.yml")
    files_before = sorted(Path.cwd().rglob("*"))

    with pytest.raises(SystemExit):
        everest_entry(["config.yml"])

    assert message in capsys.readouterr().err
    assert sorted(Path.cwd().rglob("*")) == files_before


@patch("everest.bin.everest_script.run_server_monitor_async")
@patch("everest.bin.everest_script.start_server")
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
)
def test_that_everest_run_starts_when_continue_from_folders_do_not_overlap(
    everest_script_api_mock,
    get_server_context_from_conn_info_mock,
    start_server_mock,
    start_monitor_mock,
    use_tmpdir,
):
    _write_everest_storage(
        Path("everest_output"), Path.cwd() / "everest_output" / "simulation_folder"
    )
    everest_config_with_defaults(
        environment={
            "output_folder": "everest_output_2",
            "continue_from": "everest_output",
        }
    ).write_to_file("config.yml")

    everest_entry(["config.yml"])

    start_server_mock.assert_called_once()
    assert Path("everest_output", "simulation_results").is_dir()
    assert Path("everest_output_2").is_dir()


def _submitted_and_saved_random_seeds(client_mock, saved_config: Path) -> list[int]:
    (request,) = client_mock.get_client.return_value.start_experiment.call_args.args
    saved = yaml.safe_load(saved_config.read_text(encoding="utf-8"))
    return [request["environment"]["random_seed"], saved["environment"]["random_seed"]]


@patch("everest.bin.everest_script.run_server_monitor_async")
@patch("everest.bin.everest_script.start_server")
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
)
def test_that_everest_run_submits_and_saves_the_generated_random_seed(
    everest_script_api_mock,
    get_server_context_from_conn_info_mock,
    start_server_mock,
    start_monitor_mock,
    use_tmpdir,
):
    Path("config.yml").write_text(MIN_CONFIG, encoding="utf-8")

    everest_entry(["config.yml"])

    submitted, saved = _submitted_and_saved_random_seeds(
        everest_script_api_mock, Path("everest_output/config.yml")
    )
    assert submitted > 0
    assert saved == submitted


@patch("everest.bin.everest_script.run_server_monitor_async")
@patch("everest.bin.everest_script.start_server")
@patch("everest.config.ServerConfig.get_server_context_from_conn_info")
@patch(
    "everest.bin.everest_script.ErtClient",
    **{"get_client.side_effect": [TimeoutError(), DEFAULT]},
)
def test_that_everest_run_submits_and_saves_the_recorded_random_seed(
    everest_script_api_mock,
    get_server_context_from_conn_info_mock,
    start_server_mock,
    start_monitor_mock,
    use_tmpdir,
):
    _write_everest_storage(
        Path("everest_output"), Path.cwd() / "everest_output" / "simulation_folder"
    )
    config = yaml.safe_load(MIN_CONFIG) | {
        "environment": {
            "output_folder": "everest_output_2",
            "continue_from": "everest_output",
        }
    }
    Path("config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")

    everest_entry(["config.yml"])

    assert _submitted_and_saved_random_seeds(
        everest_script_api_mock, Path("everest_output_2/config.yml")
    ) == [1234, 1234]
