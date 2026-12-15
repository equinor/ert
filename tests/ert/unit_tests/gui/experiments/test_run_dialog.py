import tempfile
from pathlib import Path
from queue import SimpleQueue
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

import httpx
import pandas as pd
import pytest
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QWidget,
)
from pytestqt.qtbot import QtBot

import ert.run_models
from _ert.events import EnsembleEvaluationWarning
from _ert.threading import ErtThread
from ert.config import ErtConfig
from ert.ensemble_evaluator import EvaluatorServerConfig, state
from ert.ensemble_evaluator.event import (
    ConnectionLostEvent,
    EndEvent,
    FullSnapshotEvent,
    SnapshotUpdateEvent,
    WarningEvent,
)
from ert.gui.ertwidgets.suggestor.suggestor import Suggestor
from ert.gui.experiments import ExperimentPanel, RunDialog
from ert.gui.experiments._design_matrix_panel import DesignMatrixPanel
from ert.gui.experiments.ensemble_experiment_panel import EnsembleExperimentPanel
from ert.gui.experiments.ensemble_smoother_panel import (
    EnsembleSmoother,
    EnsembleSmootherPanel,
)
from ert.gui.experiments.multiple_data_assimilation_panel import (
    MultipleDataAssimilationPanel,
)
from ert.gui.experiments.view.realization import RealizationWidget
from ert.gui.experiments.view.runpath_progress_widget import RunpathProgressWidget
from ert.gui.experiments.view.update import UpdateWidget
from ert.gui.experiments.view.workflow_log import WorkflowLogWidget
from ert.gui.main import GUILogHandler, _setup_main_window
from ert.gui.tools.file import FileDialog
from ert.run_models import (
    EnsembleExperiment,
    MultipleDataAssimilation,
)
from ert.run_models.event import (
    EverestBatchResultEvent,
    FinishedTotalRunPathCreationEvent,
    RunModelStatusEvent,
    RunModelUpdateBeginEvent,
    RunPathCreatedEvent,
    StartingTotalRunPathCreationEvent,
)
from ert.run_models.run_model import RunModel
from ert.scheduler.job import Job
from tests.ert.ui_tests.gui.conftest import wait_for_child
from tests.ert.utils import SnapshotBuilder

from .conftest import make_workflow_event

_original_run_ensemble_evaluator_async = RunModel.run_ensemble_evaluator_async


@pytest.fixture
def event_queue(events, request):
    successful_realizations = getattr(request, "param", [0])

    async def _add_event(self, *_):
        for event in events:
            self.send_event(event)
        return successful_realizations

    with patch(
        "ert.run_models.run_model.RunModel.run_ensemble_evaluator_async",
        _add_event,
    ):
        yield


@pytest.fixture
def event_queue_large_snapshot(large_snapshot):
    events = [
        FullSnapshotEvent(
            snapshot=large_snapshot,
            iteration_label="Foo",
            total_iterations=1,
            progress=0.5,
            realization_count=4,
            status_count={"Finished": 2, "Unknown": 2},
            iteration=0,
            ensemble_id=uuid4(),
        ),
        FullSnapshotEvent(
            snapshot=large_snapshot,
            iteration_label="Foo",
            total_iterations=1,
            progress=0.5,
            realization_count=4,
            status_count={"Finished": 2, "Unknown": 2},
            iteration=1,
            ensemble_id=uuid4(),
        ),
    ]

    async def _add_event(self, *_):
        for event in events:
            self.send_event(event)
        return [0]

    with patch(
        "ert.run_models.run_model.RunModel.run_ensemble_evaluator_async",
        _add_event,
    ):
        yield


@pytest.fixture
def mock_set_is_simulation_running():
    mock = MagicMock()
    with patch(
        "ert.gui.main_window.ErtNotifier.set_is_experiment_running", mock
    ) as _mock:
        yield _mock


@pytest.fixture
def mock_set_env_key():
    mock = MagicMock()
    with patch("ert.run_models.run_model.RunModel.set_env_key", mock) as _mock:
        yield _mock


@pytest.fixture
def start_run_dialog(qtbot: QtBot):
    models = []
    threads = []

    def start(gui):
        panel = gui.findChild(ExperimentPanel)
        assert panel is not None
        event_queue = SimpleQueue()
        model = ert.run_models.create_model(
            panel.config, panel.get_experiment_arguments(), event_queue
        )
        models.append(model)
        dialog = RunDialog(
            "Experiment",
            model.api,
            event_queue,
            panel._notifier,
            gui,
            output_path=panel.config.analysis_config.log_path,
            runpath=Path(panel.config.runpath_config.runpath_format_string),
            storage_path=panel._notifier.storage.path,
        )
        qtbot.addWidget(dialog)

        def start_simulations(*, rerun_failed_realizations=False):
            dialog.setup_event_monitoring(
                rerun_failed_realizations=rerun_failed_realizations
            )
            thread = ErtThread(
                target=lambda: model.start_simulations_thread(
                    EvaluatorServerConfig(use_ipc_protocol=True),
                    rerun_failed_realizations=rerun_failed_realizations,
                ),
                daemon=True,
            )
            threads.append(thread)
            panel._notifier.set_is_experiment_running(True)
            thread.start()

        dialog.rerun_failed_realizations_experiment.connect(
            lambda: start_simulations(rerun_failed_realizations=True)
        )
        panel.experiment_started.emit(dialog)
        start_simulations()
        return dialog

    yield start
    for model in models:
        model.cancel()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.fixture
def run_dialog(
    qtbot: QtBot, use_tmpdir, mock_set_env_key, monkeypatch, start_run_dialog
):
    config_file = "minimal_config.ert"
    monkeypatch.setattr("ert.scheduler.Scheduler.BATCH_KILLING_INTERVAL", 0.01)
    monkeypatch.setattr(
        "ert.ensemble_evaluator.EnsembleEvaluator.BATCHING_INTERVAL", 0.01
    )
    Path(config_file).write_text(
        "NUM_REALIZATIONS 1\nQUEUE_SYSTEM LOCAL", encoding="utf-8"
    )
    args_mock = Mock()
    args_mock.config = config_file
    ert_config = ErtConfig.from_file(config_file)
    gui = _setup_main_window(ert_config, args_mock, GUILogHandler(), "storage")
    qtbot.addWidget(gui)
    experiment_panel = gui.findChild(ExperimentPanel)
    assert experiment_panel
    simulation_mode_combo = experiment_panel.findChild(QComboBox)
    assert simulation_mode_combo
    simulation_mode_combo.setCurrentText(EnsembleExperiment.name())
    simulation_settings = gui.findChild(EnsembleExperimentPanel)
    simulation_settings._experiment_name_field.setText("new_experiment_name")
    run_dialog = start_run_dialog(gui)
    yield run_dialog
    qtbot.waitUntil(lambda: run_dialog.is_experiment_done() is True, timeout=10000)


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.timeout(10)
@pytest.mark.slow
def test_that_terminating_experiment_shows_a_confirmation_dialog(
    qtbot: QtBot, monkeypatch, start_run_dialog
):
    config_file = "minimal_config.ert"
    monkeypatch.setattr("ert.scheduler.Scheduler.BATCH_KILLING_INTERVAL", 0.01)
    monkeypatch.setattr(
        "ert.ensemble_evaluator.EnsembleEvaluator.BATCHING_INTERVAL", 0.01
    )
    monkeypatch.setattr(Job, "WAIT_PERIOD_FOR_TERM_MESSAGE_TO_CANCEL", 0)
    sleep_script = Path("sleep.sh")
    sleep_script.write_text("#!/bin/sh\nsleep 5", encoding="utf-8")
    sleep_script.chmod(0o755)

    sleep_job_config = Path("SLEEP")
    sleep_job_config.write_text("EXECUTABLE sleep.sh", encoding="utf-8")

    ert_config = ErtConfig.from_dict(
        {
            "NUM_REALIZATIONS": 1,
            "QUEUE_SYSTEM": "LOCAL",
            "INSTALL_JOB": [
                (
                    "sleep",
                    (
                        str(sleep_job_config),
                        sleep_job_config.read_text(encoding="utf-8"),
                    ),
                )
            ],
            "FORWARD_MODEL": [("sleep",)],
        }
    )
    args_mock = Mock()
    args_mock.config = config_file
    gui = _setup_main_window(ert_config, args_mock, GUILogHandler(), "storage")
    qtbot.addWidget(gui)
    experiment_panel = gui.findChild(ExperimentPanel)
    assert experiment_panel
    simulation_mode_combo = experiment_panel.findChild(QComboBox)
    assert simulation_mode_combo
    simulation_mode_combo.setCurrentText(EnsembleExperiment.name())
    simulation_settings = gui.findChild(EnsembleExperimentPanel)
    simulation_settings._experiment_name_field.setText("new_experiment_name")
    run_dialog = start_run_dialog(gui)
    kill_button = run_dialog.kill_button
    with qtbot.waitSignal(run_dialog.experiment_done, timeout=10000):
        # Wait for ensemble to start evaluating before cancelling
        _ = wait_for_child(run_dialog, qtbot, RealizationWidget)

        def handle_dialog():
            terminate_dialog = wait_for_child(run_dialog, qtbot, QMessageBox)
            dialog_buttons = terminate_dialog.findChild(QDialogButtonBox).buttons()
            yes_button = next(b for b in dialog_buttons if "Yes" in b.text())
            qtbot.mouseClick(yes_button, Qt.MouseButton.LeftButton)

        QTimer.singleShot(100, handle_dialog)
        assert kill_button.isEnabled()
        assert kill_button.text() == "Terminate experiment"
        qtbot.mouseClick(run_dialog.kill_button, Qt.MouseButton.LeftButton)
        assert not kill_button.isEnabled()
        assert kill_button.text() == "Terminating"
    wait_for_child(run_dialog, qtbot, Suggestor)
    assert run_dialog.fail_msg_box is not None
    assert kill_button.text() == "Terminate experiment"
    assert not kill_button.isEnabled()
    assert (
        "Experiment cancelled by user during evaluation"
        in run_dialog.fail_msg_box.findChild(QWidget, name="suggestor_messages")
        .findChild(QLabel)
        .text()
    )


@pytest.mark.slow
def test_large_snapshot(
    event_queue_large_snapshot,
    qtbot: QtBot,
    run_dialog: RunDialog,
):
    timeout_per_iter = 5000
    qtbot.waitUntil(
        lambda: run_dialog._total_progress_bar.value() == 100,
        timeout=timeout_per_iter * 3,
    )
    qtbot.waitUntil(
        lambda: run_dialog._tab_widget.count() == 2, timeout=timeout_per_iter
    )
    qtbot.waitUntil(
        lambda: run_dialog.is_experiment_done() is True, timeout=timeout_per_iter
    )


ENSEMBLE_ID = uuid4()
SECOND_ITERATION_ENSEMBLE_ID = uuid4()


@pytest.mark.parametrize(
    ("events", "tab_widget_count"),
    [
        pytest.param(
            [
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0"], state.REALIZATION_STATE_UNKNOWN)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.25,
                    realization_count=4,
                    status_count={"Finished": 1, "Pending": 1, "Unknown": 2},
                    iteration=0,
                    ensemble_id=ENSEMBLE_ID,
                ),
                SnapshotUpdateEvent(
                    snapshot=SnapshotBuilder().build(
                        [], status=state.REALIZATION_STATE_FINISHED
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=4,
                    status_count={"Finished": 2, "Unknown": 2},
                    iteration=0,
                    ensemble_id=ENSEMBLE_ID,
                ),
            ],
            1,
            id="real_less_partial",
        ),
        pytest.param(
            [
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            max_memory_usage="1000",
                            current_memory_usage="500",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0"], state.REALIZATION_STATE_UNKNOWN)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.25,
                    realization_count=4,
                    status_count={"Finished": 1, "Pending": 1, "Unknown": 2},
                    iteration=0,
                    ensemble_id=ENSEMBLE_ID,
                ),
                SnapshotUpdateEvent(
                    snapshot=SnapshotBuilder().build(
                        ["0"], status=state.REALIZATION_STATE_FINISHED
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=4,
                    status_count={"Finished": 2, "Unknown": 2},
                    iteration=0,
                    ensemble_id=ENSEMBLE_ID,
                ),
            ],
            1,
            id="fm_stepless_partial",
        ),
        pytest.param(
            [
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .add_fm_step(
                            fm_step_id="1",
                            index="1",
                            name="fm_step_1",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0", "1"], state.REALIZATION_STATE_UNKNOWN)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.25,
                    realization_count=4,
                    status_count={"Finished": 1, "Pending": 2, "Unknown": 1},
                    iteration=0,
                    ensemble_id=ENSEMBLE_ID,
                ),
                SnapshotUpdateEvent(
                    snapshot=SnapshotBuilder()
                    .add_fm_step(
                        fm_step_id="0",
                        index="0",
                        status=state.FORWARD_MODEL_STATE_FINISHED,
                        name="fm_step_0",
                    )
                    .build(["1"], status=state.REALIZATION_STATE_RUNNING),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=4,
                    status_count={"Finished": 2, "Running": 1, "Unknown": 1},
                    iteration=0,
                    ensemble_id=ENSEMBLE_ID,
                ),
                SnapshotUpdateEvent(
                    snapshot=SnapshotBuilder()
                    .add_fm_step(
                        fm_step_id="1",
                        index="1",
                        status=state.FORWARD_MODEL_STATE_FAILURE,
                        name="fm_step_1",
                    )
                    .build(["0"], status=state.REALIZATION_STATE_FAILED),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=4,
                    status_count={"Finished": 2, "Failed": 1, "Unknown": 1},
                    iteration=0,
                    ensemble_id=ENSEMBLE_ID,
                ),
            ],
            1,
            id="two_fm_step_updates_over_two_partials",
        ),
        pytest.param(
            [
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0"], state.REALIZATION_STATE_UNKNOWN)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.25,
                    realization_count=4,
                    status_count={"Pending": 1, "Unknown": 3},
                    iteration=0,
                    ensemble_id=ENSEMBLE_ID,
                ),
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0"], state.REALIZATION_STATE_UNKNOWN)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=4,
                    status_count={"Finished": 1, "Pending": 1, "Unknown": 2},
                    iteration=1,
                    ensemble_id=SECOND_ITERATION_ENSEMBLE_ID,
                ),
            ],
            2,
            id="two_iterations",
        ),
    ],
)
@pytest.mark.slow
def test_run_dialog(events, event_queue, tab_widget_count, qtbot: QtBot, run_dialog):
    qtbot.waitUntil(
        lambda: run_dialog._tab_widget.count() == tab_widget_count, timeout=5000
    )
    qtbot.waitUntil(lambda: run_dialog.is_experiment_done() is True, timeout=5000)


@pytest.mark.parametrize(
    ("events", "tab_widget_count"),
    [
        pytest.param(
            [
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0"], state.REALIZATION_STATE_UNKNOWN)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.25,
                    realization_count=4,
                    status_count={"Finished": 1, "Pending": 1, "Unknown": 2},
                    iteration=0,
                    ensemble_id=uuid4(),
                ),
                SnapshotUpdateEvent(
                    snapshot=SnapshotBuilder()
                    .add_fm_step(
                        fm_step_id="0",
                        index="0",
                        status=state.FORWARD_MODEL_STATE_RUNNING,
                        current_memory_usage="45000",
                        max_memory_usage="55000",
                        name="fm_step_0",
                    )
                    .build(["0"], status=state.REALIZATION_STATE_RUNNING),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=4,
                    status_count={"Finished": 2, "Running": 1, "Unknown": 1},
                    iteration=0,
                    ensemble_id=uuid4(),
                ),
                SnapshotUpdateEvent(
                    snapshot=SnapshotBuilder()
                    .add_fm_step(
                        fm_step_id="0",
                        index="0",
                        status=state.FORWARD_MODEL_STATE_FINISHED,
                        name="fm_step_0",
                        current_memory_usage="50000",
                        max_memory_usage="60000",
                    )
                    .build(["0"], status=state.REALIZATION_STATE_FINISHED),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=1,
                    realization_count=4,
                    status_count={"Finished": 4},
                    iteration=0,
                    ensemble_id=uuid4(),
                ),
            ],
            1,
            id="running_fm_step_with_memory_usage",
        ),
    ],
)
@pytest.mark.slow
def test_run_dialog_memory_usage_showing(
    events, event_queue, tab_widget_count, qtbot: QtBot, run_dialog
):
    qtbot.waitUntil(
        lambda: run_dialog._tab_widget.count() == tab_widget_count, timeout=5000
    )
    qtbot.waitUntil(lambda: run_dialog.is_experiment_done() is True, timeout=5000)

    # This is the container of realization boxes
    realization_box = run_dialog._tab_widget.widget(0)
    assert type(realization_box) is RealizationWidget
    # Click the first realization box
    qtbot.mouseClick(realization_box, Qt.MouseButton.LeftButton)
    fm_step_model = run_dialog._fm_step_overview.model()
    assert fm_step_model._real == 0

    fm_step_number = 0
    max_memory_column_index = 6

    max_memory_column_proxy_index = fm_step_model.index(
        fm_step_number, max_memory_column_index
    )
    max_memory_value = fm_step_model.data(
        max_memory_column_proxy_index, Qt.ItemDataRole.DisplayRole
    )
    assert max_memory_value == "60.00 KB"


@pytest.mark.parametrize(
    ("events", "tab_widget_count", "expected_host_info"),
    [
        pytest.param(
            [
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .add_fm_step(
                            fm_step_id="1",
                            index="1",
                            name="fm_step_1",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(
                            ["0", "1"],
                            status=state.REALIZATION_STATE_UNKNOWN,
                            exec_hosts="COMP_01",
                        )
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.25,
                    realization_count=4,
                    status_count={"Finished": 1, "Pending": 1, "Unknown": 2},
                    iteration=0,
                    ensemble_id=uuid4(),
                ),
            ],
            1,
            ", assigned to host: COMP_01",
            id="Simulation where exec_host present",
        ),
        pytest.param(
            [
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .add_fm_step(
                            fm_step_id="1",
                            index="1",
                            name="fm_step_1",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0", "1"], status=state.REALIZATION_STATE_UNKNOWN)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.25,
                    realization_count=4,
                    status_count={"Finished": 1, "Pending": 1, "Unknown": 2},
                    iteration=0,
                    ensemble_id=uuid4(),
                ),
            ],
            1,
            "",
            id="Simulation where exec_host not present",
        ),
    ],
)
def test_run_dialog_fm_label_show_correct_info(
    events, event_queue, tab_widget_count, expected_host_info, qtbot: QtBot, run_dialog
):
    qtbot.waitUntil(
        lambda: run_dialog._tab_widget.count() == tab_widget_count, timeout=5000
    )
    qtbot.waitUntil(lambda: run_dialog.is_experiment_done() is True, timeout=5000)

    # This is the container of realization boxes
    realization_box = run_dialog._tab_widget.widget(0)
    assert type(realization_box) is RealizationWidget
    # Click the first realization box
    qtbot.mouseClick(realization_box, Qt.MouseButton.LeftButton)
    fm_step_model = run_dialog._fm_step_overview.model()
    assert fm_step_model._real == 0

    # default selection should yield realization 0, iteration 0
    fm_step_label = run_dialog.findChild(QLabel, name="fm_step_label")
    assert "Realization id 0 in iteration 0" in fm_step_label.text()

    # clicking realization 1 should update fm_label with realization 1, iteration 0
    realization_box._item_clicked(run_dialog._fm_step_overview.model().index(1, 0))

    assert (
        fm_step_label.text() == f"Realization id 1 in iteration 0{expected_host_info}"
    )


@pytest.mark.slow
@pytest.mark.usefixtures("use_tmpdir")
def test_that_exception_in_run_model_is_displayed_in_a_suggestor_window_after_simulation_fails(  # ruff: ignore[line-too-long] E501
    qtbot: QtBot, use_tmpdir, start_run_dialog
):
    config_file = "minimal_config.ert"
    Path(config_file).write_text(
        "NUM_REALIZATIONS 1\nQUEUE_SYSTEM LOCAL", encoding="utf-8"
    )
    args_mock = Mock()
    args_mock.config = config_file

    ert_config = ErtConfig.from_file(config_file)
    with patch.object(
        ert.run_models.SingleTestRun,
        "run_experiment",
        MagicMock(side_effect=ValueError("I failed :(")),
    ):
        gui = _setup_main_window(ert_config, args_mock, GUILogHandler(), "storage")
        qtbot.addWidget(gui)

        simulation_mode_combo = gui.findChild(QComboBox)
        simulation_mode_combo.setCurrentText("Single realization test-run")
        run_dialog = start_run_dialog(gui)

        qtbot.waitUntil(lambda: run_dialog.fail_msg_box is not None, timeout=10000)
        suggestor_termination_window = run_dialog.fail_msg_box
        assert suggestor_termination_window

        text = (
            suggestor_termination_window.findChild(QWidget, name="suggestor_messages")
            .findChild(QLabel)
            .text()
        )
        assert "I failed :(" in text

        button = suggestor_termination_window.findChild(
            QPushButton, name="close_button"
        )
        assert button
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        with qtbot.captureExceptions() as exceptions:
            qtbot.waitUntil(
                lambda: run_dialog.is_experiment_done() is True or bool(exceptions),
                timeout=100000,
            )
        if exceptions:
            raise AssertionError(
                f"Exception(s) happened in Qt event loop: {exceptions}"
            )


@pytest.mark.slow
@pytest.mark.usefixtures("use_tmpdir")
def test_that_stdout_and_stderr_buttons_are_enabled_only_for_non_empty_files(
    qtbot: QtBot, start_run_dialog
):
    Path("PRINT_HELLO").write_text(
        "EXECUTABLE /bin/echo\nARGLIST hello\n", encoding="utf-8"
    )
    Path("config.ert").write_text(
        "NUM_REALIZATIONS 1\n"
        "QUEUE_SYSTEM LOCAL\n"
        "INSTALL_JOB PRINT_HELLO PRINT_HELLO\n"
        "FORWARD_MODEL PRINT_HELLO\n",
        encoding="utf-8",
    )
    ert_config = ErtConfig.from_file("config.ert")
    args_mock = Mock()
    args_mock.config = "config.ert"

    gui = _setup_main_window(
        ert_config, args_mock, GUILogHandler(), ert_config.ens_path
    )
    experiment_panel = gui.findChild(ExperimentPanel)
    assert experiment_panel
    simulation_mode_combo = experiment_panel.findChild(QComboBox)
    assert simulation_mode_combo
    simulation_mode_combo.setCurrentText(EnsembleExperiment.name())
    simulation_settings = gui.findChild(EnsembleExperimentPanel)
    simulation_settings._experiment_name_field.setText("new_experiment_name")

    run_dialog = start_run_dialog(gui)

    qtbot.waitUntil(lambda: run_dialog.is_experiment_done() is True, timeout=100000)

    fm_step_overview = run_dialog._fm_step_overview
    qtbot.waitUntil(lambda: not fm_step_overview.isHidden(), timeout=20000)
    realization_widget = run_dialog.findChild(RealizationWidget)

    click_pos = realization_widget._real_view.rectForIndex(
        realization_widget._real_list_model.index(0, 0)
    ).center()

    with qtbot.waitSignal(realization_widget.itemClicked, timeout=30000):
        qtbot.mouseClick(
            realization_widget._real_view.viewport(),
            Qt.MouseButton.LeftButton,
            pos=click_pos,
        )

    fm_step_stdout = fm_step_overview.model().index(0, 4)
    fm_step_stderr = fm_step_overview.model().index(0, 5)

    assert fm_step_stdout.data(Qt.ItemDataRole.DisplayRole) == "View"
    assert fm_step_stderr.data(Qt.ItemDataRole.DisplayRole) == "-"
    assert fm_step_stdout.data(Qt.ItemDataRole.ForegroundRole) == Qt.GlobalColor.blue
    assert fm_step_stderr.data(Qt.ItemDataRole.ForegroundRole) is None
    assert fm_step_stdout.data(Qt.ItemDataRole.FontRole).underline()
    assert fm_step_stderr.data(Qt.ItemDataRole.FontRole) is None

    click_pos = fm_step_overview.visualRect(fm_step_stdout).center()
    qtbot.mouseClick(
        fm_step_overview.viewport(), Qt.MouseButton.LeftButton, pos=click_pos
    )
    file_dialog = run_dialog.findChild(FileDialog)
    qtbot.waitUntil(file_dialog.isVisible, timeout=10000)
    file_dialog.close()


@pytest.mark.slow
@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.parametrize(
    "design_matrix_entry",
    [True, False],
)
@pytest.mark.filterwarnings("ignore:NUM_REALIZATIONS")
def test_that_design_matrix_show_parameters_button_is_visible(
    design_matrix_entry, qtbot: QtBot, use_tmpdir
):
    xls_filename = "design_matrix.xlsx"
    design_matrix_df = pd.DataFrame(
        {
            "REAL": [0, 10, 20],
            "a": [0, 1, 5],
        }
    )
    with pd.ExcelWriter(xls_filename) as xl_write:
        design_matrix_df.to_excel(xl_write, index=False, sheet_name="DesignSheet")

    config_file = "minimal_config.ert"
    design_matrix_config = (
        f"\nDESIGN_MATRIX {xls_filename}" if design_matrix_entry else ""
    )
    Path(config_file).write_text(
        "NUM_REALIZATIONS 1\nQUEUE_SYSTEM LOCAL" + design_matrix_config,
        encoding="utf-8",
    )

    args_mock = Mock()
    args_mock.config = config_file

    ert_config = ErtConfig.from_file(config_file)
    gui = _setup_main_window(ert_config, args_mock, GUILogHandler(), "storage")
    experiment_panel = gui.findChild(ExperimentPanel)
    assert experiment_panel

    simulation_mode_combo = experiment_panel.findChild(QComboBox)
    assert simulation_mode_combo

    simulation_mode_combo.setCurrentText(EnsembleExperiment.name())
    show_dm_parameters = gui.findChild(QPushButton, "show-dm-parameters")
    if design_matrix_entry:
        assert show_dm_parameters

        def dialog_appeared_and_test():
            app = QApplication.instance()
            dialogs = [w for w in app.allWidgets() if isinstance(w, DesignMatrixPanel)]

            if not dialogs:
                raise AssertionError("No DesignMatrixPanel dialog found")
            dialog = dialogs[0]

            try:  # ruff: ignore[too-many-statements-in-try-clause]
                model = dialog.model
                assert model.rowCount() == 3
                assert model.columnCount() == 1
                assert model.horizontalHeaderItem(0).text() == "a"

                assert model.verticalHeaderItem(0).text() == "0"
                assert model.verticalHeaderItem(1).text() == "10"
                assert model.verticalHeaderItem(2).text() == "20"

                assert model.item(0, 0).text() == "0"
                assert model.item(1, 0).text() == "1"
                assert model.item(2, 0).text() == "5"

                dialog.accept()
            except Exception as e:
                dialog.accept()
                raise e

        QTimer.singleShot(500, dialog_appeared_and_test)
        qtbot.mouseClick(show_dm_parameters, Qt.MouseButton.LeftButton)
    else:
        assert show_dm_parameters is None


@pytest.mark.parametrize(
    ("events", "tab_widget_count"),
    [
        pytest.param(
            [
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0", "1"], state.REALIZATION_STATE_UNKNOWN)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=2,
                    status_count={"Finished": 1, "Pending": 1},
                    iteration=0,
                    ensemble_id=uuid4(),
                ),
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0", "1"], state.REALIZATION_STATE_FINISHED)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=2,
                    status_count={"Finished": 1, "Pending": 1},
                    iteration=1,
                    ensemble_id=uuid4(),
                ),
            ],
            2,
            id="changing from between tabs",
        ),
    ],
)
def test_forward_model_overview_label_selected_on_tab_change(
    events, event_queue, tab_widget_count, qtbot: QtBot, run_dialog
):
    def qt_bot_click_realization(realization_index: int, iteration: int) -> None:
        view = run_dialog._tab_widget.widget(iteration)._real_view
        model_index = view.model().index(realization_index, 0)
        view.scrollTo(model_index)
        rect = view.visualRect(model_index)
        click_pos = rect.center()
        qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=click_pos)

    def qt_bot_click_tab_index(tab_index: int) -> None:
        tab_bar = run_dialog._tab_widget.tabBar()
        tab_rect = tab_bar.tabRect(tab_index)
        click_pos = tab_rect.center()
        qtbot.mouseClick(tab_bar, Qt.MouseButton.LeftButton, pos=click_pos)

    # verify two tabs present
    qtbot.waitUntil(
        lambda: run_dialog._tab_widget.count() == tab_widget_count, timeout=5000
    )
    qtbot.waitUntil(lambda: run_dialog.is_experiment_done() is True, timeout=5000)

    qt_bot_click_tab_index(0)
    fm_step_label = run_dialog.findChild(QLabel, name="fm_step_label")
    assert "Realization id 0 in iteration 0" in fm_step_label.text()

    qt_bot_click_realization(1, 0)
    assert "Realization id 1 in iteration 0" in fm_step_label.text()

    qt_bot_click_tab_index(1)
    assert "Realization id 0 in iteration 1" in fm_step_label.text()

    qt_bot_click_realization(1, 1)
    assert "Realization id 1 in iteration 1" in fm_step_label.text()

    qt_bot_click_tab_index(0)
    assert "Realization id 1 in iteration 0" in fm_step_label.text()

    qt_bot_click_tab_index(1)
    assert "Realization id 1 in iteration 1" in fm_step_label.text()


@pytest.mark.slow
@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.parametrize(
    ("experiment_mode", "experiment_mode_panel", "dm_realizations"),
    [
        (EnsembleExperiment, EnsembleExperimentPanel, 5),
        (EnsembleExperiment, EnsembleExperimentPanel, 15),
        (EnsembleSmoother, EnsembleSmootherPanel, 5),
        (EnsembleSmoother, EnsembleSmootherPanel, 15),
        (MultipleDataAssimilation, MultipleDataAssimilationPanel, 5),
        (MultipleDataAssimilation, MultipleDataAssimilationPanel, 15),
    ],
)
@pytest.mark.filterwarnings("ignore:NUM_REALIZATIONS")
def test_that_ert_chooses_minimum_realization_with_design_matrix(
    qtbot: QtBot, experiment_mode, dm_realizations, experiment_mode_panel, use_tmpdir
):
    xls_filename = "design_matrix.xlsx"
    design_matrix_df = pd.DataFrame(
        {
            "REAL": list(range(dm_realizations)),
            "a": list(range(dm_realizations)),
        }
    )
    default_sheet_df = pd.DataFrame([["b", 1], ["c", 2]])
    with pd.ExcelWriter(xls_filename) as xl_write:
        design_matrix_df.to_excel(xl_write, index=False, sheet_name="DesignSheet")
        default_sheet_df.to_excel(
            xl_write, index=False, sheet_name="DefaultSheet", header=False
        )

    config_num_realizations = 10
    expected_num_realizations = min(dm_realizations, config_num_realizations)
    config_file = "minimal_config.ert"
    Path(config_file).write_text(
        (
            f"NUM_REALIZATIONS {config_num_realizations}\n"
            f"DESIGN_MATRIX {xls_filename}\n"
            "QUEUE_SYSTEM LOCAL"
        ),
        encoding="utf-8",
    )

    args_mock = Mock()
    args_mock.config = config_file

    ert_config = ErtConfig.from_file(config_file)
    gui = _setup_main_window(ert_config, args_mock, GUILogHandler(), "storage")
    experiment_panel = gui.findChild(ExperimentPanel)
    assert experiment_panel

    simulation_mode_combo = experiment_panel.findChild(QComboBox)
    assert simulation_mode_combo

    simulation_mode_combo.setCurrentText(experiment_mode.name())
    simulation_settings = gui.findChild(experiment_mode_panel)
    num_realizations_label = simulation_settings.findChild(QWidget, "num_reals_label")
    assert num_realizations_label

    assert num_realizations_label.text() == f"<b>{expected_num_realizations}</b>"

    # Verify that the warning icon has the correct tooltip
    warning_icon = gui.findChild(QLabel, "warning_icon_num_realizations_design_matrix")
    assert warning_icon.toolTip() == (
        f"Ensemble size was set to {expected_num_realizations} realizations, "
        f"of which {expected_num_realizations} are active, because "
        "the DESIGN_MATRIX realization span differs from "
        "NUM_REALIZATIONS in the configuration."
    )


@pytest.mark.slow
def test_that_file_dialog_close_when_run_dialog_hidden(qtbot: QtBot, run_dialog):
    with qtbot.waitSignal(run_dialog.experiment_done, timeout=10000):
        assert not run_dialog.findChild(FileDialog)  # No file dialog from fixture setup

        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as tmp_file:
            FileDialog._init_thread = lambda self: (
                None
            )  # To avoid firing up the file watcher
            file_dialog = FileDialog(tmp_file.name, "the_step", 0, 0, 0, run_dialog)
            assert run_dialog.findChild(FileDialog)
            assert file_dialog.isVisible()
            run_dialog.setVisible(False)
            assert not file_dialog.isVisible()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("events"),
    [
        pytest.param(
            [
                WarningEvent(msg="warning"),
            ],
            id="one warning issued",
        ),
    ],
)
@pytest.mark.parametrize("event_queue", [[]], indirect=True)
def test_that_run_dialog_clears_warnings_when_rerun(
    events, event_queue, qtbot, monkeypatch, run_dialog
):
    qtbot.wait_until(run_dialog.is_experiment_done, timeout=5000)
    assert len(run_dialog.post_experiment_warnings) > 0

    monkeypatch.setattr(
        QMessageBox, "exec", value=lambda _: QMessageBox.StandardButton.Ok
    )
    assert run_dialog.is_experiment_done()

    with patch(
        "ert.run_models.run_model.RunModel.run_ensemble_evaluator_async",
        _original_run_ensemble_evaluator_async,
    ):
        run_dialog.rerun_failed_realizations()
        assert not run_dialog.is_experiment_done()
        qtbot.wait_until(run_dialog.is_experiment_done, timeout=5000)

        assert len(run_dialog.post_experiment_warnings) == 0


@pytest.mark.timeout(10)
@pytest.mark.slow
@pytest.mark.parametrize(
    "events",
    [
        pytest.param(
            [
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0", "1"], state.REALIZATION_STATE_UNKNOWN)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=2,
                    status_count={"Finished": 1, "Pending": 1},
                    iteration=0,
                    ensemble_id=uuid4(),
                ),
                EnsembleEvaluationWarning(warning_message="foo_bar_error"),
                FullSnapshotEvent(
                    snapshot=(
                        SnapshotBuilder()
                        .add_fm_step(
                            fm_step_id="0",
                            index="0",
                            name="fm_step_0",
                            status=state.FORWARD_MODEL_STATE_START,
                        )
                        .build(["0", "1"], state.REALIZATION_STATE_FINISHED)
                    ),
                    iteration_label="Foo",
                    total_iterations=1,
                    progress=0.5,
                    realization_count=2,
                    status_count={"Finished": 1, "Pending": 1},
                    iteration=1,
                    ensemble_id=uuid4(),
                ),
            ],
            id="scheduler_warning_event_between_snapshot_events",
        ),
    ],
)
def test_that_experiment_with_a_scheduler_warning_event_shows_a_warning_dialog(
    events, event_queue, qtbot: QtBot, run_dialog: RunDialog
):
    ensemble_evaluation_warning_box = wait_for_child(run_dialog, qtbot, QMessageBox)

    assert ensemble_evaluation_warning_box.text() == "foo_bar_error"
    dialog_buttons = wait_for_child(
        ensemble_evaluation_warning_box, qtbot, QDialogButtonBox
    ).buttons()
    assert (
        ensemble_evaluation_warning_box.objectName() == "EnsembleEvaluationWarningBox"
    )
    yes_button = next(b for b in dialog_buttons if "OK" in b.text())
    qtbot.mouseClick(yes_button, Qt.MouseButton.LeftButton)

    qtbot.waitUntil(lambda: run_dialog.is_experiment_done() is True, timeout=10000)
    assert run_dialog is not None


def test_that_runpath_creation_events_add_update_and_remove_tab(qtbot: QtBot):
    """After runpath creation is done the progress tab is removed and a subsequent
    snapshot event must still produce a RealizationWidget tab as normal.
    """
    queue: SimpleQueue = SimpleQueue()
    mock_api = MagicMock()
    mock_api.experiment_name = "test"
    notifier = MagicMock()

    dialog = RunDialog("Test", mock_api, queue, notifier)
    qtbot.addWidget(dialog)
    dialog.setup_event_monitoring()

    assert dialog._tab_widget.count() == 0

    ensemble_id = uuid4()
    queue.put(
        StartingTotalRunPathCreationEvent(
            total_runpaths_to_create=3, ensemble_id=ensemble_id
        )
    )
    qtbot.waitUntil(lambda: dialog._tab_widget.count() == 1, timeout=2000)
    assert "Creating runpaths" in dialog._tab_widget.tabText(0)
    assert dialog._tab_widget.currentIndex() == 0
    progress_widget = dialog._tab_widget.widget(0)
    assert isinstance(progress_widget, RunpathProgressWidget)
    assert progress_widget._bar.maximum() == 3
    assert progress_widget._bar.value() == 0

    queue.put(RunPathCreatedEvent(iens=1, ensemble_id=ensemble_id))
    qtbot.waitUntil(lambda: progress_widget._bar.value() == 1, timeout=2000)
    assert "1 / 3" in progress_widget._label.text()

    queue.put(RunPathCreatedEvent(iens=2, ensemble_id=ensemble_id))
    queue.put(RunPathCreatedEvent(iens=3, ensemble_id=ensemble_id))
    qtbot.waitUntil(lambda: progress_widget._bar.value() == 3, timeout=2000)
    assert "3 / 3" in progress_widget._label.text()

    queue.put(FinishedTotalRunPathCreationEvent(ensemble_id=ensemble_id))
    qtbot.waitUntil(lambda: dialog._tab_widget.count() == 0, timeout=2000)

    # After the progress tab is removed the snapshot model must still add a
    # RealizationWidget tab via rowsInserted and on_snapshot_new_iteration.
    queue.put(
        FullSnapshotEvent(
            snapshot=(
                SnapshotBuilder()
                .add_fm_step(
                    fm_step_id="0",
                    index="0",
                    name="fm_step_0",
                    status=state.FORWARD_MODEL_STATE_START,
                )
                .build(["0", "1"], state.REALIZATION_STATE_UNKNOWN)
            ),
            iteration_label="Iter 0",
            total_iterations=1,
            progress=0.0,
            realization_count=2,
            status_count={"Unknown": 2},
            iteration=0,
            ensemble_id=uuid4(),
        )
    )
    queue.put(EndEvent(failed=False, msg=""))

    qtbot.waitUntil(lambda: dialog._tab_widget.count() == 1, timeout=2000)
    assert isinstance(dialog._tab_widget.widget(0), RealizationWidget)
    qtbot.waitUntil(dialog.is_experiment_done, timeout=2000)


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.timeout(20)
@pytest.mark.slow
def test_that_terminating_experiment_during_hooked_workflows_stops_run_dialog(
    qtbot: QtBot, monkeypatch, start_run_dialog
):
    config_file = "hooked_workflow_config.ert"
    monkeypatch.setattr("ert.scheduler.Scheduler.BATCH_KILLING_INTERVAL", 0.01)
    monkeypatch.setattr(
        "ert.ensemble_evaluator.EnsembleEvaluator.BATCHING_INTERVAL", 0.01
    )
    monkeypatch.setattr(Job, "WAIT_PERIOD_FOR_TERM_MESSAGE_TO_CANCEL", 0)

    forward_model_script = Path("forward_model.sh")
    forward_model_script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    forward_model_script.chmod(0o755)

    forward_model_job = Path("FORWARD_MODEL_JOB")
    forward_model_job.write_text("EXECUTABLE forward_model.sh\n", encoding="utf-8")

    workflow_script = Path("slow_workflow.py")
    workflow_script.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import sys\n"
        "import time\n"
        "Path(sys.argv[1]).touch()\n"
        "time.sleep(5)\n"
        "Path(sys.argv[2]).touch()\n",
        encoding="utf-8",
    )
    workflow_script.chmod(0o755)

    workflow_job = Path("SLOW_WORKFLOW_JOB")
    workflow_job.write_text(
        "EXECUTABLE slow_workflow.py\nMIN_ARG 2\nMAX_ARG 2\nARG_TYPE 0 STRING\n",
        encoding="utf-8",
    )

    next_workflow_script = Path("touch_workflow.py")
    next_workflow_script.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import sys\n"
        "Path(sys.argv[1]).touch()\n",
        encoding="utf-8",
    )
    next_workflow_script.chmod(0o755)

    next_workflow_job = Path("TOUCH_WORKFLOW_JOB")
    next_workflow_job.write_text(
        "EXECUTABLE touch_workflow.py\nMIN_ARG 1\nMAX_ARG 1\nARG_TYPE 0 STRING\n",
        encoding="utf-8",
    )

    file_a = Path("file_a.txt")
    file_b = Path("file_b.txt")
    file_c = Path("file_c.txt")
    Path(config_file).write_text(
        f"""NUM_REALIZATIONS 1
QUEUE_SYSTEM LOCAL
INSTALL_JOB forward_model FORWARD_MODEL_JOB
FORWARD_MODEL forward_model
LOAD_WORKFLOW_JOB SLOW_WORKFLOW_JOB SLOW_WORKFLOW
LOAD_WORKFLOW_JOB TOUCH_WORKFLOW_JOB TOUCH_WORKFLOW
HOOK_WORKFLOW_JOB slow_workflow_01 SLOW_WORKFLOW {file_a} {file_b} PRE_SIMULATION
HOOK_WORKFLOW_JOB slow_workflow_02 TOUCH_WORKFLOW {file_c} PRE_SIMULATION
""",
        encoding="utf-8",
    )

    args_mock = Mock()
    args_mock.config = config_file
    ert_config = ErtConfig.from_file(config_file)
    gui = _setup_main_window(ert_config, args_mock, GUILogHandler(), "storage")
    qtbot.addWidget(gui)
    experiment_panel = gui.findChild(ExperimentPanel)
    assert experiment_panel
    simulation_mode_combo = experiment_panel.findChild(QComboBox)
    assert simulation_mode_combo
    simulation_mode_combo.setCurrentText(EnsembleExperiment.name())
    simulation_settings = gui.findChild(EnsembleExperimentPanel)
    simulation_settings._experiment_name_field.setText("new_experiment_name")
    run_dialog = start_run_dialog(gui)
    kill_button = run_dialog.kill_button

    qtbot.waitUntil(file_a.exists, timeout=10000)

    def handle_dialog() -> None:
        terminate_dialog = wait_for_child(run_dialog, qtbot, QMessageBox)
        dialog_buttons = terminate_dialog.findChild(QDialogButtonBox).buttons()
        yes_button = next(button for button in dialog_buttons if "Yes" in button.text())
        qtbot.mouseClick(yes_button, Qt.MouseButton.LeftButton)

    with qtbot.waitSignal(run_dialog.experiment_done, timeout=10000):
        QTimer.singleShot(100, handle_dialog)
        assert kill_button.isEnabled()
        assert kill_button.text() == "Terminate experiment"
        qtbot.mouseClick(kill_button, Qt.MouseButton.LeftButton)
        assert not kill_button.isEnabled()
        assert kill_button.text() == "Terminating"

    qtbot.waitUntil(lambda: run_dialog.fail_msg_box is not None, timeout=5000)

    assert file_a.exists()
    assert not file_b.exists()
    assert not file_c.exists()
    assert run_dialog.fail_msg_box is not None
    assert kill_button.text() == "Terminate experiment"
    assert not kill_button.isEnabled()
    assert (
        "Experiment cancelled by user during workflows"
        in run_dialog.fail_msg_box.findChild(QWidget, name="suggestor_messages")
        .findChild(QLabel)
        .text()
    )


def _stop_event_monitoring(qtbot: QtBot, dialog: RunDialog, queue: SimpleQueue) -> None:
    """Let the dialog's queue worker exit so it does not outlive the test."""
    queue.put(EndEvent(failed=False, msg=""))
    qtbot.waitUntil(dialog._worker_thread.isFinished, timeout=5000)


@pytest.mark.timeout(10)
def test_that_lost_connection_ends_the_experiment_without_querying_the_server(
    qtbot: QtBot,
):
    queue: SimpleQueue = SimpleQueue()
    mock_api = MagicMock()
    mock_api.experiment_name = "test"
    mock_api.supports_rerunning_failed_realizations = True
    mock_api.has_failed_realizations.side_effect = httpx.ConnectError("Server gone")
    dialog = RunDialog("Test", mock_api, queue, MagicMock())
    qtbot.addWidget(dialog)
    dialog.setup_event_monitoring()

    with qtbot.waitSignal(dialog.experiment_done, timeout=5000) as blocker:
        queue.put(ConnectionLostEvent(failed=True, msg="Lost connection"))

    assert blocker.args == [True, "Lost connection"]
    assert dialog.is_experiment_done()
    assert not dialog.rerun_button.isEnabled()
    mock_api.has_failed_realizations.assert_not_called()


@pytest.mark.timeout(10)
def test_that_workflow_events_are_collected_in_single_workflows_tab(qtbot: QtBot):
    queue: SimpleQueue = SimpleQueue()
    mock_api = MagicMock()
    mock_api.experiment_name = "test"

    dialog = RunDialog("Test", mock_api, queue, MagicMock())
    qtbot.addWidget(dialog)
    dialog.setup_event_monitoring()

    assert dialog._tab_widget.count() == 0

    queue.put(make_workflow_event(job_name="first"))
    queue.put(make_workflow_event(job_name="second", job_index=1))
    qtbot.waitUntil(lambda: dialog._tab_widget.count() == 1, timeout=2000)

    assert dialog._tab_widget.tabText(0) == "Workflows"
    widget = dialog._tab_widget.widget(0)
    assert isinstance(widget, WorkflowLogWidget)
    qtbot.waitUntil(lambda: widget._table.rowCount() == 2, timeout=2000)
    assert dialog._tab_widget.count() == 1
    assert widget._table.item(0, 2).text() == "first"
    assert widget._table.item(1, 2).text() == "second"

    _stop_event_monitoring(qtbot, dialog, queue)


@pytest.mark.timeout(10)
def test_that_update_tab_is_labeled_with_prior_iteration_and_receives_posterior_events(
    qtbot: QtBot,
):
    queue: SimpleQueue = SimpleQueue()
    mock_api = MagicMock()
    mock_api.experiment_name = "test"

    dialog = RunDialog("Test", mock_api, queue, MagicMock())
    qtbot.addWidget(dialog)
    dialog.setup_event_monitoring()

    posterior_id = uuid4()
    queue.put(
        RunModelUpdateBeginEvent(
            iteration=1, ensemble_id=posterior_id, prior_ensemble_id=uuid4()
        )
    )
    qtbot.waitUntil(lambda: dialog._tab_widget.count() == 1, timeout=2000)

    assert dialog._tab_widget.tabText(0) == "Update 0"
    update_widget = dialog._tab_widget.widget(0)
    assert isinstance(update_widget, UpdateWidget)
    assert update_widget.iteration == 1

    queue.put(
        RunModelStatusEvent(
            iteration=1, ensemble_id=posterior_id, msg="posterior status message"
        )
    )
    qtbot.waitUntil(
        lambda: "posterior status message" in update_widget._msg_list.toPlainText(),
        timeout=2000,
    )

    _stop_event_monitoring(qtbot, dialog, queue)


@pytest.mark.timeout(10)
def test_that_workflows_tab_does_not_shift_everest_batch_result_events_to_wrong_tab(
    qtbot: QtBot, monkeypatch
):
    monkeypatch.setattr(
        "ert.gui.experiments.run_dialog.is_everest_application", lambda: True
    )
    queue: SimpleQueue = SimpleQueue()
    mock_api = MagicMock()
    mock_api.experiment_name = "test"

    dialog = RunDialog("Test", mock_api, queue, MagicMock())
    qtbot.addWidget(dialog)
    dialog.setup_event_monitoring()

    queue.put(
        FullSnapshotEvent(
            snapshot=(
                SnapshotBuilder()
                .add_fm_step(
                    fm_step_id="0",
                    index="0",
                    name="fm_step_0",
                    status=state.FORWARD_MODEL_STATE_START,
                )
                .build(["0"], state.REALIZATION_STATE_UNKNOWN)
            ),
            iteration_label="Batch 0",
            total_iterations=1,
            progress=0.0,
            realization_count=1,
            status_count={"Unknown": 1},
            iteration=0,
            ensemble_id=uuid4(),
        )
    )
    qtbot.waitUntil(lambda: dialog._tab_widget.count() == 1, timeout=2000)
    batch_widget = dialog._tab_widget.widget(0)
    assert isinstance(batch_widget, RealizationWidget)

    # A workflow event arriving after the batch tab was created inserts the
    # Workflows tab in front of it, so the batch tab is no longer at index 0.
    queue.put(make_workflow_event())
    qtbot.waitUntil(lambda: dialog._tab_widget.count() == 2, timeout=2000)
    assert dialog._tab_widget.indexOf(batch_widget) == 1

    queue.put(
        EverestBatchResultEvent(
            batch=0,
            everest_event="OPTIMIZATION_RESULT",
            result_type="FunctionResult",
        )
    )
    qtbot.waitUntil(
        lambda: (
            dialog._tab_widget.tabText(dialog._tab_widget.indexOf(batch_widget))
            == "Batch 0: fn"
        ),
        timeout=2000,
    )
    assert dialog._tab_widget.tabText(0) == "Workflows"

    _stop_event_monitoring(qtbot, dialog, queue)


@pytest.mark.timeout(10)
def test_that_rerunning_failed_realizations_clears_workflows_tab(qtbot: QtBot):
    queue: SimpleQueue = SimpleQueue()
    mock_api = MagicMock()
    mock_api.experiment_name = "test"

    dialog = RunDialog("Test", mock_api, queue, MagicMock())
    qtbot.addWidget(dialog)
    dialog.setup_event_monitoring()

    queue.put(make_workflow_event(job_name="from_first_run"))
    qtbot.waitUntil(lambda: dialog._tab_widget.count() == 1, timeout=2000)
    workflows_widget = dialog._tab_widget.widget(0)
    assert isinstance(workflows_widget, WorkflowLogWidget)
    qtbot.waitUntil(lambda: workflows_widget._table.rowCount() == 1, timeout=2000)

    _stop_event_monitoring(qtbot, dialog, queue)

    # Simulate the user clicking "Rerun failed simulations": the Workflows
    # tab must not carry over rows from the previous run.
    new_queue: SimpleQueue = SimpleQueue()
    dialog._event_queue = new_queue
    dialog.setup_event_monitoring(rerun_failed_realizations=True)

    assert dialog._tab_widget.widget(0) is workflows_widget
    assert workflows_widget._table.rowCount() == 0
    assert workflows_widget._iteration_selector.count() == 0

    new_queue.put(make_workflow_event(job_name="from_second_run"))
    qtbot.waitUntil(lambda: workflows_widget._table.rowCount() == 1, timeout=2000)
    assert workflows_widget._table.item(0, 2).text() == "from_second_run"

    _stop_event_monitoring(qtbot, dialog, new_queue)
