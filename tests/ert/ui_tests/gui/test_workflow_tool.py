import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from textwrap import dedent
from typing import Any, override
from unittest.mock import Mock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox, QMessageBox, QToolButton

from ert.config import ErtConfig, ErtPlugin, ErtScriptWorkflow
from ert.gui.experiments import ExperimentPanel
from ert.gui.experiments.run_workflow_panel import RunWorkflow, RunWorkflowPanel
from ert.gui.main import _setup_main_window
from ert.gui.main_window import ErtMainWindow
from ert.gui.tools.event_viewer import GUILogHandler
from ert.plugins import ErtRuntimePlugins, get_site_plugins
from ert.run_models import EnsembleExperiment
from ert.storage import Storage

from .conftest import get_child, open_gui_with_config


def select_run_workflow(
    qtbot, gui: ErtMainWindow
) -> tuple[ExperimentPanel, RunWorkflowPanel]:
    button = gui.findChild(QToolButton, "button_Start_experiment")
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    experiment_panel = get_child(gui, ExperimentPanel)
    get_child(experiment_panel, QComboBox, name="experiment_type").setCurrentText(
        RunWorkflow.display_name()
    )
    return experiment_panel, get_child(experiment_panel, RunWorkflowPanel)


@contextmanager
def _open_main_window(
    path,
) -> Generator[tuple[ErtMainWindow, Storage, ErtConfig], None, None]:
    (path / "config.ert").write_text(
        dedent("""
    QUEUE_SYSTEM LOCAL
    NUM_REALIZATIONS 1
    LOAD_WORKFLOW test_wf
    """)
    )
    (path / "test_wf").write_text("EXPORT_RUNPATH\n")
    with open_gui_with_config(path / "config.ert") as gui:
        yield gui


@pytest.fixture
def open_gui(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with (
        _open_main_window(tmp_path) as (gui),
    ):
        yield gui


def test_that_run_workflow_runs_export_runpath_workflow_on_selected_ensemble(
    open_gui, qtbot, run_experiment, monkeypatch
):
    gui = open_gui
    run_experiment(EnsembleExperiment, gui)
    monkeypatch.setattr(QMessageBox, "information", Mock())

    experiment_panel, workflow_panel = select_run_workflow(qtbot, gui)
    assert workflow_panel.source_ensemble_selector.selected_ensemble is not None
    with qtbot.waitSignal(workflow_panel.workflowSucceeded, timeout=30000):
        qtbot.mouseClick(experiment_panel.run_button, Qt.MouseButton.LeftButton)

    assert Path(".ert_runpath_list").is_file()


def test_that_run_workflow_runs_without_a_selected_ensemble(
    qtbot, tmp_path, capsys, caplog, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.ert").write_text(
        dedent("""
            NUM_REALIZATIONS 1
            LOAD_WORKFLOW_JOB print_job PRINT
            LOAD_WORKFLOW print_workflow
            """)
    )

    print_job_content = "EXECUTABLE echo"
    (tmp_path / "print_job").write_text(print_job_content.strip())

    print_workflow_content = "PRINT Hello world"
    (tmp_path / "print_workflow").write_text(print_workflow_content.strip())

    ert_config = ErtConfig.from_file("config.ert")

    args_mock = Mock()
    args_mock.config = "config.ert"
    # handler defined here to ensure lifetime until end of function, if inlined
    # it will cause the following error:
    # RuntimeError: wrapped C/C++ object of type GUILogHandler
    handler = GUILogHandler()
    gui = _setup_main_window(ert_config, args_mock, handler, ert_config.ens_path)

    monkeypatch.setattr(QMessageBox, "information", Mock())
    experiment_panel, workflow_panel = select_run_workflow(qtbot, gui)
    assert workflow_panel.source_ensemble_selector.selected_ensemble is None
    assert experiment_panel.run_button.isEnabled()
    with (
        caplog.at_level(logging.INFO, logger="ert.workflow_runner"),
        qtbot.waitSignal(workflow_panel.workflowSucceeded, timeout=30000),
    ):
        qtbot.mouseClick(experiment_panel.run_button, Qt.MouseButton.LeftButton)
    assert capsys.readouterr().out == "Hello world\n"
    assert "workflow=print_workflow job=PRINT#0 status=success" in caplog.text
    assert "--- stdout ---\nHello world" in caplog.text
    gui.close()


def test_that_run_workflow_shows_error_of_job_that_stopped_workflow(
    qtbot, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.ert").write_text(
        dedent("""
            NUM_REALIZATIONS 1
            LOAD_WORKFLOW_JOB failing_job FAIL
            LOAD_WORKFLOW failing_workflow
            """)
    )
    (tmp_path / "failing_job").write_text(
        "INTERNAL True\nSCRIPT failing_script.py\nSTOP_ON_FAIL True\n"
    )
    (tmp_path / "failing_script.py").write_text(
        dedent("""
            from ert import ErtScript
            class FailingScript(ErtScript):
                def run(self):
                    raise ValueError("boom")
            """)
    )
    (tmp_path / "failing_workflow").write_text("FAIL\n")

    shown_messages: list[str] = []

    def record_message(_parent, _title, text):
        shown_messages.append(text)

    monkeypatch.setattr(QMessageBox, "information", record_message)
    monkeypatch.setattr(QMessageBox, "critical", record_message)

    ert_config = ErtConfig.with_plugins(get_site_plugins()).from_file("config.ert")
    args_mock = Mock()
    args_mock.config = "config.ert"
    handler = GUILogHandler()
    gui = _setup_main_window(ert_config, args_mock, handler, ert_config.ens_path)

    experiment_panel, workflow_panel = select_run_workflow(qtbot, gui)
    with qtbot.waitSignal(workflow_panel.workflowFailed, timeout=30000):
        qtbot.mouseClick(experiment_panel.run_button, Qt.MouseButton.LeftButton)

    assert shown_messages == [
        (
            "The workflow 'failing_workflow' was stopped. "
            "The following jobs failed:\nFAIL: ValueError: boom"
        )
    ]
    gui.close()


class DummyPlugin(ErtPlugin):
    @override
    def getName(self) -> str:
        return "Dummy plugin"

    @override
    def getDescription(self) -> str:
        return "Writes a marker file"

    @override
    def getArguments(self) -> list[Any]:
        return ["marker.txt", "hello"]

    def run(self, file_name: str, content: str) -> str:
        Path(file_name).write_text(content, encoding="utf-8")
        return "wrote marker"


def test_that_site_installed_plugin_in_plugins_menu_runs_and_notifies_on_completion(
    qtbot, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.ert").write_text("NUM_REALIZATIONS 1\n")

    shown_messages: list[tuple[str, str]] = []

    def record_message(msg_box: QMessageBox) -> int:
        shown_messages.append((msg_box.text(), msg_box.informativeText()))
        return 0

    monkeypatch.setattr(QMessageBox, "exec", record_message)

    ert_config = ErtConfig.with_plugins(
        ErtRuntimePlugins(
            installed_workflow_jobs={
                "DUMMY_PLUGIN": ErtScriptWorkflow(
                    name="DUMMY_PLUGIN", ert_script=DummyPlugin
                )
            }
        )
    ).from_file("config.ert")
    args_mock = Mock()
    args_mock.config = "config.ert"
    handler = GUILogHandler()
    gui = _setup_main_window(ert_config, args_mock, handler, ert_config.ens_path)

    plugins_tool = gui.plugins_tool
    assert plugins_tool is not None
    assert plugins_tool.isEnabled()
    (action,) = plugins_tool.get_menu().actions()
    assert action.text() == "Dummy plugin"
    assert action.toolTip() == "Writes a marker file"

    ert_changes: list[bool] = []
    gui.notifier.ertChanged.connect(lambda: ert_changes.append(True))
    action.trigger()

    qtbot.waitUntil(lambda: len(shown_messages) > 0 and len(ert_changes) > 0)
    assert (tmp_path / "marker.txt").read_text(encoding="utf-8") == "hello"
    assert shown_messages == [
        (
            "Job completed!",
            "The job 'Dummy plugin' was completed successfully!",
        )
    ]
    gui.close()
