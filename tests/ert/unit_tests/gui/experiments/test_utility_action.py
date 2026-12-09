import threading
from unittest.mock import Mock, patch

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMessageBox

import ert.gui
from ert.gui.ertwidgets import Suggestor
from ert.gui.ertwidgets.suggestor._suggestor_message import SuggestorMessage
from ert.gui.experiments import ExperimentPanel
from ert.gui.experiments.sample_parameters_panel import (
    SampleParameters,
    SampleParametersPanel,
)
from ert.gui.experiments.utility_action import (
    UtilityActionResult,
    UtilityTask,
)
from ert.gui.experiments.utility_action_dialog import UtilityActionDialog
from ert.gui.main import GUILogHandler
from tests.ert.ui_tests.gui.conftest import get_child


@pytest.fixture
def experiment_panel(qtbot, copy_poly_case):
    args = Mock()
    args.config = "poly.ert"
    gui, *_ = ert.gui.main._start_initial_gui_window(args, GUILogHandler())
    qtbot.addWidget(gui)
    experiment_panel = get_child(gui, ExperimentPanel)
    experiment_panel._experiment_type_combo.setCurrentText(
        SampleParameters.display_name()
    )
    return experiment_panel


def start_task(qtbot, experiment_panel, task: UtilityTask) -> None:
    with patch.object(SampleParametersPanel, "create_task", return_value=task):
        qtbot.mouseClick(experiment_panel.run_button, Qt.MouseButton.LeftButton)


def answer_cancel_confirmation(
    qtbot, dialog: UtilityActionDialog, answer: QMessageBox.StandardButton
) -> None:
    qtbot.mouseClick(dialog.cancel_button, Qt.MouseButton.LeftButton)
    confirm_box = get_child(dialog, QMessageBox)
    qtbot.mouseClick(confirm_box.button(answer), Qt.MouseButton.LeftButton)


def test_that_the_start_button_is_disabled_and_ert_changed_waits_for_the_action(
    qtbot, experiment_panel
):
    release = threading.Event()

    def run() -> UtilityActionResult:
        release.wait(timeout=10)
        return UtilityActionResult(title="Done", message="All done")

    ert_changed = Mock()
    experiment_panel._notifier.ertChanged.connect(ert_changed)
    start_task(qtbot, experiment_panel, UtilityTask(description="Working", run=run))

    dialog = get_child(experiment_panel, UtilityActionDialog)
    assert dialog.isVisible()
    assert not dialog.cancel_button.isVisible()
    assert not experiment_panel.run_button.isEnabled()
    ert_changed.assert_not_called()

    with (
        patch.object(QMessageBox, "information") as information,
        qtbot.waitSignal(experiment_panel.utility_action_finished, timeout=10000),
    ):
        release.set()

    information.assert_called_once_with(experiment_panel, "Done", "All done")
    ert_changed.assert_called_once()
    qtbot.waitUntil(lambda: experiment_panel.findChild(UtilityActionDialog) is None)
    assert experiment_panel.run_button.isEnabled()


def test_that_an_exception_in_a_utility_action_is_shown_as_an_error(
    qtbot, experiment_panel
):
    def run() -> UtilityActionResult:
        raise ValueError("boom")

    with qtbot.waitSignal(experiment_panel.utility_action_finished, timeout=10000):
        start_task(qtbot, experiment_panel, UtilityTask(description="Working", run=run))

    suggestor = get_child(experiment_panel, Suggestor)
    (error_message,) = suggestor.findChildren(SuggestorMessage)
    assert "boom" in error_message.lbl.text()
    assert experiment_panel.run_button.isEnabled()


def test_that_a_confirmed_cancel_stops_the_action_without_a_result_message(
    qtbot, experiment_panel
):
    cancelled = threading.Event()

    def run() -> UtilityActionResult | None:
        return None if cancelled.wait(timeout=10) else UtilityActionResult("", "")

    cancel = Mock(side_effect=cancelled.set)
    start_task(
        qtbot,
        experiment_panel,
        UtilityTask(description="Working", run=run, cancel=cancel),
    )
    dialog = get_child(experiment_panel, UtilityActionDialog)
    assert dialog.cancel_button.isVisible()

    with (
        patch.object(QMessageBox, "information") as information,
        qtbot.waitSignal(experiment_panel.utility_action_finished, timeout=10000),
    ):
        answer_cancel_confirmation(qtbot, dialog, QMessageBox.StandardButton.Yes)

    cancel.assert_called_once()
    information.assert_not_called()
    assert experiment_panel.findChild(Suggestor) is None


def test_that_the_utility_action_dialog_ignores_escape_and_a_declined_cancel(qtbot):
    cancel = Mock()
    dialog = UtilityActionDialog("Title", "Working", cancel)
    qtbot.addWidget(dialog)
    dialog.show()

    dialog.reject()
    answer_cancel_confirmation(qtbot, dialog, QMessageBox.StandardButton.No)

    assert dialog.isVisible()
    assert dialog.cancel_button.isEnabled()
    cancel.assert_not_called()


def test_that_finishing_during_a_cancel_confirmation_deletes_both_dialogs(
    qtbot, experiment_panel
):
    release = threading.Event()

    def run() -> UtilityActionResult:
        release.wait(timeout=10)
        return UtilityActionResult(title="Done", message="All done")

    cancel = Mock()
    start_task(
        qtbot,
        experiment_panel,
        UtilityTask(description="Working", run=run, cancel=cancel),
    )
    dialog = get_child(experiment_panel, UtilityActionDialog)
    qtbot.mouseClick(dialog.cancel_button, Qt.MouseButton.LeftButton)
    assert get_child(dialog, QMessageBox).isVisible()

    with (
        patch.object(QMessageBox, "information"),
        qtbot.waitSignal(experiment_panel.utility_action_finished, timeout=10000),
    ):
        release.set()

    qtbot.waitUntil(lambda: experiment_panel.findChild(UtilityActionDialog) is None)
    assert experiment_panel.findChild(QMessageBox) is None
    cancel.assert_not_called()
