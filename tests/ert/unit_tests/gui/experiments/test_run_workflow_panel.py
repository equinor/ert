from unittest.mock import MagicMock, Mock, patch

import pytest
from PyQt6.QtWidgets import QMessageBox

from ert.gui.ertnotifier import ErtNotifier
from ert.gui.experiments.run_workflow_panel import RunWorkflowPanel


@pytest.fixture
def notifier(tmp_path):
    notifier = ErtNotifier()
    notifier.set_storage(str(tmp_path / "storage"))
    return notifier


def make_panel(qtbot, notifier, workflow_names) -> RunWorkflowPanel:
    config = MagicMock()
    config.workflows = {name: Mock(name=name) for name in workflow_names}
    panel = RunWorkflowPanel(config, notifier)
    qtbot.addWidget(panel)
    return panel


def test_that_run_workflow_is_invalid_when_no_workflows_are_loaded(qtbot, notifier):
    assert not make_panel(qtbot, notifier, []).isConfigurationValid()


def test_that_the_summary_is_updated_with_the_selected_ensemble(qtbot, notifier):
    with notifier.write_storage() as storage:
        experiment = storage.create_experiment(name="my_experiment")
        for name in ("first", "second"):
            experiment.create_ensemble(ensemble_size=1, name=name)
    panel = make_panel(qtbot, notifier, ["workflow"])
    selector = panel.source_ensemble_selector

    with qtbot.waitSignal(panel.experiment_configuration_changed, timeout=1000):
        selector.setCurrentIndex(1)
    selected = panel.get_selected_ensemble()
    assert selected is not None
    assert str(selected.id) == selector.itemData(1)

    with qtbot.waitSignal(panel.experiment_configuration_changed, timeout=1000):
        notifier.emitErtChange()


def test_that_run_workflow_lists_workflows_in_case_insensitive_alphabetical_order(
    qtbot, notifier
):
    panel = make_panel(qtbot, notifier, ["b_workflow", "A_workflow", "c_workflow"])
    combo = panel._workflow_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "A_workflow",
        "b_workflow",
        "c_workflow",
    ]
    assert panel.isConfigurationValid()
    combo.setCurrentIndex(1)

    module = "ert.gui.experiments.run_workflow_panel"
    with (
        patch(f"{module}.WorkflowRunner") as runner,
        patch(f"{module}.ErtThread") as thread,
        patch(f"{module}.Runpaths"),
    ):
        panel.run_action()

    assert runner.call_args.kwargs["workflow"] is panel.config.workflows["b_workflow"]
    runner.return_value.run.assert_called_once()
    thread.return_value.start.assert_called_once()
    assert panel._running_workflow_dialog is not None
    assert panel._running_workflow_dialog.isVisible()


@pytest.mark.parametrize(
    "finish",
    [
        lambda panel: panel.workflowFinished([]),
        lambda panel: panel.workflowFinishedWithFail(),
        lambda panel: panel.workflowStoppedByUser(),
    ],
    ids=["succeeded", "failed", "killed"],
)
def test_that_the_workflow_dialog_closes_and_storage_is_refreshed_when_workflow_ends(
    qtbot, notifier, finish
):
    panel = make_panel(qtbot, notifier, ["workflow"])
    panel._workflow_runner = Mock(workflow_job_results=Mock(return_value=[]))
    dialog = Mock()
    panel._running_workflow_dialog = dialog
    ert_changed = Mock()
    notifier.ertChanged.connect(ert_changed)

    with (
        patch.object(QMessageBox, "information"),
        patch.object(QMessageBox, "critical"),
    ):
        finish(panel)

    assert dialog.accept.called or dialog.reject.called
    assert panel._running_workflow_dialog is None
    ert_changed.assert_called_once()
