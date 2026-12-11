from unittest.mock import MagicMock, Mock, patch

import pytest

from ert.gui.ertnotifier import ErtNotifier
from ert.gui.experiments.run_workflow_panel import RunWorkflowPanel
from ert.workflow_runner import WorkflowJobStatus

MODULE = "ert.gui.experiments.run_workflow_panel"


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


def make_job_result(name, error, status):
    job_result = Mock(error=error, status=status)
    job_result.name = name
    return job_result


def make_runner(*, succeeded=True, failed_jobs=()):
    runner = Mock()
    runner.isCancelled.return_value = False
    runner.workflowResult.return_value = succeeded
    runner.workflow_job_results.return_value = [
        make_job_result(name, error, WorkflowJobStatus.FAILED)
        for name, error in failed_jobs
    ] + [make_job_result("OK_JOB", None, WorkflowJobStatus.SUCCESS)]
    return runner


def run_task(qtbot, notifier, runner):
    panel = make_panel(qtbot, notifier, ["workflow"])
    with (
        patch(f"{MODULE}.WorkflowRunner", return_value=runner),
        patch(f"{MODULE}.Runpaths"),
    ):
        task = panel.create_task()
    return task.run()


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

    runner = make_runner()
    with (
        patch(f"{MODULE}.WorkflowRunner", return_value=runner) as runner_class,
        patch(f"{MODULE}.Runpaths"),
    ):
        task = panel.create_task()
    assert (
        runner_class.call_args.kwargs["workflow"]
        is panel.config.workflows["b_workflow"]
    )
    assert task.cancel is runner.cancel
    runner.run.assert_not_called()

    result = task.run()

    runner.run.assert_called_once()
    assert result is not None
    assert result.message == "The workflow 'b_workflow' completed successfully!"
    assert not result.errors
    assert not result.warnings


def test_that_failed_jobs_of_a_completed_workflow_are_warnings(qtbot, notifier):
    result = run_task(qtbot, notifier, make_runner(failed_jobs=[("JOB", "boom")]))
    assert result is not None
    assert result.warnings == ["JOB: boom"]
    assert not result.errors


@pytest.mark.parametrize(
    ("failed_jobs", "expected_errors"),
    [
        ([("JOB", "boom")], ["JOB: boom"]),
        ([], ["The workflow 'workflow' failed"]),
    ],
)
def test_that_a_failed_workflow_gives_errors(
    qtbot, notifier, failed_jobs, expected_errors
):
    result = run_task(
        qtbot, notifier, make_runner(succeeded=False, failed_jobs=failed_jobs)
    )
    assert result is not None
    assert result.title == "Workflow failed"
    assert result.errors == expected_errors


def test_that_a_cancelled_workflow_gives_no_result(qtbot, notifier):
    runner = make_runner()
    runner.isCancelled.return_value = True

    assert run_task(qtbot, notifier, runner) is None
    runner.wait.assert_called_once()
