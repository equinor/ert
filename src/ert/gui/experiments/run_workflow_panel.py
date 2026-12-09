from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, override

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtGui import QMovie
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QWidget,
)

from _ert.threading import ErtThread
from ert.gui.ertwidgets import EnsembleSelector
from ert.runpaths import Runpaths
from ert.workflow_runner import WorkflowJobStatus, WorkflowRunner

from .experiment_config_panel import UtilityAction, UtilityActionPanel
from .workflow_dialog import WorkflowDialog

logger = logging.getLogger(__name__)
if TYPE_CHECKING:
    from ert.config import ErtConfig
    from ert.gui.ertnotifier import ErtNotifier
    from ert.storage import Ensemble


class RunWorkflow(UtilityAction):
    @classmethod
    @override
    def name(cls) -> str:
        return "Run workflow"

    @classmethod
    @override
    def description(cls) -> str:
        return "Run a loaded workflow on an ensemble"


class RunWorkflowPanel(UtilityActionPanel):
    workflowSucceeded = Signal(list)
    workflowFailed = Signal()
    workflowKilled = Signal()

    def __init__(self, config: ErtConfig, notifier: ErtNotifier) -> None:
        super().__init__(RunWorkflow)
        self.config = config
        self.notifier = notifier
        self.setObjectName("Run_workflow_panel")

        self._workflow_combo = QComboBox()
        self._workflow_combo.setObjectName("workflow_combo")
        workflow_names = sorted(config.workflows.keys(), key=str.lower)
        self._workflow_combo.addItems(workflow_names)
        self.options_layout.addRow("Workflow:", self._workflow_combo)

        self.source_ensemble_selector = EnsembleSelector(notifier)
        self.options_layout.addRow("Ensemble:", self.source_ensemble_selector)
        self.build_layout(accordions=False)
        self.source_ensemble_selector.ensemble_populated.connect(
            self.experiment_configuration_changed
        )
        self.source_ensemble_selector.ensemble_selected.connect(
            self.experiment_configuration_changed
        )

        self._running_workflow_dialog: WorkflowDialog | None = None

        self.workflowSucceeded.connect(self.workflowFinished)
        self.workflowFailed.connect(self.workflowFinishedWithFail)
        self.workflowKilled.connect(self.workflowStoppedByUser)

        self._workflow_runner: WorkflowRunner | None = None

    def createSpinWidget(self) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout()

        size = 64
        spin_movie = QMovie("img:loading.gif")
        spin_movie.setSpeed(60)
        spin_movie.setScaledSize(QSize(size, size))
        spin_movie.start()

        processing_animation = QLabel()
        processing_animation.setMaximumSize(QSize(size, size))
        processing_animation.setMinimumSize(QSize(size, size))
        processing_animation.setMovie(spin_movie)
        layout.addWidget(processing_animation)

        processing_label = QLabel(
            f"Processing workflow '{self.getCurrentWorkflowName()}'"
        )
        layout.addWidget(processing_label, Qt.AlignmentFlag.AlignBottom)

        widget.setLayout(layout)

        return widget

    def cancelWorkflow(self) -> None:
        if self._workflow_runner is not None and self._workflow_runner.isRunning():
            cancel = QMessageBox.question(
                self,
                "Confirm cancel",
                "Are you sure you want to cancel the running workflow?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )

            if cancel == QMessageBox.StandardButton.Yes:
                self._workflow_runner.cancel()
                if self._running_workflow_dialog is not None:
                    self._running_workflow_dialog.disableCloseButton()

    def getCurrentWorkflowName(self) -> str:
        index = self._workflow_combo.currentIndex()
        return sorted(self.config.workflows.keys(), key=str.lower)[index]

    @override
    def get_selected_ensemble(self) -> Ensemble | None:
        return self.source_ensemble_selector.selected_ensemble

    @override
    def isConfigurationValid(self) -> bool:
        return self._workflow_combo.count() > 0

    @override
    def run_action(self) -> None:
        logger.info("Gui utility: Run workflow was used")
        dialog = WorkflowDialog("Running workflow", self.createSpinWidget(), self)
        dialog.closeButtonPressed.connect(self.cancelWorkflow)
        self._running_workflow_dialog = dialog

        workflow_thread = ErtThread(
            name="ert_gui_workflow_thread",
            target=self.runWorkflow,
            daemon=True,
            should_raise=False,
        )

        workflow = self.config.workflows[self.getCurrentWorkflowName()]
        ensemble = self.source_ensemble_selector.selected_ensemble

        self._workflow_runner = WorkflowRunner(
            workflow=workflow,
            fixtures={
                "ensemble": ensemble,
                "storage": self.notifier.storage,
                "random_seed": self.config.random_seed,
                "reports_dir": str(
                    self.config.analysis_config.log_path
                    / (ensemble.experiment.name if ensemble is not None else "")
                ),
                "observation_settings": self.config.analysis_config.observation_settings,  # ruff: ignore[line-too-long]
                "es_settings": self.config.analysis_config.es_settings,
                "run_paths": Runpaths.from_config(self.config),
            },
        )
        self._workflow_runner.run()

        workflow_thread.start()

        dialog.show()

    def runWorkflow(self) -> None:
        assert self._workflow_runner is not None
        while self._workflow_runner.isRunning():
            time.sleep(2)

        cancelled = self._workflow_runner.isCancelled()

        if cancelled:
            self.workflowKilled.emit()
        else:
            success = self._workflow_runner.workflowResult()

            if success:
                self.workflowSucceeded.emit(self._failed_job_errors())
            else:
                self.workflowFailed.emit()

    def _failed_job_errors(self) -> list[str]:
        assert self._workflow_runner is not None
        return [
            f"{result.name}: {result.error}"
            for result in self._workflow_runner.workflow_job_results()
            if result.status is WorkflowJobStatus.FAILED
        ]

    def workflowFinished(self, failed_job_errors: Iterable[str]) -> None:
        workflow_name = self.getCurrentWorkflowName()
        jobs_msg = "successfully!"
        if failed_job_errors:
            jobs_msg = "\nThe following jobs failed:\n" + "\n".join(failed_job_errors)

        QMessageBox.information(
            self,
            "Workflow completed!",
            f"The workflow '{workflow_name}' completed {jobs_msg}",
        )
        if self._running_workflow_dialog is not None:
            self._running_workflow_dialog.accept()
            self._running_workflow_dialog = None
        self.notifier.emitErtChange()

    def workflowFinishedWithFail(self) -> None:
        workflow_name = self.getCurrentWorkflowName()
        QMessageBox.critical(
            self,
            "Workflow failed",
            f"The workflow '{workflow_name}' was stopped. "
            "The following jobs failed:\n" + "\n".join(self._failed_job_errors()),
        )
        if self._running_workflow_dialog is not None:
            self._running_workflow_dialog.reject()
            self._running_workflow_dialog = None
        self.notifier.emitErtChange()

    def workflowStoppedByUser(self) -> None:
        if self._running_workflow_dialog is not None:
            self._running_workflow_dialog.reject()
            self._running_workflow_dialog = None
        self.notifier.emitErtChange()
