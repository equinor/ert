from __future__ import annotations

import logging
from typing import TYPE_CHECKING, override

from PyQt6.QtWidgets import QComboBox

from ert.gui.ertwidgets import EnsembleSelector
from ert.runpaths import Runpaths
from ert.workflow_runner import WorkflowJobStatus, WorkflowRunner

from .experiment_config_panel import (
    UtilityAction,
    UtilityActionPanel,
    UtilityActionResult,
    UtilityTask,
)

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
    def create_task(self) -> UtilityTask:
        logger.info("Gui utility: Run workflow was used")
        workflow_name = self.getCurrentWorkflowName()
        ensemble = self.source_ensemble_selector.selected_ensemble
        runner = WorkflowRunner(
            workflow=self.config.workflows[workflow_name],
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

        def run_workflow() -> UtilityActionResult | None:
            runner.run()
            runner.wait()
            if runner.isCancelled():
                return None

            failed_job_errors = [
                f"{result.name}: {result.error}"
                for result in runner.workflow_job_results()
                if result.status is WorkflowJobStatus.FAILED
            ]
            if not runner.workflowResult():
                return UtilityActionResult(
                    title="Workflow failed",
                    message=f"The workflow '{workflow_name}' was stopped.",
                    errors=failed_job_errors
                    or [f"The workflow '{workflow_name}' failed"],
                )
            if failed_job_errors:
                return UtilityActionResult(
                    title="Workflow completed!",
                    message=(
                        f"The workflow '{workflow_name}' completed, "
                        "but some jobs failed"
                    ),
                    warnings=failed_job_errors,
                )
            return UtilityActionResult(
                title="Workflow completed!",
                message=f"The workflow '{workflow_name}' completed successfully!",
            )

        return UtilityTask(
            description=f"Processing workflow '{workflow_name}'",
            run=run_workflow,
            cancel=runner.cancel,
        )
