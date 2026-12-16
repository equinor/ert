from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QObject
from PyQt6.QtCore import pyqtSignal as Signal

from _ert.threading import ErtThread
from ert.config import ErtConfig, WorkflowFixtures
from ert.plugins import CancelPluginException
from ert.runpaths import Runpaths
from ert.workflow_runner import WorkflowJobRunner

from .process_job_dialog import ProcessJobDialog

if TYPE_CHECKING:
    from ert.storage import LocalStorage

    from .plugin import Plugin


class PluginRunner(QObject):
    present_information = Signal(str, str, str)
    present_error = Signal(str, str, str)
    dispose = Signal()

    def __init__(
        self, plugin: Plugin, ert_config: ErtConfig, storage: LocalStorage
    ) -> None:
        super().__init__()

        self.ert_config = ert_config
        self.storage = storage
        self.__plugin = plugin
        self.__plugin_finished_callback: Callable[[], None] = lambda: None

        self.__result = None
        self._runner = WorkflowJobRunner(plugin.getWorkflowJob())
        self.poll_thread: ErtThread | None = None

    def run(self) -> None:
        ert_config = self.ert_config
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            plugin = self.__plugin
            runpaths = Runpaths.from_config(ert_config)
            arguments = plugin.getArguments(
                fixtures={
                    "storage": self.storage,
                    "random_seed": ert_config.random_seed,
                    "reports_dir": str(
                        self.ert_config.analysis_config.log_path / "reports"
                    ),
                    "observation_settings": ert_config.analysis_config.observation_settings,  # ruff: ignore[line-too-long]
                    "es_settings": ert_config.analysis_config.es_settings,
                    "run_paths": runpaths,
                }
            )
            dialog = ProcessJobDialog(plugin.getName(), plugin.getParentWindow())
            dialog.setObjectName("process_job_dialog")

            self.present_information.connect(dialog.present_information)
            self.present_error.connect(dialog.present_error)
            self.dispose.connect(dialog.dispose)
            dialog.cancelConfirmed.connect(self.cancel)
            fixtures = {"storage": self.storage, "run_paths": runpaths}
            workflow_job_thread = ErtThread(
                name="ert_gui_workflow_job_thread",
                target=self.__runWorkflowJob,
                args=(arguments, fixtures),
                daemon=True,
                should_raise=False,
            )
            workflow_job_thread.start()

            self.poll_thread = ErtThread(
                name="ert_gui_workflow_job_poll_thread",
                target=self.__pollRunner,
                daemon=True,
                should_raise=False,
            )
            self.poll_thread.start()

            dialog.show()
        except CancelPluginException:
            print("Plugin cancelled before execution!")

    def __runWorkflowJob(
        self, arguments: list[Any] | None, fixtures: WorkflowFixtures
    ) -> None:
        self.__result = self._runner.run(arguments, fixtures=fixtures)

    def __pollRunner(self) -> None:
        self.wait()

        details = ""
        if self.__result is not None:
            details = str(self.__result)

        if self._runner.hasFailed():
            self.present_error.emit(
                "Job failed!",
                f"The job '{self.__plugin.getName()}' has failed while running!",
                self._runner.error() or "",
            )
            self.dispose.emit()
        elif self._runner.isCancelled():
            self.present_information.emit(
                "Job cancelled!",
                f"The job '{self.__plugin.getName()}' was cancelled successfully!",
                details,
            )
            self.dispose.emit()
        else:
            self.present_information.emit(
                "Job completed!",
                f"The job '{self.__plugin.getName()}' was completed successfully!",
                details,
            )
            self.dispose.emit()

        self.__plugin_finished_callback()

    def isRunning(self) -> bool:
        return self._runner.isRunning()

    def isCancelled(self) -> bool:
        return self._runner.isCancelled()

    def cancel(self) -> None:
        if self.isRunning():
            self._runner.cancel()

    def wait(self) -> None:
        while self.isRunning():
            time.sleep(1)

    def setPluginFinishedCallback(self, callback: Callable[[], None]) -> None:
        self.__plugin_finished_callback = callback
