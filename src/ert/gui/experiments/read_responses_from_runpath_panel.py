from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, override

from PyQt6.QtCore import pyqtSlot as Slot
from PyQt6.QtWidgets import QLabel, QWidget

from ert.gui.ertwidgets import EnsembleSelector, StringBox, TextModel
from ert.run_models.run_model import captured_logs
from ert.storage import open_storage
from ert.storage.local_ensemble import load_parameters_and_responses_from_runpath
from ert.validation import RangeStringArgument, StringDefinition
from ert.validation.active_range import ActiveRange

from ._panel_utils import create_number_of_realizations_container
from .utility_action import (
    UtilityAction,
    UtilityActionPanel,
    UtilityActionResult,
    UtilityTask,
)

if TYPE_CHECKING:
    from ert.config import ErtConfig
    from ert.gui.ertnotifier import ErtNotifier
    from ert.storage import Ensemble

logger = logging.getLogger(__name__)


class ReadResponsesFromRunpath(UtilityAction):
    @classmethod
    @override
    def name(cls) -> str:
        return "Read responses from runpath"

    @classmethod
    @override
    def description(cls) -> str:
        return "Load parameters and responses from runpath → existing ensemble"


class ReadResponsesFromRunpathPanel(UtilityActionPanel):
    def __init__(self, config: ErtConfig, notifier: ErtNotifier) -> None:
        super().__init__(ReadResponsesFromRunpath)
        self._config = config
        self._notifier = notifier
        self.setObjectName("Read_responses_from_runpath_panel")

        self._resolved_runpath = str(
            Path(config.runpath_config.runpath_format_string).resolve()
        )

        self._ensemble_selector = EnsembleSelector(notifier)
        self._ensemble_selector.setObjectName("read_responses_ensemble_selector")
        self.options_layout.addRow("Load into ensemble:", self._ensemble_selector)

        self._experiment_name_label = QLabel()
        self._experiment_name_label.setObjectName("read_responses_experiment_name")

        self._runpath_field = StringBox(TextModel(self._current_runpath()))
        self._runpath_field.setValidator(StringDefinition(required=["<IENS>"]))
        self._runpath_field.validateString()
        self._runpath_field.setObjectName("read_responses_runpath")

        self._num_realizations = 0
        number_of_realizations_container, self._number_of_realizations_label = (
            create_number_of_realizations_container(0)
        )
        self._active_realizations_field = StringBox(TextModel(""))
        self.add_common_settings(
            self._runpath_field,
            number_of_realizations_container,
            self._active_realizations_field,
            experiment_name=self._experiment_name_label,
        )
        self.build_layout()

        for field in (self._active_realizations_field, self._runpath_field):
            field.getValidationSupport().validationChanged.connect(
                self.experiment_configuration_changed
            )
        self._ensemble_selector.ensemble_populated.connect(self._ensemble_changed)
        self._ensemble_selector.ensemble_selected.connect(self._ensemble_changed)
        self._ensemble_changed()

    @override
    @Slot(QWidget)
    def experimentTypeChanged(self, w: QWidget) -> None:
        if isinstance(w, ReadResponsesFromRunpathPanel):
            self._ensemble_changed()

    def _ensemble_changed(self) -> None:
        ensemble = self._ensemble_selector.selected_ensemble
        self._experiment_name_label.setText(
            ensemble.experiment.name if ensemble else ""
        )
        self._runpath_field.setText(self._current_runpath())
        size = ensemble.ensemble_size if ensemble else 0
        field = self._active_realizations_field
        field.setEnabled(ensemble is not None)
        if size != self._num_realizations:
            self._num_realizations = size
            self._number_of_realizations_label.setText(f"<b>{size}</b>")
            field.setValidator(RangeStringArgument(size))
            field.model.default_value = f"0-{size - 1}" if size else ""
            field.model.setValue(None)
            field.validateString()
        self.experiment_configuration_changed.emit()

    def _current_runpath(self) -> str:
        runpath = self._resolved_runpath
        if ensemble := self._ensemble_selector.selected_ensemble:
            runpath = runpath.replace("<ERTCASE>", ensemble.name)
            runpath = runpath.replace("<ERT-CASE>", ensemble.name)
        return runpath.replace("<ITER>", "0")

    @override
    def get_selected_ensemble(self) -> Ensemble | None:
        return self._ensemble_selector.selected_ensemble

    @override
    def isConfigurationValid(self) -> bool:
        return (
            self._ensemble_selector.selected_ensemble is not None
            and self._active_realizations_field.isValid()
            and self._runpath_field.isValid()
        )

    @override
    def create_task(self) -> UtilityTask:
        logger.info("GUI utility: Read responses from runpath was used")
        ensemble = self._ensemble_selector.selected_ensemble
        assert ensemble is not None
        ensemble_id = ensemble.id
        storage_path = self._notifier.storage.path
        runpath = self._runpath_field.get_text
        active_realizations = [
            iens
            for iens, active in enumerate(
                ActiveRange(
                    rangestring=self._active_realizations_field.get_text,
                    length=ensemble.ensemble_size,
                ).mask
            )
            if active
        ]

        def read_responses() -> UtilityActionResult:
            messages: list[str] = []
            with (
                captured_logs(messages),
                open_storage(storage_path, mode="w") as storage,
            ):
                loaded = load_parameters_and_responses_from_runpath(
                    runpath_format=runpath,
                    ensemble=storage.get_ensemble(ensemble_id),
                    active_realizations=active_realizations,
                )

            if loaded == len(active_realizations):
                return UtilityActionResult(
                    title="Success", message="Successfully loaded all realizations"
                )
            txt = (
                f"Loaded {loaded} of {len(active_realizations)} realization(s)\n"
                + "\n".join(messages)
            )
            return UtilityActionResult(
                title="Reading responses failed!",
                message="These errors were detected:",
                warnings=[txt],
            )

        return UtilityTask(
            description=f"Reading responses from {runpath}", run=read_responses
        )
