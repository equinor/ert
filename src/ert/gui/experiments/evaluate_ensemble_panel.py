import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import override

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtCore import pyqtSlot as Slot
from PyQt6.QtWidgets import QLabel, QWidget

from ert.config import ErrorInfo
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.ertwidgets import (
    ActiveRealizationsModel,
    EnsembleSelector,
    StringBox,
    Suggestor,
)
from ert.gui.experiments._panel_utils import create_runpath_label
from ert.gui.experiments.experiment_config_panel import ExperimentConfigPanel
from ert.mode_definitions import EVALUATE_ENSEMBLE_MODE
from ert.run_models.evaluate_ensemble import EvaluateEnsemble
from ert.storage import Ensemble, RealizationStorageState
from ert.validation import EnsembleRealizationsArgument

logger = logging.getLogger(__name__)


def create_leaf_node_ensemble_selector(notifier: ErtNotifier) -> EnsembleSelector:
    def show_only_no_children_filter(
        ensembles: Iterable[Ensemble],
    ) -> Iterable[Ensemble]:
        parents = [ens.parent for ens in notifier.storage.ensembles if ens.parent]
        return (ensemble for ensemble in ensembles if ensemble.id not in parents)

    # Filter out any ensembles which have children.
    # One use case is if a user wants to rerun because of failures
    # not related to parameterization. We can allow that, but only
    # if the ensemble has not been used in an update, as that would
    # invalidate the result.
    return EnsembleSelector(notifier, filters=[show_only_no_children_filter])


@dataclass
class Arguments:
    mode: str
    realizations: str
    ensemble_id: str


class EvaluateEnsemblePanel(ExperimentConfigPanel):
    def __init__(self, runpath: str, notifier: ErtNotifier) -> None:
        super().__init__(EvaluateEnsemble)
        self.setObjectName("Evaluate_parameters_panel")

        self._ensemble_selector = create_leaf_node_ensemble_selector(notifier)
        self.options_layout.addRow("Ensemble:", self._ensemble_selector)

        ensemble_size = 0
        if self._ensemble_selector.selected_ensemble:
            ensemble_size = self._ensemble_selector.selected_ensemble.ensemble_size

        self._experiment_name_label = QLabel()
        self._experiment_name_label.setObjectName("experiment_name")
        self._experiment_name_label.setTextFormat(Qt.TextFormat.PlainText)
        name_font = self._experiment_name_label.font()
        name_font.setBold(True)
        self._experiment_name_label.setFont(name_font)
        self._number_of_realizations_label = QLabel(f"<b>{ensemble_size}</b>")

        self._active_realizations_field = StringBox(
            ActiveRealizationsModel(ensemble_size, show_default=False),  # type: ignore
            continuous_update=True,
        )
        self._realizations_validator = EnsembleRealizationsArgument(
            lambda: self._ensemble_selector.selected_ensemble,
            required_realization_storage_states=[
                RealizationStorageState.PARAMETERS_LOADED
            ],
        )
        self._active_realizations_field.setValidator(self._realizations_validator)
        self._realizations_from_fs()
        self.add_common_settings(
            create_runpath_label(runpath),
            self._number_of_realizations_label,
            self._active_realizations_field,
            experiment_name=self._experiment_name_label,
        )

        self.build_layout()
        self._connect_signals()

    def _connect_signals(self) -> None:
        self._active_realizations_field.getValidationSupport().validationChanged.connect(
            self.experiment_configuration_changed
        )
        self._ensemble_selector.ensemble_populated.connect(self._realizations_from_fs)
        self._ensemble_selector.ensemble_populated.connect(
            self.experiment_configuration_changed
        )
        self._ensemble_selector.currentIndexChanged.connect(self._realizations_from_fs)
        self._ensemble_selector.currentIndexChanged.connect(
            self.experiment_configuration_changed
        )

    @override
    def get_selected_ensemble(self) -> Ensemble | None:
        return self._ensemble_selector.selected_ensemble

    @override
    def isConfigurationValid(self) -> bool:
        return (
            self._active_realizations_field.isValid()
            and self._ensemble_selector.currentIndex() != -1
        )

    @override
    def get_experiment_arguments(self) -> Arguments:
        assert self._ensemble_selector.selected_ensemble is not None
        return Arguments(
            mode=EVALUATE_ENSEMBLE_MODE,
            ensemble_id=str(self._ensemble_selector.selected_ensemble.id),
            realizations=self._active_realizations_field.text(),
        )

    def _realizations_from_fs(self) -> None:
        ensemble = self._ensemble_selector.selected_ensemble
        self._active_realizations_field.setEnabled(ensemble is not None)
        self._experiment_name_label.setText(
            ensemble.experiment.name if ensemble else ""
        )
        if ensemble:
            try:
                parameters = ensemble.get_realization_mask_with_parameters()
                missing_responses = ~ensemble.get_realization_mask_with_responses()
                failures = ~ensemble.get_realization_mask_without_failure()
            except OSError as err:
                logger.error(str(err))
                suggestor = Suggestor(
                    errors=[ErrorInfo(str(err))],
                    widget_info='<p style="font-size: 28px;">Error reading storage</p>',
                    parent=self,
                )
                suggestor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                suggestor.show()
                return
            mask = np.logical_and(
                parameters, np.logical_or(missing_responses, failures)
            )
            if not any(mask):
                mask = parameters
            self._active_realizations_field.model.setValueFromMask(mask)  # type: ignore
            self._number_of_realizations_label.setText(
                f"<b>{ensemble.ensemble_size}</b>"
            )

    @override
    @Slot(QWidget)
    def experimentTypeChanged(self, w: QWidget) -> None:
        if isinstance(w, EvaluateEnsemblePanel):
            self._realizations_from_fs()
