import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import cast, override

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtCore import pyqtSlot as Slot
from PyQt6.QtWidgets import QComboBox, QLabel, QWidget

from ert.config import AnalysisConfig, ErrorInfo, ParameterConfig
from ert.config.parameter_config import has_updatable_parameters
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.ertwidgets import (
    ActiveRealizationsModel,
    AnalysisModuleEdit,
    EnsembleSelector,
    StringBox,
    Suggestor,
    TextModel,
)
from ert.gui.ertwidgets.models.parameter_configuration_state_model import (
    ParameterConfigurationStateModel,
)
from ert.gui.experiments._panel_utils import (
    count_active_realizations,
    create_runpath_label,
    create_target_ensemble_format_field,
)
from ert.gui.experiments.experiment_config_panel import ExperimentConfigPanel
from ert.mode_definitions import MANUAL_ENIF_UPDATE_MODE, MANUAL_UPDATE_MODE
from ert.run_models.manual_update import ManualUpdate
from ert.storage import Ensemble, RealizationStorageState
from ert.validation import EnsembleRealizationsArgument

from ._update_strategy_summary_widget import UpdateStrategySummaryWidget

logger = logging.getLogger(__name__)


@dataclass
class Arguments:
    mode: str
    realizations: str
    ensemble_id: str
    target_ensemble: str
    ensemble_size: int
    experiment_name: str
    parameter_configuration: list[ParameterConfig]


class ManualUpdatePanel(ExperimentConfigPanel):
    def __init__(
        self,
        runpath: str,
        notifier: ErtNotifier,
        analysis_config: AnalysisConfig,
        parameter_configuration: list[ParameterConfig],
    ) -> None:
        super().__init__(ManualUpdate)
        self.setObjectName("Manual_update_panel")

        layout = self.options_layout

        self._experiment_name_field = StringBox(
            TextModel(""),
            placeholder_text="Manual update"
            if notifier.current_ensemble is None
            else f"Manual update of {notifier.current_ensemble.name}",
        )
        self._experiment_name_field.setMinimumWidth(250)

        self._update_method_dropdown = QComboBox()
        self._update_method_dropdown.addItems(
            ["ES Update", "EnIF Update (Experimental)"]
        )
        self._update_method_dropdown.setObjectName("manual_update_method_dropdown")

        layout.addRow("Update method:", self._update_method_dropdown)

        def show_only_with_response_data_filter(
            ensembles: Iterable[Ensemble],
        ) -> Iterable[Ensemble]:
            return (ensemble for ensemble in ensembles if ensemble.has_data())

        filters: list[Callable[[Iterable[Ensemble]], Iterable[Ensemble]]] = [
            show_only_with_response_data_filter
        ]
        self._ensemble_selector = EnsembleSelector(notifier, filters=filters)
        layout.addRow("Ensemble:", self._ensemble_selector)

        (
            self._ensemble_format_model,
            self._ensemble_format_field,
        ) = create_target_ensemble_format_field(analysis_config, notifier)
        layout.addRow("Ensemble format:", self._ensemble_format_field)

        self._param_state = ParameterConfigurationStateModel(
            parameter_configuration, self
        )
        self._analysis_module_edit = AnalysisModuleEdit(
            es_settings=analysis_config.es_settings,
            ensemble_size=0,
        )
        self._analysis_module_edit.setObjectName("ensemble_smoother_edit")
        self._analysis_module_edit.setEnabled(False)
        self.update_settings_layout.addRow(self._analysis_module_edit)

        self._update_strategy_label = QLabel("Parameter Localizations")
        self._update_strategy_label.setObjectName("update_strategy_label")
        self._update_strategy_summary_widget = UpdateStrategySummaryWidget(
            self._param_state, self, editable=False
        )
        self._update_strategy_label.setToolTip(
            self._update_strategy_summary_widget.toolTip()
        )
        self.update_settings_layout.addRow(self._update_strategy_label)
        self.update_settings_layout.addRow(self._update_strategy_summary_widget)

        self._number_of_realizations_label = QLabel()
        self._active_realizations_model = ActiveRealizationsModel(0, show_default=False)
        self._active_realizations_field = StringBox(
            self._active_realizations_model,  # type: ignore
            continuous_update=True,
        )
        self._active_realizations_field.setObjectName("active_realizations_box")
        self._realizations_from_fs()
        self.add_common_settings(
            create_runpath_label(runpath),
            self._number_of_realizations_label,
            self._active_realizations_field,
            experiment_name=self._experiment_name_field,
        )

        self.build_layout()
        self._connect_signals()

    def _connect_signals(self) -> None:
        self._active_realizations_field.getValidationSupport().validationChanged.connect(
            self.experiment_configuration_changed
        )
        self._ensemble_selector.ensemble_selected.connect(
            lambda ensemble: self._experiment_name_field.setPlaceholderText(
                f"Manual update of {ensemble.name}"
                if ensemble is not None
                else "Manual update"
            )
        )
        self._ensemble_selector.ensemble_populated.connect(self._realizations_from_fs)
        self._ensemble_selector.ensemble_populated.connect(
            self.experiment_configuration_changed
        )
        self._ensemble_selector.ensemble_populated.connect(
            self._parameter_configuration_changed
        )
        self._update_method_dropdown.currentTextChanged.connect(
            self._on_update_method_changed
        )
        self._ensemble_selector.currentIndexChanged.connect(self._realizations_from_fs)
        self._ensemble_selector.currentIndexChanged.connect(
            self.experiment_configuration_changed
        )
        self._ensemble_selector.currentIndexChanged.connect(
            self._parameter_configuration_changed
        )
        self._active_realizations_field.textChanged.connect(
            self._update_default_threshold
        )
        self._analysis_module_edit.validity_changed.connect(
            self.experiment_configuration_changed
        )
        self._update_method_dropdown.currentTextChanged.connect(
            self.experiment_configuration_changed
        )
        self._parameter_configuration_changed()

    def _update_default_threshold(self) -> None:
        ensemble = self._ensemble_selector.selected_ensemble
        if ensemble is None:
            return
        count = count_active_realizations(
            self._active_realizations_field, [True] * ensemble.ensemble_size
        )
        if count is not None:
            self._analysis_module_edit.set_ensemble_size(count)

    @property
    def selected_update_method(self) -> str:
        return self._update_method_dropdown.currentText()

    def _parameter_configuration_changed(self) -> None:
        if self._ensemble_selector.selected_ensemble is not None:
            self._param_state.select_prior(
                self._ensemble_selector.selected_ensemble.experiment.parameter_configuration.values()
            )
        else:
            self._param_state.deselect_prior()

    @Slot(str)
    def _on_update_method_changed(self, new_method: str) -> None:
        show_update_settings = new_method == "ES Update"
        assert self.update_settings_card is not None
        self.update_settings_card.setVisible(show_update_settings)
        self._analysis_module_edit.setVisible(show_update_settings)
        self._update_strategy_label.setVisible(show_update_settings)
        self._update_strategy_summary_widget.setVisible(show_update_settings)

    @override
    def get_selected_ensemble(self) -> Ensemble | None:
        return self._ensemble_selector.selected_ensemble

    def _selected_ensemble_is_updatable(self) -> bool:
        ensemble = self._ensemble_selector.selected_ensemble
        if ensemble is None:
            return False
        experiment = ensemble.experiment
        return has_updatable_parameters(
            experiment.parameter_configuration.values()
        ) and bool(experiment.observation_keys)

    @override
    def isConfigurationValid(self) -> bool:
        return (
            self._active_realizations_field.isValid()
            and self._selected_ensemble_is_updatable()
            and (
                self.selected_update_method != "ES Update"
                or self._analysis_module_edit.isValid()
            )
        )

    @override
    def get_experiment_arguments(self) -> Arguments:
        return Arguments(
            mode=MANUAL_UPDATE_MODE
            if self.selected_update_method == "ES Update"
            else MANUAL_ENIF_UPDATE_MODE,
            ensemble_id=str(
                cast(Ensemble, self._ensemble_selector.selected_ensemble).id
            ),
            realizations=self._active_realizations_field.text(),
            target_ensemble=self._ensemble_format_model.getValue(),  # type: ignore
            ensemble_size=self._ensemble_size,
            experiment_name=self._experiment_name_field.get_text,
            parameter_configuration=self._param_state.parameters,
        )

    def _realizations_from_fs(self) -> None:
        ensemble = self._ensemble_selector.selected_ensemble
        self._active_realizations_field.setEnabled(ensemble is not None)
        if ensemble:
            try:  # ruff: ignore[too-many-statements-in-try-clause]
                parameters = ensemble.get_realization_mask_with_parameters()
                responses = ensemble.get_realization_mask_with_responses()
                mask = np.logical_and(parameters, responses)
                self._ensemble_size = ensemble.ensemble_size
                self._active_realizations_field.setValidator(
                    EnsembleRealizationsArgument(
                        lambda: ensemble,
                        required_realization_storage_states=[
                            RealizationStorageState.PARAMETERS_LOADED,
                            RealizationStorageState.RESPONSES_LOADED,
                        ],
                    )
                )
                self._active_realizations_model.ensemble_size = ensemble.ensemble_size
                self._active_realizations_model.setValueFromMask(mask)
                self._number_of_realizations_label.setText(
                    f"<b>{ensemble.ensemble_size}</b>"
                )
                # only use active realizations for setting threshold
                active_realizations_size = sum(
                    self._active_realizations_model.getActiveRealizationsMask()
                )
                self._analysis_module_edit.set_ensemble_size(active_realizations_size)

                self._analysis_module_edit.setEnabled(bool(active_realizations_size))
            except OSError as err:
                logger.error(str(err))
                suggestor = Suggestor(
                    errors=[ErrorInfo(str(err))],
                    widget_info='<p style="font-size: 28px;">Error reading storage</p>',
                    parent=self,
                )
                suggestor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                suggestor.show()

    @override
    @Slot(QWidget)
    def experimentTypeChanged(self, w: QWidget) -> None:
        if isinstance(w, ManualUpdatePanel):
            self._realizations_from_fs()

            self._experiment_name_field.setPlaceholderText(
                f"Manual update of {self._ensemble_selector.selected_ensemble.name}"
                if self._ensemble_selector.selected_ensemble is not None
                else "Manual update"
            )
