from __future__ import annotations

import logging
from typing import TYPE_CHECKING, override

from PyQt6.QtCore import pyqtSlot as Slot
from PyQt6.QtWidgets import QMessageBox, QWidget

from ert.config import ErrorInfo
from ert.gui.ertwidgets import (
    StringBox,
    Suggestor,
    TextModel,
    wait_cursor,
)
from ert.sample_prior import sample_prior
from ert.storage.local_experiment import ExperimentConfig, ExperimentType
from ert.validation import ProperNameArgument
from ert.validation.active_range import ActiveRange

from ._panel_utils import (
    add_parameter_configuration_rows,
    create_active_realizations_field,
    create_experiment_name_field,
    create_number_of_realizations_container,
    create_runpath_label,
)
from .experiment_config_panel import UtilityAction, UtilityActionPanel

if TYPE_CHECKING:
    from ert.config import ErtConfig
    from ert.gui.ertnotifier import ErtNotifier

logger = logging.getLogger(__name__)

_EXPERIMENT_NAME = "sample_parameters"


def _manually_sampled_experiment_config(config: ErtConfig) -> ExperimentConfig:
    return {
        "parameter_configuration": [
            c.model_dump(mode="json")
            for c in config.parameter_configurations_with_design_matrix
        ],
        "response_configuration": [
            c.model_dump(mode="json")
            for c in config.ensemble_config.response_configuration
        ],
        "observations": [
            d.model_dump(mode="json") for d in config.observation_declarations
        ],
        "ert_templates": config.ert_templates,
        "experiment_type": ExperimentType.MANUALLY_SAMPLED,
        "shape_registry": config.shape_registry.model_dump(mode="json"),
    }


class SampleParameters(UtilityAction):
    @classmethod
    @override
    def name(cls) -> str:
        return "Sample parameters"

    @classmethod
    @override
    def description(cls) -> str:
        return "Create new experiment → sample parameters"


class SampleParametersPanel(UtilityActionPanel):
    def __init__(self, config: ErtConfig, notifier: ErtNotifier) -> None:
        super().__init__(SampleParameters)
        self._config = config
        self._notifier = notifier
        self.setObjectName("Sample_parameters_panel")

        self._experiment_name_field = create_experiment_name_field(
            notifier.storage, _EXPERIMENT_NAME
        )
        self._ensemble_name_field = StringBox(
            TextModel(""), placeholder_text="ensemble"
        )
        self._ensemble_name_field.setValidator(ProperNameArgument())
        self._ensemble_name_field.setMinimumWidth(250)
        self.options_layout.addRow("Ensemble name:", self._ensemble_name_field)

        active_realizations = config.active_realizations
        number_of_realizations_container, number_of_realizations_label = (
            create_number_of_realizations_container(len(active_realizations))
        )
        self._active_realizations_field, _ = create_active_realizations_field(
            active_realizations
        )
        self.add_common_settings(
            create_runpath_label(config.runpath_config.runpath_format_string),
            number_of_realizations_container,
            self._active_realizations_field,
            experiment_name=self._experiment_name_field,
        )

        parameter_configuration = config.parameter_configurations_with_design_matrix
        add_parameter_configuration_rows(
            self,
            self.options_layout,
            design_matrix=config.analysis_config.design_matrix,
            get_parameter_configuration=lambda: parameter_configuration,
            number_of_realizations_label=number_of_realizations_label,
            config_num_realization=config.runpath_config.num_realizations,
        )
        self.build_layout()

        for field in (
            self._active_realizations_field,
            self._experiment_name_field,
            self._ensemble_name_field,
        ):
            field.getValidationSupport().validationChanged.connect(
                self.experiment_configuration_changed
            )
        notifier.ertChanged.connect(self._update_experiment_name_placeholder)

    @override
    @Slot(QWidget)
    def experimentTypeChanged(self, w: QWidget) -> None:
        if isinstance(w, SampleParametersPanel):
            self._update_experiment_name_placeholder()

    def _update_experiment_name_placeholder(self) -> None:
        self._experiment_name_field.setPlaceholderText(
            self._notifier.storage.get_unique_experiment_name(_EXPERIMENT_NAME)
        )

    @override
    def isConfigurationValid(self) -> bool:
        return (
            self._active_realizations_field.isValid()
            and self._experiment_name_field.isValid()
            and self._ensemble_name_field.isValid()
        )

    @override
    def run_action(self) -> None:
        logger.info("Gui utility: Sample parameters was used")
        experiment_name = self._experiment_name_field.get_text
        ensemble_name = self._ensemble_name_field.get_text
        active_realizations = [
            iens
            for iens, active in enumerate(
                ActiveRange(
                    rangestring=self._active_realizations_field.get_text,
                    length=len(self._config.active_realizations),
                ).mask
            )
            if active
        ]
        design_matrix = self._config.analysis_config.design_matrix
        try:
            with wait_cursor(), self._notifier.write_storage() as storage:
                ensemble = storage.create_experiment(
                    experiment_config=_manually_sampled_experiment_config(self._config),
                    name=experiment_name,
                ).create_ensemble(
                    name=ensemble_name,
                    ensemble_size=self._config.ensemble_size,
                )
                sample_prior(
                    ensemble=ensemble,
                    active_realizations=active_realizations,
                    random_seed=self._config.random_seed,
                    num_realizations=self._config.runpath_config.num_realizations,
                    design_matrix_df=(
                        design_matrix.design_matrix_df if design_matrix else None
                    ),
                )
        except OSError as err:
            logger.error(str(err))
            Suggestor(
                errors=[ErrorInfo(str(err))],
                widget_info=(
                    '<p style="font-size: 28px;">'
                    "Error writing to storage, parameters not sampled</p>"
                ),
                parent=self,
            ).show()
            return

        QMessageBox.information(
            self,
            "Parameters sampled",
            f"Sampled parameters for {len(active_realizations)} realization(s) "
            f"into {experiment_name} : {ensemble_name}",
        )
