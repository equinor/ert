from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QWidget

from ert.gui.ertwidgets import (
    ActiveRealizationsModel,
    CopyableLabel,
    StringBox,
    TargetEnsembleModel,
    TextModel,
)
from ert.validation import ProperNameArgument, ProperNameFormatArgument
from ert.validation.active_range import ActiveRange
from ert.validation.range_string_argument import RangeSubsetStringArgument

from ._design_matrix_panel import DesignMatrixPanel
from .experiment_config_panel import ExperimentConfigPanel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ert.config import AnalysisConfig, ParameterConfig
    from ert.config.design_matrix import DesignMatrix
    from ert.gui.ertnotifier import ErtNotifier


def create_runpath_label(runpath: str) -> QWidget:
    label = CopyableLabel(text=runpath, wrap=True)
    label.setContentsMargins(0, 0, 0, 0)
    widget = QWidget()
    widget.setLayout(label)
    return widget


def experiment_name_in_use_hint(name: str) -> str:
    return f"A number is appended if the name is already in use (e.g. {name}_0)"


def create_experiment_name_field(mode: str) -> StringBox:
    name_field = StringBox(TextModel(""), placeholder_text=mode)
    name_field.setMinimumWidth(250)
    name_field.setValidator(ProperNameArgument())
    name_field.setToolTip(experiment_name_in_use_hint(mode))
    name_field.setObjectName("experiment_field")
    return name_field


def create_number_of_realizations_container(
    active_realizations_length: int,
) -> tuple[QWidget, QLabel]:
    number_of_realizations_container = QWidget()
    number_of_realizations_layout = QHBoxLayout(number_of_realizations_container)
    number_of_realizations_layout.setContentsMargins(0, 0, 0, 0)
    number_of_realizations_label = QLabel(f"<b>{active_realizations_length}</b>")
    number_of_realizations_label.setObjectName("num_reals_label")
    number_of_realizations_layout.addWidget(number_of_realizations_label)
    return number_of_realizations_container, number_of_realizations_label


def create_target_ensemble_format_field(
    analysis_config: AnalysisConfig, notifier: ErtNotifier
) -> tuple[TargetEnsembleModel, StringBox]:
    target_ensemble_format_model = TargetEnsembleModel(analysis_config, notifier)
    target_ensemble_format_field = StringBox(
        target_ensemble_format_model,  # type: ignore
        target_ensemble_format_model.get_default_value(),  # type: ignore
        continuous_update=True,
    )
    target_ensemble_format_field.setValidator(ProperNameFormatArgument())
    return target_ensemble_format_model, target_ensemble_format_field


def create_active_realizations_field(
    active_realizations: list[bool],
) -> tuple[StringBox, RangeSubsetStringArgument]:
    model = ActiveRealizationsModel(len(active_realizations))
    field = StringBox(
        model,  # type: ignore
    )
    validator = RangeSubsetStringArgument(ActiveRange(active_realizations))
    field.setValidator(validator)
    model.setValueFromMask(active_realizations)
    return field, validator


def count_active_realizations(
    field: StringBox, active_realizations: Sequence[bool]
) -> int | None:
    """The number of realizations selected in an active realizations field.

    Args:
        field: The field with the range string of the selected realizations.
        active_realizations: Mask of the realizations that can be selected.

    Returns:
        The number of selected realizations, or None while the field does not
        hold a valid selection.
    """
    if not field.isValid():
        return None
    try:
        selected = ActiveRange(
            rangestring=field.get_text, length=len(active_realizations)
        ).mask
    except ValueError:
        return None
    return sum(
        is_selected and is_active
        for is_selected, is_active in zip(selected, active_realizations, strict=True)
    )


def merge_design_matrix_parameters(
    design_matrix: DesignMatrix | None,
    parameter_configuration: list[ParameterConfig],
) -> list[ParameterConfig]:
    if design_matrix is None:
        return parameter_configuration

    return design_matrix.merge_with_existing_parameters(parameter_configuration)


def add_parameter_configuration_rows(
    parent: QWidget,
    layout: QFormLayout,
    *,
    design_matrix: DesignMatrix | None,
    get_parameter_configuration: Callable[[], list[ParameterConfig]],
    number_of_realizations_label: QLabel | None = None,
    config_num_realization: int | None = None,
) -> None:
    if design_matrix is not None:
        DesignMatrixPanel.add_realizations_warning(
            design_matrix, number_of_realizations_label, config_num_realization
        )

    # The parameters are shown in the summary below the experiment panels.
    if isinstance(parent, ExperimentConfigPanel):
        parent.set_parameter_configuration_getter(get_parameter_configuration)
