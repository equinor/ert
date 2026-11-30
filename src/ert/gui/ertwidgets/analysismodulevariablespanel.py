from __future__ import annotations

from typing import cast, override

from annotated_types import Ge, Gt, Le
from PyQt6.QtCore import QEvent, QLocale, QSignalBlocker, QSize, Qt
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtGui import QPalette, QValidator
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ert.config import AnalysisModule
from ert.gui.icon_utils import load_stateful_icon

from .validationsupport import ValidationSupport


class _InfoButton(QPushButton):
    """Button whose icon has the text color given by the style sheet."""

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setIconSize(QSize(16, 16))
        self._show_icon()

    def _show_icon(self) -> None:
        role = self.foregroundRole()
        palette = self.palette()
        color = palette.color(QPalette.ColorGroup.Normal, role).name()
        disabled_color = palette.color(QPalette.ColorGroup.Disabled, role).name()
        self.setIcon(
            load_stateful_icon(
                "info_circle.svg",
                resting=color,
                active=color,
                disabled=disabled_color,
            )
        )

    @override
    def changeEvent(self, event: QEvent | None) -> None:
        super().changeEvent(event)
        if event is not None and event.type() == QEvent.Type.PaletteChange:
            self._show_icon()


class _CompactDoubleSpinBox(QDoubleSpinBox):
    """Spin box that is marked as invalid while its text is not a value in range.

    The value does not follow such text, so the text shown is not what would
    be used.
    """

    def __init__(self) -> None:
        super().__init__()
        self._validation = ValidationSupport(self)
        line_edit = self.lineEdit()
        assert line_edit is not None
        # Qt does not signal when it replaces the text itself, which it does
        # when the value is set and when editing ends.
        line_edit.textChanged.connect(self.update_validity)
        self.valueChanged.connect(self.update_validity)
        self.editingFinished.connect(self.update_validity)

    def getValidationSupport(self) -> ValidationSupport:
        return self._validation

    def isValid(self) -> bool:
        return self._validation.isValid()

    def _range_description(self) -> str:
        return (
            f"Must be a number from {self.textFromValue(self.minimum())} "
            f"to {self.textFromValue(self.maximum())}."
        )

    def update_validity(self) -> None:
        valid = self.hasAcceptableInput()
        if valid == self.isValid():
            return
        self.setProperty("invalid", not valid)
        style = self.style()
        assert style is not None
        style.unpolish(self)
        style.polish(self)
        self._validation.setValidationMessage(
            "" if valid else self._range_description(), ValidationSupport.EXCLAMATION
        )

    @override
    def textFromValue(self, v: float) -> str:
        return self.locale().toString(
            v, "f", QLocale.FloatingPointPrecisionOption.FloatingPointShortest
        )

    @override
    def validate(
        self, input: str | None, pos: int
    ) -> tuple[QValidator.State, str, int]:
        text = input or ""
        if self.minimum() >= 0 and self.locale().negativeSign() in text:
            return QValidator.State.Invalid, text, pos
        return super().validate(text, pos)


_THRESHOLD_TOOLTIP = (
    "<p>Adaptive localization updates a parameter using only the responses "
    "whose correlation with it is, in absolute value, above this threshold. "
    "With 0 the update is the same as without localization, with 1 nothing "
    "is updated.</p>"
    "<p>Select Use auto threshold to use the default, min(1, 3/&radic;N), where N "
    "is the number of realizations in the update. {default}</p>"
)


def _default_threshold_text(default: float | None, ensemble_size: int) -> str:
    if default is None:
        return "N not available"
    return f"{default:.3g} for N={ensemble_size}"


def _threshold_tooltip(default: float | None, ensemble_size: int) -> str:
    if default is None:
        return _THRESHOLD_TOOLTIP.format(default="")
    plural_s = "" if ensemble_size == 1 else "s"
    return _THRESHOLD_TOOLTIP.format(
        default=(
            f"That is {default:.3g} for the {ensemble_size} active "
            f"realization{plural_s} selected now. Realizations that fail are "
            "left out of the update, so the default that is used can be higher."
        )
    )


class AnalysisModuleVariablesPanel(QWidget):
    correlation_threshold_changed = Signal(object)
    enkf_truncation_changed = Signal(float)
    validity_changed = Signal()

    def __init__(
        self,
        correlation_threshold: float | None,
        enkf_truncation: float,
    ) -> None:
        QWidget.__init__(self)

        self._correlation_threshold = correlation_threshold
        self._last_manual_threshold = correlation_threshold
        self._default_threshold: float | None = None
        self._enkf_truncation = enkf_truncation

        layout = QFormLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.blockSignals(True)

        var_name = "enkf_truncation"
        metadata = AnalysisModule.model_fields[var_name]
        self.truncation_spinner = self._create_double_spinbox(
            var_name,
            self._enkf_truncation,
            cast(float, next(v for v in metadata.metadata if isinstance(v, Gt)).gt)
            + 0.001,
            cast(float, next(v for v in metadata.metadata if isinstance(v, Le)).le),
            0.01,
        )
        self.truncation_spinner.valueChanged.connect(self._on_truncation_changed)

        layout.addRow("Singular value truncation", self.truncation_spinner)

        var_name = "localization_correlation_threshold"
        metadata = AnalysisModule.model_fields[var_name]
        self.threshold_spinner = self._create_double_spinbox(
            var_name,
            correlation_threshold if correlation_threshold is not None else 0.0,
            cast(float, next(v for v in metadata.metadata if isinstance(v, Ge)).ge),
            cast(float, next(v for v in metadata.metadata if isinstance(v, Le)).le),
            0.1,
        )
        self.threshold_spinner.valueChanged.connect(self._on_threshold_changed)
        self.auto_threshold_checkbox = QCheckBox()
        self.auto_threshold_checkbox.setObjectName(
            "localization_correlation_threshold_auto"
        )
        self.auto_threshold_checkbox.setChecked(correlation_threshold is None)
        self.auto_threshold_checkbox.toggled.connect(self._on_auto_threshold_toggled)
        self.threshold_info_button = _InfoButton()
        self.threshold_info_button.setObjectName(
            "localization_correlation_threshold_info"
        )
        self.threshold_info_button.setAccessibleName(
            "Automatic correlation threshold information"
        )
        self.threshold_info_button.clicked.connect(self._show_threshold_tooltip)
        threshold_controls = QWidget()
        threshold_layout = QVBoxLayout(threshold_controls)
        threshold_layout.setContentsMargins(0, 0, 0, 0)
        auto_layout = QHBoxLayout()
        auto_layout.addWidget(self.auto_threshold_checkbox)
        auto_layout.addWidget(self.threshold_info_button)
        auto_layout.addStretch(1)
        threshold_layout.addLayout(auto_layout)
        self._custom_threshold_controls = QWidget()
        custom_layout = QHBoxLayout(self._custom_threshold_controls)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        self.custom_threshold_label = QLabel("Use custom value:")
        custom_layout.addWidget(self.custom_threshold_label)
        custom_layout.addWidget(self.threshold_spinner)
        custom_layout.addStretch(1)
        threshold_layout.addWidget(self._custom_threshold_controls)
        self._custom_threshold_controls.setVisible(correlation_threshold is not None)
        self.set_default_threshold(None, 0)

        threshold_label = QLabel("Adaptive localization correlation threshold")
        threshold_label.setWordWrap(True)
        layout.addRow(threshold_label)
        layout.addRow(threshold_controls)

        self.setLayout(layout)
        self.blockSignals(False)

        for spinner in (self.truncation_spinner, self.threshold_spinner):
            spinner.getValidationSupport().validationChanged.connect(
                self.validity_changed
            )

    def is_valid(self) -> bool:
        """Whether the values shown are the ones that will be used."""
        return self.truncation_spinner.isValid() and (
            self.auto_threshold_checkbox.isChecked() or self.threshold_spinner.isValid()
        )

    def _on_truncation_changed(self, value: float) -> None:
        self._enkf_truncation = value
        self.enkf_truncation_changed.emit(value)

    def _on_threshold_changed(self, value: float) -> None:
        if self.auto_threshold_checkbox.isChecked():
            return
        self._last_manual_threshold = value
        self._correlation_threshold = value
        self.correlation_threshold_changed.emit(self._correlation_threshold)

    def _show_threshold_tooltip(self) -> None:
        button = self.threshold_info_button
        QToolTip.showText(
            button.mapToGlobal(button.rect().bottomLeft()), button.toolTip(), button
        )

    def _on_auto_threshold_toggled(self, auto: bool) -> None:
        value = (
            self._last_manual_threshold
            if self._last_manual_threshold is not None
            else self._default_threshold
        )
        if value is not None:
            with QSignalBlocker(self.threshold_spinner):
                self.threshold_spinner.setValue(value)
        self.threshold_spinner.update_validity()
        self._custom_threshold_controls.setVisible(not auto)
        self._correlation_threshold = None if auto else self.threshold_spinner.value()
        if not auto:
            self._last_manual_threshold = self._correlation_threshold
        self.correlation_threshold_changed.emit(self._correlation_threshold)
        self.validity_changed.emit()

    def set_default_threshold(self, default: float | None, ensemble_size: int) -> None:
        """Tell which threshold is used when none is given.

        Args:
            default: The default for ensemble_size, or None if it is not known.
            ensemble_size: The number of realizations the default is for.
        """
        self._default_threshold = default
        self.auto_threshold_checkbox.setText(
            f"Use auto threshold: {_default_threshold_text(default, ensemble_size)}"
        )
        tooltip = _threshold_tooltip(default, ensemble_size)
        self.auto_threshold_checkbox.setToolTip(tooltip)
        self.threshold_info_button.setToolTip(tooltip)
        self.threshold_spinner.setToolTip(tooltip)
        if self._last_manual_threshold is None and default is not None:
            with QSignalBlocker(self.threshold_spinner):
                self.threshold_spinner.setValue(default)

    def set_values(
        self,
        correlation_threshold: float | None,
        enkf_truncation: float,
    ) -> None:
        """Show new values without emitting change signals."""
        self._correlation_threshold = correlation_threshold
        if correlation_threshold is not None:
            self._last_manual_threshold = correlation_threshold
        with QSignalBlocker(self.auto_threshold_checkbox):
            self.auto_threshold_checkbox.setChecked(correlation_threshold is None)
        with QSignalBlocker(self.threshold_spinner):
            value = (
                self._last_manual_threshold
                if self._last_manual_threshold is not None
                else self._default_threshold
            )
            if value is not None:
                self.threshold_spinner.setValue(value)
        self._custom_threshold_controls.setVisible(correlation_threshold is not None)
        self._enkf_truncation = enkf_truncation
        with QSignalBlocker(self.truncation_spinner):
            self.truncation_spinner.setValue(enkf_truncation)
        self.threshold_spinner.update_validity()
        self.truncation_spinner.update_validity()

    @property
    def correlation_threshold(self) -> float | None:
        """The threshold to use, or None to use the default."""
        return self._correlation_threshold

    @property
    def enkf_truncation(self) -> float:
        return self._enkf_truncation

    def _create_double_spinbox(
        self,
        variable_name: str,
        variable_value: float,
        min_value: float,
        max_value: float,
        step_length: float,
    ) -> _CompactDoubleSpinBox:
        spinner = _CompactDoubleSpinBox()
        spinner.setRange(min_value, max_value)
        self._configure_spinbox(spinner, variable_name, step_length)
        spinner.setValue(variable_value)
        return spinner

    @staticmethod
    def _configure_spinbox(
        spinner: QDoubleSpinBox, variable_name: str, step_length: float
    ) -> None:
        spinner.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spinner.setDecimals(6)
        spinner.setFixedWidth(180)
        spinner.setObjectName(variable_name)
        spinner.setSingleStep(step_length)
