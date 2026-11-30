from __future__ import annotations

from typing import cast, override

from annotated_types import Ge, Gt, Le
from PyQt6.QtCore import QLocale, QSignalBlocker
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QDoubleSpinBox,
    QFormLayout,
    QWidget,
)

from ert.config import AnalysisModule

from .validationsupport import ValidationSupport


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


class _OptionalDoubleSpinBox(_CompactDoubleSpinBox):
    """Spin box that can be left empty, in which case it has no value.

    While empty it shows the special value text.
    """

    def __init__(self, minimum: float, maximum: float) -> None:
        super().__init__()
        self._lowest_value = minimum
        # Qt shows the special value text for the minimum of the range, so
        # the range is extended with a value that stands for no value.
        self.setRange(minimum - 1.0, maximum)

    def optional_value(self) -> float | None:
        return None if self._is_unset() else self.value()

    def set_optional_value(self, value: float | None) -> None:
        self.setValue(self.minimum() if value is None else value)

    def set_text_when_empty(self, text: str) -> None:
        self.setSpecialValueText(text)
        line_edit = self.lineEdit()
        assert line_edit is not None
        # Shown while the field is being edited and all text is removed.
        line_edit.setPlaceholderText(text)
        self.update_validity()

    def _is_unset(self) -> bool:
        return self.value() < self._lowest_value

    @override
    def _range_description(self) -> str:
        return (
            f"Must be a number from {self.textFromValue(self._lowest_value)} "
            f"to {self.textFromValue(self.maximum())}, or empty to use the default."
        )

    @override
    def validate(
        self, input: str | None, pos: int
    ) -> tuple[QValidator.State, str, int]:
        text = input or ""
        if not text.strip() or text == self.specialValueText():
            return QValidator.State.Acceptable, text, pos
        if self._lowest_value >= 0 and self.locale().negativeSign() in text:
            return QValidator.State.Invalid, text, pos
        state, text, pos = super().validate(text, pos)
        if (
            state == QValidator.State.Acceptable
            and super().valueFromText(text) < self._lowest_value
        ):
            return QValidator.State.Invalid, text, pos
        return state, text, pos

    @override
    def valueFromText(self, text: str | None) -> float:
        if not text or not text.strip() or text == self.specialValueText():
            return self.minimum()
        return super().valueFromText(text)

    @override
    def stepBy(self, steps: int) -> None:
        if self._is_unset():
            if steps > 0:
                self.setValue(self._lowest_value)
            return
        stepped = self.value() + steps * self.singleStep()
        if stepped >= self._lowest_value:
            super().stepBy(steps)
        elif self.value() > self._lowest_value:
            self.setValue(self._lowest_value)
        else:
            self.setValue(self.minimum())


_THRESHOLD_TOOLTIP = (
    "<p>Adaptive localization updates a parameter using only the responses "
    "whose correlation with it is, in absolute value, above this threshold. "
    "With 0 the update is the same as without localization, with 1 nothing "
    "is updated.</p>"
    "<p>Leave the field empty to use the default, min(1, 3/&radic;N), where N "
    "is the number of realizations in the update. {default}</p>"
)


def _default_threshold_text(default: float | None, ensemble_size: int) -> str:
    if default is None:
        return "Auto"
    return f"Auto: {default:.3g} for N={ensemble_size}"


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
        self._enkf_truncation = enkf_truncation

        layout = QFormLayout()
        layout.setContentsMargins(0, 0, 0, 0)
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
        self.threshold_spinner = _OptionalDoubleSpinBox(
            cast(float, next(v for v in metadata.metadata if isinstance(v, Ge)).ge),
            cast(float, next(v for v in metadata.metadata if isinstance(v, Le)).le),
        )
        self._configure_spinbox(self.threshold_spinner, var_name, 0.1)
        self.threshold_spinner.set_optional_value(self._correlation_threshold)
        self.set_default_threshold(None, 0)
        self.threshold_spinner.valueChanged.connect(self._on_threshold_changed)

        layout.addRow(
            "Adaptive localization correlation threshold", self.threshold_spinner
        )

        self.setLayout(layout)
        self.blockSignals(False)

        for spinner in (self.truncation_spinner, self.threshold_spinner):
            spinner.getValidationSupport().validationChanged.connect(
                self.validity_changed
            )

    def is_valid(self) -> bool:
        """Whether the values shown are the ones that will be used."""
        return self.truncation_spinner.isValid() and self.threshold_spinner.isValid()

    def _on_truncation_changed(self, value: float) -> None:
        self._enkf_truncation = value
        self.enkf_truncation_changed.emit(value)

    def _on_threshold_changed(self) -> None:
        self._correlation_threshold = self.threshold_spinner.optional_value()
        self.correlation_threshold_changed.emit(self._correlation_threshold)

    def set_default_threshold(self, default: float | None, ensemble_size: int) -> None:
        """Tell which threshold is used when none is given.

        Args:
            default: The default for ensemble_size, or None if it is not known.
            ensemble_size: The number of realizations the default is for.
        """
        self.threshold_spinner.set_text_when_empty(
            _default_threshold_text(default, ensemble_size)
        )
        self.threshold_spinner.setToolTip(_threshold_tooltip(default, ensemble_size))

    def set_values(
        self,
        correlation_threshold: float | None,
        enkf_truncation: float,
    ) -> None:
        """Show new values without emitting change signals."""
        self._correlation_threshold = correlation_threshold
        with QSignalBlocker(self.threshold_spinner):
            self.threshold_spinner.set_optional_value(correlation_threshold)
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
