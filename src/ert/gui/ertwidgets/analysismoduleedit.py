from __future__ import annotations

from typing import override

from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtGui import QShowEvent
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from ert.config import ESSettings

from .analysismodulevariablespanel import AnalysisModuleVariablesPanel


class AnalysisModuleEdit(QWidget):
    validity_changed = Signal()

    def __init__(self, es_settings: ESSettings, ensemble_size: int) -> None:
        QWidget.__init__(self)

        self._es_settings: ESSettings = es_settings
        self._ensemble_size: int = ensemble_size

        self._variables_panel = AnalysisModuleVariablesPanel(
            correlation_threshold=self._es_settings.localization_correlation_threshold,
            enkf_truncation=self._es_settings.enkf_truncation,
        )
        self._show_default_threshold()
        self._variables_panel.correlation_threshold_changed.connect(
            lambda value: setattr(
                self._es_settings, "localization_correlation_threshold", value
            )
        )
        self._variables_panel.enkf_truncation_changed.connect(
            lambda value: setattr(self._es_settings, "enkf_truncation", value)
        )
        self._variables_panel.validity_changed.connect(self.validity_changed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._variables_panel)

    @property
    def variables_panel(self) -> AnalysisModuleVariablesPanel:
        return self._variables_panel

    def isValid(self) -> bool:
        return self._variables_panel.is_valid()

    def set_ensemble_size(self, ensemble_size: int) -> None:
        self._ensemble_size = ensemble_size
        self.refresh()

    def _show_default_threshold(self) -> None:
        self._variables_panel.set_default_threshold(
            ESSettings.default_correlation_threshold(self._ensemble_size)
            if self._ensemble_size
            else None,
            self._ensemble_size,
        )

    def refresh(self) -> None:
        self._variables_panel.set_values(
            self._es_settings.localization_correlation_threshold,
            self._es_settings.enkf_truncation,
        )
        self._show_default_threshold()

    @override
    def showEvent(self, event: QShowEvent | None) -> None:
        # The settings are shared between experiment types, so pick up
        # changes made in another one.
        self.refresh()
        super().showEvent(event)
