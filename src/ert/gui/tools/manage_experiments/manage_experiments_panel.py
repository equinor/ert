from __future__ import annotations

from typing import TYPE_CHECKING, override

from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QSplitter,
    QTabWidget,
    QWidget,
)

from .rft_qc_widget import divider_color
from .storage_info_widget import StorageInfoWidget
from .storage_widget import StorageWidget

if TYPE_CHECKING:
    from ert.config import ErtConfig
    from ert.gui.ertnotifier import ErtNotifier


class ManageExperimentsPanel(QTabWidget):
    def __init__(self, config: ErtConfig, notifier: ErtNotifier) -> None:
        QTabWidget.__init__(self)
        self.ert_config = config
        self.notifier = notifier

        self._add_create_new_ensemble_tab()

        self.installEventFilter(self)

        self.setWindowTitle("Manage experiments")
        self.setMinimumWidth(850)
        self.setMinimumHeight(250)

    def _add_create_new_ensemble_tab(self) -> None:
        panel = QWidget()
        panel.setObjectName("create_new_ensemble_tab")

        storage_widget = StorageWidget(self.notifier)
        self._storage_info_widget = StorageInfoWidget(self.ert_config)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(storage_widget)
        splitter.addWidget(self._storage_info_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 900])
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setHandleWidth(7)
        splitter.setStyleSheet(
            f"""
            QSplitter::handle:horizontal {{
                background-color: {divider_color()};
                margin: 0 2px;
            }}
            """
        )

        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        panel.setLayout(layout)

        storage_widget.onSelectExperiment.connect(
            self._storage_info_widget.setExperiment
        )
        storage_widget.onSelectEnsemble.connect(self._storage_info_widget.setEnsemble)
        storage_widget.onSelectRealization.connect(
            self._storage_info_widget.setRealization
        )

        self.addTab(panel, "Experiments Overview")

    @override
    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:
        if a1 is not None and a1.type() == QEvent.Type.Close:
            self.notifier.emitErtChange()
        return super().eventFilter(a0, a1)
