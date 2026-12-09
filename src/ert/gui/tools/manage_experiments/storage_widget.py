import contextlib
import re
from typing import cast, override

from PyQt6.QtCore import (
    QAbstractItemModel,
    QItemSelectionModel,
    QModelIndex,
    QSortFilterProxyModel,
    Qt,
)
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtGui import QShowEvent
from PyQt6.QtWidgets import (
    QLineEdit,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from ert.gui.ertnotifier import ErtNotifier
from ert.storage import Ensemble, Experiment

from .storage_model import (
    ChildModel,
    EnsembleModel,
    ExperimentModel,
    RealizationModel,
    StorageModel,
)


class _SortingProxyModel(QSortFilterProxyModel):
    def __init__(self, model: QAbstractItemModel) -> None:
        super().__init__()
        self.setSourceModel(model)

    @override
    def lessThan(self, left: QModelIndex, right: QModelIndex) -> bool:
        left_display = left.data(Qt.ItemDataRole.DisplayRole)
        right_display = right.data(Qt.ItemDataRole.DisplayRole)
        if (
            isinstance(left_display, str)
            and left_display.startswith("Realization ")
            and isinstance(right_display, str)
            and right_display.startswith("Realization ")
        ):
            try:
                left_num = int(left_display.split(" ")[1])
                right_num = int(right_display.split(" ")[1])
            except (IndexError, ValueError):
                return left_display.lower() < right_display.lower()
            return left_num < right_num

        role = int(self.sortRole())
        left_data = left.data(role)
        right_data = right.data(role)

        if left_data is None and right_data is None:
            return False
        if left_data is None:
            return False
        if right_data is None:
            return True

        if isinstance(left_data, str) and isinstance(right_data, str):

            def natural_key(s: str) -> list[int | str]:
                return [
                    int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)
                ]

            lk = natural_key(left_data)
            rk = natural_key(right_data)
            if lk == rk:
                return left_data.lower() < right_data.lower()
            return lk < rk

        return left_data < right_data


class StorageWidget(QWidget):
    onSelectEnsemble = Signal(Ensemble)
    onSelectExperiment = Signal(Experiment)
    onSelectRealization = Signal(Ensemble, int)

    def __init__(self, notifier: ErtNotifier) -> None:
        QWidget.__init__(self)

        self._notifier = notifier
        self._selected: ChildModel | None = None
        self._emit_selected_when_shown = False
        self.setMinimumWidth(250)

        self._tree_view = QTreeView(self)
        storage_model = StorageModel(self._notifier.storage)
        notifier.ertChanged.connect(
            lambda: storage_model.reloadStorage(self._notifier.storage)
        )
        notifier.ertChanged.connect(self._storage_changed)

        search_bar = QLineEdit(self)
        search_bar.setPlaceholderText("Filter")
        proxy_model = _SortingProxyModel(storage_model)
        proxy_model.setFilterKeyColumn(-1)  # Search all columns.
        proxy_model.setSourceModel(storage_model)
        proxy_model.setSortRole(Qt.ItemDataRole.UserRole)
        proxy_model.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        proxy_model.setDynamicSortFilter(True)
        proxy_model.sort(1, Qt.SortOrder.DescendingOrder)

        self._tree_view.setModel(proxy_model)
        self._tree_view.setSortingEnabled(True)
        header = self._tree_view.header()
        if header is not None:
            header.setSortIndicatorShown(True)
        search_bar.textChanged.connect(proxy_model.setFilterFixedString)

        self._sel_model = QItemSelectionModel(proxy_model)
        self._sel_model.currentChanged.connect(self._currentChanged)
        self._tree_view.setSelectionModel(self._sel_model)
        self._tree_view.setColumnWidth(0, 225)
        self._tree_view.setColumnWidth(1, 125)
        self._tree_view.setColumnWidth(2, 100)

        layout = QVBoxLayout()
        layout.addWidget(search_bar)
        layout.addWidget(self._tree_view)

        self.setLayout(layout)

    def _currentChanged(self, selected: QModelIndex, previous: QModelIndex) -> None:
        model = cast(_SortingProxyModel, self._tree_view.model())
        idx = model.mapToSource(selected)
        if idx.isValid():
            self._selected = idx.internalPointer()
            self._emit_selected()

    def _storage_changed(self) -> None:
        # Receivers redraw tables and plots, so wait while hidden
        if self.isVisible():
            self._emit_selected()
        else:
            self._emit_selected_when_shown = True

    @override
    def showEvent(self, a0: QShowEvent | None) -> None:
        super().showEvent(a0)
        if self._emit_selected_when_shown:
            self._emit_selected()

    def _emit_selected(self) -> None:
        self._emit_selected_when_shown = False
        selected = self._selected
        storage = self._notifier.storage
        # The selected item may be gone after the storage is reloaded
        with contextlib.suppress(KeyError):
            if isinstance(selected, EnsembleModel):
                self.onSelectEnsemble.emit(storage.get_ensemble(selected._id))
            elif isinstance(selected, ExperimentModel):
                self.onSelectExperiment.emit(storage.get_experiment(selected._id))
            elif isinstance(selected, RealizationModel):
                self.onSelectRealization.emit(
                    storage.get_ensemble(selected.ensemble_id), selected.realization
                )
