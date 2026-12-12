from typing import override

from PyQt6.QtCore import QModelIndex, QSize, Qt
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ert.gui.ertwidgets import SearchBox
from ert.gui.icon_utils import load_icon
from ert.gui.plotting.models import (
    DataTypeKeysListModel,
    DataTypeProxyModel,
    DataTypeSeparator,
)
from ert.gui.plotting.plot_api import PlotApiKeyDefinition
from ert.gui.utils import is_everest_application

from .filter_popup import FilterPopup

_EVEREST_GROUP_ORDER = [
    "everest_batch_objectives",
    "everest_objectives",
    "everest_parameters",
    "everest_constraints",
    "gen_data",
    "summary",
]

_EVEREST_GROUP_LABELS: dict[str, str] = {
    "everest_batch_objectives": "Aggregated objective values",
    "everest_constraints": "Constraints",
    "everest_objectives": "Objectives",
    "everest_parameters": "Controls",
    "gen_data": "Generic results",
    "summary": "Summary results",
}


def _group_everest_keys(
    key_defs: list[PlotApiKeyDefinition],
) -> list[PlotApiKeyDefinition | DataTypeSeparator]:
    groups: dict[str, list[PlotApiKeyDefinition]] = {}
    for key_def in key_defs:
        origin = key_def.metadata.get("data_origin", "")
        groups.setdefault(origin, []).append(key_def)

    ordered_origins = _EVEREST_GROUP_ORDER + [
        origin for origin in groups if origin not in _EVEREST_GROUP_ORDER
    ]

    result: list[PlotApiKeyDefinition | DataTypeSeparator] = []
    for origin in ordered_origins:
        if origin not in groups:
            continue
        label = _EVEREST_GROUP_LABELS.get(origin, origin)
        result.append(DataTypeSeparator(label=f"— {label} —"))
        result.extend(groups[origin])
    return result


class _LegendMarker(QWidget):
    """A widget that shows a colored box"""

    def __init__(self, color: QColor) -> None:
        QWidget.__init__(self)

        self.setMaximumSize(QSize(12, 12))
        self.setMinimumSize(QSize(12, 12))

        self.color = color

    @override
    def paintEvent(self, a0: QPaintEvent | None) -> None:
        painter = QPainter(self)

        rect = self.contentsRect()
        rect.setWidth(rect.width() - 1)
        rect.setHeight(rect.height() - 1)
        painter.drawRect(rect)

        rect.setX(rect.x() + 1)
        rect.setY(rect.y() + 1)
        painter.fillRect(rect, self.color)


class _Legend(QWidget):
    """Combines a _LegendMarker with a label"""

    def __init__(self, legend: str | None, color: QColor) -> None:
        QWidget.__init__(self)

        self.setMinimumWidth(140)
        self.setMaximumHeight(25)

        self.legend = legend

        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)

        self.legend_marker = _LegendMarker(color)
        self.legend_marker.setToolTip(legend or "")

        layout.addWidget(self.legend_marker)
        self.legend_label = QLabel(legend)
        self.legend_label.setObjectName("observation_legend_label")
        layout.addWidget(self.legend_label)
        layout.addStretch()

        self.setLayout(layout)


class SelectionListView(QListView):
    """A QListView that ignores mouse clicks on non-selectable rows."""

    def _is_selectable(self, event: QMouseEvent) -> bool:
        index = self.indexAt(event.pos())
        return bool(index.flags() & Qt.ItemFlag.ItemIsSelectable)

    @override
    def mousePressEvent(self, e: QMouseEvent | None) -> None:
        if e is not None and not self._is_selectable(e):
            return
        super().mousePressEvent(e)

    @override
    def mouseMoveEvent(self, e: QMouseEvent | None) -> None:
        if e is not None and not self._is_selectable(e):
            return
        super().mouseMoveEvent(e)

    @override
    def mouseReleaseEvent(self, e: QMouseEvent | None) -> None:
        if e is not None and not self._is_selectable(e):
            return
        super().mouseReleaseEvent(e)


class DataTypeKeysWidget(QWidget):
    dataTypeKeySelected = Signal()

    def __init__(self, key_defs: list[PlotApiKeyDefinition]) -> None:
        QWidget.__init__(self)

        self._updating_filter = False

        self.__filter_popup = FilterPopup(self, key_defs)
        self.__filter_popup.filterSettingsChanged.connect(self.onItemChanged)

        layout = QVBoxLayout()

        is_everest = is_everest_application()
        model_items: list[PlotApiKeyDefinition | DataTypeSeparator] = (
            _group_everest_keys(key_defs) if is_everest else list(key_defs)
        )
        self.model = DataTypeKeysListModel(model_items)
        self.filter_model = DataTypeProxyModel(self, self.model)

        filter_layout = QHBoxLayout()

        self.search_box = SearchBox()
        self.search_box.filterChanged.connect(self.setSearchString)
        filter_layout.addWidget(self.search_box)

        filter_popup_button = QToolButton()
        filter_popup_button.setIcon(load_icon("filter_list.svg"))
        filter_popup_button.clicked.connect(self.showFilterPopup)
        filter_layout.addWidget(filter_popup_button)
        layout.addLayout(filter_layout)

        self.data_type_keys_widget = SelectionListView()
        self.data_type_keys_widget.setUniformItemSizes(True)
        self.data_type_keys_widget.setModel(self.filter_model)
        self._sel_model = self.data_type_keys_widget.selectionModel()
        if self._sel_model:
            self._sel_model.currentChanged.connect(self.itemSelected)

        layout.addSpacing(15)
        layout.addWidget(self.data_type_keys_widget, 2)
        layout.addStretch()

        observations = key_defs and any(key_def.observations for key_def in key_defs)

        if not is_everest and observations:
            layout.addWidget(
                _Legend(
                    "Observations available", DataTypeKeysListModel.HAS_OBSERVATIONS
                )
            )

        self.setLayout(layout)

    def _clear_current_index_if_source_item_is_hidden(
        self, previous_source_index: QModelIndex
    ) -> None:
        previous_proxy_index = self.filter_model.mapFromSource(previous_source_index)

        if not previous_proxy_index.isValid():
            self.data_type_keys_widget.setCurrentIndex(QModelIndex())

    def _current_source_index(self) -> QModelIndex:
        return self.filter_model.mapToSource(self.data_type_keys_widget.currentIndex())

    def onItemChanged(self, item: dict[str, bool]) -> None:
        previous_source_index = self._current_source_index()

        self._updating_filter = True
        try:
            for value, visible in item.items():
                self.filter_model.setFilterOnMetadata("data_origin", value, visible)

            self._clear_current_index_if_source_item_is_hidden(previous_source_index)
        finally:
            self._updating_filter = False

    def itemSelected(self, current: QModelIndex, previous: QModelIndex) -> None:
        if self._updating_filter:
            return

        selected_item = self.getSelectedItem()
        if selected_item is not None:
            self.dataTypeKeySelected.emit()

    def getSelectedItem(self) -> PlotApiKeyDefinition | None:
        index = self.data_type_keys_widget.currentIndex()
        source_index = self.filter_model.mapToSource(index)
        return self.model.itemAt(source_index)

    def selectDefault(self) -> None:
        for i in range(self.filter_model.rowCount()):
            # Need to skip the DataTypeSeparators
            index = self.filter_model.index(i, 0)
            source_index = self.filter_model.mapToSource(index)
            if self.model.itemAt(source_index) is not None:
                self.data_type_keys_widget.setCurrentIndex(index)
                return

    def setSearchString(self, filter_: str | None) -> None:
        previous_source_index = self._current_source_index()

        self._updating_filter = True
        try:
            self.filter_model.setFilterFixedString(filter_ or "")
            self._clear_current_index_if_source_item_is_hidden(previous_source_index)
        finally:
            self._updating_filter = False

    def showFilterPopup(self) -> None:
        self.__filter_popup.show()
