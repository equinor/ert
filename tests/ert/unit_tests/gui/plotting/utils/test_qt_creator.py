from PyQt6.QtWidgets import (
    QCheckBox,
    QVBoxLayout,
)

from ert.gui.plotting.utils.qt_creator import create_group_layout


def test_that_create_group_layout_creates_layout_with_widgets(qtbot):
    mock_widget1 = QCheckBox("Widget 1")
    mock_widget2 = QCheckBox("Widget 2")
    widgets = [mock_widget1, mock_widget2]

    for widget in widgets:
        qtbot.addWidget(widget)

    layout = create_group_layout(widgets)

    assert isinstance(layout, QVBoxLayout)

    assert layout.count() == len(widgets)

    for i in range(layout.count()):
        assert layout.itemAt(i).widget() == widgets[i]
