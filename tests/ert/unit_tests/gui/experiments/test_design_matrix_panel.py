import polars as pl
import pytest
from PyQt6.QtCore import QItemSelectionModel
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QApplication, QTableView
from pytestqt.qtbot import QtBot

from ert.gui.experiments._design_matrix_panel import DesignMatrixPanel


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        pytest.param([], "old value", id="empty-selection"),
        pytest.param([(0, 1)], "20", id="single-cell"),
        pytest.param(
            [(1, 1), (0, 1), (1, 0), (0, 0)],
            "10\t20\n30\t40",
            id="rectangle-in-table-order",
        ),
        pytest.param([(0, 0), (1, 1)], "10\t\n\t40", id="sparse-selection"),
    ],
)
def test_copy_design_matrix_selection(qtbot: QtBot, cells, expected):
    panel = DesignMatrixPanel(
        pl.DataFrame({"realization": [0, 1], "a": [10, 30], "b": [20, 40]}),
        "test",
    )
    qtbot.addWidget(panel)
    table = panel.findChild(QTableView)
    assert table is not None
    selection = table.selectionModel()
    assert selection is not None
    clipboard = QApplication.clipboard()
    assert clipboard is not None
    previous = clipboard.text()
    try:
        clipboard.setText("old value")
        for row, column in cells:
            selection.select(
                panel.model.index(row, column), QItemSelectionModel.SelectionFlag.Select
            )
        panel.show()
        table.setFocus()
        sequence = QKeySequence(QKeySequence.StandardKey.Copy)
        qtbot.keySequence(table, sequence)
        assert clipboard.text() == expected
    finally:
        clipboard.setText(previous)
