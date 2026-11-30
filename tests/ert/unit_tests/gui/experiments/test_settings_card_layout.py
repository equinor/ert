from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from ert.gui.ertwidgets.card import Card
from ert.gui.experiments.experiment_config_panel import ExperimentConfigPanel
from ert.gui.summarypanel import SummaryPanel
from ert.run_models import MultipleDataAssimilation


@pytest.mark.parametrize("mode", ["three", "hidden-third", "no-accordions"])
def test_that_settings_card_edges_align_with_summary_cards(qtbot: QtBot, mode: str):
    window = QWidget()
    qtbot.addWidget(window)
    layout = QVBoxLayout(window)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(Card.SPACING)
    settings = ExperimentConfigPanel(MultipleDataAssimilation)
    settings.common_layout.addRow(QLabel("Main"))
    settings.options_layout.addRow(QLabel("Options"))
    if mode == "three":
        settings.update_settings_layout.addRow(QLabel("Update"))
    settings.build_layout(accordions=mode != "no-accordions")
    summary = SummaryPanel(MagicMock())
    layout.addWidget(settings)
    layout.addWidget(summary)
    window.show()
    qtbot.waitExposed(window)
    settings_layout = settings.layout()
    summary_layout = summary.layout()
    assert isinstance(settings_layout, QGridLayout)
    assert isinstance(summary_layout, QHBoxLayout)

    def edges_align() -> bool:
        for column in range(3 if mode == "three" else 2):
            settings_item = settings_layout.itemAtPosition(0, column)
            summary_item = summary_layout.itemAt(column)
            assert settings_item is not None
            assert summary_item is not None
            settings_card = settings_item.widget()
            summary_card = summary_item.widget()
            assert settings_card is not None
            assert summary_card is not None
            if (
                settings_card.mapTo(window, QPoint()).x(),
                settings_card.width(),
            ) != (
                summary_card.mapTo(window, QPoint()).x(),
                summary_card.width(),
            ):
                return False
        return True

    for width in (900, 901, 1001):
        window.resize(width, 500)
        qtbot.waitUntil(edges_align)
