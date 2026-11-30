import pytest
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QLabel
from pytestqt.qtbot import QtBot

from ert.gui import eds_colors
from ert.gui.eds_theme import render_eds_stylesheet
from ert.gui.ertwidgets.accordion import Accordion


def test_that_toggling_accordion_header_shows_and_hides_content_and_emits_toggled(
    qtbot: QtBot,
):
    accordion = Accordion("Options", QLabel("content"), expanded=False)
    qtbot.addWidget(accordion)
    accordion.show()
    toggled: list[bool] = []
    accordion.toggled.connect(toggled.append)
    assert accordion.content.isHidden()

    accordion.header.click()
    assert accordion.content.isVisible()

    accordion.header.click()
    assert accordion.content.isHidden()
    assert toggled == [True, False]


def test_that_accordion_is_expanded_by_default(qtbot: QtBot):
    accordion = Accordion("Options", QLabel("content"))
    qtbot.addWidget(accordion)
    accordion.show()

    assert accordion.header.isChecked()
    assert accordion.content.isVisible()


@pytest.mark.parametrize("dark_mode", [False, True])
def test_that_accordion_headers_keep_interactive_colors_when_collapsed(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, dark_mode: bool
):
    monkeypatch.setattr("ert.gui.eds_theme.is_dark_mode", lambda: dark_mode)
    accordion = Accordion("Update settings", QLabel("content"), expanded=False)
    qtbot.addWidget(accordion)
    accordion.setStyleSheet(render_eds_stylesheet())
    accordion.show()
    qtbot.waitExposed(accordion)
    accent = QColor(
        eds_colors.DARK_COLORS["MEDIUM_GREEN"] if dark_mode else eds_colors.MEDIUM_GREEN
    )

    for expanded in (False, True, False):
        accordion.header.setChecked(expanded)
        image = accordion.header.grab().toImage()
        assert accordion.header.palette().color(QPalette.ColorRole.ButtonText) == accent
        assert image.pixelColor(image.width() // 2, image.height() - 1) == accent
