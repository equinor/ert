from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication, QComboBox
from pytestqt.qtbot import QtBot

from ert.config import GenKwConfig
from ert.config.parameter_config import (
    LocalizationType,
    ParameterConfig,
    ParameterType,
)
from ert.gui import eds_colors
from ert.gui.eds_theme import render_eds_stylesheet
from ert.gui.ertwidgets.models.parameter_configuration_state_model import (
    ParameterConfigurationStateModel,
)
from ert.gui.experiments._update_strategy_summary_widget import (
    UpdateStrategySummaryWidget,
    _summarize_parameters,
)


@pytest.mark.parametrize(
    ("entries", "rows"),
    [
        ([], []),
        (
            [
                ("surface", None, 1),
                ("gen_kw", LocalizationType.ADAPTIVE, 2),
                ("field", LocalizationType.DISTANCE, 1),
                ("gen_kw", LocalizationType.GLOBAL, 3),
                ("gen_kw", None, 1),
            ],
            [
                ("Adaptive", "GenKW", "2"),
                ("Distance", "Field", "1"),
                ("Global", "GenKW", "3"),
                ("Non-updatable", "GenKW", "1"),
                ("Non-updatable", "Surface", "1"),
            ],
        ),
        (
            [("gen_kw", LocalizationType.GLOBAL, 10_000)],
            [("Global", "GenKW", "10,000")],
        ),
        (
            [("custom<type>", None, 1)],
            [("Non-updatable", "custom<type>", "1")],
        ),
    ],
)
def test_that_strategy_summary_orders_counts_lexicographically_by_strategy_and_type(
    entries: list[tuple[str, LocalizationType | None, int]],
    rows: list[tuple[str, str, str]],
):
    configs = []
    for param_type, strategy, count in entries:
        config = MagicMock(spec=ParameterConfig)
        config.type = param_type
        config.update_strategy = strategy
        config.__len__.return_value = 100
        configs.extend([config] * count)

    assert _summarize_parameters(iter(configs)) == rows


def _parameter(
    update_strategy: LocalizationType | None = LocalizationType.GLOBAL,
) -> GenKwConfig:
    return GenKwConfig(
        name="parameter",
        distribution={"name": "uniform", "min": 0, "max": 1},
        update_strategy=update_strategy,
    )


def _rows(widget: UpdateStrategySummaryWidget) -> list[tuple[str, ...]]:
    return [
        tuple(widget.item(row, column).text() for column in range(widget.columnCount()))
        for row in range(widget.rowCount())
    ]


def test_that_strategy_summary_widget_refreshes_rows_when_parameter_state_changes(
    qtbot: QtBot,
):
    state = ParameterConfigurationStateModel([_parameter()])
    widget = UpdateStrategySummaryWidget(state)
    qtbot.addWidget(widget)
    assert _rows(widget) == [("Global", "GenKW", "1")]

    state.apply_update_strategies({ParameterType.GEN_KW: LocalizationType.ADAPTIVE})
    assert _rows(widget) == [("Adaptive", "GenKW", "1")]

    state.select_prior([_parameter(update_strategy=None)])
    assert _rows(widget) == [("Non-updatable", "GenKW", "1")]

    state.select_prior([])
    assert _rows(widget) == []

    state.deselect_prior()
    assert _rows(widget) == [("Adaptive", "GenKW", "1")]


def _strategy_selector(widget: UpdateStrategySummaryWidget) -> QComboBox | None:
    return widget.findChild(QComboBox, ParameterType.GEN_KW)


@pytest.mark.parametrize("parameter_type", list(ParameterType))
def test_that_strategy_selector_only_offers_supported_localization_types(
    qtbot: QtBot, parameter_type: ParameterType
):
    config = MagicMock(spec=ParameterConfig)
    config.type = parameter_type
    config.update_strategy = LocalizationType.GLOBAL
    config.__len__.return_value = 1
    widget = UpdateStrategySummaryWidget(ParameterConfigurationStateModel([config]))
    qtbot.addWidget(widget)

    selector = widget.findChild(QComboBox, parameter_type)
    assert selector is not None

    offered = {selector.itemData(index) for index in range(selector.count())}
    assert offered == set(parameter_type.supported_localization_types)


def test_that_choosing_a_strategy_in_the_summary_applies_it_to_the_parameters(
    qtbot: QtBot,
):
    state = ParameterConfigurationStateModel([_parameter()])
    widget = UpdateStrategySummaryWidget(state)
    qtbot.addWidget(widget)
    selector = _strategy_selector(widget)
    assert selector is not None

    selector.setCurrentIndex(selector.findData(LocalizationType.ADAPTIVE))

    assert state.update_strategies == {ParameterType.GEN_KW: LocalizationType.ADAPTIVE}
    assert _rows(widget) == [("Adaptive", "GenKW", "1")]


@pytest.mark.parametrize("dark_mode", [False, True])
def test_that_themed_strategy_popup_keeps_all_options_visible_after_selection(
    qtbot: QtBot, qapp: QApplication, monkeypatch: pytest.MonkeyPatch, dark_mode: bool
):
    monkeypatch.setattr("ert.gui.eds_theme.is_dark_mode", lambda: dark_mode)
    original_stylesheet = qapp.styleSheet()
    try:
        qapp.setStyleSheet(render_eds_stylesheet())
        state = ParameterConfigurationStateModel([_parameter()])
        widget = UpdateStrategySummaryWidget(state)
        qtbot.addWidget(widget)
        widget.show()
        qtbot.waitExposed(widget)

        for strategy in (
            LocalizationType.ADAPTIVE,
            LocalizationType.GLOBAL,
            LocalizationType.ADAPTIVE,
        ):
            selector = widget.cellWidget(0, 0)
            assert isinstance(selector, QComboBox)
            selector.showPopup()
            view = selector.view()
            for index in range(selector.count()):
                item_rect = view.visualRect(view.model().index(index, 0))
                assert item_rect.top() >= 0
                assert item_rect.bottom() < view.viewport().height()

            target = view.model().index(selector.findData(strategy), 0)
            center = view.visualRect(target).center()
            with qtbot.waitSignal(selector.destroyed):
                qtbot.mouseMove(view.viewport(), center)
                qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
            assert state.update_strategies == {ParameterType.GEN_KW: strategy}
            assert _rows(widget) == [(strategy.value.capitalize(), "GenKW", "1")]
    finally:
        qapp.setStyleSheet(original_stylesheet)


def test_that_strategy_cannot_be_chosen_in_the_summary_when_a_prior_is_selected(
    qtbot: QtBot,
):
    state = ParameterConfigurationStateModel([_parameter()])
    widget = UpdateStrategySummaryWidget(state)
    qtbot.addWidget(widget)
    state.select_prior([_parameter(LocalizationType.DISTANCE)])

    assert widget.cellWidget(0, 0) is None
    assert _rows(widget) == [("Distance", "GenKW", "1")]
    assert widget.item(0, 0).toolTip()


def test_that_strategy_selector_covers_the_cell_text_with_an_opaque_background(
    qtbot: QtBot,
):
    widget = UpdateStrategySummaryWidget(
        ParameterConfigurationStateModel([_parameter()])
    )
    qtbot.addWidget(widget)
    widget.setStyleSheet(render_eds_stylesheet())
    widget.show()

    selector = _strategy_selector(widget)
    assert selector is not None
    pixel = selector.grab().toImage().pixelColor(2, selector.height() // 2)

    assert pixel == QColor(eds_colors.INPUT_BACKGROUND)


def test_that_strategy_selector_is_not_clipped_by_the_cell(qtbot: QtBot):
    widget = UpdateStrategySummaryWidget(
        ParameterConfigurationStateModel([_parameter()])
    )
    qtbot.addWidget(widget)
    widget.setStyleSheet(render_eds_stylesheet())
    widget.show()
    qtbot.waitExposed(widget)

    selector = _strategy_selector(widget)
    assert selector is not None
    assert selector.width() >= selector.sizeHint().width()
    assert selector.height() <= widget.rowHeight(0)
