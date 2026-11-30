import math

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QToolTip
from pytestqt.qtbot import QtBot

from ert.config import ESSettings
from ert.gui.ertwidgets.analysismoduleedit import AnalysisModuleEdit


@pytest.fixture
def es_settings() -> ESSettings:
    settings = ESSettings()
    settings.localization_correlation_threshold = 0.5
    settings.enkf_truncation = 0.2
    return settings


def _create_analysis_module_edit(
    qtbot: QtBot, es_settings: ESSettings, ensemble_size: int = 10
) -> AnalysisModuleEdit:
    widget = AnalysisModuleEdit(es_settings=es_settings, ensemble_size=ensemble_size)
    qtbot.addWidget(widget)
    return widget


def test_that_editing_spinners_writes_to_es_settings(
    qtbot: QtBot, es_settings: ESSettings
):
    panel = _create_analysis_module_edit(qtbot, es_settings).variables_panel

    panel.threshold_spinner.setValue(0.7)
    panel.truncation_spinner.setValue(0.3)

    assert es_settings.localization_correlation_threshold == pytest.approx(0.7)
    assert es_settings.enkf_truncation == pytest.approx(0.3)


def test_that_refresh_shows_changes_made_to_es_settings_elsewhere(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings)

    es_settings.localization_correlation_threshold = 0.8
    es_settings.enkf_truncation = 0.4
    widget.refresh()

    assert math.isclose(widget.variables_panel.threshold_spinner.value(), 0.8)
    assert math.isclose(widget.variables_panel.truncation_spinner.value(), 0.4)


def _default_text(ensemble_size: int) -> str:
    default = ESSettings.default_correlation_threshold(ensemble_size)
    return f"Use auto threshold: {default:.3g} for N={ensemble_size}"


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    initial_ensemble_size=st.integers(min_value=1, max_value=10_000),
    new_ensemble_size=st.integers(min_value=1, max_value=10_000),
)
def test_that_unset_correlation_threshold_shows_default_for_ensemble_size(
    qtbot: QtBot, initial_ensemble_size: int, new_ensemble_size: int
):
    settings = ESSettings()
    widget = _create_analysis_module_edit(
        qtbot, settings, ensemble_size=initial_ensemble_size
    )
    panel = widget.variables_panel

    assert panel.auto_threshold_checkbox.isChecked()
    assert not panel.threshold_spinner.isVisibleTo(panel)
    assert not panel.custom_threshold_label.isVisibleTo(panel)
    assert panel.auto_threshold_checkbox.text() == _default_text(initial_ensemble_size)

    widget.set_ensemble_size(new_ensemble_size)

    assert panel.auto_threshold_checkbox.text() == _default_text(new_ensemble_size)
    assert settings.localization_correlation_threshold is None


def test_that_set_correlation_threshold_is_shown_instead_of_the_default(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings, ensemble_size=100)

    assert not widget.variables_panel.auto_threshold_checkbox.isChecked()
    assert widget.variables_panel.threshold_spinner.isVisibleTo(widget.variables_panel)
    assert widget.variables_panel.threshold_spinner.value() == pytest.approx(0.5)
    assert widget.variables_panel.auto_threshold_checkbox.text() == _default_text(100)


def test_that_empty_manual_threshold_is_invalid_until_auto_is_selected(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings, ensemble_size=100)
    spinner = widget.variables_panel.threshold_spinner

    spinner.selectAll()
    qtbot.keyClick(spinner, Qt.Key.Key_Delete)

    assert es_settings.localization_correlation_threshold == pytest.approx(0.5)
    assert not widget.isValid()
    assert not widget.variables_panel.auto_threshold_checkbox.isChecked()

    widget.variables_panel.auto_threshold_checkbox.setChecked(True)

    assert es_settings.localization_correlation_threshold is None
    assert widget.isValid()
    assert not spinner.isVisibleTo(widget.variables_panel)


def test_that_typing_a_manual_correlation_threshold_updates_settings(qtbot: QtBot):
    settings = ESSettings()
    widget = _create_analysis_module_edit(qtbot, settings, ensemble_size=100)
    spinner = widget.variables_panel.threshold_spinner
    widget.variables_panel.auto_threshold_checkbox.setChecked(False)

    spinner.selectAll()
    qtbot.keyClicks(spinner, spinner.locale().toString(0.25))

    assert settings.localization_correlation_threshold == pytest.approx(0.25)


def test_that_a_negative_correlation_threshold_cannot_be_typed(qtbot: QtBot):
    settings = ESSettings()
    widget = _create_analysis_module_edit(qtbot, settings, ensemble_size=100)
    spinner = widget.variables_panel.threshold_spinner
    widget.variables_panel.auto_threshold_checkbox.setChecked(False)

    spinner.selectAll()
    qtbot.keyClicks(spinner, spinner.locale().toString(-0.5))

    assert spinner.value() == pytest.approx(0.5)
    assert settings.localization_correlation_threshold == pytest.approx(0.5)


def test_that_stepping_below_zero_manual_threshold_does_not_enable_auto(
    qtbot: QtBot, es_settings: ESSettings
):
    es_settings.localization_correlation_threshold = 0.05
    widget = _create_analysis_module_edit(qtbot, es_settings, ensemble_size=100)
    spinner = widget.variables_panel.threshold_spinner

    spinner.stepDown()
    assert es_settings.localization_correlation_threshold == pytest.approx(0.0)

    spinner.stepDown()
    assert es_settings.localization_correlation_threshold == pytest.approx(0.0)
    assert not widget.variables_panel.auto_threshold_checkbox.isChecked()

    spinner.stepUp()
    assert es_settings.localization_correlation_threshold == pytest.approx(0.1)


@pytest.mark.parametrize("ensemble_size", [9, 100, 10_000])
def test_that_first_manual_threshold_uses_the_current_auto_calculation(
    qtbot: QtBot, ensemble_size: int
):
    settings = ESSettings()
    widget = _create_analysis_module_edit(qtbot, settings, ensemble_size=100)
    widget.set_ensemble_size(ensemble_size)
    panel = widget.variables_panel

    panel.auto_threshold_checkbox.setChecked(False)

    expected = ESSettings.default_correlation_threshold(ensemble_size)
    assert panel.threshold_spinner.isVisibleTo(panel)
    assert panel.custom_threshold_label.isVisibleTo(panel)
    assert panel.auto_threshold_checkbox.isVisibleTo(panel)
    assert panel.threshold_spinner.value() == pytest.approx(expected)
    assert settings.localization_correlation_threshold == pytest.approx(expected)


def test_that_manual_threshold_is_restored_after_auto_and_ensemble_size_changes(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings, ensemble_size=100)
    panel = widget.variables_panel
    panel.threshold_spinner.setValue(0.4)
    panel.auto_threshold_checkbox.setChecked(True)
    assert es_settings.localization_correlation_threshold is None

    N = 25
    widget.set_ensemble_size(N)

    assert panel.auto_threshold_checkbox.text() == _default_text(N)
    assert not panel.threshold_spinner.isVisibleTo(panel)
    panel.auto_threshold_checkbox.setChecked(False)
    assert panel.threshold_spinner.value() == pytest.approx(0.4)
    assert es_settings.localization_correlation_threshold == pytest.approx(0.4)


def test_that_refresh_updates_auto_controls_without_emitting_threshold_changes(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings, ensemble_size=100)
    panel = widget.variables_panel
    changes: list[float | None] = []
    panel.correlation_threshold_changed.connect(changes.append)

    es_settings.localization_correlation_threshold = None
    widget.refresh()
    assert panel.auto_threshold_checkbox.isChecked()
    assert not panel.threshold_spinner.isVisibleTo(panel)
    assert not panel.custom_threshold_label.isVisibleTo(panel)

    es_settings.localization_correlation_threshold = 0.8
    widget.refresh()
    assert not panel.auto_threshold_checkbox.isChecked()
    assert panel.threshold_spinner.value() == pytest.approx(0.8)
    assert panel.threshold_spinner.isVisibleTo(panel)
    assert panel.custom_threshold_label.isVisibleTo(panel)
    assert changes == []


@pytest.mark.parametrize("auto", [True, False])
def test_that_info_button_shows_the_current_default_tooltip_in_both_modes(
    qtbot: QtBot, auto: bool
):
    widget = _create_analysis_module_edit(qtbot, ESSettings(), ensemble_size=100)
    panel = widget.variables_panel
    panel.auto_threshold_checkbox.setChecked(auto)
    widget.show()
    qtbot.waitExposed(widget)

    assert panel.auto_threshold_checkbox.text() == _default_text(100)
    assert panel.custom_threshold_label.text() == "Use custom value:"
    assert panel.custom_threshold_label.isVisibleTo(panel) == (not auto)
    try:
        qtbot.mouseClick(panel.threshold_info_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(QToolTip.isVisible)
        assert "min(1, 3/&radic;N)" in QToolTip.text()
        assert "Select Use auto threshold" in QToolTip.text()
        assert "0.3 for the 100 active realizations" in QToolTip.text()
        assert "Realizations that fail" in QToolTip.text()

        widget.set_ensemble_size(42)
        assert (
            panel.auto_threshold_checkbox.text() == "Use auto threshold: 0.463 for N=42"
        )
        qtbot.mouseClick(panel.threshold_info_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(
            lambda: "0.463 for the 42 active realizations" in QToolTip.text()
        )
        assert QToolTip.text() == panel.threshold_info_button.toolTip()
    finally:
        QToolTip.hideText()


def test_that_showing_widget_picks_up_changes_made_to_es_settings(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings)

    es_settings.enkf_truncation = 0.4
    widget.show()

    assert math.isclose(widget.variables_panel.truncation_spinner.value(), 0.4)


@pytest.mark.parametrize("typed", ["", "0.0005", "0."])
def test_that_truncation_text_outside_the_range_is_invalid_and_not_stored(
    qtbot: QtBot, es_settings: ESSettings, typed: str
):
    widget = _create_analysis_module_edit(qtbot, es_settings)
    spinner = widget.variables_panel.truncation_spinner

    spinner.selectAll()
    with qtbot.waitSignal(widget.validity_changed):
        qtbot.keyClick(spinner, Qt.Key.Key_Delete)
        qtbot.keyClicks(spinner, typed)

    assert spinner.text() == typed
    assert es_settings.enkf_truncation == pytest.approx(0.2)
    assert not widget.isValid()
    assert spinner.property("invalid")
    assert (
        spinner.getValidationSupport()._validation_message
        == "Must be a number from 0.001 to 1."
    )


def test_that_completing_the_truncation_text_makes_it_valid_and_stored(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings)
    spinner = widget.variables_panel.truncation_spinner
    spinner.selectAll()
    qtbot.keyClicks(spinner, "0.")
    assert not widget.isValid()

    with qtbot.waitSignal(widget.validity_changed):
        qtbot.keyClicks(spinner, "5")

    assert widget.isValid()
    assert not spinner.property("invalid")
    assert es_settings.enkf_truncation == pytest.approx(0.5)


def test_that_leaving_invalid_truncation_text_restores_the_stored_value(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings)
    spinner = widget.variables_panel.truncation_spinner
    spinner.selectAll()
    qtbot.keyClick(spinner, Qt.Key.Key_Delete)

    qtbot.keyClick(spinner, Qt.Key.Key_Return)

    assert spinner.text() == "0.2"
    assert widget.isValid()


def test_that_refresh_replaces_invalid_truncation_text_with_the_stored_value(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings)
    spinner = widget.variables_panel.truncation_spinner
    spinner.selectAll()
    qtbot.keyClick(spinner, Qt.Key.Key_Delete)

    widget.refresh()

    assert spinner.text() == "0.2"
    assert widget.isValid()
