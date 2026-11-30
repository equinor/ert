import math

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PyQt6.QtCore import Qt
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
    return f"Auto: {default:.3g} for N={ensemble_size}"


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
    spinner = widget.variables_panel.threshold_spinner

    assert spinner.text() == _default_text(initial_ensemble_size)

    widget.set_ensemble_size(new_ensemble_size)

    assert spinner.text() == _default_text(new_ensemble_size)
    assert settings.localization_correlation_threshold is None


def test_that_set_correlation_threshold_is_shown_instead_of_the_default(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings, ensemble_size=100)

    assert widget.variables_panel.threshold_spinner.text() == "0.5"


def test_that_removing_the_correlation_threshold_text_selects_the_default(
    qtbot: QtBot, es_settings: ESSettings
):
    widget = _create_analysis_module_edit(qtbot, es_settings, ensemble_size=100)
    spinner = widget.variables_panel.threshold_spinner

    spinner.selectAll()
    qtbot.keyClick(spinner, Qt.Key.Key_Delete)

    assert es_settings.localization_correlation_threshold is None
    line_edit = spinner.lineEdit()
    assert line_edit is not None
    assert line_edit.placeholderText() == "Auto: 0.3 for N=100"

    spinner.interpretText()

    assert spinner.text() == "Auto: 0.3 for N=100"


def test_that_typing_a_correlation_threshold_replaces_the_default(qtbot: QtBot):
    settings = ESSettings()
    widget = _create_analysis_module_edit(qtbot, settings, ensemble_size=100)
    spinner = widget.variables_panel.threshold_spinner

    spinner.selectAll()
    qtbot.keyClicks(spinner, "0.25")

    assert settings.localization_correlation_threshold == pytest.approx(0.25)


def test_that_a_negative_correlation_threshold_cannot_be_typed(qtbot: QtBot):
    settings = ESSettings()
    widget = _create_analysis_module_edit(qtbot, settings, ensemble_size=100)
    spinner = widget.variables_panel.threshold_spinner

    spinner.selectAll()
    qtbot.keyClicks(spinner, "-0.5")

    assert spinner.text() == "0.5"
    assert settings.localization_correlation_threshold == pytest.approx(0.5)


def test_that_stepping_below_zero_correlation_threshold_selects_the_default(
    qtbot: QtBot, es_settings: ESSettings
):
    es_settings.localization_correlation_threshold = 0.05
    widget = _create_analysis_module_edit(qtbot, es_settings, ensemble_size=100)
    spinner = widget.variables_panel.threshold_spinner

    spinner.stepDown()
    assert es_settings.localization_correlation_threshold == pytest.approx(0.0)

    spinner.stepDown()
    assert es_settings.localization_correlation_threshold is None
    assert spinner.text() == "Auto: 0.3 for N=100"

    spinner.stepUp()
    assert es_settings.localization_correlation_threshold == pytest.approx(0.0)


def test_that_correlation_threshold_tooltip_explains_the_default(qtbot: QtBot):
    widget = _create_analysis_module_edit(qtbot, ESSettings(), ensemble_size=100)
    spinner = widget.variables_panel.threshold_spinner

    assert "min(1, 3/&radic;N)" in spinner.toolTip()
    assert "0.3 for the 100 active realizations" in spinner.toolTip()
    assert "Realizations that fail" in spinner.toolTip()

    widget.set_ensemble_size(9)

    assert "1 for the 9 active realizations" in spinner.toolTip()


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
