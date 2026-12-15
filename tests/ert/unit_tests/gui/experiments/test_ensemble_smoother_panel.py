from PyQt6.QtWidgets import QComboBox
from pytestqt.qtbot import QtBot

from ert.config import GenKwConfig
from ert.config.analysis_config import AnalysisConfig
from ert.config.distribution import RawSettings
from ert.config.parameter_config import LocalizationType
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.experiments._update_strategy_summary_widget import (
    UpdateStrategySummaryWidget,
)
from ert.gui.experiments.ensemble_smoother_panel import EnsembleSmootherPanel
from ert.mode_definitions import ES_MDA_MODE

from .conftest import MockStorage


def _create_panel(qtbot: QtBot, num_realizations: int = 3) -> EnsembleSmootherPanel:
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    panel = EnsembleSmootherPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[
            GenKwConfig(
                name="configured",
                distribution=RawSettings(),
                update_strategy=LocalizationType.GLOBAL,
            )
        ],
        runpath="",
        notifier=notifier,
        active_realizations=[True] * num_realizations,
        config_num_realization=num_realizations,
    )
    qtbot.addWidget(panel)
    return panel


def test_that_ensemble_smoother_panel_runs_es_mda_with_a_single_unit_weight(
    qtbot: QtBot,
):
    arguments = _create_panel(qtbot).get_experiment_arguments()

    assert arguments.mode == ES_MDA_MODE
    assert arguments.weights == "1"
    assert arguments.prior_ensemble_id is None


def test_that_update_strategy_chosen_in_summary_is_used_in_experiment_arguments(
    qtbot: QtBot,
):
    panel = _create_panel(qtbot)
    summary = panel.findChild(UpdateStrategySummaryWidget)
    assert summary is not None
    selector = summary.cellWidget(0, 0)
    assert isinstance(selector, QComboBox)

    selector.setCurrentIndex(selector.findData(LocalizationType.ADAPTIVE))

    assert (
        panel.get_experiment_arguments().parameter_configuration[0].update_strategy
        == LocalizationType.ADAPTIVE
    )


def test_that_default_correlation_threshold_follows_typed_active_realizations(
    qtbot: QtBot,
):
    panel = _create_panel(qtbot, num_realizations=100)
    calculation = panel._analysis_module_edit.variables_panel.auto_threshold_checkbox
    assert calculation.text() == "Use auto threshold: 0.3 for N=100"

    panel._active_realizations_field.selectAll()
    qtbot.keyClicks(panel._active_realizations_field, "0-24")

    assert calculation.text() == "Use auto threshold: 0.6 for N=25"
    assert panel.get_experiment_arguments().realizations == "0-24"


def test_that_invalid_active_realizations_keep_the_last_default_correlation_threshold(
    qtbot: QtBot,
):
    panel = _create_panel(qtbot, num_realizations=100)
    calculation = panel._analysis_module_edit.variables_panel.auto_threshold_checkbox

    panel._active_realizations_field.setText("0-24")
    panel._active_realizations_field.setText("0-")

    assert calculation.text() == "Use auto threshold: 0.6 for N=25"


def test_that_configuration_is_invalid_while_truncation_text_is_outside_the_range(
    qtbot: QtBot,
):
    panel = _create_panel(qtbot)
    spinner = panel._analysis_module_edit.variables_panel.truncation_spinner
    assert panel.isConfigurationValid()

    spinner.selectAll()
    with qtbot.waitSignal(panel.experiment_configuration_changed):
        qtbot.keyClicks(spinner, "0.0005")

    assert not panel.isConfigurationValid()

    with qtbot.waitSignal(panel.experiment_configuration_changed):
        spinner.setValue(0.5)

    assert panel.isConfigurationValid()


def test_that_an_experiment_name_in_use_is_valid_and_sent_as_typed(qtbot: QtBot):
    panel = _create_panel(qtbot)
    panel.notifier.storage._setup_mocked_run("ensemble", "name_in_use", [])

    panel._experiment_name_field.setText("name_in_use")

    assert panel.isConfigurationValid()
    assert panel.get_experiment_arguments().experiment_name == "name_in_use"
