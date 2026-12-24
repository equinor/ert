from unittest.mock import Mock, patch

import pytest
from PyQt6.QtWidgets import QMessageBox

import ert.gui
from ert.config import ErtConfig
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.ertwidgets import Suggestor
from ert.gui.ertwidgets.chip import DataSource
from ert.gui.experiments import ExperimentPanel
from ert.gui.experiments.read_responses_from_runpath_panel import (
    ReadResponsesFromRunpath,
    ReadResponsesFromRunpathPanel,
)
from ert.gui.experiments.sample_parameters_panel import (
    SampleParameters,
    SampleParametersPanel,
)
from ert.gui.main import GUILogHandler
from tests.ert.ui_tests.gui.conftest import get_child, start_utility_action


@pytest.fixture
def poly_gui_with_ensemble(qtbot, copy_poly_case):
    args = Mock()
    args.config = "poly.ert"
    gui, *_ = ert.gui.main._start_initial_gui_window(args, GUILogHandler())
    qtbot.addWidget(gui)
    experiment_panel = get_child(gui, ExperimentPanel)
    experiment_panel._experiment_type_combo.setCurrentText(
        SampleParameters.display_name()
    )
    sample_panel = get_child(experiment_panel, SampleParametersPanel)
    sample_panel._ensemble_name_field.setText("my_ensemble")
    with patch.object(QMessageBox, "information"):
        start_utility_action(qtbot, experiment_panel)
    return gui


def select_read_responses(gui) -> tuple[ExperimentPanel, ReadResponsesFromRunpathPanel]:
    experiment_panel = get_child(gui, ExperimentPanel)
    experiment_panel._experiment_type_combo.setCurrentText(
        ReadResponsesFromRunpath.display_name()
    )
    return experiment_panel, get_child(experiment_panel, ReadResponsesFromRunpathPanel)


def test_that_the_summary_shows_the_stored_settings_of_the_target_ensemble(
    poly_gui_with_ensemble,
):
    experiment_panel, _ = select_read_responses(poly_gui_with_ensemble)
    summary = experiment_panel.configuration_summary
    for card in (summary.parameters_card, summary.observations_card):
        assert card.chip.source == DataSource.SELECTED_ENSEMBLE
        full_text = card.chip.toolTip() or card.chip.text()
        assert full_text == "From sample_parameters : my_ensemble"


def test_that_read_responses_from_runpath_loads_from_the_edited_runpath(
    qtbot, poly_gui_with_ensemble
):
    experiment_panel, panel = select_read_responses(poly_gui_with_ensemble)
    assert panel._experiment_name_label.text() == "sample_parameters"
    panel._runpath_field.setText("my_runpath/realization-<IENS>")
    panel._active_realizations_field.setText("0-2")
    assert experiment_panel.run_button.isEnabled()

    with (
        patch(
            "ert.gui.experiments.read_responses_from_runpath_panel."
            "load_parameters_and_responses_from_runpath",
            return_value=3,
        ) as load,
        patch.object(QMessageBox, "information") as information,
    ):
        start_utility_action(qtbot, experiment_panel)

    assert load.call_args.kwargs["runpath_format"] == "my_runpath/realization-<IENS>"
    assert load.call_args.kwargs["active_realizations"] == [0, 1, 2]
    assert load.call_args.kwargs["ensemble"].name == "my_ensemble"
    information.assert_called_once()


@pytest.mark.parametrize("loaded", [0, 1])
def test_that_a_warning_is_shown_when_not_all_realizations_are_read_from_runpath(
    qtbot, poly_gui_with_ensemble, loaded
):
    experiment_panel, _ = select_read_responses(poly_gui_with_ensemble)
    with (
        patch(
            "ert.gui.experiments.read_responses_from_runpath_panel."
            "load_parameters_and_responses_from_runpath",
            return_value=loaded,
        ),
        patch.object(QMessageBox, "information") as information,
        patch.object(Suggestor, "show") as show_suggestor,
    ):
        start_utility_action(qtbot, experiment_panel)

    show_suggestor.assert_called_once()
    information.assert_not_called()


def test_that_read_responses_from_runpath_requires_iens_in_the_runpath(
    poly_gui_with_ensemble,
):
    experiment_panel, panel = select_read_responses(poly_gui_with_ensemble)
    panel._runpath_field.setText("my_runpath/realization")
    assert not panel.isConfigurationValid()
    assert not experiment_panel.run_button.isEnabled()


def test_that_a_configured_runpath_without_iens_is_invalid(qtbot, tmp_path):
    config = ErtConfig.from_file_contents(
        "NUM_REALIZATIONS 2\nRUNPATH out/realization/iter-<ITER>\n"
    )
    notifier = ErtNotifier()
    notifier.set_storage(str(tmp_path / "storage"))
    panel = ReadResponsesFromRunpathPanel(config, notifier)
    qtbot.addWidget(panel)
    assert panel._runpath_field.text().endswith("out/realization/iter-0")
    assert not panel._runpath_field.isValid()


def test_that_runpath_realizations_follow_the_selected_ensemble(qtbot, tmp_path):
    config = ErtConfig.from_file_contents(
        "NUM_REALIZATIONS 4\nRUNPATH out/realization-<IENS>\n"
    )
    notifier = ErtNotifier()
    notifier.set_storage(str(tmp_path / "storage"))
    panel = ReadResponsesFromRunpathPanel(config, notifier)
    qtbot.addWidget(panel)
    field = panel._active_realizations_field
    assert not panel.isConfigurationValid()

    with notifier.write_storage() as storage:
        experiment = storage.create_experiment()
        small = experiment.create_ensemble(name="small", ensemble_size=3)
        large = experiment.create_ensemble(name="large", ensemble_size=5)
        small_id, large_id = str(small.id), str(large.id)

    selector = panel._ensemble_selector
    for ensemble_id, size in [(small_id, 3), (large_id, 5), (small_id, 3)]:
        selector.setCurrentIndex(selector.findData(ensemble_id))
        assert field.text() == f"0-{size - 1}"
        assert panel.isConfigurationValid()
        with patch(
            "ert.gui.experiments.read_responses_from_runpath_panel."
            "load_parameters_and_responses_from_runpath",
            return_value=size,
        ) as load:
            panel.create_task().run()
        assert load.call_args.kwargs["active_realizations"] == list(range(size))

        field.setText(str(size))
        assert not panel.isConfigurationValid()
        field.setText(str(size - 1))
        assert panel.isConfigurationValid()
