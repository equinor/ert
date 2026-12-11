from unittest.mock import Mock, patch

import pytest
from PyQt6.QtWidgets import QMessageBox

import ert.gui
from ert.config import ErtConfig
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.ertwidgets import Suggestor
from ert.gui.experiments import ExperimentPanel
from ert.gui.experiments.sample_parameters_panel import (
    SampleParameters,
    SampleParametersPanel,
)
from ert.gui.main import GUILogHandler
from ert.gui.tools.manage_experiments import ManageExperimentsPanel
from ert.gui.tools.manage_experiments.storage_widget import StorageWidget
from tests.ert.ui_tests.gui.conftest import get_child, start_utility_action


@pytest.fixture
def poly_gui(qtbot):
    args = Mock()
    args.config = "poly.ert"
    gui, *_ = ert.gui.main._start_initial_gui_window(args, GUILogHandler())
    qtbot.addWidget(gui)
    return gui


def select_sample_parameters(gui) -> tuple[ExperimentPanel, SampleParametersPanel]:
    experiment_panel = get_child(gui, ExperimentPanel)
    experiment_panel._experiment_type_combo.setCurrentText(
        SampleParameters.display_name()
    )
    return experiment_panel, get_child(experiment_panel, SampleParametersPanel)


@pytest.mark.usefixtures("copy_poly_case")
def test_that_pressing_start_with_sample_parameters_samples_into_a_new_ensemble(
    qtbot, poly_gui
):
    experiment_panel, panel = select_sample_parameters(poly_gui)
    panel._experiment_name_field.setText("my_experiment")
    panel._ensemble_name_field.setText("my_ensemble")
    panel._active_realizations_field.setText("0-2")
    ert_changed = Mock()
    poly_gui.notifier.ertChanged.connect(ert_changed)

    with patch.object(QMessageBox, "information") as information:
        start_utility_action(qtbot, experiment_panel)

    information.assert_called_once()
    ert_changed.assert_called_once()
    experiment = poly_gui.notifier.storage.get_experiment_by_name("my_experiment")
    ensemble = experiment.get_ensemble_by_name("my_ensemble")
    assert ensemble.get_realization_mask_with_parameters().nonzero()[0].tolist() == [
        0,
        1,
        2,
    ]
    assert panel._experiment_name_field.placeholderText() == "sample_parameters"


@pytest.mark.usefixtures("copy_poly_case")
def test_that_sample_parameters_is_invalid_with_an_improper_ensemble_name(poly_gui):
    experiment_panel, panel = select_sample_parameters(poly_gui)
    panel._ensemble_name_field.setText("invalid name")
    assert not panel.isConfigurationValid()
    assert not experiment_panel.run_button.isEnabled()


@pytest.mark.usefixtures("copy_poly_case")
def test_that_a_storage_write_error_in_sample_parameters_is_shown_to_the_user(
    qtbot, poly_gui
):
    experiment_panel, _ = select_sample_parameters(poly_gui)
    with (
        patch(
            "ert.gui.experiments.sample_parameters_panel.open_storage",
            side_effect=OSError("disk full"),
        ),
        patch.object(QMessageBox, "information") as information,
        patch.object(Suggestor, "show") as show_suggestor,
    ):
        start_utility_action(qtbot, experiment_panel)

    show_suggestor.assert_called_once()
    information.assert_not_called()


@pytest.mark.usefixtures("copy_poly_case")
def test_that_manage_experiments_panel_lists_sampled_experiments(qtbot, poly_gui):
    experiment_panel, panel = select_sample_parameters(poly_gui)
    panel._experiment_name_field.setText("my_experiment")
    with patch.object(QMessageBox, "information"):
        start_utility_action(qtbot, experiment_panel)

    manage_panel = ManageExperimentsPanel(poly_gui.ert_config, poly_gui.notifier)
    qtbot.addWidget(manage_panel)

    model = get_child(manage_panel, StorageWidget)._tree_view.model()
    experiment_names = {model.index(row, 0).data() for row in range(model.rowCount())}
    assert "my_experiment" in experiment_names


@pytest.mark.usefixtures("copy_poly_case")
def test_that_sample_parameters_can_be_retried_with_the_same_names_after_failing(
    qtbot,
):
    config = ErtConfig.from_file("poly.ert")
    notifier = ErtNotifier()
    notifier.set_storage(str(config.ens_path))
    panel = SampleParametersPanel(config, notifier)
    qtbot.addWidget(panel)
    panel._experiment_name_field.setText("my_experiment")
    panel._ensemble_name_field.setText("my_ensemble")

    with (
        patch(
            "ert.gui.experiments.sample_parameters_panel.sample_prior",
            side_effect=ValueError("sampling failed"),
        ),
        pytest.raises(ValueError, match="sampling failed"),
    ):
        panel.create_task().run()

    notifier.storage.reload()
    assert not list(notifier.storage.ensembles)

    panel.create_task().run()

    notifier.storage.reload()
    ensemble = notifier.storage.get_experiment_by_name(
        "my_experiment"
    ).get_ensemble_by_name("my_ensemble")
    assert ensemble.get_realization_mask_with_parameters().all()
