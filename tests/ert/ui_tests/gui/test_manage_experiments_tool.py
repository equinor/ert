import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QPushButton,
    QTableWidget,
    QTextEdit,
)

from ert.analysis.event import (
    AnalysisCompleteEvent,
    AnalysisDataEvent,
    AnalysisErrorEvent,
    DataSection,
)
from ert.config import ErtConfig, SummaryConfig
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.experiments.view.update import ReportLogTable, UpdateLogTable
from ert.gui.tools.manage_experiments import ManageExperimentsPanel
from ert.gui.tools.manage_experiments.ensemble_widget import (
    EnsembleWidget,
    _EnsembleWidgetTabs,
)
from ert.gui.tools.manage_experiments.export_dialog import ExportDialog
from ert.gui.tools.manage_experiments.storage_info_widget import (
    _ExperimentWidget,
    _ExperimentWidgetTabs,
    _RealizationWidget,
    _WidgetType,
)
from ert.gui.tools.manage_experiments.storage_widget import StorageWidget
from ert.storage import (
    RealizationStorageState,
    Storage,
    open_storage,
)
from tests.ert.ui_tests.cli.analysis.test_adaptive_localization import (
    run_cli_single_update_with_case,
)
from tests.ert.unit_tests.gui.experiments.conftest import make_workflow_event

from .conftest import add_experiment_in_manage_experiment_dialog


def test_design_matrix_in_manage_experiments_panel(
    copy_poly_case_with_design_matrix, qtbot, use_tmpdir
):
    num_realizations = 10
    a_values = list(range(num_realizations))
    design_dict = {
        "REAL": list(range(num_realizations)),
        "a": a_values,
    }
    default_list = [["b", 1], ["c", 2]]
    copy_poly_case_with_design_matrix(design_dict, default_list)
    config = ErtConfig.from_file("poly.ert")
    notifier = ErtNotifier()
    notifier.set_storage(str(config.ens_path))
    assert config.ensemble_config.parameter_configuration == []
    assert config.analysis_config.design_matrix is not None

    with notifier.write_storage() as storage:
        storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    pc.model_dump(mode="json")
                    for pc in (
                        config.analysis_config.design_matrix.parameter_configurations
                    )
                ],
                "response_configuration": [
                    rc.model_dump(mode="json")
                    for rc in config.ensemble_config.response_configuration
                ],
            },
            name="my-experiment",
        ).create_ensemble(
            ensemble_size=config.runpath_config.num_realizations,
            name="my-design",
        )

    # Notifier storage is persistent, read-storage is not,
    # hence we get the ensemble from the read storage
    ensemble = notifier.storage.get_experiment_by_name(
        "my-experiment"
    ).get_ensemble_by_name("my-design")
    assert all(
        RealizationStorageState.UNDEFINED in s for s in ensemble.get_ensemble_state()
    )

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )
    qtbot.mouseClick(
        tool.findChild(QPushButton, name="initialize_from_scratch_button"),
        Qt.MouseButton.LeftButton,
    )
    assert (
        RealizationStorageState.PARAMETERS_LOADED in s
        for s in ensemble.get_ensemble_state()
    )

    params = ensemble.load_parameters("DESIGN_MATRIX").drop("realization")
    np.testing.assert_array_equal(params["a"].to_list(), a_values)
    np.testing.assert_array_equal(params["b"].to_list(), np.ones(num_realizations))
    np.testing.assert_array_equal(params["c"].to_list(), 2 * np.ones(num_realizations))

    add_experiment_in_manage_experiment_dialog(
        qtbot, tool, experiment_name="my-experiment-2", ensemble_name="my-design-2"
    )

    experiments = list(notifier.storage.experiments)
    assert len(experiments) == 2

    # The write-storage writes the experiments,
    # and the read-storage refreshes itself.
    # There is no guarantee that the experiment UUIDs are in order-of-creation
    # hence, we do not assert the order here
    assert {e.name for e in experiments} == {"my-experiment", "my-experiment-2"}
    exp2 = notifier.storage.get_experiment_by_name("my-experiment-2")
    ensemble = exp2.get_ensemble_by_name("my-design-2")
    for param in exp2.parameter_configuration.values():
        assert param.group_name == "DESIGN_MATRIX"
    assert {p.name for p in exp2.parameter_configuration.values()} == {"a", "b", "c"}
    assert all(
        RealizationStorageState.UNDEFINED in s for s in ensemble.get_ensemble_state()
    )


@pytest.mark.usefixtures("copy_poly_case")
def test_init_prior(qtbot):
    config = ErtConfig.from_file("poly.ert")
    config.random_seed = 1234
    notifier = ErtNotifier()
    notifier.set_storage(config.ens_path)

    with notifier.write_storage() as storage:
        ensemble = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    pc.model_dump(mode="json")
                    for pc in config.ensemble_config.parameter_configuration
                ],
                "response_configuration": [
                    rc.model_dump(mode="json")
                    for rc in config.ensemble_config.response_configuration
                ],
            },
            name="my-experiment",
        ).create_ensemble(
            ensemble_size=config.runpath_config.num_realizations,
            name="prior",
        )

        assert all(
            RealizationStorageState.UNDEFINED in s
            for s in ensemble.get_ensemble_state()
        )

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )
    qtbot.mouseClick(
        tool.findChild(QPushButton, name="initialize_from_scratch_button"),
        Qt.MouseButton.LeftButton,
    )
    assert (
        RealizationStorageState.PARAMETERS_LOADED in s
        for s in notifier.current_ensemble.get_ensemble_state()
    )
    assert notifier.current_ensemble.load_parameters_numpy(
        "COEFFS", np.arange(ensemble.ensemble_size)
    ).mean() == pytest.approx(0.0458710649708845)


@pytest.mark.usefixtures("copy_poly_case")
def test_that_init_updates_the_info_tab(qtbot):
    config = ErtConfig.from_file("poly.ert")
    notifier = ErtNotifier()
    notifier.set_storage(config.ens_path)
    ensemble_config = config.ensemble_config

    with notifier.write_storage() as storage:
        storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    pc.model_dump(mode="json")
                    for pc in ensemble_config.parameter_configuration
                ],
                "response_configuration": [
                    rc.model_dump(mode="json")
                    for rc in ensemble_config.response_configuration
                ],
                "observations": [
                    od.model_dump(mode="json") for od in config.observation_declarations
                ],
                "ert_templates": config.ert_templates,
            },
            name="my-experiment",
        ).create_ensemble(
            ensemble_size=config.runpath_config.num_realizations, name="default"
        )

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )

    html_edit = tool.findChild(QTextEdit, name="ensemble_state_text")
    assert not html_edit.toPlainText()

    # select the created ensemble
    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    model_index = storage_widget._tree_view.model().index(
        0, 0, storage_widget._tree_view.model().index(0, 0)
    )
    storage_widget._tree_view.setCurrentIndex(model_index)

    # select the correct tab
    ensemble_widget = tool.findChild(EnsembleWidget)
    ensemble_widget._current_tab_changed(1)

    assert "UNDEFINED" in html_edit.toPlainText()
    assert "RealizationStorageState.UNDEFINED" not in html_edit.toPlainText()

    # Change to the "initialize from scratch" tab
    tool.setCurrentIndex(1)
    qtbot.mouseClick(
        tool.findChild(QPushButton, name="initialize_from_scratch_button"),
        Qt.MouseButton.LeftButton,
    )

    # Change back to first tab
    tool.setCurrentIndex(0)
    ensemble_widget._current_tab_changed(1)
    assert "PARAMETERS_LOADED" in html_edit.toPlainText()
    assert "RealizationStorageState.PARAMETERS_LOADED" not in html_edit.toPlainText()

    # select the observation
    storage_info_widget = tool._storage_info_widget
    storage_info_widget._ensemble_widget._tab_widget.setCurrentIndex(
        _EnsembleWidgetTabs.OBSERVATIONS_TAB
    )
    observation_tree = storage_info_widget._ensemble_widget._observations_tree_widget
    model_index = observation_tree.model().index(
        0, 0, observation_tree.model().index(0, 0)
    )
    observation_tree.setCurrentIndex(model_index)
    assert (
        storage_info_widget._ensemble_widget._figure.axes[0].title.get_text()
        == "POLY_OBS"
    )


def test_experiment_view(
    qtbot, snake_oil_case_storage: ErtConfig, snake_oil_storage: Storage
):
    config = snake_oil_case_storage
    storage = snake_oil_storage

    notifier = ErtNotifier()
    notifier.set_storage(str(storage.path))

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )

    # select the experiment
    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    model_index = storage_widget._tree_view.model().index(0, 0)
    storage_widget._tree_view.setCurrentIndex(model_index)
    assert (
        tool._storage_info_widget._content_layout.currentIndex()
        == _WidgetType.EXPERIMENT_WIDGET
    )

    experiment_widget = tool._storage_info_widget._content_layout.currentWidget()
    assert isinstance(experiment_widget, _ExperimentWidget)
    assert experiment_widget._name_label.text()
    assert experiment_widget._uuid_label.text()
    assert experiment_widget._parameters_text_edit.toPlainText()
    assert experiment_widget._responses_text_edit.toPlainText()
    assert experiment_widget._observations_text_edit.toPlainText()


def test_ensemble_view(
    qtbot, snake_oil_case_storage: ErtConfig, snake_oil_storage: Storage
):
    config = snake_oil_case_storage
    storage = snake_oil_storage

    notifier = ErtNotifier()
    notifier.set_storage(str(storage.path))

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )

    # select the ensemble
    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    model_index = storage_widget._tree_view.model().index(
        0, 0, storage_widget._tree_view.model().index(0, 0)
    )
    storage_widget._tree_view.setCurrentIndex(model_index)
    assert (
        tool._storage_info_widget._content_layout.currentIndex()
        == _WidgetType.ENSEMBLE_WIDGET
    )

    ensemble_widget = tool._storage_info_widget._content_layout.currentWidget()
    assert isinstance(ensemble_widget, EnsembleWidget)
    assert ensemble_widget._name_label.text()
    assert ensemble_widget._uuid_label.text()
    assert not ensemble_widget._state_text_edit.toPlainText()

    ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.STATE_TAB)
    assert ensemble_widget._state_text_edit.toPlainText()

    ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.OBSERVATIONS_TAB)
    ensemble_widget._observations_tree_widget.expandAll()
    assert ensemble_widget._observations_tree_widget.topLevelItemCount() == 2
    assert ensemble_widget._observations_tree_widget.topLevelItem(0).childCount() == 4
    assert ensemble_widget._observations_tree_widget.topLevelItem(1).childCount() == 6

    # simulate clicking some different entries in observation list
    ensemble_widget._observations_tree_widget.currentItemChanged.emit(
        ensemble_widget._observations_tree_widget.topLevelItem(0).child(10), None
    )
    assert ensemble_widget._figure.get_axes()[0].get_title() == "WPR_DIFF_1"

    ensemble_widget._observations_tree_widget.currentItemChanged.emit(
        ensemble_widget._observations_tree_widget.topLevelItem(1).child(2), None
    )
    assert ensemble_widget._figure.get_axes()[0].get_title() == "WOPR_OP1_72"

    ensemble_widget._observations_tree_widget.currentItemChanged.emit(
        ensemble_widget._observations_tree_widget.topLevelItem(1).child(3), None
    )
    assert ensemble_widget._figure.get_axes()[0].get_title() == "WOPR_OP1_108"


@pytest.mark.usefixtures("copy_poly_case")
def test_ensemble_observations_view(qtbot):
    Path("observations").write_text(
        """GENERAL_OBSERVATION POLY_OBS {
        DATA       = POLY_RES;
        INDEX_LIST = 0,1,2,3,4;
        OBS_FILE   = poly_obs_data.txt;
    };
    GENERAL_OBSERVATION POLY_OBS1_1 {
        DATA       = POLY_RES1;
        INDEX_LIST = 0,1,2,3,4;
        OBS_FILE   = poly_obs_data1.txt;
    };
    GENERAL_OBSERVATION POLY_OBS1_2 {
        DATA       = POLY_RES2;
        INDEX_LIST = 0,1,2,3,4;
        OBS_FILE   = poly_obs_data2.txt;
    };
    """,
        encoding="utf-8",
    )

    Path("poly_eval.py").write_text(
        """#!/usr/bin/env python3
import json


def _load_coeffs(filename):
    with open(filename, encoding="utf-8") as f:
        return json.load(f)


def _evaluate(coeffs, x):
    return coeffs["a"]["value"] * x**2 + coeffs["b"]["value"] * x + coeffs["c"]["value"]


if __name__ == "__main__":
    coeffs = _load_coeffs("parameters.json")
    output = [_evaluate(coeffs, x) for x in range(10)]
    with open("poly.out", "w", encoding="utf-8") as f:
        f.write("\\n".join(map(str, output)))

    with open("poly.out1", "w", encoding="utf-8") as f:
        f.write("\\n".join(map(str, [x*2 for x in output])))

    with open("poly.out2", "w", encoding="utf-8") as f:
        f.write("\\n".join(map(str, [x*3 for x in output])))
""",
        encoding="utf-8",
    )

    shutil.copy("poly_obs_data.txt", "poly_obs_data1.txt")
    shutil.copy("poly_obs_data.txt", "poly_obs_data2.txt")

    Path("poly_localization_0.ert").write_text(
        """
        QUEUE_SYSTEM LOCAL
QUEUE_OPTION LOCAL MAX_RUNNING 2

RUNPATH poly_out/realization-<IENS>/iter-<ITER>

OBS_CONFIG observations
REALIZATION_MEMORY 50mb

NUM_REALIZATIONS 100
MIN_REALIZATIONS 1

GEN_KW COEFFS coeff_priors
GEN_DATA POLY_RES RESULT_FILE:poly.out
GEN_DATA POLY_RES1 RESULT_FILE:poly.out1
GEN_DATA POLY_RES2 RESULT_FILE:poly.out2

INSTALL_JOB poly_eval POLY_EVAL
FORWARD_MODEL poly_eval

ANALYSIS_SET_VAR PARAMETERS GEN_KW ADAPTIVE
ANALYSIS_SET_VAR STD_ENKF LOCALIZATION_CORRELATION_THRESHOLD 0.0

ANALYSIS_SET_VAR OBSERVATIONS AUTO_SCALE *
ANALYSIS_SET_VAR OBSERVATIONS AUTO_SCALE POLY_OBS1_*
""",
        encoding="utf-8",
    )

    prior_ens_id, _, _ = run_cli_single_update_with_case(
        "poly_localization_0.ert", "test_experiment"
    )
    config = ErtConfig.from_file("poly_localization_0.ert")

    notifier = ErtNotifier()
    with open_storage(config.ens_path, mode="r") as storage:
        notifier.set_storage(str(storage.path))

        tool = ManageExperimentsPanel(
            config, notifier, config.runpath_config.num_realizations
        )

        assert storage.get_ensemble(prior_ens_id).name

        # select the ensemble
        storage_widget = tool.findChild(StorageWidget)
        storage_widget._tree_view.expandAll()

        model = storage_widget._tree_view.model()
        experiment_index = model.index(0, 0)

        target_index = None
        for r in range(model.rowCount(experiment_index)):
            idx = model.index(r, 0, experiment_index)
            if model.data(idx, Qt.ItemDataRole.DisplayRole) == "iter-1":
                target_index = idx
                break
        assert target_index is not None
        storage_widget._tree_view.setCurrentIndex(target_index)
        assert (
            tool._storage_info_widget._content_layout.currentIndex()
            == _WidgetType.ENSEMBLE_WIDGET
        )

        ensemble_widget = tool._storage_info_widget._content_layout.currentWidget()
        assert isinstance(ensemble_widget, EnsembleWidget)
        assert ensemble_widget._name_label.text()
        assert ensemble_widget._uuid_label.text()
        assert not ensemble_widget._state_text_edit.toPlainText()

        ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.STATE_TAB)
        assert ensemble_widget._state_text_edit.toPlainText()

        ensemble_widget._tab_widget.setCurrentIndex(
            _EnsembleWidgetTabs.OBSERVATIONS_TAB
        )

        # Check that a scaled observation is plotted
        assert any(
            line
            for line in ensemble_widget._figure.get_axes()[0].get_lines()
            if "Scaled observation" in line.get_xdata()
        )


@pytest.mark.usefixtures("copy_poly_case")
def test_ensemble_observations_view_on_empty_ensemble(qtbot):
    config = ErtConfig.from_file("poly.ert")
    notifier = ErtNotifier()
    notifier.set_storage(config.ens_path)

    with notifier.write_storage() as storage:
        notifier.set_storage(str(storage.path))
        exp = storage.create_experiment(
            experiment_config={
                "response_configuration": [
                    SummaryConfig(keys=["*"]).model_dump(mode="json")
                ],
                "observations": [
                    {
                        "type": "summary_observation",
                        "name": "O4",
                        "key": "FOPR",
                        "date": "2000-01-01",
                        "value": 10.2,
                        "error": 0.1,
                    }
                ],
            }
        )

        exp.create_ensemble(
            name="test", ensemble_size=config.runpath_config.num_realizations
        )

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )

    # select the ensemble
    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    model_index = storage_widget._tree_view.model().index(
        0, 0, storage_widget._tree_view.model().index(0, 0)
    )
    storage_widget._tree_view.setCurrentIndex(model_index)
    assert (
        tool._storage_info_widget._content_layout.currentIndex()
        == _WidgetType.ENSEMBLE_WIDGET
    )

    ensemble_widget = tool._storage_info_widget._content_layout.currentWidget()
    assert isinstance(ensemble_widget, EnsembleWidget)
    assert ensemble_widget._name_label.text()
    assert ensemble_widget._uuid_label.text()
    assert not ensemble_widget._state_text_edit.toPlainText()

    ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.STATE_TAB)
    assert ensemble_widget._state_text_edit.toPlainText()

    ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.OBSERVATIONS_TAB)

    # Expect only one figure, the one for the observation
    assert len(ensemble_widget._figure.get_axes()) == 1


@pytest.fixture
def observations_of_ensemble_without_responses(
    qtbot, copy_poly_case
) -> ManageExperimentsPanel:
    config = ErtConfig.from_file("poly.ert")
    notifier = ErtNotifier()
    notifier.set_storage(config.ens_path)

    with notifier.write_storage() as storage:
        storage.create_experiment(
            experiment_config={
                "response_configuration": [
                    rc.model_dump(mode="json")
                    for rc in config.ensemble_config.response_configuration
                ],
                "observations": [
                    od.model_dump(mode="json") for od in config.observation_declarations
                ],
            }
        ).create_ensemble(name="default", ensemble_size=1)

    tool = ManageExperimentsPanel(config, notifier, 1)
    qtbot.addWidget(tool)
    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    model = storage_widget._tree_view.model()
    storage_widget._tree_view.setCurrentIndex(model.index(0, 0, model.index(0, 0)))
    tool.findChild(EnsembleWidget)._tab_widget.setCurrentIndex(
        _EnsembleWidgetTabs.OBSERVATIONS_TAB
    )
    return tool


def save_response_in_only_ensemble(notifier: ErtNotifier) -> None:
    with notifier.write_storage() as storage:
        (ensemble,) = storage.ensembles
        ensemble.save_response(
            "gen_data",
            pl.DataFrame(
                {
                    "response_key": "POLY_RES",
                    "report_step": pl.Series([0] * 10, dtype=pl.UInt16),
                    "index": pl.Series(range(10), dtype=pl.UInt16),
                    "values": pl.Series(range(10), dtype=pl.Float32),
                }
            ),
            0,
        )


def plotted_categories(tool: ManageExperimentsPanel) -> list[str]:
    (axes,) = tool.findChild(EnsembleWidget)._figure.get_axes()
    return [label.get_text() for label in axes.get_xticklabels()]


def test_that_observation_plot_shows_responses_saved_after_ensemble_was_selected(
    observations_of_ensemble_without_responses,
):
    tool = observations_of_ensemble_without_responses
    tool.show()
    assert plotted_categories(tool) == ["Observation"]

    save_response_in_only_ensemble(tool.notifier)

    assert plotted_categories(tool) == ["Observation", "Responses"]


def test_that_hidden_observation_plot_shows_saved_responses_when_shown(
    observations_of_ensemble_without_responses,
):
    tool = observations_of_ensemble_without_responses

    save_response_in_only_ensemble(tool.notifier)

    assert plotted_categories(tool) == ["Observation"]
    tool.show()
    assert plotted_categories(tool) == ["Observation", "Responses"]


def test_that_selected_observation_stays_selected_when_storage_changes(
    observations_of_ensemble_without_responses,
):
    tool = observations_of_ensemble_without_responses
    tool.show()
    observations = tool.findChild(EnsembleWidget)._observations_tree_widget
    observations.setCurrentItem(observations.topLevelItem(0).child(2))
    selected = observations.currentItem().text(0)

    save_response_in_only_ensemble(tool.notifier)

    assert observations.currentItem().text(0) == selected


def test_realization_view(
    qtbot, snake_oil_case_storage: ErtConfig, snake_oil_storage: Storage
):
    config = snake_oil_case_storage
    storage = snake_oil_storage

    notifier = ErtNotifier()
    notifier.set_storage(str(storage.path))

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )

    # select the realization
    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    model_index = storage_widget._tree_view.model().index(
        0,
        0,
        storage_widget._tree_view.model().index(
            0, 0, storage_widget._tree_view.model().index(0, 0)
        ),
    )
    storage_widget._tree_view.setCurrentIndex(model_index)
    assert (
        tool._storage_info_widget._content_layout.currentIndex()
        == _WidgetType.REALIZATION_WIDGET
    )

    realization_widget = tool._storage_info_widget._content_layout.currentWidget()
    assert type(realization_widget) is _RealizationWidget

    assert (
        realization_widget._state_label.text()
        == "Realization state: PARAMETERS_LOADED, RESPONSES_LOADED"
    )
    assert {"gen_data - RESPONSES_LOADED", "summary - RESPONSES_LOADED"}.issubset(
        set(realization_widget._response_text_edit.toPlainText().splitlines())
    )

    assert {
        "OP1_PERSISTENCE - PARAMETERS_LOADED",
        "OP1_OCTAVES - PARAMETERS_LOADED",
        "OP1_DIVERGENCE_SCALE - PARAMETERS_LOADED",
        "OP1_OFFSET - PARAMETERS_LOADED",
        "OP2_PERSISTENCE - PARAMETERS_LOADED",
        "OP2_OCTAVES - PARAMETERS_LOADED",
        "OP2_DIVERGENCE_SCALE - PARAMETERS_LOADED",
        "OP2_OFFSET - PARAMETERS_LOADED",
        "BPR_555_PERSISTENCE - PARAMETERS_LOADED",
        "BPR_138_PERSISTENCE - PARAMETERS_LOADED",
    } == set(realization_widget._parameter_text_edit.toPlainText().strip().splitlines())


def test_that_parameters_pane_is_populated_correctly(
    qtbot, snake_oil_case_storage: ErtConfig, snake_oil_storage: Storage
):
    config = snake_oil_case_storage
    storage = snake_oil_storage

    notifier = ErtNotifier()
    notifier.set_storage(str(storage.path))

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )

    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    model_index = storage_widget._tree_view.model().index(
        0, 0, storage_widget._tree_view.model().index(0, 0)
    )
    storage_widget._tree_view.setCurrentIndex(model_index)
    assert (
        tool._storage_info_widget._content_layout.currentIndex()
        == _WidgetType.ENSEMBLE_WIDGET
    )
    ensemble_widget = tool._storage_info_widget._content_layout.currentWidget()
    ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.PARAMETERS_TAB)

    assert isinstance(ensemble_widget._tab_widget.currentWidget(), QFrame)

    parameters_frame = ensemble_widget._tab_widget.currentWidget()
    assert parameters_frame.findChild(QPushButton) is not None
    assert parameters_frame.findChild(QTableWidget) is not None

    model = parameters_frame.findChild(QTableWidget).model()
    assert model.rowCount() == 5, "The Snake oil test case should have 5 realizations"
    assert model.columnCount() == 11, (
        "The Snake oil test case should have 11 parameters"
    )

    triggers = parameters_frame.findChild(QTableWidget).editTriggers()
    assert triggers == QAbstractItemView.EditTrigger.NoEditTriggers


@pytest.mark.usefixtures("copy_poly_case")
def test_that_sub_tab_persists_when_switching_ensembles(qtbot):
    config = ErtConfig.from_file("poly.ert")
    notifier = ErtNotifier()
    notifier.set_storage(config.ens_path)

    with notifier.write_storage() as storage:
        exp = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    pc.model_dump(mode="json")
                    for pc in config.ensemble_config.parameter_configuration
                ],
                "response_configuration": [
                    rc.model_dump(mode="json")
                    for rc in config.ensemble_config.response_configuration
                ],
            },
            name="my-experiment",
        )
        exp.create_ensemble(
            ensemble_size=config.runpath_config.num_realizations, name="prior"
        )
        exp.create_ensemble(
            ensemble_size=config.runpath_config.num_realizations, name="posterior"
        )

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )

    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    experiment_index = storage_widget._tree_view.model().index(0, 0)

    # Select first ensemble
    first_ensemble_index = storage_widget._tree_view.model().index(
        0, 0, experiment_index
    )
    storage_widget._tree_view.setCurrentIndex(first_ensemble_index)

    ensemble_widget = tool._storage_info_widget._content_layout.currentWidget()
    assert isinstance(ensemble_widget, EnsembleWidget)

    # Switch to STATE_TAB
    ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.STATE_TAB)
    assert ensemble_widget._tab_widget.currentIndex() == _EnsembleWidgetTabs.STATE_TAB

    # Select second ensemble
    second_ensemble_index = storage_widget._tree_view.model().index(
        1, 0, experiment_index
    )
    storage_widget._tree_view.setCurrentIndex(second_ensemble_index)

    # Tab should remain on STATE_TAB, not reset to ENSEMBLE_TAB
    assert ensemble_widget._tab_widget.currentIndex() == _EnsembleWidgetTabs.STATE_TAB


def _select_ensemble_named(storage_widget, experiment_index, name):
    """Ensembles are not listed in a guaranteed order, so pick the row by name."""
    model = storage_widget._tree_view.model()
    for row in range(model.rowCount(experiment_index)):
        index = model.index(row, 0, experiment_index)
        if model.data(index) == name:
            storage_widget._tree_view.setCurrentIndex(index)
            return
    raise AssertionError(f"No ensemble named {name} in the storage tree")


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize("posterior_iteration", [1, 3])
@pytest.mark.parametrize("failed", [False, True], ids=["completed", "failed"])
def test_that_update_tab_shows_incoming_update_on_posterior_ensemble(
    qtbot, posterior_iteration, failed
):
    config = ErtConfig.from_file("poly.ert")
    notifier = ErtNotifier()
    notifier.set_storage(config.ens_path)

    with notifier.write_storage() as storage:
        experiment = storage.create_experiment(name="experiment")
        prior = experiment.create_ensemble(
            ensemble_size=config.runpath_config.num_realizations,
            name="prior",
            iteration=posterior_iteration - 1,
        )
        posterior = experiment.create_ensemble(
            ensemble_size=config.runpath_config.num_realizations,
            name="posterior",
            iteration=posterior_iteration,
            prior_ensemble=prior,
        )
        posterior.save_blob(
            AnalysisDataEvent(
                name="Auto scale: POLY_OBS",
                data=DataSection(header=["Observation"], data=[("POLY_OBS",)]),
            )
        )
        if failed:
            posterior.save_blob(
                AnalysisErrorEvent(
                    data=None,
                    error_msg="No active observations left",
                    update_algorithm="ensemble_smoother",
                )
            )
        else:
            posterior.save_blob(
                AnalysisCompleteEvent(
                    data=DataSection(
                        header=["observation_key", "status", "missing_realizations"],
                        data=[("POLY_OBS", "Active", "")],
                        extra={"Parent ensemble": "prior"},
                    ),
                    update_algorithm="ensemble_smoother",
                )
            )

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )
    qtbot.addWidget(tool)
    tool.show()

    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    experiment_index = storage_widget._tree_view.model().index(0, 0)

    _select_ensemble_named(storage_widget, experiment_index, "prior")
    ensemble_widget = tool._storage_info_widget._content_layout.currentWidget()
    assert isinstance(ensemble_widget, EnsembleWidget)
    assert not ensemble_widget._tab_widget.isTabVisible(_EnsembleWidgetTabs.UPDATE_TAB)

    _select_ensemble_named(storage_widget, experiment_index, "posterior")
    assert ensemble_widget._tab_widget.isTabVisible(_EnsembleWidgetTabs.UPDATE_TAB)
    assert (
        ensemble_widget._tab_widget.tabText(_EnsembleWidgetTabs.UPDATE_TAB)
        == f"Update {posterior_iteration - 1}"
    )

    ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.UPDATE_TAB)
    update_view = ensemble_widget._update_view
    assert update_view._description_label.isVisible()
    assert update_view._description_label.text() == (
        f"Update {posterior_iteration - 1}: iter-{posterior_iteration - 1}"
        f" \u2192 iter-{posterior_iteration}"
    )
    assert update_view._status_label.text() == (
        "The ensemble_smoother update failed: No active observations left"
        if failed
        else "Updated with ensemble_smoother"
    )
    assert [
        update_view._tab_widget.tabText(index)
        for index in range(update_view._tab_widget.count())
    ] == (["Auto scale: POLY_OBS"] if failed else ["Auto scale: POLY_OBS", "Report"])
    assert [
        type(update_view._tab_widget.widget(index).findChild(UpdateLogTable))
        for index in range(update_view._tab_widget.count())
    ] == ([UpdateLogTable] if failed else [UpdateLogTable, ReportLogTable])

    _select_ensemble_named(storage_widget, experiment_index, "prior")
    assert not ensemble_widget._tab_widget.isTabVisible(_EnsembleWidgetTabs.UPDATE_TAB)
    assert update_view._tab_widget.count() == 0
    assert not update_view._description_label.text()
    assert not update_view._status_label.text()


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize("sequential", [False, True], ids=["siblings", "sequential"])
def test_that_switching_posterior_ensembles_shows_their_own_updates(qtbot, sequential):
    config = ErtConfig.from_file("poly.ert")
    notifier = ErtNotifier()
    notifier.set_storage(config.ens_path)

    with notifier.write_storage() as storage:
        experiment = storage.create_experiment(name="experiment")
        prior = experiment.create_ensemble(
            ensemble_size=config.runpath_config.num_realizations, name="prior"
        )
        for posterior_name, update_algorithm in (
            ("first", "ensemble_smoother"),
            ("second", "enif"),
        ):
            posterior = experiment.create_ensemble(
                ensemble_size=config.runpath_config.num_realizations,
                name=posterior_name,
                iteration=prior.iteration + 1,
                prior_ensemble=prior,
            )
            posterior.save_blob(
                AnalysisCompleteEvent(
                    data=DataSection(
                        header=["observation_key", "status", "missing_realizations"],
                        data=[(f"{posterior_name}_observation", "Active", "")],
                    ),
                    update_algorithm=update_algorithm,
                )
            )
            if sequential:
                prior = posterior

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )
    qtbot.addWidget(tool)
    tool.show()

    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    experiment_index = storage_widget._tree_view.model().index(0, 0)
    _select_ensemble_named(storage_widget, experiment_index, "first")
    ensemble_widget = tool._storage_info_widget._content_layout.currentWidget()
    ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.UPDATE_TAB)

    update_view = ensemble_widget._update_view
    assert update_view._status_label.text() == "Updated with ensemble_smoother"
    assert (
        update_view._tab_widget.findChild(ReportLogTable).item(0, 0).text()
        == "first_observation"
    )

    _select_ensemble_named(storage_widget, experiment_index, "second")
    assert ensemble_widget._tab_widget.currentIndex() == _EnsembleWidgetTabs.UPDATE_TAB
    update_iteration = 1 if sequential else 0
    assert (
        ensemble_widget._tab_widget.tabText(_EnsembleWidgetTabs.UPDATE_TAB)
        == f"Update {update_iteration}"
    )
    assert update_view._description_label.text() == (
        f"Update {update_iteration}: iter-{update_iteration}"
        f" \u2192 iter-{update_iteration + 1}"
    )
    assert update_view._status_label.text() == "Updated with enif"
    assert update_view._tab_widget.count() == 1
    assert (
        update_view._tab_widget.widget(0).findChild(ReportLogTable).item(0, 0).text()
        == "second_observation"
    )

    _select_ensemble_named(storage_widget, experiment_index, "first")
    assert (
        ensemble_widget._tab_widget.tabText(_EnsembleWidgetTabs.UPDATE_TAB)
        == "Update 0"
    )
    assert update_view._status_label.text() == "Updated with ensemble_smoother"
    assert update_view._tab_widget.count() == 1
    assert (
        update_view._tab_widget.widget(0).findChild(ReportLogTable).item(0, 0).text()
        == "first_observation"
    )


def test_that_export_parameters_button_opens_the_export_dialog(
    qtbot, snake_oil_case_storage: ErtConfig, snake_oil_storage: Storage
):
    config = snake_oil_case_storage
    storage = snake_oil_storage

    notifier = ErtNotifier()
    notifier.set_storage(str(storage.path))

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )

    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    model_index = storage_widget._tree_view.model().index(
        0, 0, storage_widget._tree_view.model().index(0, 0)
    )
    storage_widget._tree_view.setCurrentIndex(model_index)
    assert (
        tool._storage_info_widget._content_layout.currentIndex()
        == _WidgetType.ENSEMBLE_WIDGET
    )
    ensemble_widget = tool._storage_info_widget._content_layout.currentWidget()
    ensemble_widget._tab_widget.setCurrentIndex(_EnsembleWidgetTabs.PARAMETERS_TAB)
    assert isinstance(ensemble_widget._tab_widget.currentWidget(), QFrame)

    parameters_frame = ensemble_widget._tab_widget.currentWidget()
    parameters_frame.findChild(QPushButton).click()
    assert isinstance(QApplication.activeModalWidget(), ExportDialog)


def _child_names_under(model, parent_index):
    return [
        model.data(model.index(r, 0, parent_index), Qt.ItemDataRole.DisplayRole)
        for r in range(model.rowCount(parent_index))
    ]


def _find_root_row_by_name(model, name: str):
    for r in range(model.rowCount()):
        idx = model.index(r, 0)
        if model.data(idx, Qt.ItemDataRole.DisplayRole) == name:
            return idx
    return None


@pytest.mark.usefixtures("copy_poly_case")
def test_that_storage_widget_sorts_by_name_and_created(qtbot):
    config = ErtConfig.from_file("poly.ert")
    notifier = ErtNotifier()
    notifier.set_storage(config.ens_path)

    with notifier.write_storage() as storage:
        exp = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    pc.model_dump(mode="json")
                    for pc in config.ensemble_config.parameter_configuration
                ],
                "response_configuration": [
                    rc.model_dump(mode="json")
                    for rc in config.ensemble_config.response_configuration
                ],
            },
            name="exp-sort",
        )

        # Create two ensembles with a small delay to ensure distinct started_at
        exp.create_ensemble(
            name="a-ens", ensemble_size=config.runpath_config.num_realizations
        )
        time.sleep(1)
        exp.create_ensemble(
            name="b-ens", ensemble_size=config.runpath_config.num_realizations
        )

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )
    storage_widget = tool.findChild(StorageWidget)
    assert storage_widget is not None

    tree_view = storage_widget._tree_view
    tree_view.expandAll()
    model = tree_view.model()
    exp_index = _find_root_row_by_name(model, "exp-sort")
    assert exp_index is not None

    def current_child_names():
        return _child_names_under(model, exp_index)

    tree_view.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    qtbot.waitUntil(lambda: current_child_names() == ["a-ens", "b-ens"], timeout=500)

    tree_view.sortByColumn(0, Qt.SortOrder.DescendingOrder)
    qtbot.waitUntil(lambda: current_child_names() == ["b-ens", "a-ens"], timeout=500)

    tree_view.sortByColumn(1, Qt.SortOrder.AscendingOrder)
    qtbot.waitUntil(lambda: current_child_names() == ["a-ens", "b-ens"], timeout=500)

    tree_view.sortByColumn(1, Qt.SortOrder.DescendingOrder)
    qtbot.waitUntil(lambda: current_child_names() == ["b-ens", "a-ens"], timeout=500)


def test_that_workflows_tab_shows_output_stored_for_experiment_when_tab_is_reselected(
    qtbot, snake_oil_case_storage: ErtConfig, snake_oil_storage: Storage
):
    config = snake_oil_case_storage
    storage = snake_oil_storage

    notifier = ErtNotifier()
    notifier.set_storage(str(storage.path))

    tool = ManageExperimentsPanel(
        config, notifier, config.runpath_config.num_realizations
    )
    qtbot.addWidget(tool)

    storage_widget = tool.findChild(StorageWidget)
    storage_widget._tree_view.expandAll()
    storage_widget._tree_view.setCurrentIndex(
        storage_widget._tree_view.model().index(0, 0)
    )

    experiment_widget = tool._storage_info_widget._content_layout.currentWidget()
    assert isinstance(experiment_widget, _ExperimentWidget)
    workflow_log_view = experiment_widget._workflow_log_view
    tab_widget = experiment_widget._tab_widget

    tab_widget.setCurrentIndex(_ExperimentWidgetTabs.WORKFLOWS_TAB)
    assert workflow_log_view._stack.currentWidget() is workflow_log_view._placeholder

    experiment = next(iter(storage.experiments))
    experiment.append_workflow_events(
        [
            make_workflow_event(
                job_name="FIRST_JOB", stdout="output of first job"
            ).model_dump_json(),
            make_workflow_event(
                job_name="SECOND_JOB", stdout="output of second job"
            ).model_dump_json(),
        ]
    )
    tab_widget.setCurrentIndex(_ExperimentWidgetTabs.EXPERIMENT_TAB)
    tab_widget.setCurrentIndex(_ExperimentWidgetTabs.WORKFLOWS_TAB)

    table = workflow_log_view._workflow_log._table
    assert [table.item(row, 2).text() for row in range(table.rowCount())] == [
        "FIRST_JOB",
        "SECOND_JOB",
    ]

    table.selectRow(0)
    assert (
        workflow_log_view._workflow_log._stdout_view.toPlainText()
        == "output of first job"
    )
