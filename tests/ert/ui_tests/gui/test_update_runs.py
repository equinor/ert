import fileinput
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from PyQt6.QtWidgets import QComboBox, QTextEdit

from ert.gui.experiments import ExperimentPanel
from ert.gui.experiments.ensemble_smoother_panel import EnsembleSmoother
from ert.gui.experiments.run_dialog import RunDialog
from ert.gui.experiments.view.update import UpdateLogTable, UpdateWidget
from ert.run_models import (
    EnsembleExperiment,
    EnsembleInformationFilter,
    MultipleDataAssimilation,
)
from ert.run_models.manual_update import ManualUpdate
from tests.ert.conftest import _create_design_matrix
from tests.ert.ui_tests.gui.conftest import (
    _new_poly_example,
    get_child,
    open_gui_with_config,
)


def _disable_update_of_gen_kw_in_poly_config():
    with fileinput.input("poly.ert", inplace=True) as fin:
        for line in fin:
            if "GEN_KW COEFFS coeff_priors" in line:
                print(f"{line[:-1]} UPDATE:FALSE")
            else:
                print(line, end="")


@pytest.mark.usefixtures("copy_poly_case")
# Stored ensembles can be updated even with invalid current config
def test_that_esmda_and_manual_update_stay_selectable_when_parameters_are_not_updatable(
    qtbot,
):
    _disable_update_of_gen_kw_in_poly_config()

    with open_gui_with_config("poly.ert") as gui:
        experiment_panel = get_child(gui, ExperimentPanel)
        simulation_mode_combo = get_child(experiment_panel, QComboBox)
        for run_model in (MultipleDataAssimilation, ManualUpdate, EnsembleExperiment):
            idx = simulation_mode_combo.findText(run_model.display_name())
            assert simulation_mode_combo.model().item(idx).isEnabled()


def test_that_stored_updatable_ensemble_can_be_updated_after_disabling_update_in_config(
    qtbot, source_root, tmp_path, monkeypatch, run_experiment
):
    monkeypatch.chdir(tmp_path)
    _new_poly_example(source_root, tmp_path, 2)
    with open_gui_with_config(tmp_path / "poly.ert") as gui:
        run_experiment(EnsembleExperiment, gui)

    _disable_update_of_gen_kw_in_poly_config()

    with open_gui_with_config(tmp_path / "poly.ert") as gui:
        simulation_mode_combo = get_child(get_child(gui, ExperimentPanel), QComboBox)
        idx = simulation_mode_combo.findText(ManualUpdate.display_name())
        assert simulation_mode_combo.model().item(idx).isEnabled()

        run_experiment(ManualUpdate, gui, check_realizations=False)

        assert sorted(
            ensemble.iteration for ensemble in gui.notifier.storage.ensembles
        ) == [0, 1]


@pytest.mark.usefixtures("copy_poly_case")
def test_that_experiment_with_only_design_matrix_updates_enable_es_and_enif_run_models(
    qtbot,
):
    num_realizations = 100
    _create_design_matrix(
        "poly_design.xlsx",
        pl.DataFrame(
            {
                "REAL": range(num_realizations),
                "a": range(num_realizations),
                "b": range(num_realizations),
                "c": range(num_realizations),
            }
        ),
    )

    with fileinput.input("poly.ert", inplace=True) as fin:
        for line in fin:
            if "GEN_KW COEFFS coeff_priors" not in line:
                print(line, end="")
    with Path("poly.ert").open("a", encoding="utf-8") as config_file:
        config_file.write("DESIGN_MATRIX poly_design.xlsx UPDATE:TRUE\n")

    with open_gui_with_config("poly.ert") as gui:
        experiment_panel = get_child(gui, ExperimentPanel)
        simulation_mode_combo = get_child(experiment_panel, QComboBox)

        for run_model in (EnsembleSmoother, EnsembleInformationFilter):
            idx = simulation_mode_combo.findText(run_model.display_name())
            assert idx >= 0
            item = simulation_mode_combo.model().item(idx)
            assert item is not None
            assert item.isEnabled()


@pytest.fixture
def copy_run_to_current_test(tmp_path, monkeypatch):
    def _copy_case(src_path):
        monkeypatch.chdir(tmp_path)

        dst_path = tmp_path
        shutil.copytree(src_path, dst_path, dirs_exist_ok=True)

    return _copy_case


def remove_responses_in_realization0(gui, indices_to_drop):
    """Removes responses in the first realization of the only ensemble.
    indices_to_drop are expected to correspond to observation indices that must
    be disabled.
    """
    ensemble_path = gui.notifier.storage._ensemble_path(
        next(iter(gui.notifier.storage._ensembles.keys()))
    )

    realization0_response_file_path = ensemble_path / "realization-0/gen_data.parquet"
    df = pl.read_parquet(realization0_response_file_path)

    assert len(df) == 10, "test setup is expected to have 10 responses"
    df = df.filter(~pl.Series(range(len(df))).is_in(indices_to_drop))
    df.write_parquet(realization0_response_file_path)

    gui.notifier.emitErtChange()


def change_responses_in_realization0(gui, indices_to_change):
    """Changes report_step to new value for rows in indices_to_change."""
    ensemble_path = gui.notifier.storage._ensemble_path(
        next(iter(gui.notifier.storage._ensembles.keys()))
    )

    realization0_response_file_path = ensemble_path / "realization-0/gen_data.parquet"
    df = pl.read_parquet(realization0_response_file_path)
    assert len(df) == 10, "test setup is expected to have 10 responses"

    df = df.with_columns(
        pl.when(pl.Series(range(len(df))).is_in(indices_to_change))
        .then(666)
        .otherwise(pl.col("report_step"))
        .alias("report_step")
    )
    df.write_parquet(realization0_response_file_path)

    gui.notifier.emitErtChange()


@pytest.fixture(scope="module")
def poly_example_with_missing_responses_dir(tmp_path_factory):
    return tmp_path_factory.mktemp(
        "poly_example_with_missing_responses_for_each_observation"
    )


@pytest.fixture(scope="module")
def setup_poly_case_with_missing_response_for_each_observation(
    source_root, run_experiment, poly_example_with_missing_responses_dir
):
    """
    Sets up a poly case with removed responses corresponding to all
    observations. Setup is used by several tests, so is created as a module
    fixture to save time.
    """
    path = poly_example_with_missing_responses_dir
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(path)
        _new_poly_example(source_root, path, 2)

        with open_gui_with_config(path / "poly.ert") as gui:
            run_experiment(EnsembleExperiment, gui)

            # removed indexes are all indexes poly example has observations for
            remove_responses_in_realization0(gui, indices_to_drop=[0, 2, 4, 6, 8])


@pytest.fixture
def poly_case_with_missing_response_for_each_observation(
    copy_run_to_current_test,
    setup_poly_case_with_missing_response_for_each_observation,
    poly_example_with_missing_responses_dir,
    tmp_path,
):
    copy_run_to_current_test(poly_example_with_missing_responses_dir)
    with open_gui_with_config(tmp_path / "poly.ert") as gui:
        yield gui


@pytest.mark.parametrize("update_method", ["ES Update", "EnIF Update (Experimental)"])
def test_that_report_table_is_displayed_on_no_active_observations(
    qtbot,
    run_experiment,
    update_method,
    poly_case_with_missing_response_for_each_observation,
):
    gui = poly_case_with_missing_response_for_each_observation

    run_experiment(
        ManualUpdate, gui, check_realizations=False, update_method=update_method
    )
    run_dialog = gui.findChildren(RunDialog)[-1]

    update_widget = run_dialog.findChild(UpdateWidget)
    assert update_widget._tab_widget.count() == 2
    assert update_widget._tab_widget.tabText(0) == "Status"
    assert update_widget._tab_widget.tabText(1) == "Report"

    status_text = update_widget._tab_widget.widget(0).findChild(QTextEdit)

    content = status_text.toPlainText()
    count = content.count("No active observations for update step")
    assert count == 1, "message is expected to appear just once"


@pytest.fixture
def poly_case_with_autoscale_observations_config(
    source_root, tmp_path, monkeypatch, run_experiment
):
    monkeypatch.chdir(tmp_path)
    _new_poly_example(source_root, tmp_path, 2)

    config_path = tmp_path / "poly.ert"

    with Path(config_path).open("a", encoding="utf-8") as f:
        f.write("\nANALYSIS_SET_VAR OBSERVATIONS AUTO_SCALE *\n")

    with open_gui_with_config(config_path) as gui:
        run_experiment(EnsembleExperiment, gui)
        yield gui


def test_that_autoscale_tab_is_displayed_in_es_update(
    qtbot, poly_case_with_autoscale_observations_config, run_experiment
):
    gui = poly_case_with_autoscale_observations_config

    run_experiment(ManualUpdate, gui, check_realizations=False)

    run_dialog = gui.findChildren(RunDialog)[-1]
    update_widget = run_dialog.findChild(UpdateWidget)
    assert update_widget._tab_widget.count() == 3
    assert update_widget._tab_widget.tabText(0) == "Status"
    assert update_widget._tab_widget.tabText(1) == "Auto scale: *"
    assert update_widget._tab_widget.tabText(2) == "Report"

    update_log_table = update_widget.findChild(UpdateLogTable)
    expected_columns = [
        "Observation",
        "Index",
        "Cluster",
        "Nr components",
        "Scaling factor",
    ]

    for i, name in enumerate(expected_columns):
        assert update_log_table.horizontalHeaderItem(i).text() == name


@pytest.fixture
def poly_case_with_one_missing_response(
    source_root, tmp_path, monkeypatch, run_experiment
):
    """
    Sets up a poly case with missing response in realization 0 at indices
    corresponding to observations 2 and 4.
    """
    monkeypatch.chdir(tmp_path)
    _new_poly_example(source_root, tmp_path, 2)
    config_path = tmp_path / "poly.ert"
    # ensures observations are not disabled due to unlucky responses
    with Path(config_path).open("a", encoding="utf-8") as f:
        f.write("\nRANDOM_SEED 1234\n")

    with open_gui_with_config(config_path) as gui:
        run_experiment(EnsembleExperiment, gui)
        # observations exist at response indices 0, 2, 4, 6, 8
        remove_responses_in_realization0(gui, indices_to_drop=[4, 8])
        yield gui


def test_that_report_table_is_displayed_on_missing_responses(
    qtbot, poly_case_with_one_missing_response, run_experiment
):
    gui = poly_case_with_one_missing_response

    run_experiment(ManualUpdate, gui, check_realizations=False)

    run_dialog = gui.findChildren(RunDialog)[-1]
    update_widget = run_dialog.findChild(UpdateWidget)
    assert update_widget._tab_widget.count() == 2
    assert update_widget._tab_widget.tabText(0) == "Status"
    assert update_widget._tab_widget.tabText(1) == "Report"

    update_log_table = update_widget._tab_widget.widget(1).findChild(UpdateLogTable)

    response_mean_index = update_log_table.data.header.index("response_mean")
    status_index = update_log_table.data.header.index("status")
    missing_realizations_index = update_log_table.data.header.index(
        "missing_realizations"
    )

    expected_disabled_observations = [2, 4]
    for obs_index, row in enumerate(update_log_table.data.data):
        if obs_index in expected_disabled_observations:
            assert row[status_index] == "nan", f"at row {obs_index}"
            assert row[response_mean_index] is not None, f"at row {obs_index}"
            response_index = obs_index * 2
            msg = (
                "0: no response matched observation data: "
                f"response_key=POLY_RES, report_step=0, index={response_index}"
            )
            assert row[missing_realizations_index] == msg
        else:
            assert row[status_index] == "Active", f"at row {obs_index}"
            assert row[response_mean_index] is not None, f"at row {obs_index}"
            assert not row[missing_realizations_index]


@pytest.fixture(
    params=[range(10), range(8)],
    ids=[
        "all responses mismatched observation in realization 0",
        "one response has a match in observation in realization 0",
    ],
)
def poly_case_with_changed_response_on_match_key(
    source_root, tmp_path, monkeypatch, run_experiment, request
):
    """Sets up a poly case with all responses changed on match key in realization 0."""
    monkeypatch.chdir(tmp_path)
    _new_poly_example(source_root, tmp_path, 2)
    config_path = tmp_path / "poly.ert"
    # ensures observations are not disabled due to unlucky responses
    with Path(config_path).open("a", encoding="utf-8") as f:
        f.write("\nRANDOM_SEED 1234\n")

    with open_gui_with_config(config_path) as gui:
        run_experiment(EnsembleExperiment, gui)
        change_responses_in_realization0(gui, indices_to_change=request.param)
        yield gui


def test_that_response_mean_is_calculated_on_mismatched_responses(
    qtbot, poly_case_with_changed_response_on_match_key, run_experiment, request
):
    gui = poly_case_with_changed_response_on_match_key
    run_experiment(ManualUpdate, gui, check_realizations=False)

    run_dialog = gui.findChildren(RunDialog)[-1]
    update_widget = run_dialog.findChild(UpdateWidget)
    update_log_table = update_widget._tab_widget.widget(1).findChild(UpdateLogTable)
    response_mean_index = update_log_table.data.header.index("response_mean")

    for obs_index, row in enumerate(update_log_table.data.data):
        assert not np.isnan(row[response_mean_index]), f"at row {obs_index}"
