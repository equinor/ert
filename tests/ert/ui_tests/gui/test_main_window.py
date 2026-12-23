import contextlib
import logging
import shutil
import stat
from pathlib import Path
from queue import SimpleQueue
from textwrap import dedent
from unittest.mock import MagicMock, Mock, patch

import httpx
import numpy as np
import polars as pl
import pytest
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QLabel,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QToolButton,
    QTreeView,
    QWidget,
)
from xtgeo import RegularSurface

import ert.gui
from ert.config import EcosystemPlugin, ErtConfig
from ert.gui.about_dialog import AboutDialog
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.ertwidgets import (
    EnsembleSelector,
    StringBox,
    Suggestor,
)
from ert.gui.ertwidgets.suggestor._suggestor_message import SuggestorMessage
from ert.gui.experiments import ExperimentPanel, RunDialog
from ert.gui.experiments.combobox_with_description import GROUP_TITLE_ROLE
from ert.gui.experiments.ensemble_smoother_panel import EnsembleSmoother
from ert.gui.experiments.run_workflow_panel import RunWorkflow
from ert.gui.main import ErtMainWindow, GUILogHandler, _setup_main_window
from ert.gui.main_window import SidebarToolButton
from ert.gui.plotting.plot_window import (
    PlotApi,
    PlotWindow,
)
from ert.gui.plotting.widgets import DataTypeKeysWidget, EnsembleSelectListWidget
from ert.gui.plotting.widgets.collapsible_section import CollapsibleSection
from ert.gui.tools.event_viewer import add_gui_log_handler
from ert.gui.tools.manage_experiments import ManageExperimentsPanel
from ert.gui.tools.manage_experiments.storage_widget import StorageWidget
from ert.plugins import GuiMessage, MessageSeverity, get_site_plugins
from ert.run_models import (
    EnsembleExperiment,
    EnsembleInformationFilter,
    MultipleDataAssimilation,
    SingleTestRun,
)
from ert.services import ErtClient, ErtServerController
from ert.services.ert_server_controller import ServerAlreadyRunningError
from ert.storage import open_storage
from tests.ert.conftest import _create_design_matrix
from tests.ert.handle_runpath_dialog import handle_runpath_dialog
from tests.ert.utils import local_max_running

from .conftest import (
    get_child,
    get_children,
    load_results_manually,
    open_gui_with_config,
    sample_parameters_in_gui,
    start_utility_action,
    wait_for_child,
)

NUMBER_OF_PANELS = 13
RUN_WORKFLOW_INDEX = 12
UTILITIES_HEADER_INDEX = 9


@pytest.mark.usefixtures("qtbot")
def test_that_gui_context_destroys_the_window_before_returning(tmp_path: Path):
    config_path = tmp_path / "config.ert"
    config_path.write_text("NUM_REALIZATIONS 1\n", encoding="utf-8")
    destroyed = Mock()

    with open_gui_with_config(config_path) as gui:
        gui.destroyed.connect(destroyed)

    destroyed.assert_called_once()


def test_that_runpath_callback_is_cancelled_when_start_returns_without_a_dialog(
    qtbot, tmp_path, run_experiment
):
    config_path = tmp_path / "config.ert"
    config_path.write_text("NUM_REALIZATIONS 1\n", encoding="utf-8")

    with (
        patch.object(ExperimentPanel, "run_experiment") as start,
        patch("tests.ert.ui_tests.gui.conftest.handle_runpath_dialog") as handle_dialog,
    ):
        with open_gui_with_config(config_path) as gui:
            run_experiment(
                SingleTestRun, gui, wait_done=False, check_realizations=False
            )
            start.assert_called_once()

        qtbot.wait(1200)
        handle_dialog.assert_not_called()


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
@pytest.mark.parametrize(
    ("config", "expected_message_types"),
    [
        (
            (
                "NUM_REALIZATIONS 1\n"
                "INSTALL_JOB job job\n"
                "INSTALL_JOB job job\n"
                "FORWARD_MODEL not_installed\n"
            ),
            ["Error", "Warning"],
        ),
        ("NUM_REALIZATIONS you_cant_do_this\n", ["Error"]),
        ("NUM_REALIZATIONS 1\n UMASK 0222\n", ["Deprecation"]),
    ],
)
def test_both_errors_and_warning_can_be_shown_in_suggestor(
    qapp, tmp_path, config, expected_message_types
):
    config_file = tmp_path / "config.ert"
    job_file = tmp_path / "job"
    job_file.write_text("EXECUTABLE echo\n")
    config_file.write_text(config)

    args = Mock()
    args.config = str(config_file)
    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(args, log_handler)
        assert isinstance(gui, Suggestor)
        suggestions = gui.findChildren(SuggestorMessage)
        shown_messages = [elem.lbl.text() for elem in suggestions]
        assert all(
            e in m for m, e in zip(shown_messages, expected_message_types, strict=False)
        )


def test_that_gui_startup_messages_are_shown_in_dismissable_rows(qtbot, tmp_path):
    config_file = tmp_path / "config.ert"
    config_file.write_text("NUM_REALIZATIONS 1\n")
    args = Mock()
    args.config = str(config_file)
    gui = _setup_main_window(
        ErtConfig.from_file(str(config_file)),
        args,
        GUILogHandler(),
        str(tmp_path / "storage"),
        plugin_messages=[
            GuiMessage("Upgrade now", MessageSeverity.CRITICAL),
            GuiMessage("Maintenance", MessageSeverity.WARNING, url="https://a.b"),
        ],
    )
    qtbot.addWidget(gui)
    gui.show()
    critical = get_child(gui, QFrame, name="plugin_message_critical")
    warning = get_child(gui, QFrame, name="plugin_message_warning")
    assert "Upgrade now" in get_child(critical, QLabel).text()
    assert '<a href="https://a.b"' in get_child(warning, QLabel).text()

    qtbot.mouseClick(get_child(warning, QToolButton), Qt.MouseButton.LeftButton)
    assert not warning.isVisible()
    assert critical.isVisible()


class _GuiStartupEcosystem(EcosystemPlugin):
    name: str = "DUMMY"
    startup_calls: int = 0

    def configure(self, config_dict):
        pass

    def on_gui_startup(self):
        self.startup_calls += 1


def test_that_selected_ecosystem_plugins_are_notified_on_gui_startup(qapp, tmp_path):
    config_file = tmp_path / "config.ert"
    config_file.write_text("NUM_REALIZATIONS 1\nECOSYSTEM DUMMY\n", encoding="utf-8")
    ecosystem = _GuiStartupEcosystem()
    runtime_plugins = get_site_plugins().model_copy(
        update={"installed_ecosystem_plugins": {"DUMMY": ecosystem}}
    )

    args = Mock()
    args.config = str(config_file)
    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(
            args, log_handler, runtime_plugins
        )
        assert isinstance(gui, ErtMainWindow)

    assert ecosystem.startup_calls == 1


def test_that_gui_startup_is_skipped_when_the_selected_ecosystem_is_not_installed():
    plugin = Mock(spec=EcosystemPlugin)
    config = Mock(
        spec=ErtConfig,
        ecosystem="MISSING",
        PREINSTALLED_ECOSYSTEM_PLUGINS={"OTHER": plugin},
    )

    ert.gui.main._run_ecosystem_gui_startup(config, Mock(spec=logging.Logger))

    plugin.on_gui_startup.assert_not_called()


def test_that_gui_startup_is_skipped_when_no_ecosystem_is_selected():
    plugin = Mock(spec=EcosystemPlugin)
    config = Mock(
        spec=ErtConfig,
        ecosystem=None,
        PREINSTALLED_ECOSYSTEM_PLUGINS={"OTHER": plugin},
    )

    ert.gui.main._run_ecosystem_gui_startup(config, Mock(spec=logging.Logger))

    plugin.on_gui_startup.assert_not_called()


def test_that_failing_ecosystem_gui_startup_is_logged_and_does_not_raise(caplog):
    class FailingEcosystem(_GuiStartupEcosystem):
        def on_gui_startup(self):
            raise RuntimeError("no credentials")

    config = Mock(
        spec=ErtConfig,
        ecosystem="DUMMY",
        PREINSTALLED_ECOSYSTEM_PLUGINS={"DUMMY": FailingEcosystem()},
    )

    with caplog.at_level(logging.ERROR):
        ert.gui.main._run_ecosystem_gui_startup(config, logging.getLogger(__name__))

    assert "Ecosystem plugin 'DUMMY' failed during gui startup" in caplog.text
    assert "no credentials" in caplog.text


@pytest.mark.usefixtures("copy_poly_case")
def test_that_initial_window_does_not_wait_for_storage_server(qapp):
    args = Mock()
    args.config = "poly.ert"
    with (
        patch(
            "ert.gui.experiments.experiment_panel.ErtClient.get_client",
            side_effect=AssertionError(
                "Server is not started during window construction"
            ),
        ) as get_client,
        add_gui_log_handler() as log_handler,
    ):
        gui, *_ = ert.gui.main._start_initial_gui_window(args, log_handler)
        assert isinstance(gui, ErtMainWindow)
        get_client.assert_not_called()


@pytest.mark.usefixtures("copy_poly_case", "qapp")
def test_that_run_gui_reports_error_and_exits_when_server_is_already_running(capsys):
    args = Mock()
    args.config = "poly.ert"
    with (
        patch("ert.gui.main.signal"),
        # Constructing a second QApplication next to qapp segfaults
        patch("ert.gui.main.QApplication") as application,
        patch.object(
            ErtServerController,
            "init_service",
            side_effect=ServerAlreadyRunningError("Server already running for poly"),
        ),
    ):
        assert ert.gui.main.run_gui(args) == -1

    application.return_value.exec.assert_not_called()
    assert "Server already running for poly" in capsys.readouterr().err


@pytest.mark.usefixtures("copy_poly_case")
def test_that_the_ui_show_no_errors_and_enables_update_for_poly_example(qapp):
    args = Mock()
    args.config = "poly.ert"
    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(args, log_handler)
        combo_box = get_child(gui, QComboBox, name="experiment_type")
        assert combo_box.count() == NUMBER_OF_PANELS

        for i in range(combo_box.count()):
            assert combo_box.model().item(i).isEnabled() == (
                combo_box.itemData(i, GROUP_TITLE_ROLE) is None
                and i != RUN_WORKFLOW_INDEX
            )
        assert combo_box.currentText() == SingleTestRun.display_name()

        assert gui.windowTitle().startswith("ERT - poly.ert")


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_gui_shows_a_warning_and_disables_update_when_there_are_no_observations(
    qapp, tmp_path
):
    config_file = tmp_path / "config.ert"
    config_file.write_text("NUM_REALIZATIONS 1\n")

    args = Mock()
    args.config = str(config_file)
    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(args, log_handler)
        combo_box = get_child(gui, QComboBox, name="experiment_type")
        assert combo_box.count() == NUMBER_OF_PANELS

        for i in (*range(1, 4), *range(UTILITIES_HEADER_INDEX + 1, RUN_WORKFLOW_INDEX)):
            assert combo_box.model().item(i).isEnabled()
        for i in (0, *range(4, UTILITIES_HEADER_INDEX + 1), RUN_WORKFLOW_INDEX):
            assert not combo_box.model().item(i).isEnabled()

        assert gui.windowTitle().startswith("ERT - config.ert")


@pytest.mark.usefixtures("copy_poly_case")
def test_that_esmda_remains_selectable_when_parameters_are_missing(qapp):
    with (
        Path("poly.ert").open(encoding="utf-8") as fin,
        Path("poly-no-gen-kw.ert").open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            if "GEN_KW" not in line:
                fout.write(line)

    args = Mock()

    args.config = "poly-no-gen-kw.ert"
    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(args, log_handler)
        combo_box = get_child(gui, QComboBox, name="experiment_type")
        assert combo_box.count() == NUMBER_OF_PANELS

        esmda_index = 5
        for i in (
            *range(1, 4),
            esmda_index,
            *range(UTILITIES_HEADER_INDEX + 1, RUN_WORKFLOW_INDEX),
        ):
            assert combo_box.model().item(i).isEnabled()
        for i in (
            0,
            4,
            *range(esmda_index + 1, UTILITIES_HEADER_INDEX + 1),
            RUN_WORKFLOW_INDEX,
        ):
            assert not combo_box.model().item(i).isEnabled()

        assert gui.windowTitle().startswith("ERT - poly-no-gen-kw.ert")


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_there_is_a_link_to_github_in_the_suggester(tmp_path, qtbot):
    """
    WHEN I am shown an error in the gui
    THEN the suggester gui comes up
    AND I can go to github to submit an issue by clicking a button.
    """
    config_file = tmp_path / "config.ert"
    config_file.write_text(
        "NUM_REALIZATIONS 1\n RUNPATH iens-%d/iter-%d\n", encoding="utf-8"
    )

    args = Mock()
    args.config = str(config_file)
    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(
            args, log_handler, get_site_plugins()
        )
        assert isinstance(gui, Suggestor)

        with patch("webbrowser.open", MagicMock(return_value=True)) as browser_open:
            github_button = get_child(gui, QWidget, name="GitHub page")
            qtbot.mouseClick(github_button, Qt.MouseButton.LeftButton)
            assert browser_open.called


@pytest.mark.usefixtures("copy_poly_case")
def test_that_run_workflow_is_disabled_when_there_are_no_workflows(qapp):
    args = Mock()
    args.config = "poly.ert"
    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(args, log_handler)
        assert gui.windowTitle().startswith("ERT - poly.ert")
        combo_box = get_child(gui, QComboBox, name="experiment_type")
        assert combo_box.itemText(RUN_WORKFLOW_INDEX) == RunWorkflow.display_name()
        assert not combo_box.model().item(RUN_WORKFLOW_INDEX).isEnabled()


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_run_workflow_is_enabled_when_there_are_workflows(qapp, tmp_path: Path):
    config_file = tmp_path / "config.ert"

    with Path(config_file).open("a+", encoding="utf-8") as ert_file:
        ert_file.write("NUM_REALIZATIONS 1\n")
        ert_file.write("LOAD_WORKFLOW_JOB workflows/UBER_PRINT print_uber\n")
        ert_file.write("LOAD_WORKFLOW workflows/MAGIC_PRINT magic_print\n")

    (tmp_path / "workflows").mkdir()

    (tmp_path / "workflows/MAGIC_PRINT").write_text("print_uber\n", encoding="utf-8")
    (tmp_path / "workflows/UBER_PRINT").write_text("EXECUTABLE ls\n", encoding="utf-8")

    args = Mock()
    args.config = str(config_file)

    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(args, log_handler)
        assert gui.windowTitle().startswith("ERT - config.ert")
        combo_box = get_child(gui, QComboBox, name="experiment_type")
        assert combo_box.itemText(RUN_WORKFLOW_INDEX) == RunWorkflow.display_name()
        assert combo_box.model().item(RUN_WORKFLOW_INDEX).isEnabled()


@pytest.mark.usefixtures("copy_poly_case")
def test_that_es_mda_is_disabled_when_weights_are_invalid(qtbot):
    args = Mock()
    args.config = "poly.ert"
    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(args, log_handler)
        assert gui.windowTitle().startswith("ERT - poly.ert")

        combo_box = get_child(gui, QComboBox, name="experiment_type")
        combo_box.setCurrentText(MultipleDataAssimilation.display_name())

        assert combo_box.currentText() == MultipleDataAssimilation.display_name()

        es_mda_panel = get_child(gui, QWidget, name="ES_MDA_panel")
        assert es_mda_panel

        run_sim_button = get_child(gui, QToolButton, name="run_experiment")
        assert run_sim_button
        assert run_sim_button.isEnabled()

        es_mda_panel._relative_iteration_weights_box.setText("0")

        assert not run_sim_button.isEnabled()

        es_mda_panel._relative_iteration_weights_box.setText("1")

        assert run_sim_button.isEnabled()


@pytest.mark.usefixtures("use_tmpdir")
def test_that_ert_changes_to_config_directory(qtbot, monkeypatch):
    """
    This is a regression test that verifies that ert changes directories
    to the config dir (where .ert is).
    Failure to do so would in this case result in SURFACE keyword not
    finding the INIT_FILE provided (surface/small.irap)
    """
    rng = np.random.default_rng()

    Path("test_data/surface").mkdir(parents=True)
    nx = 5
    ny = 10
    surf = RegularSurface(
        ncol=nx, nrow=ny, xinc=1.0, yinc=1.0, values=rng.standard_normal(size=(nx, ny))
    )
    surf.to_file("test_data/surface/surf_init_0.irap", fformat="irap_binary")
    Path("test_data/surface_case.ert").write_text(
        "NUM_REALIZATIONS 1\n"
        "SURFACE TOP INIT_FILES:surface/surf_init_<IENS>.irap "
        "OUTPUT_FILE:surface/surf_updated.irap "
        "BASE_SURFACE:surface/surf_init_0.irap FORWARD_INIT:False\n",
        encoding="utf-8",
    )

    args = Mock()
    args.config = "test_data/surface_case.ert"
    with add_gui_log_handler() as log_handler:
        gui, *_ = ert.gui.main._start_initial_gui_window(args, log_handler)
        assert gui.windowTitle().startswith("ERT - surface_case.ert")


@pytest.mark.skip_mac_ci
def test_that_the_plot_window_contains_the_expected_elements(
    esmda_has_run: ErtMainWindow, qtbot
):
    gui = esmda_has_run
    with open_storage(gui.ert_config.ens_path, mode="r"):
        expected_ensembles = [
            "es_mda : iter-0",
            "es_mda : iter-1",
            "es_mda : iter-2",
            "es_mda : iter-3",
        ]

        # Click on Create plot after esmda has run
        button_plot_tool = gui.findChild(QToolButton, "button_Create_plot")
        assert button_plot_tool
        qtbot.mouseClick(button_plot_tool, Qt.MouseButton.LeftButton)
        plot_window = wait_for_child(gui, qtbot, PlotWindow)

        data_types = get_child(plot_window, DataTypeKeysWidget)
        case_selection = get_child(
            plot_window, EnsembleSelectListWidget, "ensemble_selector"
        )
        general_options = get_child(plot_window, CollapsibleSection, "general_options")
        for checkbox_name in (
            "legend_checkbox",
            "grid_checkbox",
            "history_checkbox",
            "observations_checkbox",
            "log_scale_checkbox",
        ):
            assert get_child(general_options, QCheckBox, checkbox_name)

        # Assert that the Case selection widget contains the expected ensembles
        ensemble_names = [
            case_selection.item(index).text() for index in range(case_selection.count())
        ]

        assert sorted(ensemble_names) == expected_ensembles

        data_names = []
        data_keys = data_types.data_type_keys_widget
        for i in range(data_keys.model().rowCount()):
            index = data_keys.model().index(i, 0)
            data_names.append(str(index.data(Qt.ItemDataRole.DisplayRole)))

        expected_data_names = [
            "POLY_RES@0",
            "COEFFS:a",
            "COEFFS:b",
            "COEFFS:c",
        ]
        expected_data_names.sort()
        data_names.sort()
        assert expected_data_names == data_names

        assert {
            plot_window._central_tab.tabText(i)
            for i in range(plot_window._central_tab.count())
        } == {
            "Cross ensemble statistics",
            "Distribution",
            "Ensemble",
            "Field update",
            "Histogram",
            "Maps",
            "Statistics",
            "Std dev",
            "Misfits",
            "Cross plot",
            "Waterfall",
        }

        model = data_keys.model()
        assert model is not None

        def tab_index_by_text(text: str) -> int:
            for i in range(plot_window._central_tab.count()):
                if plot_window._central_tab.tabText(i) == text:
                    return i
            raise AssertionError(f"Tab '{text}' not found")

        def click_plotter_item(pos: int) -> None:
            center = data_keys.visualRect(model.index(pos, 0)).center()
            viewport = data_keys.viewport()
            center = viewport.mapToGlobal(center)
            local_pos = viewport.mapFromGlobal(center)
            qtbot.mouseClick(
                data_keys.viewport(), Qt.MouseButton.LeftButton, pos=local_pos
            )

        def click_tab_index(pos: int) -> None:
            tab_bar = plot_window._central_tab.tabBar()
            tab_center = tab_bar.tabRect(pos).center()
            qtbot.mouseClick(tab_bar, Qt.MouseButton.LeftButton, pos=tab_center)

        def get_log_checkbox():
            return plot_window.findChild(QCheckBox, "log_scale_checkbox")

        # make sure plotter remembers plot types selected previously
        response_index = 0  # responses are at the start, thus POLY_RES@0 is at index0
        gen_kw_index = 3
        response_alternate_index = 1
        gen_kw_alternate_index = tab_index_by_text("Histogram")

        # check default selections
        click_plotter_item(response_index)
        assert plot_window._central_tab.currentIndex() == tab_index_by_text("Ensemble")

        # no log scale checkbox yet
        cb = get_log_checkbox()
        assert cb is not None
        assert not cb.isVisible()

        click_plotter_item(gen_kw_index)
        assert plot_window._central_tab.currentIndex() == tab_index_by_text("Histogram")

        # alter selections
        click_plotter_item(response_index)
        click_tab_index(response_alternate_index)
        click_plotter_item(gen_kw_index)
        click_tab_index(gen_kw_alternate_index)

        # verify previous selections still valid
        click_plotter_item(response_index)
        assert plot_window._central_tab.currentIndex() == response_alternate_index
        click_plotter_item(gen_kw_index)
        assert plot_window._central_tab.currentIndex() == gen_kw_alternate_index

        cb = get_log_checkbox()
        assert cb is not None
        # COEFFS distributions start at 0 (UNIFORM 0 N) and esmda posterior
        # values can go negative, so log scale is correctly suppressed here.
        assert not cb.isVisible()

        # finally click all items
        for i in range(model.rowCount()):
            click_plotter_item(i)
            for tab_index in range(plot_window._central_tab.count()):
                if not plot_window._central_tab.isTabEnabled(tab_index):
                    continue
                click_tab_index(tab_index)

        plot_window.close()


def test_that_the_manage_experiments_tool_can_be_used(esmda_has_run, qtbot):
    gui = esmda_has_run
    button_manage_experiments = gui.findChild(QToolButton, "button_Manage_experiments")
    assert button_manage_experiments
    qtbot.mouseClick(button_manage_experiments, Qt.MouseButton.LeftButton)
    experiments_panel = wait_for_child(gui, qtbot, ManageExperimentsPanel)

    storage_widget = get_child(experiments_panel, StorageWidget)
    tree_view = get_child(storage_widget, QTreeView)
    tree_view.expandAll()

    assert tree_view.model().rowCount() == 1
    assert tree_view.model().rowCount(tree_view.model().index(0, 0)) == 4


def test_that_the_manage_experiments_tool_can_be_used_with_clean_storage(
    opened_main_window_poly, qtbot
):
    gui = opened_main_window_poly

    button_manage_experiments = gui.findChild(QToolButton, "button_Manage_experiments")
    assert button_manage_experiments
    qtbot.mouseClick(button_manage_experiments, Qt.MouseButton.LeftButton)
    experiments_panel = wait_for_child(gui, qtbot, ManageExperimentsPanel)

    storage_widget = get_child(experiments_panel, StorageWidget)
    tree_view = get_child(storage_widget, QTreeView)
    tree_view.expandAll()

    assert tree_view.model().rowCount() == 0

    sample_parameters_in_gui(
        qtbot, gui, experiment_name="my-experiment", ensemble_name="_new_ensemble_"
    )
    tree_view.expandAll()

    assert tree_view.model().rowCount() == 1
    assert tree_view.model().rowCount(tree_view.model().index(0, 0)) == 1
    assert "_new_ensemble_" in tree_view.model().index(
        0, 0, tree_view.model().index(0, 0)
    ).data(0)


def test_that_sample_parameters_creates_an_experiment_with_sampled_parameters(
    opened_main_window_poly, qtbot, monkeypatch
):
    gui = opened_main_window_poly
    information_messages = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, text: information_messages.append(text),
    )

    experiment_panel = get_child(gui, ExperimentPanel)
    combo_box = get_child(experiment_panel, QComboBox, name="experiment_type")
    combo_box.setCurrentText("Sample parameters")
    panel = experiment_panel._experiment_widgets[
        experiment_panel.get_current_experiment_type()
    ]
    panel._experiment_name_field.setText("sampled")
    panel._ensemble_name_field.setText("prior")
    panel._active_realizations_field.setText("0-2")

    start_utility_action(qtbot, experiment_panel)

    assert information_messages == [
        "Sampled parameters for 3 realization(s) into sampled : prior"
    ]
    ensemble = gui.notifier.storage.get_experiment_by_name(
        "sampled"
    ).get_ensemble_by_name("prior")
    assert ensemble.get_realization_mask_with_parameters().tolist() == [
        True,
        True,
        True,
    ] + [False] * (ensemble.ensemble_size - 3)
    assert gui.findChild(RunDialog) is None


@pytest.mark.usefixtures("use_tmpdir")
def test_that_load_results_manually_can_be_run_after_esmda(esmda_has_run, qtbot):
    load_results_manually(qtbot, esmda_has_run)


def test_that_a_failing_job_shows_error_message_with_context(
    opened_main_window_poly, qtbot, use_tmpdir
):
    gui = opened_main_window_poly

    # break poly eval script so realz fail
    poly_py = Path("poly_eval.py")
    poly_py.write_text(
        dedent(
            """\
                #!/usr/bin/env python

                if __name__ == "__main__":
                    raise RuntimeError('Argh')
                """
        ),
        encoding="utf-8",
    )
    poly_py.chmod(poly_py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    with contextlib.suppress(FileNotFoundError):
        shutil.rmtree("poly_out")
    # Select correct experiment in the simulation panel
    experiment_panel = get_child(gui, ExperimentPanel)
    simulation_mode_combo = get_child(experiment_panel, QComboBox)
    simulation_mode_combo.setCurrentText(SingleTestRun.name())

    # Click start simulation and agree to the message
    run_experiment = get_child(experiment_panel, QWidget, name="run_experiment")
    qtbot.mouseClick(run_experiment, Qt.MouseButton.LeftButton)

    run_dialog = wait_for_child(gui, qtbot, RunDialog)
    qtbot.waitUntil(lambda: run_dialog.fail_msg_box is not None, timeout=100000)
    error_dialog: Suggestor = run_dialog.fail_msg_box

    assert "ERT experiment failed" in error_dialog.findChild(QLabel).text()
    expected_substrings = [
        "Realization: 0 failed after reaching max submit (1)",
        "Step poly_eval failed",
        "Process exited with status code 1",
        "Traceback",
        "raise RuntimeError('Argh')",
        "RuntimeError: Argh",
    ]
    suggestor_messages = (
        error_dialog.findChild(QWidget, name="suggestor_messages")
        .findChild(QLabel)
        .text()
    )
    for substring in expected_substrings:
        assert substring in suggestor_messages


@pytest.mark.skip_mac_ci
@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_gui_plotter_works_when_no_data(qtbot, monkeypatch, use_tmpdir):
    monkeypatch.setattr(PlotApi, "get_all_ensembles", lambda _: [])
    config_file = "minimal_config.ert"
    Path(config_file).write_text(
        "NUM_REALIZATIONS 1\nENSPATH storage\nQUEUE_SYSTEM LOCAL", encoding="utf-8"
    )

    args_mock = Mock()
    args_mock.config = config_file
    ert_config = ErtConfig.from_file(config_file)
    # Open up storage to create it, so that ert server can be mounted onto it
    # Not creating will result in ert server hanging/lagging
    open_storage(ert_config.ens_path, mode="r")

    with ErtServerController.init_service(
        project=Path(ert_config.ens_path).absolute(),
    ):
        gui = _setup_main_window(
            ert_config, args_mock, GUILogHandler(), ert_config.ens_path
        )
        qtbot.addWidget(gui)

        button_plot_tool = gui.findChild(QToolButton, "button_Create_plot")
        assert button_plot_tool
        qtbot.mouseClick(button_plot_tool, Qt.MouseButton.LeftButton)
        plot_window = wait_for_child(gui, qtbot, PlotWindow)

        ensemble_plot_names = get_child(
            plot_window, EnsembleSelectListWidget, "ensemble_selector"
        ).get_checked_ensembles()
        assert len(ensemble_plot_names) == 0


@pytest.mark.skip_mac_ci
@pytest.mark.usefixtures("use_tmpdir", "use_site_configurations_with_no_queue_options")
def test_right_click_plot_button_opens_external_plotter(qtbot, use_tmpdir, monkeypatch):
    monkeypatch.setattr(PlotApi, "get_all_ensembles", lambda _: [])
    config_file = "minimal_config.ert"
    Path(config_file).write_text(
        "NUM_REALIZATIONS 1\nENSPATH storage\nQUEUE_SYSTEM LOCAL", encoding="utf-8"
    )

    # Open up storage to create it, so that ert server can be mounted onto it
    # Not creating will result in ert server hanging/lagging
    open_storage("storage", mode="r")

    args_mock = Mock()
    args_mock.config = config_file
    ert_config = ErtConfig.from_file(config_file)
    with ErtServerController.init_service(
        project=Path(ert_config.ens_path).absolute(),
    ):
        gui = _setup_main_window(
            ert_config, args_mock, GUILogHandler(), ert_config.ens_path
        )
        qtbot.addWidget(gui)

        button_plot_tool = gui.findChild(QToolButton, "button_Create_plot")
        assert button_plot_tool

        def top_level_plotter_windows() -> list[PlotWindow]:
            return [
                win
                for win in QApplication.topLevelWidgets()
                if isinstance(win, PlotWindow)
                and "Plotting" in win.windowTitle()
                and win.isVisible()
            ]

        def right_click_plotter_button() -> None:
            top_level_windows = len(top_level_plotter_windows())
            qtbot.mouseClick(button_plot_tool, Qt.MouseButton.RightButton)
            qtbot.wait_until(
                lambda: len(top_level_plotter_windows()) > top_level_windows,
                timeout=5000,
            )

        right_click_plotter_button()
        right_click_plotter_button()
        right_click_plotter_button()

        window_list = top_level_plotter_windows()
        assert len(window_list) == 3

        for window in window_list:
            window.close()

        qtbot.wait_until(lambda: not top_level_plotter_windows(), timeout=5000)

        qtbot.mouseClick(button_plot_tool, Qt.MouseButton.LeftButton)
        plot_window = wait_for_child(gui, qtbot, PlotWindow)
        assert plot_window
        assert "Plotting" in plot_window.windowTitle()

    gui.close()


def test_that_es_mda_select_prior_run_box_is_disabled_when_there_are_no_valid_cases(
    qtbot, opened_main_window_minimal_realizations, run_experiment
):
    gui = opened_main_window_minimal_realizations

    combo_box = get_child(gui, QComboBox, name="experiment_type")
    qtbot.mouseClick(combo_box, Qt.MouseButton.LeftButton)
    assert combo_box.count() == NUMBER_OF_PANELS
    combo_box.setCurrentText(MultipleDataAssimilation.display_name())

    assert combo_box.currentText() == MultipleDataAssimilation.display_name()

    es_mda_panel = get_child(gui, QWidget, name="ES_MDA_panel")
    assert es_mda_panel

    select_prior_button = get_child(
        es_mda_panel, QCheckBox, name="select_prior_checkbox_esmda"
    )
    ensemble_selector = get_child(es_mda_panel, EnsembleSelector)

    assert select_prior_button

    assert ensemble_selector.count() == 0
    assert not select_prior_button.isEnabled()

    sample_parameters_in_gui(qtbot, gui, ensemble_name="test_ensemble")

    assert ensemble_selector.count() == 1
    assert select_prior_button.isEnabled()

    run_experiment(EnsembleExperiment, gui)

    assert ensemble_selector.count() == 2
    assert select_prior_button.isEnabled()


@pytest.mark.usefixtures("copy_poly_case")
def test_that_the_help_menu_contains_the_about_dialog(qtbot):
    args = Mock()
    args.config = "poly.ert"
    gui, *_ = ert.gui.main._start_initial_gui_window(args, GUILogHandler())
    assert gui.windowTitle().startswith("ERT - poly.ert")
    menu_bar = gui.menuBar()
    assert isinstance(menu_bar, QMenuBar)
    get_child(menu_bar, QAction, name="about_action").trigger()
    about_dialog = wait_for_child(gui, qtbot, AboutDialog)
    assert about_dialog.windowTitle() == "About"
    qtbot.mouseClick(
        get_child(about_dialog, QPushButton, name="close_button"),
        Qt.MouseButton.LeftButton,
    )


@pytest.mark.parametrize(
    ("exp_type", "panel_name"),
    [
        (EnsembleExperiment, "Ensemble_experiment_panel"),
        (EnsembleSmoother, "ensemble_smoother_panel"),
        (EnsembleInformationFilter, "enif_panel"),
        (MultipleDataAssimilation, "ES_MDA_panel"),
    ],
)
def test_that_the_run_experiment_button_is_disabled_when_the_experiment_name_is_invalid(
    opened_main_window_poly, qtbot, exp_type, panel_name
):
    gui = opened_main_window_poly
    experiment_panel = get_child(gui, ExperimentPanel)
    experiment_types = get_child(experiment_panel, QComboBox, name="experiment_type")
    run_experiment = get_child(experiment_panel, QWidget, name="run_experiment")

    experiment_types.setCurrentText(exp_type.display_name())

    experiment_config_panel = get_child(gui, QWidget, name=panel_name)
    experiment_field = get_child(
        experiment_config_panel, StringBox, name="experiment_field"
    )
    experiment_field.setText(" @not val id")
    assert not run_experiment.isEnabled()

    experiment_field.setText("valid_")
    assert run_experiment.isEnabled()


def test_that_simulation_status_button_adds_menu_on_subsequent_runs(
    opened_main_window_poly, qtbot
):
    gui = opened_main_window_poly

    def find_and_click_button(
        button_name: str, *, should_click: bool, expected_enabled_state: bool
    ):
        button = gui.findChild(SidebarToolButton, button_name)
        assert button
        assert button.isEnabled() == expected_enabled_state
        if should_click:
            qtbot.mouseClick(button, Qt.MouseButton.LeftButton)

    def find_and_check_selected(button_name: str, *, expected_selected_state: bool):
        button = gui.findChild(SidebarToolButton, button_name)
        assert button
        assert button.isChecked() == expected_selected_state

    def run_experiment():
        run_experiment_panel = wait_for_child(gui, qtbot, ExperimentPanel)
        qtbot.wait_until(lambda: not run_experiment_panel.isHidden(), timeout=5000)
        assert run_experiment_panel.run_button.isEnabled()
        qtbot.mouseClick(run_experiment_panel.run_button, Qt.MouseButton.LeftButton)

    def wait_for_simulation_completed():
        run_dialogs = get_children(gui, RunDialog)
        dialog = run_dialogs[-1]
        qtbot.wait_until(lambda: not dialog.isHidden(), timeout=5000)
        qtbot.wait_until(lambda: dialog.is_experiment_done() is True, timeout=15000)

    # not clickable since no simulations started yet
    find_and_click_button(
        "button_Experiment_status", should_click=False, expected_enabled_state=False
    )
    find_and_click_button(
        "button_Start_experiment", should_click=True, expected_enabled_state=True
    )

    run_experiment()
    wait_for_simulation_completed()

    # just toggle to see if next button yields intended change
    find_and_click_button(
        "button_Start_experiment", should_click=True, expected_enabled_state=True
    )
    experiments_panel = wait_for_child(gui, qtbot, ExperimentPanel)
    qtbot.wait_until(lambda: not experiments_panel.isHidden(), timeout=5000)

    find_and_click_button(
        "button_Experiment_status", should_click=True, expected_enabled_state=True
    )
    run_dialog = wait_for_child(gui, qtbot, RunDialog)
    qtbot.wait_until(lambda: not run_dialog.isHidden(), timeout=5000)

    # verify no drop menu
    button_simulation_status = gui.findChild(
        SidebarToolButton, "button_Experiment_status"
    )
    assert button_simulation_status.menu() is None

    find_and_click_button(
        "button_Start_experiment", should_click=True, expected_enabled_state=True
    )
    QTimer.singleShot(
        500, lambda: handle_runpath_dialog(gui, qtbot, delete_runpath=True)
    )
    run_experiment()
    wait_for_simulation_completed()

    # verify menu available
    assert len(button_simulation_status.menu().actions()) == 2

    find_and_click_button(
        "button_Start_experiment", should_click=True, expected_enabled_state=True
    )
    QTimer.singleShot(
        500, lambda: handle_runpath_dialog(gui, qtbot, delete_runpath=True)
    )
    run_experiment()
    wait_for_simulation_completed()

    # click on something else just to shift focus
    find_and_click_button(
        "button_Start_experiment", should_click=True, expected_enabled_state=True
    )
    # verify correct button in focus
    find_and_check_selected("button_Start_experiment", expected_selected_state=True)
    find_and_check_selected("button_Experiment_status", expected_selected_state=False)

    assert len(button_simulation_status.menu().actions()) == 3
    for choice in button_simulation_status.menu().actions():
        assert "Single realization test-run" in choice.text()

        # verify correct button in focus when selecting from drop-down
        choice.trigger()
        find_and_check_selected(
            "button_Start_experiment", expected_selected_state=False
        )
        find_and_check_selected(
            "button_Experiment_status", expected_selected_state=True
        )


def test_that_visible_experiment_label_matches_bold_simulation_menu_action(
    opened_main_window_poly, qtbot, run_experiment
):
    gui = opened_main_window_poly

    runs = {}
    actions = {}
    titles = []

    def retrieve_latest_dialog_title(expected_dialogs_number):
        run_dialogs = get_children(gui, RunDialog)
        assert len(run_dialogs) == expected_dialogs_number
        latest_run_dialog = run_dialogs[-1]
        latest_run_title = latest_run_dialog._experiment_name_label.text()
        assert latest_run_title not in titles
        titles.append(latest_run_title)
        runs[latest_run_title] = latest_run_dialog

    def retrieve_existing_menu_actions(expected_actions_number):
        simulation_status_menu = gui.findChild(
            SidebarToolButton, "button_Experiment_status"
        ).menu()
        assert len(simulation_status_menu.actions()) == expected_actions_number
        for action in simulation_status_menu.actions():
            actions[action.text()] = action

    def verify_only_latest_run_is_marked_bold_and_dialog_visible_on_new_experiment():
        for title in titles[:-1]:
            assert not actions[title].font().bold()
            assert runs[title].isHidden()

        latest_run_title = titles[-1]
        assert actions[latest_run_title].font().bold()
        assert not runs[latest_run_title].isHidden()

    def verify_clicking_on_action_changes_bold_action_and_visible_dialog():
        first_run_title = titles[0]
        first_run_dialog = runs[first_run_title]

        latest_run_title = titles[-1]
        currently_active_dialog = runs[latest_run_title]

        first_run_action = actions[first_run_title]
        first_run_action.trigger()
        qtbot.wait_until(currently_active_dialog.isHidden, timeout=5000)
        assert not first_run_dialog.isHidden()
        assert actions[first_run_title].font().bold()

    run_experiment(SingleTestRun, gui)
    retrieve_latest_dialog_title(1)

    run_experiment(SingleTestRun, gui)
    retrieve_latest_dialog_title(2)
    retrieve_existing_menu_actions(2)
    verify_only_latest_run_is_marked_bold_and_dialog_visible_on_new_experiment()
    verify_clicking_on_action_changes_bold_action_and_visible_dialog()

    run_experiment(SingleTestRun, gui)
    retrieve_latest_dialog_title(3)
    retrieve_existing_menu_actions(3)
    verify_only_latest_run_is_marked_bold_and_dialog_visible_on_new_experiment()
    verify_clicking_on_action_changes_bold_action_and_visible_dialog()


def test_that_run_dialogs_added_within_the_same_second_get_distinct_names(
    opened_main_window_poly, qtbot
):
    gui = opened_main_window_poly

    def make_run_dialog():
        api = MagicMock()
        api.experiment_name = "Ensemble experiment"
        dialog = RunDialog("Test", api, SimpleQueue(), MagicMock())
        qtbot.addWidget(dialog)
        return dialog

    first, second = make_run_dialog(), make_run_dialog()
    second.set_experiment_name(first.property("experiment_name"))

    gui.slot_add_widget(first)
    gui.slot_add_widget(second)

    first_name = first.property("experiment_name")
    second_name = second.property("experiment_name")
    assert second_name == f"{first_name} (2)"
    assert second._experiment_name_label.text() == second_name
    assert gui.central_panels_map[first_name] is first
    assert gui.central_panels_map[second_name] is second

    menu = gui.findChild(SidebarToolButton, "button_Experiment_status").menu()
    assert [action.text() for action in menu.actions()] == [second_name, first_name]


def test_warnings_from_forward_model_are_propagated_to_ert_main_window_post_simulation(
    qtbot, opened_main_window_poly, use_tmpdir
):
    forward_model_file = Path("WARNING_EXAMPLE")
    forward_model_file.write_text(
        """
    EXECUTABLE warning.py""",
        encoding="utf-8",
    )

    script_file = Path("warning.py")
    script_file_content = """#!/usr/bin/env python
import warnings
warnings.warn('Foobar')"""

    script_file.write_text(dedent(script_file_content), encoding="utf-8")

    script_file.chmod(
        script_file.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )

    config_file = "config.ert"
    config_file_content = """\
            NUM_REALIZATIONS 1
            INSTALL_JOB poly_eval WARNING_EXAMPLE
            FORWARD_MODEL poly_eval
        """
    Path(config_file).write_text(dedent(config_file_content), encoding="utf-8")

    ert_config = ErtConfig.from_file(config_file)
    args_mock = Mock()
    args_mock.config = config_file

    gui = _setup_main_window(
        ert_config, args_mock, GUILogHandler(), ert_config.ens_path
    )
    qtbot.addWidget(gui)

    experiments_panel = wait_for_child(gui, qtbot, ExperimentPanel)
    qtbot.wait_until(lambda: not experiments_panel.isHidden(), timeout=5000)
    qtbot.mouseClick(experiments_panel.run_button, Qt.MouseButton.LeftButton)

    run_dialog = wait_for_child(gui, qtbot, RunDialog)

    qtbot.wait_until(lambda: run_dialog.fail_msg_box is not None, timeout=20000)
    expected_messages = [
        "ERT experiment succeeded!",
        "These warnings were detected",
        "UserWarning: Foobar",
    ]
    messages = "\n".join(
        [child.text() for child in run_dialog.fail_msg_box.findChildren(QLabel)]
    )

    for expected_message in expected_messages:
        assert expected_message in messages

    # Regression test for total progress bar being green given
    # PostExperimentWarning and no failures
    assert (
        run_dialog._total_progress_label.text()
        == "Total progress 100% — Experiment completed."
    )

    # Test that show_warnings_button enables and disables
    # the suggestor window containing warnings/errors
    assert run_dialog.fail_msg_box.isVisible()
    show_warnings_button = run_dialog.show_warnings_button
    assert show_warnings_button.isEnabled()
    show_warnings_button.click()
    assert not run_dialog.fail_msg_box.isVisible()
    show_warnings_button.click()
    assert run_dialog.fail_msg_box.isVisible()


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize(
    ("existing_runpath", "delete_runpath", "proceed", "deletion_succeeds"),
    [
        (False, False, True, True),
        (True, False, True, True),
        (True, True, True, True),
        (True, False, False, True),
        (True, True, False, False),
        (True, True, True, False),
    ],
)
def test_that_run_action_registers_once_and_reuses_config_id(
    qtbot, existing_runpath, delete_runpath, proceed, deletion_succeeds
):
    config = ErtConfig.from_file("poly.ert")
    with open_storage(config.ens_path, mode="w"):
        pass
    notifier = ErtNotifier()
    notifier.set_storage(config.ens_path)
    panel = ExperimentPanel(config, notifier, "poly.ert")
    qtbot.addWidget(panel)
    args = panel.get_experiment_arguments()
    client = Mock(spec=ErtClient)
    client.register_ert_experiment.return_value = "registered-config"
    client.get_runmodel_data.return_value = {
        "number_of_existing_runpaths": 1,
        "number_of_active_realizations": 1,
        "supports_rerunning_failed_realizations": False,
    }
    client.runpath_exists.return_value = existing_runpath
    if not deletion_succeeds:
        client.runpath_delete.side_effect = PermissionError("Permission denied")
    client.start_experiment_ert.return_value = None
    event_queue = SimpleQueue()
    event_thread = Mock()
    client.setup_event_queue_from_ws_endpoint.return_value = event_queue, event_thread

    def accept_runpath_warning():
        if client.runpath_delete.called:
            return (
                QMessageBox.StandardButton.Yes
                if proceed
                else QMessageBox.StandardButton.No
            )
        message_box = get_child(panel, QMessageBox, name="RUNPATH_WARNING_BOX")
        checkbox = message_box.checkBox()
        assert checkbox is not None
        checkbox.setChecked(delete_runpath)
        return (
            QMessageBox.StandardButton.Yes
            if proceed or delete_runpath
            else QMessageBox.StandardButton.No
        )

    try:
        with (
            patch.object(ErtClient, "get_client", return_value=client),
            patch.object(panel, "get_experiment_arguments", return_value=args),
            patch.object(
                QMessageBox, "exec", side_effect=accept_runpath_warning
            ) as warning,
            patch.object(QMessageBox, "warning") as deletion_failed_warning,
            patch.object(RunDialog, "setup_event_monitoring") as monitor,
            (
                qtbot.waitSignal(panel.experiment_started)
                if proceed
                else qtbot.assertNotEmitted(panel.experiment_started)
            ),
        ):
            qtbot.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)

        client.register_ert_experiment.assert_called_once_with(config, args)
        client.get_runmodel_data.assert_called_once_with("registered-config")
        client.runpath_exists.assert_called_once_with("registered-config")
        if existing_runpath:
            assert warning.call_count == (2 if not deletion_succeeds else 1)
            assert deletion_failed_warning.call_count == (
                1 if delete_runpath and not deletion_succeeds else 0
            )
        else:
            warning.assert_not_called()
        if not proceed:
            client.discard_registration.assert_called_once_with("registered-config")
            if delete_runpath:
                client.runpath_delete.assert_called_once_with("registered-config")
            else:
                client.runpath_delete.assert_not_called()
            client.start_experiment_ert.assert_not_called()
            client.setup_event_queue_from_ws_endpoint.assert_not_called()
            monitor.assert_not_called()
            event_thread.start.assert_not_called()
            assert panel.run_button.isEnabled()
            assert not notifier.is_experiment_running
            return
        if delete_runpath:
            client.runpath_delete.assert_called_once_with("registered-config")
        else:
            client.runpath_delete.assert_not_called()
        client.start_experiment_ert.assert_called_once_with("registered-config")
        client.discard_registration.assert_not_called()
        client.setup_event_queue_from_ws_endpoint.assert_called_once_with(
            "registered-config"
        )
        monitor.assert_called_once()
        event_thread.start.assert_called_once()
        assert not panel.run_button.isEnabled()
        assert notifier.is_experiment_running
        qtbot.addWidget(panel._dialog)
    finally:
        notifier.storage.close()


@pytest.mark.parametrize("failing_method", ["get_runmodel_data", "runpath_exists"])
def test_that_preflight_errors_discard_the_registration(
    opened_main_window_poly, failing_method
):
    panel = get_child(opened_main_window_poly, ExperimentPanel)
    client = Mock(spec=ErtClient)
    client.register_ert_experiment.return_value = "registered-config"
    getattr(client, failing_method).side_effect = RuntimeError("Preflight error")

    with (
        patch.object(ErtClient, "get_client", return_value=client),
        pytest.raises(RuntimeError, match="Preflight error"),
    ):
        panel.run_experiment()

    client.discard_registration.assert_called_once_with("registered-config")
    client.start_experiment_ert.assert_not_called()
    assert panel.run_button.isEnabled()


@pytest.mark.parametrize(
    "failing_method", ["get_runmodel_data", "start_experiment_ert"]
)
def test_that_request_errors_when_starting_show_a_warning_and_discard_the_registration(
    opened_main_window_poly, failing_method
):
    panel = get_child(opened_main_window_poly, ExperimentPanel)
    client = Mock(spec=ErtClient)
    client.register_ert_experiment.return_value = "registered-config"
    client.runpath_exists.return_value = False
    getattr(client, failing_method).side_effect = httpx.RequestError("Server down")

    with (
        patch.object(ErtClient, "get_client", return_value=client),
        patch.object(QMessageBox, "warning") as warning,
    ):
        panel.run_experiment()

    warning.assert_called_once()
    assert "Server down" in warning.call_args.args[2]
    client.discard_registration.assert_called_once_with("registered-config")
    assert panel.run_button.isEnabled()


def test_that_failing_to_discard_the_registration_shows_both_errors(
    opened_main_window_poly,
):
    panel = get_child(opened_main_window_poly, ExperimentPanel)
    client = Mock(spec=ErtClient)
    client.register_ert_experiment.return_value = "registered-config"
    client.runpath_exists.return_value = False
    client.start_experiment_ert.side_effect = httpx.RequestError("Start failed")
    client.discard_registration.side_effect = httpx.RequestError("Discard failed")

    with (
        patch.object(ErtClient, "get_client", return_value=client),
        patch.object(QMessageBox, "warning") as warning,
    ):
        panel.run_experiment()

    assert warning.call_count == 2
    assert "Start failed" in warning.call_args_list[0].args[2]
    assert "Discard failed" in warning.call_args_list[1].args[2]


def test_that_request_error_when_rerunning_failed_realizations_restores_controls(
    opened_main_window_poly,
):
    panel = get_child(opened_main_window_poly, ExperimentPanel)
    client = Mock(spec=ErtClient)
    client.register_ert_experiment.return_value = "registered-config"
    client.get_runmodel_data.return_value = {
        "number_of_existing_runpaths": 0,
        "number_of_active_realizations": 1,
        "supports_rerunning_failed_realizations": True,
    }
    client.runpath_exists.return_value = False
    client.setup_event_queue_from_ws_endpoint.return_value = SimpleQueue(), Mock()

    with (
        patch.object(ErtClient, "get_client", return_value=client),
        patch.object(RunDialog, "setup_event_monitoring"),
        patch.object(QMessageBox, "warning") as warning,
    ):
        panel.run_experiment()
        dialog = panel._dialog
        dialog.rerun_button.setEnabled(True)
        client.start_experiment_ert.side_effect = httpx.RequestError("Server down")

        dialog.rerun_button.click()

    warning.assert_called_once()
    assert "Server down" in warning.call_args.args[2]
    assert dialog.rerun_button.isEnabled()
    assert not dialog.kill_button.isEnabled()
    assert not dialog._is_rerunning_failed_realizations


def test_that_declining_runpath_reuse_leaves_storage_unlocked(
    qtbot, opened_main_window_poly
):
    gui = opened_main_window_poly
    run_experiment_panel = wait_for_child(gui, qtbot, ExperimentPanel)
    get_child(run_experiment_panel, QComboBox).setCurrentText(
        EnsembleExperiment.display_name()
    )
    runpath = gui.ert_config.runpath_config.runpath_format_string.replace(
        "<IENS>", "0"
    ).replace("<ITER>", "0")
    Path(runpath).mkdir(parents=True, exist_ok=True)

    with (
        patch.object(
            QMessageBox, "exec", return_value=QMessageBox.StandardButton.No
        ) as warning,
        patch.object(ErtClient, "start_experiment_ert") as start,
    ):
        run_experiment_panel.run_experiment()
        warning.assert_called_once()
        start.assert_not_called()
    with open_storage(gui.ert_config.ens_path, mode="w"):
        pass


@pytest.mark.usefixtures("qtbot")
def test_that_summary_of_experiment_is_logged_when_running_poly_example_with_design_matrix(  # ruff: ignore[line-too-long]
    copy_poly_case_with_design_matrix,
    caplog,
    run_experiment,
):
    caplog.set_level(logging.INFO)

    num_realizations = 5
    a_values = list(range(num_realizations))
    design_dict = {
        "REAL": list(range(num_realizations)),
        "a": a_values,
    }
    default_list = [["b", 1], ["c", 2]]
    copy_poly_case_with_design_matrix(design_dict, default_list)

    with open_gui_with_config("poly.ert") as gui:
        run_experiment(SingleTestRun, gui)

    assert "Experiment summary:" in caplog.text
    assert "Runmodel: test_run" in caplog.text
    assert "Realizations: 1" in caplog.text
    assert "Parameters: 3" in caplog.text
    assert "Observations: 5" in caplog.text


@pytest.mark.usefixtures("copy_poly_case", "qtbot")
def test_that_esmda_from_gui_keeps_design_matrix_integers_with_sampled_priority(
    run_experiment,
):
    _create_design_matrix(
        "poly_design.xlsx", pl.DataFrame({"REAL": [0, 1], "int_param": [1, 2]})
    )
    Path("poly.ert").write_text(
        dedent(
            f"""\
            QUEUE_SYSTEM LOCAL
            QUEUE_OPTION LOCAL MAX_RUNNING {local_max_running()}
            RUNPATH poly_out/realization-<IENS>/iter-<ITER>
            OBS_CONFIG observations
            NUM_REALIZATIONS 2
            GEN_KW COEFFS coeff_priors
            GEN_DATA POLY_RES RESULT_FILE:poly.out
            DESIGN_MATRIX poly_design.xlsx PRIORITY:sampled
            ANALYSIS_SET_VAR STD_ENKF WEIGHTS 1
            INSTALL_JOB poly_eval POLY_EVAL
            FORWARD_MODEL poly_eval
            """
        ),
        encoding="utf-8",
    )

    with open_gui_with_config("poly.ert") as gui:
        run_experiment(MultipleDataAssimilation, gui)

    with open_storage(ErtConfig.from_file("poly.ert").ens_path) as storage:
        prior = next(
            ensemble for ensemble in storage.ensembles if ensemble.iteration == 0
        )
        int_param = prior.load_parameters("int_param")["int_param"]
    assert int_param.dtype.is_integer()
    assert int_param.to_list() == [1, 2]
