from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pandas as pd
import pytest
from httpx import RequestError
from matplotlib.backend_bases import Event, MouseEvent
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QLabel,
    QPushButton,
    QToolButton,
    QToolTip,
)
from pytestqt.qtbot import QtBot

from ert.config import Field
from ert.config.breakthrough_config import BreakthroughConfig
from ert.config.distribution import RawSettings
from ert.config.gen_kw_config import DataSource, GenKwConfig
from ert.field_utils import ErtboxParameters, FieldFileFormat
from ert.gui.plotting.ert_plots.histogram import HistogramPlot
from ert.gui.plotting.ert_plots.maps import MISFIT_MAP_TITLE
from ert.gui.plotting.models import DataTypeSeparator
from ert.gui.plotting.plot_api import EnsembleObject, PlotApi, PlotApiKeyDefinition
from ert.gui.plotting.plot_window import (
    PlotWindow,
    create_error_dialog,
    handle_exception,
)
from ert.gui.plotting.utils import PlotConfig, PlotContext
from ert.gui.plotting.utils.plot_maps import (
    CROSSPLOT,
    DISTRIBUTION,
    ENSEMBLE,
    ERT_PLOT_MAP,
    HISTOGRAM,
    MAPS,
    MISFITS,
    STATISTICS,
)
from ert.gui.plotting.widgets import DataTypeKeysWidget
from ert.gui.plotting.widgets.collapsible_section import CollapsibleSection
from ert.gui.plotting.widgets.plot_ensemble_selection_widget import (
    EnsembleSelectListWidget,
)
from ert.gui.plotting.widgets.plot_widget import PlotWidget
from ert.services import ErtServerController

EVEREST_KEY_DEFS = [
    PlotApiKeyDefinition(
        "obj1",
        metadata={"data_origin": "everest_objectives"},
        observations=False,
        dimensionality=2,
    ),
    PlotApiKeyDefinition(
        "ctrl1",
        metadata={"data_origin": "everest_parameters"},
        observations=False,
        dimensionality=1,
    ),
    PlotApiKeyDefinition(
        "con1",
        metadata={"data_origin": "everest_constraints"},
        observations=False,
        dimensionality=2,
    ),
]

OBSERVATION_KEY_DEFS = [
    PlotApiKeyDefinition(
        "obs1",
        metadata={"data_origin": "everest_observations"},
        observations=True,
        dimensionality=2,
    )
]


def test_pressing_copy_button_in_error_dialog(qtbot: QtBot):
    qd = create_error_dialog("hello", "world")
    qtbot.addWidget(qd)

    qtbot.mouseClick(
        qd.findChild(QPushButton, name="copy_button"), Qt.MouseButton.LeftButton
    )
    assert QApplication.clipboard().text() == "world"


def test_that_request_error_dialog_includes_the_underlying_error_message(
    monkeypatch: pytest.MonkeyPatch,
):
    open_error_dialog = MagicMock()
    monkeypatch.setattr(
        "ert.gui.plotting.plot_window.open_error_dialog", open_error_dialog
    )

    handle_exception(RequestError("Response key FOPR not found"))

    title, content = open_error_dialog.call_args.args
    assert title == "RequestError"
    assert "An error occurred while making a request to the Plot API." in content
    assert "Response key FOPR not found" in content


@pytest.fixture
def mock_plot_api(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    api = MagicMock(spec=PlotApi)
    storage_version = "0.0"
    api.api_version = storage_version
    api.observations_by_experiment.return_value = {}
    monkeypatch.setattr(
        "ert.gui.plotting.plot_window.get_storage_api_version", lambda: storage_version
    )
    monkeypatch.setattr(
        "ert.gui.plotting.plot_window.PlotApi", MagicMock(return_value=api)
    )
    return api


@pytest.mark.slow
def test_that_no_data_message_is_displayed(qtbot: QtBot, tmp_path, use_tmpdir):
    with ErtServerController.init_service(project=tmp_path):
        pw = PlotWindow("", tmp_path, None)
        qtbot.addWidget(pw)
        pw.show()
        widget = pw._central_tab.currentWidget()

        assert isinstance(widget, PlotWidget)

        fig = widget._figure
        texts = fig.texts
        assert len(texts) == 1
        assert (
            texts[0].get_text()
            == "No data to visualize. Head over to 'Start experiment' to get started!"
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("key_defs", "expected"),
    [(OBSERVATION_KEY_DEFS, "Observations available"), ([], None)],
)
def test_that_legend_displays_correct_message(
    qtbot: QtBot, tmp_path, use_tmpdir, key_defs, expected, mock_plot_api
):

    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = key_defs

    with ErtServerController.init_service(project=tmp_path):
        pw = PlotWindow("", tmp_path, None)
        qtbot.addWidget(pw)
        pw.show()

        legend_label = pw._data_type_keys_widget.findChild(
            QLabel, name="observation_legend_label"
        )
        if expected is None:
            assert not legend_label
        else:
            assert legend_label
            assert legend_label.text() == expected


@pytest.mark.slow
def test_that_observation_legend_is_not_displayed_when_its_everest(
    qtbot: QtBot,
    tmp_path,
    use_tmpdir,
    monkeypatch,
):
    monkeypatch.setattr(
        "ert.gui.plotting.widgets.data_type_keys_widget.is_everest_application",
        lambda: True,
    )

    with ErtServerController.init_service(project=tmp_path):
        pw = PlotWindow("", tmp_path, None)
        qtbot.addWidget(pw)
        pw.show()

        legend_label = pw._data_type_keys_widget.findChild(
            QLabel, name="observation_legend_label"
        )
        assert not legend_label


def test_warning_is_visible_on_incompatible_plot_api_version(
    qtbot: QtBot, tmp_path, monkeypatch
):
    mock_plot_api_cls = MagicMock(spec=PlotApi)
    mock_plot_api = MagicMock(spec=PlotApi)
    mock_plot_api_cls.return_value = mock_plot_api

    mock_get_data = MagicMock()
    mock_get_data.return_value = "0.2"

    monkeypatch.setattr("ert.gui.plotting.plot_window.PlotApi", mock_plot_api_cls)
    monkeypatch.setattr(
        "ert.gui.plotting.plot_window.get_storage_api_version",
        mock_get_data,
    )

    pw = PlotWindow("", tmp_path, None)
    qtbot.addWidget(pw)
    pw.show()

    label = pw.findChild(QLabel, name="plot_api_warning_label")
    assert label
    assert label.isVisible()
    assert label.text().startswith("<b>Plot API version mismatch detected")


@pytest.mark.slow
def test_that_plotting_gen_kw_parameter_with_negative_values_hides_log_scale_checkbox(
    qtbot: QtBot,
    mock_plot_api,
):
    """Verify sidebar log-scale checkbox behavior for GEN_KW values.

    The checkbox is hidden for keys with negative values, and its checked state
    is preserved when switching back to a key that supports log scale.
    """
    plot_api_key_def_positive = PlotApiKeyDefinition(
        "gen_kw_a",
        metadata={"data_origin": "GEN_KW"},
        observations=False,
        dimensionality=1,
        parameter=GenKwConfig(
            name="gen_kw_a", distribution={"name": "uniform", "min": 0, "max": 1}
        ),
    )
    plot_api_key_def_negative = PlotApiKeyDefinition(
        "gen_kw_b",
        metadata={"data_origin": "GEN_KW"},
        observations=False,
        dimensionality=1,
        parameter=GenKwConfig(
            name="gen_kw_b", distribution={"name": "uniform", "min": -1, "max": 0}
        ),
    )

    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = [
        plot_api_key_def_positive,
        plot_api_key_def_negative,
    ]

    def mock_data_for_parameter(ensemble_id: str, parameter_key: str) -> pd.DataFrame:
        if parameter_key == "gen_kw_a":
            return pd.DataFrame({0: [0.1, 0.5, 0.9]})
        return pd.DataFrame({0: [-0.1, -0.5, -0.9]})

    mock_plot_api.data_for_parameter.side_effect = mock_data_for_parameter
    mock_plot_api.has_history_data.return_value = False

    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ensemble",
            "ensemble",
            False,
            "experiment",
            "2026-01-01T00:00:00",
        )
    ]

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()
    general_options = plot_window._general_options.get_widget()
    _expand(general_options)

    plot_widget = plot_window._central_tab.currentWidget()
    assert plot_widget is not None

    log_checkbox = plot_window.findChild(QCheckBox, name="log_scale_checkbox")
    assert log_checkbox is not None
    assert log_checkbox.isVisible()
    assert not log_checkbox.isChecked()

    def get_x_axis_scale() -> str:
        return (
            cast(PlotWidget, plot_window._central_tab.currentWidget())
            ._figure.axes[0]
            .xaxis.get_scale()
        )

    assert get_x_axis_scale() == "linear"

    log_checkbox.setChecked(True)
    qtbot.waitUntil(lambda: get_x_axis_scale() == "log", timeout=5000)
    assert log_checkbox.isChecked()

    # Select the second key (gen_kw_b), which has negative values.
    data_type_keys_widget = plot_window._data_type_keys_widget.data_type_keys_widget
    data_type_keys_widget.setCurrentIndex(
        plot_window._data_type_keys_widget.filter_model.index(1, 0)
    )
    qtbot.waitUntil(lambda: not log_checkbox.isVisible(), timeout=5000)
    assert get_x_axis_scale() == "linear"

    # Switch back to the first key (gen_kw_a) with positive values.
    data_type_keys_widget.setCurrentIndex(
        plot_window._data_type_keys_widget.filter_model.index(0, 0)
    )
    qtbot.waitUntil(log_checkbox.isVisible, timeout=5000)
    assert log_checkbox.isChecked(), "Log scale checkbox should still be checked"
    assert get_x_axis_scale() == "log", "Plot scale should still be log"


@pytest.mark.parametrize(
    ("key", "history_data_available", "observations_available"),
    [
        pytest.param("summary", False, False, id="neither-available"),
        pytest.param("summary", True, False, id="history-available"),
        pytest.param("summary", False, True, id="observations-available"),
        pytest.param("summary", True, True, id="both-available"),
        pytest.param("summaryH", False, False, id="history-key"),
        pytest.param("summaryH", False, True, id="history-key-with-observations"),
        pytest.param("WOPRH:OP1", False, False, id="well-history-key"),
    ],
)
def test_that_history_and_observations_checkboxes_match_data_availability(
    qtbot: QtBot,
    key: str,
    history_data_available: bool,
    observations_available: bool,
    mock_plot_api: MagicMock,
):

    key_def = PlotApiKeyDefinition(
        key,
        metadata={"data_origin": "SUMMARY"},
        observations=observations_available,
        dimensionality=1,
        response=MagicMock(type="summary"),
    )
    mock_plot_api.responses_api_key_defs = [key_def]
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.has_history_data.return_value = history_data_available
    mock_plot_api.get_all_ensembles.return_value = []

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()
    general_options = plot_window._general_options.get_widget()
    _expand(general_options)
    history_checkbox = plot_window.findChild(QCheckBox, name="history_checkbox")
    assert history_checkbox is not None
    is_history_key = key.endswith("H") or "H:" in key
    assert history_checkbox.isVisible() is history_data_available
    if is_history_key:
        mock_plot_api.has_history_data.assert_not_called()

    observations_checkbox = plot_window.findChild(
        QCheckBox, name="observations_checkbox"
    )
    assert observations_checkbox is not None
    assert observations_checkbox.isVisible() is observations_available


def test_that_history_and_observations_checkbox_state_update_when_switching_keys(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    mock_plot_api: MagicMock,
):

    key_defs = [
        PlotApiKeyDefinition(
            "summary",
            metadata={"data_origin": "SUMMARY"},
            observations=True,
            dimensionality=1,
            response=MagicMock(type="summary"),
        ),
        PlotApiKeyDefinition(
            "summaryH",
            metadata={"data_origin": "SUMMARY"},
            observations=False,
            dimensionality=1,
            response=MagicMock(type="summary"),
        ),
    ]
    mock_plot_api.responses_api_key_defs = key_defs
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.has_history_data.return_value = True
    mock_plot_api.get_all_ensembles.return_value = []

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()
    general_options = plot_window._general_options.get_widget()
    _expand(general_options)
    history_checkbox = plot_window.findChild(QCheckBox, name="history_checkbox")
    observations_checkbox = plot_window.findChild(
        QCheckBox, name="observations_checkbox"
    )
    assert history_checkbox is not None
    assert observations_checkbox is not None
    data_type_keys_widget = plot_window._data_type_keys_widget.data_type_keys_widget
    filter_model = plot_window._data_type_keys_widget.filter_model

    assert history_checkbox.isVisible()
    assert observations_checkbox.isVisible()

    history_checkbox.setChecked(False)
    observations_checkbox.setChecked(False)

    mock_plot_api.has_history_data.reset_mock()
    data_type_keys_widget.setCurrentIndex(filter_model.index(1, 0))
    qtbot.waitUntil(lambda: not history_checkbox.isVisible(), timeout=5000)
    qtbot.waitUntil(lambda: not observations_checkbox.isVisible(), timeout=5000)
    mock_plot_api.has_history_data.assert_not_called()

    data_type_keys_widget.setCurrentIndex(filter_model.index(0, 0))
    qtbot.waitUntil(history_checkbox.isVisible, timeout=5000)
    qtbot.waitUntil(observations_checkbox.isVisible, timeout=5000)
    mock_plot_api.has_history_data.assert_called_once_with("summary")
    assert not history_checkbox.isChecked()
    assert not observations_checkbox.isChecked()


@pytest.mark.slow
def test_that_general_option_checkboxes_change_rendered_plot(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    mock_plot_api: MagicMock,
):

    observations_enabled_states: list[bool] = []
    original_set_observations_enabled = PlotConfig.set_observations_enabled

    def record_observations_enabled(plot_config: PlotConfig, enabled: bool) -> None:
        observations_enabled_states.append(enabled)
        original_set_observations_enabled(plot_config, enabled)

    monkeypatch.setattr(
        PlotConfig,
        "set_observations_enabled",
        record_observations_enabled,
    )

    key_def = PlotApiKeyDefinition(
        "summary",
        metadata={"data_origin": "SUMMARY"},
        observations=True,
        dimensionality=2,
        response=MagicMock(type="summary"),
    )
    ensemble = EnsembleObject(
        "ensemble",
        "ensemble",
        False,
        "experiment",
        "2026-01-01T00:00:00",
    )
    mock_plot_api.responses_api_key_defs = [key_def]
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.data_for_response.return_value = pd.DataFrame(
        {
            pd.Timestamp("2023-01-01"): [1.0, 2.0],
            pd.Timestamp("2023-01-02"): [2.0, 3.0],
        },
        index=pd.Index([0, 1], name="Realization"),
    )
    mock_plot_api.has_history_data.return_value = True
    mock_plot_api.history_data.return_value = pd.DataFrame(
        {"history": [1.5, 2.5]},
        index=pd.to_datetime(["2023-01-01", "2023-01-02"]),
    )
    mock_plot_api.get_all_ensembles.return_value = [ensemble]

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()
    general_options = plot_window._general_options.get_widget()
    _expand(general_options)

    statistics_index = next(
        index
        for index in range(plot_window._central_tab.count())
        if plot_window._central_tab.tabText(index) == STATISTICS
    )
    plot_window._central_tab.setCurrentIndex(statistics_index)
    plot_widget = cast(PlotWidget, plot_window._central_tab.currentWidget())
    qtbot.waitUntil(lambda: len(plot_widget._figure.axes) == 1, timeout=5000)

    def current_axes():
        return plot_widget._figure.axes[0]

    def current_legend_labels() -> set[str]:
        legend = current_axes().get_legend()
        return (
            set()
            if legend is None
            else {text.get_text() for text in legend.get_texts()}
        )

    legend_checkbox = plot_window.findChild(QCheckBox, name="legend_checkbox")
    grid_checkbox = plot_window.findChild(QCheckBox, name="grid_checkbox")
    history_checkbox = plot_window.findChild(QCheckBox, name="history_checkbox")
    observations_checkbox = plot_window.findChild(
        QCheckBox, name="observations_checkbox"
    )
    assert legend_checkbox is not None
    assert grid_checkbox is not None
    assert history_checkbox is not None
    assert observations_checkbox is not None
    assert history_checkbox.isVisible()
    assert current_axes().get_legend() is not None
    assert "History" in current_legend_labels()
    assert any(gridline.get_visible() for gridline in current_axes().get_xgridlines())

    for checkbox in (
        history_checkbox,
        observations_checkbox,
        legend_checkbox,
        grid_checkbox,
    ):
        checkbox.setChecked(False)
    qtbot.waitUntil(
        lambda: "History" not in current_legend_labels(),
        timeout=5000,
    )
    qtbot.waitUntil(lambda: observations_enabled_states[-1] is False, timeout=5000)
    qtbot.waitUntil(lambda: current_axes().get_legend() is None, timeout=5000)
    qtbot.waitUntil(
        lambda: (
            not any(
                gridline.get_visible() for gridline in current_axes().get_xgridlines()
            )
        ),
        timeout=5000,
    )

    for checkbox in (
        history_checkbox,
        observations_checkbox,
        legend_checkbox,
        grid_checkbox,
    ):
        checkbox.setChecked(True)
    qtbot.waitUntil(
        lambda: "History" in current_legend_labels(),
        timeout=5000,
    )
    qtbot.waitUntil(lambda: current_axes().get_legend() is not None, timeout=5000)
    qtbot.waitUntil(
        lambda: any(
            gridline.get_visible() for gridline in current_axes().get_xgridlines()
        ),
        timeout=5000,
    )
    qtbot.waitUntil(lambda: observations_enabled_states[-1] is True, timeout=5000)

    general_options = plot_window._general_options.get_widget()
    std_dev_index = next(
        index
        for index in range(plot_window._central_tab.count())
        if plot_window._central_tab.tabText(index) == "Std dev"
    )
    plot_window._central_tab.setCurrentIndex(std_dev_index)
    qtbot.waitUntil(lambda: not general_options.isVisible(), timeout=5000)

    plot_window._central_tab.setCurrentIndex(statistics_index)
    qtbot.waitUntil(general_options.isVisible, timeout=5000)


@pytest.mark.slow
def test_that_log_scale_state_is_preserved_when_switching_plot_tabs(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, mock_plot_api: MagicMock
):

    key_def = PlotApiKeyDefinition(
        "gen_kw",
        metadata={"data_origin": "GEN_KW"},
        observations=False,
        dimensionality=1,
        parameter=GenKwConfig(
            name="gen_kw",
            distribution={"name": "uniform", "min": 0, "max": 1},
        ),
    )

    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = [key_def]
    mock_plot_api.data_for_parameter.return_value = pd.DataFrame({0: [0.1, 0.5, 0.9]})
    mock_plot_api.has_history_data.return_value = False
    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ensemble",
            "ensemble",
            False,
            "experiment",
            "2026-01-01T00:00:00",
        )
    ]

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()
    general_options = plot_window._general_options.get_widget()
    _expand(general_options)

    tab_index_by_name = {
        plot_window._central_tab.tabText(index): index
        for index in range(plot_window._central_tab.count())
    }

    histogram_index = tab_index_by_name[HISTOGRAM]
    assert plot_window._central_tab.isTabEnabled(histogram_index)

    log_scale_tabs = {HISTOGRAM, DISTRIBUTION}
    non_log_scale_index = next(
        index
        for index in range(plot_window._central_tab.count())
        if plot_window._central_tab.isTabEnabled(index)
        and plot_window._central_tab.tabText(index) not in log_scale_tabs
    )

    log_checkbox = plot_window.findChild(
        QCheckBox,
        name="log_scale_checkbox",
    )
    assert log_checkbox is not None

    plot_window._central_tab.setCurrentIndex(histogram_index)
    qtbot.waitUntil(log_checkbox.isVisible, timeout=5000)

    log_checkbox.setChecked(True)
    assert log_checkbox.isChecked()

    plot_window._central_tab.setCurrentIndex(non_log_scale_index)
    qtbot.waitUntil(lambda: not log_checkbox.isVisible(), timeout=5000)

    plot_window._central_tab.setCurrentIndex(histogram_index)
    qtbot.waitUntil(log_checkbox.isVisible, timeout=5000)

    assert log_checkbox.isChecked()


def _plot_window_with_response_and_gen_kw_keys(
    qtbot: QtBot, mock_plot_api: MagicMock
) -> PlotWindow:

    mock_plot_api.responses_api_key_defs = [
        PlotApiKeyDefinition(
            "POLY_RES",
            metadata={"data_origin": "gen_data"},
            observations=False,
            dimensionality=2,
            response=MagicMock(type="gen_data"),
        )
    ]
    mock_plot_api.parameters_api_key_defs = [
        PlotApiKeyDefinition(
            "gen_kw",
            metadata={"data_origin": "GEN_KW"},
            observations=False,
            dimensionality=1,
            parameter=GenKwConfig(
                name="gen_kw",
                distribution={"name": "uniform", "min": 0, "max": 1},
            ),
        )
    ]
    mock_plot_api.has_history_data.return_value = False
    mock_plot_api.get_all_ensembles.return_value = []

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()
    return plot_window


def _select_data_type_key(plot_window: PlotWindow, key: str) -> None:
    filter_model = plot_window._data_type_keys_widget.filter_model
    for row in range(filter_model.rowCount()):
        index = filter_model.index(row, 0)
        if str(filter_model.data(index)) == key:
            plot_window._data_type_keys_widget.data_type_keys_widget.setCurrentIndex(
                index
            )
            return
    raise AssertionError(f"Data type key '{key}' not found")


def _current_tab_name(plot_window: PlotWindow) -> str:
    return plot_window._central_tab.tabText(plot_window._central_tab.currentIndex())


@pytest.mark.slow
def test_that_default_plot_tab_is_unaffected_by_plot_map_ordering(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, mock_plot_api: MagicMock
):
    # Reversing the plot map changes every tab position, so a default tab
    # resolved by position would land on the wrong plot type.
    monkeypatch.setattr(
        "ert.gui.plotting.plot_window.ERT_PLOT_MAP",
        dict(reversed(list(ERT_PLOT_MAP.items()))),
    )

    plot_window = _plot_window_with_response_and_gen_kw_keys(qtbot, mock_plot_api)

    _select_data_type_key(plot_window, "POLY_RES")
    _select_data_type_key(plot_window, "gen_kw")
    assert _current_tab_name(plot_window) == HISTOGRAM

    _select_data_type_key(plot_window, "POLY_RES")
    assert _current_tab_name(plot_window) == ENSEMBLE


@pytest.mark.slow
def test_that_plot_tab_last_used_for_a_data_type_is_restored_when_returning_to_it(
    qtbot: QtBot, mock_plot_api: MagicMock
):
    plot_window = _plot_window_with_response_and_gen_kw_keys(qtbot, mock_plot_api)

    _select_data_type_key(plot_window, "gen_kw")
    plot_window._central_tab.setCurrentWidget(
        plot_window._find_widget_by_name(HISTOGRAM)
    )

    _select_data_type_key(plot_window, "POLY_RES")
    _select_data_type_key(plot_window, "gen_kw")
    assert _current_tab_name(plot_window) == HISTOGRAM


@pytest.mark.parametrize("tab_name", [HISTOGRAM, DISTRIBUTION])
@pytest.mark.parametrize(
    ("values", "expected_visible"),
    [
        pytest.param([-0.1, -0.5, -0.9], False, id="negative-values"),
        pytest.param([0.1, 0.1, 0.1], False, id="constant-values"),
        pytest.param([0.1, 0.5, 0.9], True, id="positive-values"),
    ],
)
@pytest.mark.slow
def test_that_density_tabs_show_log_scale_only_for_valid_gen_kw_values(
    qtbot: QtBot,
    tab_name: str,
    values: list[float],
    expected_visible: bool,
    mock_plot_api: MagicMock,
):

    key_def = PlotApiKeyDefinition(
        "gen_kw",
        metadata={"data_origin": "GEN_KW"},
        observations=False,
        dimensionality=1,
        parameter=GenKwConfig(
            name="gen_kw",
            distribution={"name": "uniform", "min": 0.0, "max": 1.0},
        ),
    )

    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = [key_def]
    mock_plot_api.data_for_parameter.return_value = pd.DataFrame({0: values})
    mock_plot_api.has_history_data.return_value = False
    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ensemble",
            "ensemble",
            False,
            "experiment",
            "2026-01-01T00:00:00",
        )
    ]

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.resize(1200, 800)
    plot_window.show()
    general_options = plot_window._general_options.get_widget()
    _expand(general_options)

    tab_index = next(
        index
        for index in range(plot_window._central_tab.count())
        if plot_window._central_tab.tabText(index) == tab_name
    )
    plot_window._central_tab.setCurrentIndex(tab_index)

    log_checkbox = plot_window.findChild(QCheckBox, name="log_scale_checkbox")
    assert log_checkbox is not None
    qtbot.waitUntil(
        lambda: log_checkbox.isVisible() is expected_visible,
        timeout=5000,
    )


@pytest.mark.slow
def test_that_plot_window_ignores_negative_check_for_non_numeric_columns(
    qtbot: QtBot, mock_plot_api: MagicMock
):
    """Regression test: gen_kw data may include non-numeric columns if they are
    from design matrix. Those values should be ignored when checking for
    negative values to determine whether log scale is possible.
    """

    plot_api_key_def = PlotApiKeyDefinition(
        "animal_type",
        metadata={"data_origin": "GEN_KW"},
        observations=False,
        dimensionality=1,
        parameter=GenKwConfig(
            name="animal_type",
            distribution=RawSettings(),
            group="DESIGN_MATRIX",
            input_source=DataSource.DESIGN_MATRIX,
        ),
    )

    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = [plot_api_key_def]

    def mixed_dtype_data_for_parameter(
        ensemble_id: str, parameter_key: str
    ) -> pd.DataFrame:
        assert parameter_key == "animal_type"
        return pd.DataFrame(
            {
                0: ["cat", "dog", "fish"],
            }
        )

    mock_plot_api.data_for_parameter.side_effect = mixed_dtype_data_for_parameter
    mock_plot_api.has_history_data.return_value = False
    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ensemble",
            "ensemble",
            False,
            "experiment",
            "2026-01-01T00:00:00",
        )
    ]

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()

    # This is the call that previously crashed with TypeError.
    plot_window.update_plot()


@pytest.mark.parametrize(
    "axis",
    [
        pytest.param("x", id="x-axis"),
        pytest.param("y", id="y-axis"),
    ],
)
@pytest.mark.slow
def test_that_clicking_axis_label_emits_edit_request(qtbot: QtBot, axis: str):
    ensemble = EnsembleObject(
        "ensemble",
        "ensemble",
        False,
        "experiment",
        "2026-01-01T00:00:00",
    )

    plot_context = PlotContext(
        PlotConfig(),
        ensembles=[ensemble],
        ensembles_color_indexes=[0],
        key="some_key",
        layer=None,
    )

    def _plot_with_axis_labels(figure: Figure, *_args, **_kwargs) -> None:
        axes = figure.add_subplot(111)
        axes.set_xlabel("Old x label")
        axes.set_ylabel("Old y label")

    plotter = MagicMock()
    plotter.dimensionality = 1
    plotter.requires_observations = False
    plotter.plot.side_effect = _plot_with_axis_labels

    plot_widget = PlotWidget("Any", plotter)
    qtbot.addWidget(plot_widget)

    received: list[str] = []
    plot_widget.axisLabelEditRequested.connect(received.append)

    plot_widget.update_plot(
        plot_context,
        {ensemble: pd.DataFrame({0: [1.0, 2.0, 3.0]})},
        pd.DataFrame(),
        {},
        None,
    )

    axes = plot_widget._figure.axes[0]
    artist = axes.xaxis.label if axis == "x" else axes.yaxis.label
    pick_event = type("PickEventStub", (), {"artist": artist})()
    plot_widget._on_canvas_pick(pick_event)

    assert received == [axis]


def test_that_clicking_title_emits_edit_request(qtbot: QtBot):
    ensemble = EnsembleObject(
        "ensemble",
        "ensemble",
        False,
        "experiment",
        "2026-01-01T00:00:00",
    )

    plot_context = PlotContext(
        PlotConfig(),
        ensembles=[ensemble],
        ensembles_color_indexes=[0],
        key="some_key",
        layer=None,
    )

    def _plot_with_title(figure: Figure, *_args, **_kwargs) -> None:
        axes = figure.add_subplot(111)
        axes.set_title("Old title")

    plotter = MagicMock()
    plotter.dimensionality = 1
    plotter.requires_observations = False
    plotter.plot.side_effect = _plot_with_title

    plot_widget = PlotWidget("Any", plotter)
    qtbot.addWidget(plot_widget)

    received = MagicMock()
    plot_widget.titleEditRequested.connect(received)

    plot_widget.update_plot(
        plot_context,
        {ensemble: pd.DataFrame({0: [1.0, 2.0, 3.0]})},
        pd.DataFrame(),
        {},
        None,
    )

    pick_event = type(
        "PickEventStub", (), {"artist": plot_widget._figure.axes[0].title}
    )()
    plot_widget._on_canvas_pick(pick_event)

    received.assert_called_once_with()


def test_that_axes_headings_are_not_editable_when_the_figure_has_a_suptitle(
    qtbot: QtBot,
):
    def _plot_with_figure_suptitle(figure: Figure, *_args, **_kwargs) -> None:
        figure.add_subplot(111).set_title("Fixed heading")
        figure.suptitle("Editable title")

    plotter = MagicMock()
    plotter.dimensionality = 1
    plotter.requires_observations = False
    plotter.plot.side_effect = _plot_with_figure_suptitle

    plot_widget = PlotWidget("Any", plotter)
    qtbot.addWidget(plot_widget)
    received = MagicMock()
    plot_widget.titleEditRequested.connect(received)

    plot_widget.update_plot(
        PlotContext(
            PlotConfig(),
            ensembles=[],
            ensembles_color_indexes=[],
            key="some_key",
            layer=None,
        ),
        {},
        pd.DataFrame(),
        {},
        None,
    )

    heading = plot_widget._figure.axes[0].title
    assert not heading.get_picker()

    plot_widget._on_canvas_pick(type("PickEventStub", (), {"artist": heading})())

    received.assert_not_called()

    plot_widget._on_canvas_pick(
        type("PickEventStub", (), {"artist": plot_widget._figure.texts[0]})()
    )

    received.assert_called_once_with()


@pytest.mark.parametrize(
    "text_kind",
    [
        pytest.param("x-axis", id="x-axis"),
        pytest.param("y-axis", id="y-axis"),
        pytest.param("title", id="title"),
    ],
)
@pytest.mark.slow
def test_that_hovering_editable_text_shows_it_as_clickable(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, text_kind: str
):
    show_text = MagicMock()
    monkeypatch.setattr(QToolTip, "showText", show_text)

    plotter = MagicMock()
    plotter.dimensionality = 1
    plotter.requires_observations = False

    def _plot_with_editable_text(figure: Figure, *_args, **_kwargs) -> None:
        axes = figure.add_subplot(111)
        axes.set_xlabel("X label")
        axes.set_ylabel("Y label")
        axes.set_title("Title")

    plotter.plot.side_effect = _plot_with_editable_text
    plot_widget = PlotWidget("Any", plotter)
    qtbot.addWidget(plot_widget)
    plot_widget.update_plot(
        PlotContext(
            PlotConfig(),
            ensembles=[],
            ensembles_color_indexes=[],
            key="key",
            layer=None,
        ),
        {},
        pd.DataFrame(),
        {},
        None,
    )

    axes = plot_widget._figure.axes[0]
    text = {
        "x-axis": axes.xaxis.label,
        "y-axis": axes.yaxis.label,
        "title": axes.title,
    }[text_kind]
    original_properties = text.get_fontproperties().copy()
    x_pos, y_pos = text.get_window_extent().get_points().mean(axis=0)
    event = MouseEvent("motion_notify_event", plot_widget._canvas, x_pos, y_pos)
    plot_widget._on_canvas_motion(event)

    assert text.get_fontweight() == "bold"
    assert show_text.call_args.args[1:] == ("Click to edit", plot_widget._canvas)

    plot_widget._on_canvas_leave(Event("figure_leave_event", plot_widget._canvas))

    assert text.get_fontproperties() == original_properties
    assert plot_widget._hovered_text_artist is None
    assert plot_widget._hovered_font_properties is None


def _create_plot_window_for_text_edit(
    qtbot: QtBot,
    mock_plot_api: MagicMock,
) -> PlotWindow:

    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.get_all_ensembles.return_value = []

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.getSelectedKey = MagicMock(
        return_value=MagicMock(key="some_key", dimensionality=1, metadata={})
    )
    return plot_window


def _expand(section: CollapsibleSection) -> None:
    button = section.findChild(QToolButton)
    assert button is not None
    button.setChecked(True)


@pytest.mark.parametrize(
    ("axis", "configured_label", "visible_label", "expected_label"),
    [
        pytest.param(
            "x",
            "Configured x",
            "Visible x label",
            "Configured x",
            id="configured-x-label",
        ),
        pytest.param(
            "y",
            "Configured y",
            "Visible y label",
            "Configured y",
            id="configured-y-label",
        ),
        pytest.param(
            "x",
            None,
            "Visible x label",
            "Visible x label",
            id="visible-x-label",
        ),
        pytest.param(
            "y",
            None,
            "Visible y label",
            "Visible y label",
            id="visible-y-label",
        ),
    ],
)
def test_that_sidebar_axis_label_edit_uses_configured_or_visible_label(
    qtbot: QtBot,
    axis: str,
    configured_label: str | None,
    visible_label: str | None,
    expected_label: str,
    mock_plot_api: MagicMock,
):
    plot_window = _create_plot_window_for_text_edit(qtbot, mock_plot_api)
    get_text_input = MagicMock(return_value=("", False))
    plot_window._general_options.get_text_input = get_text_input
    labels = plot_window._x_labels if axis == "x" else plot_window._y_labels
    labels["some_key"] = configured_label
    current_widget = plot_window._central_tab.currentWidget()
    assert isinstance(current_widget, PlotWidget)
    if visible_label is not None:
        axis_object = current_widget._figure.add_subplot(111)
        if axis == "x":
            axis_object.set_xlabel(visible_label)
        else:
            axis_object.set_ylabel(visible_label)

    plot_window._edit_axis_label(axis)

    get_text_input.assert_called_once_with(
        f"Edit {axis}-label", f"New {axis}-label:", expected_label
    )


@pytest.mark.parametrize(
    ("axis", "current_label", "new_label", "accepted"),
    [
        pytest.param("x", "Old x", "New x", True, id="x-axis-accepted"),
        pytest.param("y", "Old y", "New y", True, id="y-axis-accepted"),
        pytest.param(
            "x",
            "Existing label",
            "Changed despite cancellation",
            False,
            id="x-axis-cancelled",
        ),
        pytest.param(
            "x",
            "Existing label",
            "",
            True,
            id="x-axis-cleared",
        ),
    ],
)
@pytest.mark.slow
def test_that_axis_label_edit_updates_or_preserves_persistent_config(
    qtbot: QtBot,
    axis: str,
    current_label: str,
    new_label: str,
    accepted: bool,
    mock_plot_api: MagicMock,
):
    plot_window = _create_plot_window_for_text_edit(qtbot, mock_plot_api)
    get_text_input = MagicMock(return_value=(new_label, accepted))
    plot_window._general_options.get_text_input = get_text_input
    plot_window.update_plot = MagicMock()
    labels = plot_window._x_labels if axis == "x" else plot_window._y_labels
    labels["some_key"] = current_label

    plot_window._edit_axis_label(axis)

    expected_label = (new_label or None) if accepted else current_label
    assert labels["some_key"] == expected_label
    get_text_input.assert_called_once_with(
        f"Edit {axis}-label", f"New {axis}-label:", current_label
    )


@pytest.mark.parametrize(
    ("dialog_value", "expected_title", "accepted"),
    [
        pytest.param("New title", "New title", True, id="custom-title"),
        pytest.param("", "some_key", True, id="empty-title-restores-key-title"),
        pytest.param(
            "Changed despite cancellation",
            "Existing title",
            False,
            id="cancelled-title",
        ),
    ],
)
def test_that_title_edit_updates_or_preserves_persistent_config(
    qtbot: QtBot,
    mock_plot_api: MagicMock,
    dialog_value: str,
    expected_title: str,
    accepted: bool,
):
    plot_window = _create_plot_window_for_text_edit(qtbot, mock_plot_api)
    get_text_input = MagicMock(return_value=(dialog_value, accepted))
    plot_window._general_options.get_text_input = get_text_input
    plot_window.update_plot = MagicMock()
    plot_window._titles["some_key"] = "Existing title"

    plot_window._edit_title()

    assert plot_window._titles["some_key"] == expected_title
    get_text_input.assert_called_once_with("Edit title", "New title:", "Existing title")


@pytest.mark.slow
def test_that_clearing_custom_title_restores_key_title_when_rendering(
    qtbot: QtBot,
    mock_plot_api: MagicMock,
):

    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = [
        PlotApiKeyDefinition(
            "some_key",
            metadata={"data_origin": "GEN_KW"},
            observations=False,
            dimensionality=1,
            parameter=GenKwConfig(
                name="some_key",
                distribution=RawSettings(),
                group="DESIGN_MATRIX",
                input_source=DataSource.DESIGN_MATRIX,
            ),
        )
    ]
    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ensemble",
            "ensemble",
            False,
            "experiment",
            "2026-01-01T00:00:00",
        )
    ]
    mock_plot_api.data_for_parameter.return_value = pd.DataFrame({0: [1.0, 2.0, 3.0]})
    mock_plot_api.has_history_data.return_value = False

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window._general_options.get_text_input = MagicMock(return_value=("", True))
    plot_window.update_plot()

    plot_window._titles["some_key"] = "Custom title"
    plot_window._edit_title()

    plot_widget = plot_window._central_tab.currentWidget()
    assert plot_widget._figure.axes[0].get_title() == "some_key"


@pytest.mark.slow
def test_that_breakthrough_response_title_keeps_the_breakthrough_prefix(
    qtbot: QtBot,
    mock_plot_api: MagicMock,
):
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.responses_api_key_defs = [
        PlotApiKeyDefinition(
            "BREAKTHROUGH:WWCT:OP1",
            metadata={"data_origin": "summary"},
            observations=False,
            dimensionality=2,
            response=BreakthroughConfig(),
        )
    ]
    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ensemble",
            "ensemble",
            False,
            "experiment",
            "2026-01-01T00:00:00",
        )
    ]
    mock_plot_api.data_for_response.return_value = pd.DataFrame({0: [1.0, 2.0, 3.0]})
    mock_plot_api.has_history_data.return_value = False

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.update_plot()

    plot_widget = cast(PlotWidget, plot_window._central_tab.currentWidget())
    assert plot_widget._figure.axes[0].get_title() == "BREAKTHROUGH:WWCT:OP1"


@pytest.mark.slow
def test_that_resetting_axis_label_restores_histogram_default_label(qtbot: QtBot):
    ensemble = EnsembleObject(
        "ensemble",
        "ensemble",
        False,
        "experiment",
        "2026-01-01T00:00:00",
    )

    plot_config = PlotConfig()
    plot_config.set_x_label("Custom x-label")
    plot_config.histogram = True

    plot_context = PlotContext(
        plot_config,
        ensembles=[ensemble],
        ensembles_color_indexes=[0],
        key="some_key",
        layer=None,
    )

    plot_widget = PlotWidget("Distribution", HistogramPlot())
    qtbot.addWidget(plot_widget)

    ensemble_data = {ensemble: pd.DataFrame({0: [1.0, 2.0, 3.0]})}

    plot_widget.update_plot(
        plot_context,
        ensemble_data,
        pd.DataFrame(),
        {},
        None,
    )

    assert plot_widget._figure.axes[0].get_xlabel() == "Custom x-label"

    plot_config.set_x_label(None)

    plot_widget.update_plot(
        plot_context,
        ensemble_data,
        pd.DataFrame(),
        {},
        None,
    )

    assert plot_widget._figure.axes[0].get_xlabel() == "Value"


def test_that_separators_are_included_in_everest(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "ert.gui.plotting.widgets.data_type_keys_widget.is_everest_application",
        lambda: True,
    )

    widget = DataTypeKeysWidget(EVEREST_KEY_DEFS)
    qtbot.addWidget(widget)
    model = widget.model
    assert any(isinstance(item, DataTypeSeparator) for item in model._keys)


def test_that_datatype_separators_are_not_selectable(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "ert.gui.plotting.widgets.data_type_keys_widget.is_everest_application",
        lambda: True,
    )
    widget = DataTypeKeysWidget(EVEREST_KEY_DEFS)
    qtbot.addWidget(widget)
    model = widget.model
    for i, item in enumerate(model._keys):
        if isinstance(item, DataTypeSeparator):
            idx = model.index(i, 0)
            flags = model.flags(idx)
            assert not (flags & Qt.ItemFlag.ItemIsSelectable)


def test_that_datatype_separators_are_never_set_as_default(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "ert.gui.plotting.widgets.data_type_keys_widget.is_everest_application",
        lambda: True,
    )
    widget = DataTypeKeysWidget(EVEREST_KEY_DEFS)
    qtbot.addWidget(widget)
    widget.selectDefault()
    selected = widget.getSelectedItem()
    assert selected is not None
    assert isinstance(selected, PlotApiKeyDefinition)


def _plot_window_with_seismic_prior_and_posterior(
    qtbot: QtBot, mock_plot_api: MagicMock
) -> tuple[PlotWindow, EnsembleObject, EnsembleObject]:

    first_ensemble = EnsembleObject(
        "prior", "prior-id", False, "experiment", "2026-01-01T00:00:00"
    )
    later_ensemble = EnsembleObject(
        "posterior", "posterior-id", False, "experiment", "2026-01-01T00:30:00"
    )

    mock_plot_api.responses_api_key_defs = [
        PlotApiKeyDefinition(
            "SEISMIC",
            observations=True,
            dimensionality=2,
            metadata={"data_origin": "seismic"},
            response=MagicMock(type="seismic"),
        )
    ]
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.has_history_data.return_value = False

    ensembles = [first_ensemble, later_ensemble]
    mock_plot_api.get_all_ensembles.return_value = ensembles
    observations = pd.DataFrame(
        data={
            0: [1.0, 10.0, "100.0,200.0", 100.0, 200.0],
            1: [1.0, 20.0, "150.0,250.0", 150.0, 250.0],
            2: [1.0, 30.0, "200.0,100.0", 200.0, 100.0],
        },
        index=["STD", "OBS", "key_index", "EAST", "NORTH"],
    )
    mock_plot_api.observations_by_experiment.return_value = {"": observations}

    def _data_for_response(ensemble_id, **_):
        if ensemble_id == first_ensemble.id:
            return pd.DataFrame(
                data={
                    "100.01,199.99": [12.0, 12.0],
                    "150.01,249.99": [24.0, 23.0],
                    "200.01,99.99": [36.0, 36.0],
                },
                index=pd.Index([0, 1], name="Realization"),
            )
        return pd.DataFrame(
            data={
                "100.01,199.99": [11.0, 12.0],
                "150.01,249.99": [22.0, 21.0],
                "200.01,99.99": [33.0, 32.0],
            },
            index=pd.Index([0, 1], name="Realization"),
        )

    mock_plot_api.data_for_response.side_effect = _data_for_response

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    return plot_window, first_ensemble, later_ensemble


@pytest.mark.slow
def test_that_misfit_map_color_range_is_derived_from_earliest_ensemble(
    qtbot: QtBot, mock_plot_api: MagicMock
):
    plot_window, _, _ = _plot_window_with_seismic_prior_and_posterior(
        qtbot, mock_plot_api
    )
    maps_widget = plot_window._widget_by_name(MAPS)
    plot_window._central_tab.setCurrentWidget(maps_widget)

    ensemble_list = plot_window._ensemble_selection_widget._selected_ensembles
    ensemble_items = [ensemble_list.item(i) for i in range(ensemble_list.count())]
    assert len(ensemble_items) == 2

    # Min and max of the signed chi-squared misfit for the first ensemble
    expected_v_range = (4.0, 36.0)

    for item in ensemble_items:
        ensemble_list.itemClicked.emit(item)
        (misfit_axes,) = [
            axes
            for axes in maps_widget._figure.axes
            if axes.get_title() == MISFIT_MAP_TITLE
        ]

        plot_artist = misfit_axes.collections[0]
        assert (plot_artist.norm.vmin, plot_artist.norm.vmax) == expected_v_range


def test_that_unchecking_misfit_map_skips_loading_ensemble_for_color_range(
    qtbot: QtBot, mock_plot_api: MagicMock
):
    plot_window, first_ensemble, later_ensemble = (
        _plot_window_with_seismic_prior_and_posterior(qtbot, mock_plot_api)
    )

    maps_widget = plot_window._widget_by_name(MAPS)
    plot_window._central_tab.setCurrentWidget(maps_widget)

    misfit_checkbox = plot_window._map_options.get_widget().findChild(
        QCheckBox, "misfit_map_checkbox"
    )
    assert plot_window._ensemble_selection_widget.get_selected_ensembles() == [
        later_ensemble
    ]
    mock_plot_api.data_for_response.reset_mock()
    misfit_checkbox.setChecked(False)

    assert MISFIT_MAP_TITLE not in [a.get_title() for a in maps_widget._figure.axes]
    assert all(
        c.kwargs.get("ensemble_id") != first_ensemble.id
        for c in mock_plot_api.data_for_response.call_args_list
    )


def _plot_window_with_observed_seismic_and_gen_data_keys(
    qtbot: QtBot, mock_plot_api: MagicMock
) -> PlotWindow:

    mock_plot_api.responses_api_key_defs = [
        PlotApiKeyDefinition(
            "SEISMIC",
            observations=True,
            dimensionality=2,
            metadata={"data_origin": "seismic"},
            response=MagicMock(type="seismic"),
        ),
        PlotApiKeyDefinition(
            "POLY_RES",
            observations=False,
            dimensionality=1,
            metadata={"data_origin": "gen_data"},
            response=MagicMock(type="gen_data"),
        ),
    ]
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.has_history_data.return_value = False
    mock_plot_api.data_for_response.return_value = pd.DataFrame()
    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            f"ensemble_{index}",
            f"ensemble-id-{index}",
            False,
            "experiment",
            f"2026-01-0{index + 1}T00:00:00",
        )
        for index in range(3)
    ]
    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    return plot_window


def _select_additional_ensemble(plot_window: PlotWindow, row: int) -> None:
    ensemble_list = plot_window._ensemble_selection_widget._selected_ensembles
    ensemble_list.itemClicked.emit(ensemble_list.item(row))


@pytest.mark.parametrize("tab_name", [MAPS])
@pytest.mark.slow
def test_that_switching_to_a_map_tab_narrows_ensemble_selection_to_one(
    qtbot: QtBot, tab_name: str, mock_plot_api: MagicMock
):
    plot_window = _plot_window_with_observed_seismic_and_gen_data_keys(
        qtbot, mock_plot_api
    )
    _select_data_type_key(plot_window, "SEISMIC")
    selection_widget = plot_window._ensemble_selection_widget
    _select_additional_ensemble(plot_window, 1)
    assert len(selection_widget.get_selected_ensembles()) == 2

    plot_window._central_tab.setCurrentWidget(plot_window._widget_by_name(tab_name))

    assert selection_widget.get_maximum_ensemble_limit() == 1
    assert len(selection_widget.get_selected_ensembles()) == 1


@pytest.mark.slow
def test_that_switching_away_from_maps_tab_restores_default_ensemble_limit(
    qtbot: QtBot, mock_plot_api: MagicMock
):
    plot_window = _plot_window_with_observed_seismic_and_gen_data_keys(
        qtbot, mock_plot_api
    )
    _select_data_type_key(plot_window, "SEISMIC")
    selection_widget = plot_window._ensemble_selection_widget

    plot_window._central_tab.setCurrentWidget(plot_window._widget_by_name(MAPS))
    assert selection_widget.get_maximum_ensemble_limit() == 1

    plot_window._central_tab.setCurrentWidget(plot_window._widget_by_name(MISFITS))

    assert (
        selection_widget.get_maximum_ensemble_limit()
        == EnsembleSelectListWidget.DEFAULT_MAXIMUM_SELECTED
    )


@pytest.mark.slow
def test_that_selecting_a_key_without_a_maps_tab_restores_default_ensemble_limit(
    qtbot: QtBot, mock_plot_api: MagicMock
):
    plot_window = _plot_window_with_observed_seismic_and_gen_data_keys(
        qtbot, mock_plot_api
    )
    _select_data_type_key(plot_window, "SEISMIC")
    selection_widget = plot_window._ensemble_selection_widget
    plot_window._central_tab.setCurrentWidget(plot_window._widget_by_name(MAPS))
    assert selection_widget.get_maximum_ensemble_limit() == 1

    _select_data_type_key(plot_window, "POLY_RES")

    assert _current_tab_name(plot_window) == HISTOGRAM
    assert (
        selection_widget.get_maximum_ensemble_limit()
        == EnsembleSelectListWidget.DEFAULT_MAXIMUM_SELECTED
    )


@pytest.mark.slow
def test_that_selecting_a_key_restoring_the_maps_tab_narrows_selection_to_one(
    qtbot: QtBot, mock_plot_api: MagicMock
):
    plot_window = _plot_window_with_observed_seismic_and_gen_data_keys(
        qtbot, mock_plot_api
    )
    _select_data_type_key(plot_window, "SEISMIC")
    selection_widget = plot_window._ensemble_selection_widget
    # Remembered as the tab to return to for two-dimensional keys
    plot_window._central_tab.setCurrentWidget(plot_window._widget_by_name(MAPS))
    _select_data_type_key(plot_window, "POLY_RES")
    _select_additional_ensemble(plot_window, 1)
    assert len(selection_widget.get_selected_ensembles()) == 2

    _select_data_type_key(plot_window, "SEISMIC")

    assert _current_tab_name(plot_window) == MAPS
    assert selection_widget.get_maximum_ensemble_limit() == 1
    assert len(selection_widget.get_selected_ensembles()) == 1


def test_that_realization_count_matches_largest_selected_ensemble(
    qtbot: QtBot, mock_plot_api: MagicMock
):

    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ensemble", "ensemble", False, "experiment", "2026-01-01T00:00:00", size=3
        ),
        EnsembleObject(
            "ensemble2", "ensemble2", False, "experiment", "2026-01-01T00:00:00", size=8
        ),
    ]

    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.has_history_data.return_value = False

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()

    ensemble_list = plot_window._ensemble_selection_widget._selected_ensembles
    realization_list = plot_window._realization_selection_widget._realizations_list
    assert realization_list.count() == 3
    ensemble_list.slot_toggle_plot(ensemble_list.item(1))

    assert len(ensemble_list) == 2
    assert realization_list.count() == 8

    labels = [realization_list.item(i).text() for i in range(realization_list.count())]
    assert labels == [str(i) for i in range(8)]


def test_that_realization_selector_ignores_hidden_ensembles_when_computing_max_size(
    qtbot: QtBot, mock_plot_api: MagicMock
):

    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ensemble", "ensemble", False, "experiment", "2026-01-01T00:00:00", size=3
        ),
        EnsembleObject(
            "ensemble2", "ensemble2", True, "experiment", "2026-01-01T00:00:00", size=8
        ),
    ]

    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.has_history_data.return_value = False

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()

    ensemble_list = plot_window._ensemble_selection_widget._selected_ensembles
    assert len(ensemble_list) == 1
    realization_list = plot_window._realization_selection_widget._realizations_list
    assert realization_list.count() == 3

    labels = [realization_list.item(i).text() for i in range(realization_list.count())]
    assert labels == [str(i) for i in range(3)]


@pytest.mark.slow
def test_that_realization_selection_group_is_visible_only_when_cross_plot_tab_is_active(
    qtbot: QtBot,
    mock_plot_api: MagicMock,
):
    expected_visible_by_tab = {
        ENSEMBLE: False,
        STATISTICS: False,
        CROSSPLOT: True,
        MISFITS: False,
    }

    seismic_key_def = PlotApiKeyDefinition(
        "seismic_key",
        metadata={"data_origin": "seismic"},
        observations=True,
        dimensionality=2,
        response=MagicMock(type="seismic"),
    )
    mock_plot_api.responses_api_key_defs = [seismic_key_def]
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.has_history_data.return_value = False
    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ens", "ens", False, "experiment", "2026-01-01T00:00:00", size=3
        ),
    ]
    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)

    plot_window.show()

    for selected_tab, expected_visible in expected_visible_by_tab.items():
        tab_index = next(
            index
            for index in range(plot_window._central_tab.count())
            if plot_window._central_tab.tabText(index) == selected_tab
        )
        plot_window._central_tab.setCurrentIndex(tab_index)

        qtbot.waitUntil(
            lambda expected_visible=expected_visible: (
                plot_window._realization_group.isVisible() is expected_visible
            ),
            timeout=5000,
        )


@pytest.mark.parametrize(
    ("response_type", "data_origin", "cross_plot_enabled"),
    [
        pytest.param("seismic", "seismic", True),
        pytest.param("summary", "SUMMARY", False),
    ],
)
def test_that_cross_plot_tab_is_enabled_only_for_observed_seismic_keys(
    qtbot: QtBot,
    response_type: str,
    data_origin: str,
    cross_plot_enabled: bool,
    mock_plot_api: MagicMock,
):

    key_def = PlotApiKeyDefinition(
        "observed_key",
        metadata={"data_origin": data_origin},
        observations=True,
        dimensionality=2,
        response=MagicMock(type=response_type),
    )
    mock_plot_api.responses_api_key_defs = [key_def]
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.has_history_data.return_value = False
    mock_plot_api.get_all_ensembles.return_value = [
        EnsembleObject(
            "ens", "ens", False, "experiment", "2026-01-01T00:00:00", size=3
        ),
    ]

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()

    tab_index_by_name = {
        plot_window._central_tab.tabText(i): i
        for i in range(plot_window._central_tab.count())
    }

    data_type_keys_widget = plot_window._data_type_keys_widget.data_type_keys_widget
    data_type_keys_widget.setCurrentIndex(
        plot_window._data_type_keys_widget.filter_model.index(0, 0)
    )

    qtbot.waitUntil(
        lambda: (
            plot_window._central_tab.isTabEnabled(tab_index_by_name[CROSSPLOT])
            == cross_plot_enabled
        ),
        timeout=5000,
    )


def test_that_responses_are_only_requested_for_ensembles_that_define_the_selected_key(
    qtbot: QtBot, mock_plot_api: MagicMock
):
    ensembles = [
        EnsembleObject(name, name, False, f"experiment_{name}", "2026-01-01T00:00:00")
        for name in ("with_key", "without_key")
    ]
    mock_plot_api.responses_api_key_defs = [
        PlotApiKeyDefinition(
            "FOPR",
            metadata={"data_origin": "summary"},
            observations=True,
            dimensionality=2,
            response=MagicMock(type="summary"),
            ensemble_ids=frozenset({"with_key"}),
        )
    ]
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.data_for_response.return_value = pd.DataFrame(
        {pd.Timestamp("2023-01-01"): [1.0, 2.0]},
        index=pd.Index([0, 1], name="Realization"),
    )
    mock_plot_api.has_history_data.return_value = True
    mock_plot_api.history_data.return_value = pd.DataFrame()
    mock_plot_api.get_all_ensembles.return_value = ensembles

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window._ensemble_selection_widget.select_all_ensembles()
    assert plot_window._ensemble_selection_widget.get_selected_ensembles() == ensembles
    for mocked_request in (
        mock_plot_api.data_for_response,
        mock_plot_api.observations_by_experiment,
        mock_plot_api.history_data,
    ):
        mocked_request.reset_mock()

    plot_window.update_plot()

    mock_plot_api.data_for_response.assert_called_once_with(
        ensemble_id="with_key", response_key="FOPR", filter_on=None
    )
    mock_plot_api.observations_by_experiment.assert_called_once_with(
        ["with_key"], "FOPR"
    )
    mock_plot_api.history_data.assert_called_once_with("FOPR", ["with_key"])


def _plot_window_with_observed_summary_key_in_two_experiments(
    qtbot: QtBot, mock_plot_api: MagicMock, second_experiment_observations
) -> PlotWindow:
    ensembles = [
        EnsembleObject(
            name,
            name,
            False,
            f"experiment_{name}",
            "2026-01-01T00:00:00",
            experiment_id=f"experiment_id_{name}",
        )
        for name in ("first", "second")
    ]
    mock_plot_api.responses_api_key_defs = [
        PlotApiKeyDefinition(
            "FOPR",
            metadata={"data_origin": "summary"},
            observations=True,
            dimensionality=2,
            response=MagicMock(type="summary"),
        )
    ]
    mock_plot_api.parameters_api_key_defs = []
    mock_plot_api.data_for_response.return_value = pd.DataFrame(
        {pd.Timestamp("2023-01-01"): [1.0, 2.0]},
        index=pd.Index([0, 1], name="Realization"),
    )
    mock_plot_api.has_history_data.return_value = False
    mock_plot_api.observations_by_experiment.return_value = {
        "experiment_id_first": _summary_observation(1.0),
        "experiment_id_second": second_experiment_observations,
    }
    mock_plot_api.get_all_ensembles.return_value = ensembles

    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window.show()
    _expand(plot_window._general_options.get_widget())
    plot_window._ensemble_selection_widget.select_all_ensembles()
    plot_window.update_plot()
    return plot_window


def _summary_observation(value: float) -> pd.DataFrame:
    return pd.DataFrame(
        {0: [0.1, value, pd.Timestamp("2023-01-01")]},
        index=["STD", "OBS", "key_index"],
    )


def _plotted_observations(plot_window: PlotWindow) -> pd.DataFrame:
    plot_widget = cast(PlotWidget, plot_window._central_tab.currentWidget())
    return plot_widget._plotter.plot.call_args.args[3]


def test_that_observations_are_shown_from_the_experiment_selected_among_differing(
    qtbot: QtBot, mock_plot_api: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    plot_window = _plot_window_with_observed_summary_key_in_two_experiments(
        qtbot, mock_plot_api, _summary_observation(5.0)
    )
    plot_widget = cast(PlotWidget, plot_window._central_tab.currentWidget())
    monkeypatch.setattr(plot_widget._plotter, "plot", MagicMock())
    experiments = plot_window.findChild(QComboBox, name="observations_experiment")
    assert experiments is not None
    assert experiments.isVisible()
    assert [experiments.itemText(i) for i in range(experiments.count())] == [
        "experiment_first",
        "experiment_second",
    ]

    plot_window.update_plot()
    assert _plotted_observations(plot_window).equals(_summary_observation(1.0))

    experiments.setCurrentIndex(1)
    experiments.activated.emit(1)
    assert _plotted_observations(plot_window).equals(_summary_observation(5.0))


def test_that_experiments_with_the_same_observations_give_no_experiment_to_select(
    qtbot: QtBot, mock_plot_api: MagicMock
):
    plot_window = _plot_window_with_observed_summary_key_in_two_experiments(
        qtbot, mock_plot_api, _summary_observation(1.0)
    )

    experiments = plot_window.findChild(QComboBox, name="observations_experiment")
    assert experiments is not None
    assert not experiments.isVisible()


def test_that_each_ensemble_gets_the_observations_of_its_own_experiment(
    qtbot: QtBot, mock_plot_api: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    plot_window = _plot_window_with_observed_summary_key_in_two_experiments(
        qtbot, mock_plot_api, _summary_observation(5.0)
    )
    plot_widget = cast(PlotWidget, plot_window._central_tab.currentWidget())
    monkeypatch.setattr(plot_widget._plotter, "plot", MagicMock())

    plot_window.update_plot()

    plot_context = plot_widget._plotter.plot.call_args.args[1]
    assert {
        ensemble_id: observations.loc["OBS", 0]
        for ensemble_id, observations in plot_context.observations_by_ensemble.items()
    } == {"first": 1.0, "second": 5.0}


def test_that_each_ensemble_gets_the_observation_locations_of_its_own_experiment(
    qtbot: QtBot, mock_plot_api: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    ensembles = [
        EnsembleObject(
            name,
            name,
            False,
            f"experiment_{name}",
            "2026-01-01T00:00:00",
            experiment_id=f"experiment_id_{name}",
        )
        for name in ("first", "second")
    ]
    mock_plot_api.responses_api_key_defs = []
    mock_plot_api.parameters_api_key_defs = [
        PlotApiKeyDefinition(
            key="PORO",
            observations=False,
            dimensionality=3,
            metadata={"data_origin": "field"},
            parameter=Field(
                name="PORO",
                ertbox_params=ErtboxParameters(2, 2, 1),
                file_format=FieldFileFormat.ROFF_BINARY,
                forward_init=False,
                forward_init_file="init.roff",
                output_file="output.roff",
                grid_file="grid.roff",
                update_strategy="global",
            ),
        )
    ]
    mock_plot_api.get_all_ensembles.return_value = ensembles
    mock_plot_api.observation_locations.side_effect = sorted
    monkeypatch.setattr(
        "ert.gui.plotting.plot_window.transform_observation_locations",
        lambda locations, _: locations,
    )
    plot_window = PlotWindow(config_file="", ens_path=Path(), parent=None)
    qtbot.addWidget(plot_window)
    plot_window._ensemble_selection_widget.select_all_ensembles()
    plot_widget = cast(PlotWidget, plot_window._central_tab.currentWidget())
    monkeypatch.setattr(plot_widget._plotter, "plot", MagicMock())

    plot_window.update_plot()

    plot_context = plot_widget._plotter.plot.call_args.args[1]
    assert plot_context.observation_locations_by_ensemble == {
        "first": ["experiment_id_first"],
        "second": ["experiment_id_second"],
    }
