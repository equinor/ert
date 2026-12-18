from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock

import polars as pl
import pytest
from PyQt6.QtGui import QStandardItemModel
from pytestqt.qtbot import QtBot

from ert.config import ConfigWarning, ErtConfig
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.ertwidgets.chip import DataSource
from ert.gui.experiments import ExperimentPanel
from ert.gui.experiments.ensemble_smoother_panel import EnsembleSmoother
from ert.run_models import (
    EnsembleInformationFilter,
    MultipleDataAssimilation,
)
from ert.run_models.manual_update import ManualUpdate

from .conftest import MockStorage


def _experiment_type_enabled(panel: ExperimentPanel, display_name: str) -> bool:
    combo = panel._experiment_type_combo
    model = combo.model()
    assert isinstance(model, QStandardItemModel)
    index = combo.findText(display_name)
    assert index != -1
    item = model.item(index)
    assert item is not None
    return item.isEnabled()


def test_that_summary_shows_parameters_and_observations_of_the_selected_ensemble():
    stored_parameter = MagicMock()
    ensemble = MagicMock()
    ensemble.name = "iter-0"
    ensemble.experiment.name = "my_experiment"
    ensemble.experiment.parameter_configuration = {"stored": stored_parameter}
    ensemble.experiment.experiment_config = {
        "observations": [
            {"name": "OBS", "type": "summary_observation"},
            {"name": "OBS", "type": "summary_observation"},
        ]
    }
    config_panel = MagicMock()
    config_panel.get_parameter_configuration.return_value = None
    config_panel.get_selected_ensemble.return_value = ensemble
    experiment_panel = MagicMock()
    experiment_panel._experiment_widgets = {
        experiment_panel.get_current_experiment_type(): config_panel
    }

    ExperimentPanel._update_parameter_summary(experiment_panel)

    summary = experiment_panel.configuration_summary
    summary.set_parameter_configuration.assert_called_once_with(
        [stored_parameter], DataSource.SELECTED_ENSEMBLE, "my_experiment : iter-0"
    )
    summary.set_observations.assert_called_once_with(
        [{"observation_key": "OBS", "count": 2}],
        DataSource.SELECTED_ENSEMBLE,
        "my_experiment : iter-0",
    )


def test_that_update_run_models_enable_with_only_design_matrix_parameters(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    pl.DataFrame(
        {"REAL": [0, 1, 2], "a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}
    ).write_excel("design.xlsx", worksheet="DesignSheet")
    Path("obs.txt").write_text(
        "GENERAL_OBSERVATION POLY_OBS {\n"
        "    DATA = POLY_RES; INDEX_LIST = 0; VALUE = 1.0; ERROR = 0.1;\n"
        "};\n",
        encoding="utf-8",
    )
    Path("config.ert").write_text(
        dedent(
            """\
            NUM_REALIZATIONS 3
            OBS_CONFIG obs.txt
            GEN_DATA POLY_RES RESULT_FILE:poly.out
            DESIGN_MATRIX design.xlsx DESIGN_SHEET:DesignSheet UPDATE:TRUE
            """
        ),
        encoding="utf-8",
    )

    config = ErtConfig.from_file("config.ert")
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    panel = ExperimentPanel(config, notifier, "config.ert")
    qtbot.addWidget(panel)

    for run_model in (
        MultipleDataAssimilation,
        EnsembleSmoother,
        EnsembleInformationFilter,
        ManualUpdate,
    ):
        assert _experiment_type_enabled(panel, run_model.display_name())

    assert panel._experiment_widgets[EnsembleSmoother].isConfigurationValid()
    assert panel._experiment_widgets[EnsembleInformationFilter].isConfigurationValid()


@pytest.mark.parametrize(
    ("design_df", "extra_config", "dm_options", "expects_warning"),
    [
        pytest.param(
            pl.DataFrame({"REAL": [0, 1], "a": [1.0, 2.0]}),
            "",
            "UPDATE:FALSE",
            False,
            id="design-matrix-update-false",
        ),
        pytest.param(
            pl.DataFrame({"REAL": [0, 1], "a": ["low", "high"]}),
            "",
            "UPDATE:TRUE",
            True,
            id="design-matrix-categorical-only",
        ),
        pytest.param(
            pl.DataFrame({"REAL": [0, 1], "a": [1.0, 2.0]}),
            "GEN_KW COEFFS prior.txt\n",
            "UPDATE:FALSE",
            True,
            id="design-matrix-overrides-gen-kw-update-false",
        ),
    ],
)
def test_that_update_run_models_disable_without_updatable_design_matrix_params(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    design_df: pl.DataFrame,
    extra_config: str,
    dm_options: str,
    expects_warning: bool,
):
    monkeypatch.chdir(tmp_path)
    design_df.write_excel("design.xlsx", worksheet="DesignSheet")
    if extra_config:
        Path("prior.txt").write_text("a NORMAL 0 1\n", encoding="utf-8")
    Path("obs.txt").write_text(
        "GENERAL_OBSERVATION POLY_OBS {\n"
        "    DATA = POLY_RES; INDEX_LIST = 0; VALUE = 1.0; ERROR = 0.1;\n"
        "};\n",
        encoding="utf-8",
    )
    Path("config.ert").write_text(
        dedent(
            f"""\
            NUM_REALIZATIONS 2
            OBS_CONFIG obs.txt
            {extra_config}GEN_DATA POLY_RES RESULT_FILE:poly.out
            DESIGN_MATRIX design.xlsx DESIGN_SHEET:DesignSheet {dm_options}
            """
        ),
        encoding="utf-8",
    )

    if expects_warning:
        with pytest.warns(ConfigWarning):
            config = ErtConfig.from_file("config.ert")
    else:
        config = ErtConfig.from_file("config.ert")

    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    panel = ExperimentPanel(config, notifier, "config.ert")
    qtbot.addWidget(panel)

    for run_model in (
        EnsembleSmoother,
        EnsembleInformationFilter,
        ManualUpdate,
    ):
        assert not _experiment_type_enabled(panel, run_model.display_name())
