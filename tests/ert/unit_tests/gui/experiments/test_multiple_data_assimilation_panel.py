from dataclasses import dataclass
from unittest.mock import MagicMock, Mock

import polars as pl
import pytest
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)
from pytestqt.qtbot import QtBot

from ert.config import DesignMatrix, DesignMatrixConfig, EnsembleConfig, GenKwConfig
from ert.config.analysis_config import AnalysisConfig
from ert.config.analysis_module import ESSettings
from ert.config.distribution import RawSettings
from ert.config.parameter_config import LocalizationType, ParameterConfig
from ert.gui.eds_theme import render_eds_stylesheet
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.ertwidgets import EnsembleSelector, StringBox
from ert.gui.experiments._update_strategy_summary_widget import (
    UpdateStrategySummaryWidget,
)
from ert.gui.experiments.experiment_config_panel import ExperimentConfigPanel
from ert.gui.experiments.multiple_data_assimilation_panel import (
    MultipleDataAssimilationPanel,
)
from ert.run_models import MultipleDataAssimilation
from ert.storage.local_experiment import ExperimentType
from tests.ert.conftest import _create_design_matrix

from .conftest import (
    REALIZATION_FINISHED_SUCCESSFULLY,
    REALIZATION_UNDEFINED,
    MockStorage,
)


def _summary_rows(summary: UpdateStrategySummaryWidget) -> list[tuple[str, str, str]]:
    return [
        tuple(
            summary.item(row, column).text() for column in range(summary.columnCount())
        )
        for row in range(summary.rowCount())
    ]


def test_that_settings_cards_reserve_the_tallest_height_when_collapsed(qtbot: QtBot):
    window = QWidget()
    qtbot.addWidget(window)
    window_layout = QVBoxLayout(window)
    panel = ExperimentConfigPanel(MultipleDataAssimilation)
    window_layout.addWidget(panel)
    below = QLabel("Summary cards")
    below.setFixedHeight(20)
    window_layout.addWidget(below)
    panel.setStyleSheet(render_eds_stylesheet())
    for layout, height in (
        (panel.common_layout, 200),
        (panel.options_layout, 140),
        (panel.update_settings_layout, 260),
    ):
        content = QLabel("Settings")
        content.setFixedHeight(height)
        layout.addRow(content)
    panel.build_layout()
    accordions = (
        panel.common_accordion,
        panel.options_accordion,
        panel.update_settings_accordion,
    )
    assert all(accordion is not None for accordion in accordions)
    for accordion in accordions:
        assert accordion is not None
        accordion.header.setChecked(True)
    window.resize(1000, 500)
    window.show()
    qtbot.waitExposed(window)
    reserved_height = panel.sizeHint().height()
    summary_y = below.y()

    def cards_have_expected_heights() -> bool:
        if panel.sizeHint().height() != reserved_height or below.y() != summary_y:
            return False
        for accordion in accordions:
            assert accordion is not None
            card = accordion.parentWidget()
            assert card is not None
            if card.isHidden():
                continue
            expected_height = (
                reserved_height
                if accordion.header.isChecked()
                else accordion.header.height()
            )
            if card.height() != expected_height or card.y() != 0:
                return False
        return True

    qtbot.waitUntil(cards_have_expected_heights)
    assert panel.update_settings_card is not None
    panel.update_settings_card.hide()
    qtbot.waitUntil(cards_have_expected_heights)
    for accordion in reversed(accordions):
        assert accordion is not None
        accordion.header.click()
        qtbot.waitUntil(cards_have_expected_heights)
    panel.update_settings_card.show()
    qtbot.waitUntil(cards_have_expected_heights)
    for accordion in accordions:
        assert accordion is not None
        accordion.header.click()
        qtbot.waitUntil(cards_have_expected_heights)


@pytest.mark.parametrize(
    ("update_strategy", "expected_valid"),
    [
        pytest.param(LocalizationType.GLOBAL, True, id="updatable"),
        pytest.param(None, False, id="not_updatable"),
    ],
)
def test_that_configuration_validity_reflects_updatable_parameters(
    qtbot: QtBot, update_strategy, expected_valid
):
    notifier = ErtNotifier()
    notifier._storage = MockStorage()

    param_mock: ParameterConfig = Mock(
        spec=ParameterConfig, type="gen_kw", update_strategy=update_strategy
    )
    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[param_mock],
        runpath="",
        notifier=notifier,
        active_realizations=[True],
        config_num_realization=1,
    )
    qtbot.addWidget(panel)

    assert panel.isConfigurationValid() is expected_valid


@pytest.mark.parametrize(
    ("prior_update_strategy", "expected_valid"),
    [
        pytest.param(None, False, id="prior_not_updatable"),
        pytest.param(LocalizationType.GLOBAL, True, id="prior_updatable"),
    ],
)
def test_that_configuration_validity_reflects_prior_ensemble_updatable_parameters(
    qtbot: QtBot, prior_update_strategy, expected_valid
):
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    prior_param_mock: ParameterConfig = Mock(
        spec=ParameterConfig, type="gen_kw", update_strategy=prior_update_strategy
    )
    notifier._storage._setup_mocked_run(
        "mock_ensemble",
        "mock_experiment",
        [
            REALIZATION_FINISHED_SUCCESSFULLY,
        ],
        experiment_type=ExperimentType.ES_MDA,
        iteration=0,
        parameter_configuration={"PARAMETER": prior_param_mock},
    )

    param_mock: ParameterConfig = Mock(
        spec=ParameterConfig, type="gen_kw", update_strategy=None
    )
    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[param_mock],
        runpath="",
        notifier=notifier,
        active_realizations=[True],
        config_num_realization=1,
    )
    qtbot.addWidget(panel)
    assert not panel.isConfigurationValid()

    select_prior_ensemble_checkbox = panel.findChild(
        QCheckBox, "select_prior_checkbox_esmda"
    )
    assert not select_prior_ensemble_checkbox.isChecked()
    select_prior_ensemble_checkbox.click()
    assert select_prior_ensemble_checkbox.isChecked()

    assert panel.isConfigurationValid() is expected_valid


def test_that_switching_prior_ensemble_revalidates_configuration_from_its_parameters(
    qtbot: QtBot,
):
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    for name, update_strategy in [
        ("updatable", LocalizationType.GLOBAL),
        ("not_updatable", None),
    ]:
        notifier._storage._setup_mocked_run(
            name,
            f"{name}_experiment",
            [REALIZATION_FINISHED_SUCCESSFULLY],
            experiment_type=ExperimentType.ES_MDA,
            parameter_configuration={
                "PARAMETER": Mock(
                    spec=ParameterConfig, type="gen_kw", update_strategy=update_strategy
                )
            },
        )
    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[],
        runpath="",
        notifier=notifier,
        active_realizations=[True],
        config_num_realization=1,
    )
    qtbot.addWidget(panel)
    select_prior_checkbox = panel.findChild(QCheckBox, "select_prior_checkbox_esmda")
    assert select_prior_checkbox is not None
    select_prior_checkbox.setChecked(True)
    selector = panel.findChild(EnsembleSelector)
    assert selector is not None
    assert selector.selected_ensemble is not None
    assert selector.selected_ensemble.name == "not_updatable"
    assert not panel.isConfigurationValid()

    with qtbot.waitSignal(panel.experiment_configuration_changed, timeout=0):
        selector.setCurrentIndex(selector.findText("updatable_experiment : updatable"))
    assert panel.isConfigurationValid()

    with qtbot.waitSignal(panel.experiment_configuration_changed, timeout=0):
        selector.setCurrentIndex(
            selector.findText("not_updatable_experiment : not_updatable")
        )
    assert not panel.isConfigurationValid()


def test_that_prior_selection_updates_summary_and_run_configuration(qtbot: QtBot):
    parameter = GenKwConfig(
        name="configured",
        distribution={"name": "uniform", "min": 0, "max": 1},
    )
    notifier = ErtNotifier()
    storage = MockStorage()
    notifier._storage = storage
    for index, strategy in enumerate(["adaptive", "distance"]):
        storage._setup_mocked_run(
            f"prior_{index}",
            f"experiment_{index}",
            [REALIZATION_FINISHED_SUCCESSFULLY] * 3,
            experiment_type=ExperimentType.ES_MDA,
            parameter_configuration={
                "stored": GenKwConfig(
                    name="stored",
                    distribution={"name": "uniform", "min": 0, "max": 1},
                    update_strategy=strategy,
                )
            },
        )

    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[parameter],
        runpath="",
        notifier=notifier,
        active_realizations=[True] * 3,
        config_num_realization=3,
    )
    qtbot.addWidget(panel)
    summary = panel.findChild(UpdateStrategySummaryWidget)
    assert summary is not None
    assert _summary_rows(summary) == [("Global", "GenKW", "1")]

    checkbox = panel.findChild(QCheckBox, "select_prior_checkbox_esmda")
    selector = panel.findChild(EnsembleSelector)
    assert checkbox is not None
    assert selector is not None
    assert panel.get_selected_ensemble() is None
    checkbox.setChecked(True)
    for index, expected_row in enumerate(
        [("Adaptive", "GenKW", "1"), ("Distance", "GenKW", "1")]
    ):
        selector.setCurrentIndex(
            selector.findText(f"experiment_{index} : prior_{index}")
        )
        assert _summary_rows(summary) == [expected_row]
        selected_ensemble = selector.selected_ensemble
        assert selected_ensemble is not None
        assert panel.get_selected_ensemble() is selected_ensemble
        assert panel.get_experiment_arguments().parameter_configuration == list(
            selected_ensemble.experiment.parameter_configuration.values()
        )
    checkbox.setChecked(False)
    assert panel.get_selected_ensemble() is None
    assert _summary_rows(summary) == [("Global", "GenKW", "1")]
    assert panel.get_experiment_arguments().parameter_configuration == [parameter]


@pytest.mark.parametrize(
    "panel_type",
    [MultipleDataAssimilationPanel],
)
def test_that_update_strategy_summary_includes_design_matrix_parameters(
    qtbot: QtBot, tmp_path, panel_type
):
    design_matrix_path = tmp_path / "design_matrix.xlsx"
    _create_design_matrix(
        design_matrix_path,
        pl.DataFrame({"REAL": [0, 1], "matrix_parameter": [1.0, 2.0]}),
    )
    design_matrix = DesignMatrix.from_config(
        DesignMatrixConfig(
            filename=design_matrix_path,
            design_sheet="DesignSheet",
            default_sheet=None,
            update=True,
        ),
        gen_kw_update_strategy=LocalizationType.DISTANCE,
    )
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    panel = panel_type(
        analysis_config=AnalysisConfig(
            minimum_required_realizations=1,
            design_matrix=design_matrix,
        ),
        parameter_configuration=[
            GenKwConfig(
                name="configured",
                distribution={"name": "uniform", "min": 0, "max": 1},
                update_strategy=LocalizationType.ADAPTIVE,
            )
        ],
        runpath="",
        notifier=notifier,
        active_realizations=[True] * 2,
        config_num_realization=2,
    )
    qtbot.addWidget(panel)

    summary = panel.findChild(UpdateStrategySummaryWidget)
    assert summary is not None
    assert _summary_rows(summary) == [
        ("Adaptive", "GenKW", "1"),
        ("Distance", "GenKW", "1"),
    ]


@pytest.mark.parametrize("design_parameter_name", ["design_parameter", "original"])
def test_that_strategy_chosen_in_summary_applies_to_design_matrix_parameters(
    qtbot: QtBot, tmp_path, design_parameter_name: str
):
    original_parameter = GenKwConfig(
        name="original",
        distribution=RawSettings(),
        update_strategy=LocalizationType.GLOBAL,
    )
    design_matrix_path = tmp_path / "design_matrix.xlsx"
    _create_design_matrix(
        design_matrix_path,
        pl.DataFrame({"REAL": [0], design_parameter_name: [1]}),
    )
    design_matrix = DesignMatrix.from_config(
        DesignMatrixConfig(
            filename=design_matrix_path,
            design_sheet="DesignSheet",
            default_sheet=None,
            update=True,
        )
    )
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(design_matrix=design_matrix),
        parameter_configuration=[original_parameter],
        runpath="",
        notifier=notifier,
        active_realizations=[True],
        config_num_realization=1,
    )
    qtbot.addWidget(panel)
    summary = panel.findChild(UpdateStrategySummaryWidget)
    assert summary is not None
    selector = summary.cellWidget(0, 0)
    assert isinstance(selector, QComboBox)

    selector.setCurrentIndex(selector.findData(LocalizationType.ADAPTIVE))

    parameter_configuration = panel.get_experiment_arguments().parameter_configuration
    assert _summary_rows(summary) == [
        ("Adaptive", "GenKW", str(len(parameter_configuration)))
    ]
    assert all(
        parameter.update_strategy == LocalizationType.ADAPTIVE
        for parameter in parameter_configuration
    )


def test_that_active_realizations_selector_validates_with_ensemble_size_from_config(
    qtbot: QtBot,
):
    """This is a test that makes sure the realization selector autofills and
    validates with the num_realizations from config/designmatrix, and the autofilled
    configuration is valid. It also makes sure the "Select prior ensemble" button is
    disabled if there are no previous experiments/ensembles in storage
    """
    active_realizations = [True, True, False, True, False, True, True]
    config_num_realizations = len(active_realizations)
    notifier = ErtNotifier()
    notifier._storage = MockStorage()

    param_mock: ParameterConfig = Mock(
        spec=ParameterConfig, type="gen_kw", update_strategy=LocalizationType.GLOBAL
    )
    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[param_mock],
        runpath="",
        notifier=notifier,
        active_realizations=active_realizations,
        config_num_realization=config_num_realizations,
    )
    qtbot.addWidget(panel)
    realization_selector = panel.findChild(StringBox, "active_realizations_box")
    ensemble_selector = panel.findChild(EnsembleSelector)
    assert realization_selector is not None
    assert realization_selector.isValid()
    assert realization_selector.get_text == "0-1, 3, 5-6"
    assert not ensemble_selector.isEnabled()
    select_prior_checkbox = panel.findChild(QCheckBox, "select_prior_checkbox_esmda")
    assert not select_prior_checkbox.isEnabled()
    assert not select_prior_checkbox.isChecked()
    assert panel.isConfigurationValid()


def test_that_active_realizations_selector_validates_with_with_realizations_from_storage_on_rerun_from(  # ruff: ignore[line-too-long]
    qtbot: QtBot,
):
    """This is a test that makes sure that the active realizations field is
    validated against the num_realizations from config/designmatrix on default,
    but swaps to the realizations found in storage if the
    'rerun from' checkbox is toggled
    """

    config_num_realizations = 20
    active_realizations = [True] * config_num_realizations
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    prior_param_mock: ParameterConfig = Mock(
        spec=ParameterConfig, type="gen_kw", update_strategy=LocalizationType.GLOBAL
    )
    notifier._storage._setup_mocked_run(
        "mock_ensemble",
        "mock_experiment",
        [
            REALIZATION_FINISHED_SUCCESSFULLY,
            REALIZATION_FINISHED_SUCCESSFULLY,
            REALIZATION_FINISHED_SUCCESSFULLY,
            REALIZATION_UNDEFINED,
            REALIZATION_UNDEFINED,
            REALIZATION_FINISHED_SUCCESSFULLY,
        ],
        experiment_type=ExperimentType.ES_MDA,
        iteration=0,
        parameter_configuration={"PARAMETER": prior_param_mock},
    )

    param_mock: ParameterConfig = Mock(
        spec=ParameterConfig, type="gen_kw", update_strategy=LocalizationType.GLOBAL
    )
    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[param_mock],
        runpath="",
        notifier=notifier,
        active_realizations=active_realizations,
        config_num_realization=config_num_realizations,
    )

    qtbot.addWidget(panel)
    realization_selector = panel.findChild(StringBox, "active_realizations_box")
    ensemble_selector = panel.findChild(EnsembleSelector)
    assert realization_selector is not None
    assert realization_selector.isValid()
    assert realization_selector.text() == "0-19"
    assert panel.isConfigurationValid()
    assert not ensemble_selector.isEnabled()
    select_prior_checkbox = panel.findChild(QCheckBox, "select_prior_checkbox_esmda")
    assert select_prior_checkbox.isEnabled()
    assert not select_prior_checkbox.isChecked()
    select_prior_checkbox.click()
    assert select_prior_checkbox.isChecked()
    assert ensemble_selector.isEnabled()
    assert ensemble_selector.currentText() == "mock_experiment : mock_ensemble"
    assert realization_selector.text() == "0-2, 5"
    assert panel.isConfigurationValid()
    # We try rerunning from a realization that failed previously
    realization_selector.setText("0-2, 4-5")
    assert not panel.isConfigurationValid()
    select_prior_checkbox.setChecked(False)
    assert realization_selector.text() == "0-19"
    assert panel.isConfigurationValid()


def test_that_multiple_data_assimilation_panel_sets_active_realizations_to_initial_active_realizations_when_select_prior_toggled(  # ruff: ignore[line-too-long]
    qtbot,
):
    active_realizations = [True, True, False, True, True]
    active_realizations_string = "0-1, 3-4"

    mock_notifier = MagicMock()
    mda_panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=MagicMock(),
        runpath="",
        notifier=mock_notifier,
        active_realizations=active_realizations,
        config_num_realization=2,
    )
    assert mda_panel._active_realizations_field.text() == active_realizations_string
    mda_panel.select_prior_toggled()
    assert mda_panel._active_realizations_field.text() == active_realizations_string


def test_that_multiple_data_assimilation_panel_uses_config_weights(qtbot: QtBot):
    active_realizations = [True] * 5
    notifier = ErtNotifier()
    notifier._storage = MockStorage()

    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(
            minimum_required_realizations=1,
            es_settings=ESSettings(weights="8, 4, 2, 1"),
        ),
        parameter_configuration=EnsembleConfig().parameter_configuration,
        runpath="",
        notifier=notifier,
        active_realizations=active_realizations,
        config_num_realization=len(active_realizations),
    )
    qtbot.addWidget(panel)

    weights_box = panel.findChild(StringBox, "weights_input_esmda")
    assert weights_box.text() == "8, 4, 2, 1"


def test_that_multiple_data_assimilation_panel_shows_weight_mismatch_warning(
    qtbot: QtBot,
):
    active_realizations = [True] * 5
    notifier = ErtNotifier()
    notifier._storage = MockStorage()

    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=EnsembleConfig().parameter_configuration,
        runpath="",
        notifier=notifier,
        active_realizations=active_realizations,
        config_num_realization=len(active_realizations),
    )
    qtbot.addWidget(panel)

    weights_box = panel.findChild(StringBox, "weights_input_esmda")
    warning_icon = panel.findChild(QLabel, "warning_icon_weights_esmda")

    assert warning_icon.isHidden()

    weights_box.setText("8, 4, 2, 1")

    assert not warning_icon.isHidden()
    assert "differs from the default ES-MDA weights" in warning_icon.toolTip()


def test_that_multiple_data_assimilation_panel_no_warning_for_equivalent_weight_formatting(  # ruff: ignore[line-too-long]
    qtbot: QtBot,
):
    active_realizations = [True] * 5
    notifier = ErtNotifier()
    notifier._storage = MockStorage()

    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=EnsembleConfig().parameter_configuration,
        runpath="",
        notifier=notifier,
        active_realizations=active_realizations,
        config_num_realization=len(active_realizations),
    )
    qtbot.addWidget(panel)

    weights_box = panel.findChild(StringBox, "weights_input_esmda")
    warning_icon = panel.findChild(QLabel, "warning_icon_weights_esmda")

    assert warning_icon.isHidden()

    weights_box.setText("4,2,1")

    assert warning_icon.isHidden()


@dataclass(frozen=True)
class EnsInfo:
    ensemble_id: str
    experiment_id: str
    parent: str | None
    experiment_type: ExperimentType
    iteration: int = 0

    @property
    def ensemble(self) -> str:
        return self.ensemble_id + "_ens"

    @property
    def experiment(self) -> str:
        return self.experiment_id + "_exp"


def _create_panel_with_prior_ensembles(
    qtbot: QtBot, notifier: ErtNotifier, ensemble_names: list[str]
) -> MultipleDataAssimilationPanel:
    notifier._storage = MockStorage()
    for ensemble_name in ensemble_names:
        notifier._storage._setup_mocked_run(
            ensemble_name,
            "prior_experiment",
            [REALIZATION_FINISHED_SUCCESSFULLY] * 3,
            experiment_type=ExperimentType.ES_MDA,
        )
    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[
            Mock(
                spec=ParameterConfig,
                type="gen_kw",
                update_strategy=LocalizationType.GLOBAL,
            )
        ],
        runpath="",
        notifier=notifier,
        active_realizations=[True] * 3,
        config_num_realization=3,
    )
    qtbot.addWidget(panel)
    return panel


def test_that_experiment_name_is_the_experiment_created_when_running_from_prior(
    qtbot: QtBot,
):
    panel = _create_panel_with_prior_ensembles(
        qtbot, ErtNotifier(), ["first_ensemble", "second_ensemble"]
    )
    ensemble_selector = panel.findChild(EnsembleSelector)
    assert ensemble_selector is not None

    panel.findChild(QCheckBox, "select_prior_checkbox_esmda").click()

    for index in range(ensemble_selector.count()):
        ensemble_selector.setCurrentIndex(index)
        prior_ensemble = ensemble_selector.selected_ensemble
        assert prior_ensemble is not None
        created_experiment_name = MultipleDataAssimilation.experiment_name_for_prior(
            prior_ensemble.name
        )
        assert panel._experiment_name_field.text() == created_experiment_name
        assert (
            panel.get_experiment_arguments().experiment_name == created_experiment_name
        )


def test_that_experiment_name_hint_is_only_shown_when_not_running_from_prior(
    qtbot: QtBot,
):
    panel = _create_panel_with_prior_ensembles(qtbot, ErtNotifier(), ["first_ensemble"])
    select_prior = panel.findChild(QCheckBox, "select_prior_checkbox_esmda")
    assert "es_mda_0" in panel._experiment_name_field.toolTip()

    select_prior.click()
    assert not panel._experiment_name_field.toolTip()

    select_prior.click()
    assert "es_mda_0" in panel._experiment_name_field.toolTip()


def test_that_experiment_name_follows_the_prior_selected_after_a_storage_change(
    qtbot: QtBot,
):
    notifier = ErtNotifier()
    panel = _create_panel_with_prior_ensembles(qtbot, notifier, ["first_ensemble"])
    panel.findChild(QCheckBox, "select_prior_checkbox_esmda").click()
    assert panel._experiment_name_field.text() == "Run from first_ensemble"

    notifier._storage._setup_mocked_run(
        "second_ensemble",
        "prior_experiment",
        [REALIZATION_FINISHED_SUCCESSFULLY] * 3,
        experiment_type=ExperimentType.ES_MDA,
    )
    notifier.ertChanged.emit()

    ensemble_selector = panel.findChild(EnsembleSelector)
    assert ensemble_selector.selected_ensemble.name == "second_ensemble"
    assert panel._experiment_name_field.text() == "Run from second_ensemble"


@pytest.mark.parametrize(
    ("extra_ensembles", "expected_ensembles"),
    [
        pytest.param(
            [
                EnsInfo("a", "mda", None, ExperimentType.ES_MDA, 0),
                EnsInfo("b", "mda", "a_ens", ExperimentType.ES_MDA, 1),
                EnsInfo("c", "mda", "b_ens", ExperimentType.ES_MDA, 2),
                EnsInfo("leaf", "mda", "c_ens", ExperimentType.ES_MDA, 3),
                EnsInfo("faux_child1", "e1", "c_ens", ExperimentType.MANUAL_UPDATE),
                EnsInfo("faux_child2", "e2", "leaf_ens", ExperimentType.MANUAL_UPDATE),
            ],
            [
                "mda_exp : a_ens",
                "mda_exp : b_ens",
                "mda_exp : c_ens",
            ],
            id="ES-MDA ensembles when not a leaf in the current ES_MDA",
        ),
        pytest.param(
            [
                EnsInfo(
                    "ensemble", "experiment", None, ExperimentType.ENSEMBLE_EXPERIMENT
                ),
                EnsInfo("a", "mda", None, ExperimentType.UNDEFINED, 0),
                EnsInfo("b", "mda", "a_ens", ExperimentType.UNDEFINED, 1),
            ],
            [
                "experiment_exp : ensemble_ens",
                "mda_exp : a_ens",
                "mda_exp : b_ens",
            ],
            id="both ensemble runs and old-storage ES_MDA non-leafs",
        ),
        pytest.param(
            [
                EnsInfo("sampled", "manual", None, ExperimentType.MANUALLY_SAMPLED),
            ],
            ["manual_exp : sampled_ens"],
            id="manually sampled ensembles",
        ),
    ],
)
def test_that_prior_ensemble_selector_contains_only_eligible_ensembles(
    qtbot: QtBot, extra_ensembles, expected_ensembles
):
    config_num_realizations = 5
    active_realizations = [True] * config_num_realizations
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    storage = notifier._storage
    ensembles_that_should_not_show_up = [
        EnsInfo("test", "test", None, ExperimentType.SINGLE_TEST_RUN),
        EnsInfo("es0", "es", None, ExperimentType.ENSEMBLE_SMOOTHER, 0),
        EnsInfo("es1", "es", "es0_ens", ExperimentType.ENSEMBLE_SMOOTHER, 1),
    ]
    ensembles = ensembles_that_should_not_show_up + extra_ensembles
    for ensemble_info in ensembles:
        storage._setup_mocked_run(
            ensemble_info.ensemble,
            ensemble_info.experiment,
            [
                REALIZATION_FINISHED_SUCCESSFULLY,
            ],
            experiment_type=ensemble_info.experiment_type,
            iteration=ensemble_info.iteration,
        )
        if ensemble_info.parent is not None:
            keys = list(storage._ensembles.keys())
            storage._ensembles[keys[-1]]._index.prior_ensemble_id = next(
                k for k in keys if storage._ensembles[k].name == ensemble_info.parent
            )

    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=EnsembleConfig().parameter_configuration,
        runpath="",
        notifier=notifier,
        active_realizations=active_realizations,
        config_num_realization=config_num_realizations,
    )

    qtbot.addWidget(panel)
    ensemble_selector = panel.findChild(EnsembleSelector)
    assert ensemble_selector.count() == len(expected_ensembles)
    for i in range(ensemble_selector.count()):
        assert ensemble_selector.itemText(i) in expected_ensembles


def test_that_default_correlation_threshold_follows_active_realizations(qtbot: QtBot):
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[
            Mock(
                spec=ParameterConfig,
                type="gen_kw",
                update_strategy=LocalizationType.GLOBAL,
            )
        ],
        runpath="",
        notifier=notifier,
        active_realizations=[True] * 100,
        config_num_realization=100,
    )
    qtbot.addWidget(panel)
    calculation = panel._analysis_module_edit.variables_panel.auto_threshold_checkbox
    assert calculation.text() == "Use auto threshold: 0.3 for N=100"

    panel._active_realizations_field.setText("0-24")

    assert calculation.text() == "Use auto threshold: 0.6 for N=25"


def test_that_configuration_is_invalid_while_truncation_text_is_outside_the_range(
    qtbot: QtBot,
):
    notifier = ErtNotifier()
    notifier._storage = MockStorage()
    panel = MultipleDataAssimilationPanel(
        analysis_config=AnalysisConfig(minimum_required_realizations=1),
        parameter_configuration=[
            Mock(
                spec=ParameterConfig,
                type="gen_kw",
                update_strategy=LocalizationType.GLOBAL,
            )
        ],
        runpath="",
        notifier=notifier,
        active_realizations=[True] * 3,
        config_num_realization=3,
    )
    qtbot.addWidget(panel)
    spinner = panel._analysis_module_edit.variables_panel.truncation_spinner
    assert panel.isConfigurationValid()

    spinner.selectAll()
    with qtbot.waitSignal(panel.experiment_configuration_changed):
        qtbot.keyClicks(spinner, "0.0005")

    assert not panel.isConfigurationValid()
