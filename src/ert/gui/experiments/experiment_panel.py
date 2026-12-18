from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import httpx
from PyQt6.QtCore import QEvent, QSize, Qt
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtGui import QPalette, QStandardItemModel
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QMessageBox,
    QSizePolicy,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from _ert.threading import ErtThread
from ert.config import ErrorInfo, WarningInfo, parameter_config
from ert.ensemble_evaluator import EvaluatorServerConfig
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.ertwidgets import ErtSummary, Suggestor, wait_cursor
from ert.gui.ertwidgets.card import Card
from ert.gui.ertwidgets.chip import DataSource
from ert.gui.ertwidgets.models.ertsummary import count_observations
from ert.gui.find_ert_info import find_ert_info
from ert.gui.icon_utils import load_stateful_icon
from ert.gui.summarypanel import SummaryPanel
from ert.run_models import RunModel
from ert.run_models.run_model import RunModelAPI
from ert.services.ert_client import ErtClient

from .combobox_with_description import QComboBoxWithDescription
from .ensemble_experiment_panel import EnsembleExperimentPanel
from .ensemble_information_filter_panel import EnsembleInformationFilterPanel
from .ensemble_smoother_panel import EnsembleSmootherPanel
from .evaluate_ensemble_panel import EvaluateEnsemblePanel
from .experiment_config_panel import ExperimentConfigPanel
from .manual_update_panel import ManualUpdatePanel
from .multiple_data_assimilation_panel import MultipleDataAssimilationPanel
from .read_responses_from_runpath_panel import ReadResponsesFromRunpathPanel
from .run_dialog import RunDialog
from .run_workflow_panel import RunWorkflowPanel
from .sample_parameters_panel import SampleParametersPanel
from .single_test_run_panel import SingleTestRunPanel
from .utility_action import UtilityAction, UtilityActionPanel, UtilityActionResult
from .utility_action_dialog import UtilityActionDialog

if TYPE_CHECKING:
    from ert.config import ErtConfig

logger = logging.getLogger(__name__)

EXPERIMENT_IS_MANUAL_UPDATE_MESSAGE = "Execute selected"
UPDATE_DISABLED_REASON = (
    "Both observations and parameters must be defined.\n"
    "There must be parameters to update."
)


class _RunButton(QToolButton):
    """Button whose icon has the text color given by the style sheet."""

    _ICON_SIZE = 24
    # Qt draws 4px between icon and text; pad to the 8px EDS button gap.
    _ICON_GAP = 4

    def __init__(self) -> None:
        super().__init__()
        self.setIconSize(QSize(self._ICON_SIZE + self._ICON_GAP, self._ICON_SIZE))
        self._update_icon()

    def _update_icon(self) -> None:
        palette = self.palette()
        role = self.foregroundRole()
        color = palette.color(QPalette.ColorGroup.Normal, role).name()
        disabled_color = palette.color(QPalette.ColorGroup.Disabled, role).name()
        self.setIcon(
            load_stateful_icon(
                "play_circle.svg",
                resting=color,
                active=color,
                disabled=disabled_color,
                trailing_gap=self._ICON_GAP / self._ICON_SIZE,
            )
        )

    @override
    def changeEvent(self, event: QEvent | None) -> None:
        super().changeEvent(event)
        if event is not None and event.type() == QEvent.Type.PaletteChange:
            self._update_icon()


class _CurrentPageStack(QWidget):
    """Shows one page at a time, sized after that page.

    Unlike QStackedWidget, hidden pages do not affect the size, so the
    summary below can use the space a smaller page leaves.
    """

    def __init__(self) -> None:
        super().__init__()
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._current: QWidget | None = None

    def addWidget(self, widget: QWidget) -> None:
        widget.setVisible(self._current is None)
        if self._current is None:
            self._current = widget
        self._layout.addWidget(widget)

    def setCurrentWidget(self, widget: QWidget) -> None:
        if widget is self._current:
            return
        if self._current is not None:
            self._current.hide()
        self._current = widget
        widget.show()


class ExperimentPanel(QWidget):
    experiment_type_changed = Signal(ExperimentConfigPanel)
    experiment_started = Signal(RunDialog)
    utility_action_finished = Signal()
    _utility_task_done = Signal(object)

    def __init__(
        self,
        config: ErtConfig,
        notifier: ErtNotifier,
        config_file: str,
    ) -> None:
        QWidget.__init__(self)
        self._notifier = notifier
        self.config = config
        runpath = config.runpath_config.runpath_format_string
        self._config_file = config_file

        self.setObjectName("experiment_panel")
        layout = QVBoxLayout()

        self._experiment_type_combo = QComboBoxWithDescription()
        self._experiment_type_combo.setObjectName("experiment_type")

        self._experiment_type_combo.currentIndexChanged.connect(
            self.toggleExperimentType
        )

        experiment_type_layout = QHBoxLayout()
        experiment_type_layout.setContentsMargins(0, 0, 0, 0)
        experiment_type_layout.addWidget(
            self._experiment_type_combo, 0, Qt.AlignmentFlag.AlignVCenter
        )

        self._experiment_done: bool = True
        self._utility_action_dialog: UtilityActionDialog | None = None
        self._utility_task_done.connect(self._on_utility_task_done)
        self.run_button = _RunButton()
        self.run_button.setFixedHeight(36)
        self.run_button.setObjectName("run_experiment")
        self.run_button.setText("Start")
        self.run_button.setToolTip(EXPERIMENT_IS_MANUAL_UPDATE_MESSAGE)
        self.run_button.clicked.connect(self.run_experiment)
        self.run_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        experiment_type_layout.addWidget(self.run_button)
        experiment_type_layout.addStretch(1)

        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(Card.SPACING)
        layout.addLayout(experiment_type_layout)

        self._experiment_stack = _CurrentPageStack()
        self._experiment_stack.setObjectName("experiment_stack")
        self._experiment_stack.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum
        )

        layout.addWidget(self._experiment_stack)

        self._experiment_widgets: dict[
            type[RunModel | UtilityAction], ExperimentConfigPanel
        ] = OrderedDict()
        analysis_config = config.analysis_config
        self.addExperimentConfigPanel(
            SingleTestRunPanel(
                analysis_config,
                config.ensemble_config.parameter_configuration,
                runpath,
                notifier,
            ),
            True,
        )

        active_realizations = config.active_realizations
        config_num_realization = config.runpath_config.num_realizations
        self.addExperimentConfigPanel(
            EnsembleExperimentPanel(
                analysis_config,
                config.ensemble_config.parameter_configuration,
                active_realizations,
                config_num_realization,
                runpath,
                notifier,
            ),
            True,
        )
        self.addExperimentConfigPanel(
            EvaluateEnsemblePanel(runpath, notifier),
            True,
        )

        has_observation_declarations = bool(config.observation_declarations)
        has_updatable_parameters = parameter_config.has_updatable_parameters(
            config.parameter_configurations_with_design_matrix
        )

        self.addExperimentConfigPanel(
            MultipleDataAssimilationPanel(
                analysis_config,
                config.ensemble_config.parameter_configuration,
                runpath,
                notifier,
                active_realizations,
                config_num_realization,
            ),
            has_observation_declarations,
            disabled_reason=UPDATE_DISABLED_REASON,
        )
        self.addExperimentConfigPanel(
            EnsembleSmootherPanel(
                analysis_config,
                config.ensemble_config.parameter_configuration,
                runpath,
                notifier,
                active_realizations,
                config_num_realization,
            ),
            has_observation_declarations and has_updatable_parameters,
            disabled_reason=UPDATE_DISABLED_REASON,
        )
        self.addExperimentConfigPanel(
            EnsembleInformationFilterPanel(
                analysis_config,
                config.ensemble_config.parameter_configuration,
                runpath,
                notifier,
                active_realizations,
                config_num_realization,
            ),
            has_observation_declarations and has_updatable_parameters,
            disabled_reason=UPDATE_DISABLED_REASON,
        )
        self.addExperimentConfigPanel(
            ManualUpdatePanel(
                runpath,
                notifier,
                analysis_config,
                config.parameter_configurations_with_design_matrix,
            ),
            has_observation_declarations and has_updatable_parameters,
            disabled_reason=UPDATE_DISABLED_REASON,
        )
        self.addExperimentConfigPanel(SampleParametersPanel(config, notifier), True)
        self.addExperimentConfigPanel(
            ReadResponsesFromRunpathPanel(config, notifier), True
        )
        self.addExperimentConfigPanel(
            RunWorkflowPanel(config, notifier),
            len(config.workflows) > 0,
            disabled_reason="There are no workflows loaded.",
        )

        self.configuration_summary = SummaryPanel(config)
        layout.addWidget(self.configuration_summary, 1)
        self._update_parameter_summary()

        self.setLayout(layout)

    def addExperimentConfigPanel(
        self,
        panel: ExperimentConfigPanel,
        mode_enabled: bool,
        disabled_reason: str | None = None,
    ) -> None:
        assert isinstance(panel, ExperimentConfigPanel)
        self._experiment_stack.addWidget(panel)
        experiment_type = panel.get_experiment_type()
        self._experiment_widgets[experiment_type] = panel
        item_index = self._experiment_type_combo.addDescriptionItem(
            experiment_type.display_name(),
            experiment_type.description(),
            experiment_type.group(),
        )

        if not mode_enabled:
            model = self._experiment_type_combo.model()
            assert isinstance(model, QStandardItemModel)
            sim_item = model.item(item_index)
            assert sim_item is not None
            sim_item.setEnabled(False)
            sim_item.setToolTip(disabled_reason)
            style = self.style()
            assert style is not None
            sim_item.setIcon(
                style.standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning)
            )

        panel.experiment_configuration_changed.connect(self.validationStatusChanged)
        panel.experiment_configuration_changed.connect(self._update_parameter_summary)
        self.experiment_type_changed.connect(panel.experimentTypeChanged)

    @property
    def _ert_client(self) -> ErtClient:
        return ErtClient.get_client(Path(self.config.ens_path))

    def get_current_experiment_type(self) -> Any:
        experiment_type_display_name = self._experiment_type_combo.currentText()
        return next(
            w
            for w in self._experiment_widgets
            if w.display_name() == experiment_type_display_name
        )

    def get_experiment_arguments(self) -> Any:
        simulation_widget = self._experiment_widgets[self.get_current_experiment_type()]
        return simulation_widget.get_experiment_arguments()

    def _prepare_runpath(
        self, client: ErtClient, config_id: str, model_data: dict[str, Any]
    ) -> bool:
        delete = False
        with wait_cursor():
            try:
                runpath_exists = client.runpath_exists(config_id)
            except httpx.RequestError as e:
                QMessageBox.warning(
                    self,
                    "Runpath check failed",
                    str(e),
                    QMessageBox.StandardButton.Ok,
                )
                return False
        if runpath_exists:
            msg_box = QMessageBox(self)
            msg_box.setObjectName("RUNPATH_WARNING_BOX")

            msg_box.setIcon(QMessageBox.Icon.Warning)

            msg_box.setText("Run experiments")
            msg_box.setInformativeText(
                "ERT is running in an existing runpath.\n\n"
                "Please be aware of the following:\n"
                "- Previously generated results "
                "might be overwritten.\n"
                "- Previously generated files might "
                "be used if not configured correctly.\n"
                f"- {model_data['number_of_existing_runpaths']} out "
                f"of {model_data['number_of_active_realizations']} realizations "
                "are running in existing runpaths.\n"
                "Are you sure you want to continue?"
            )

            delete_runpath_checkbox = QCheckBox()
            delete_runpath_checkbox.setText("Delete runpath")
            msg_box.setCheckBox(delete_runpath_checkbox)

            msg_box.setStandardButtons(
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            msg_box.setDefaultButton(QMessageBox.StandardButton.No)

            msg_box.setWindowModality(Qt.WindowModality.ApplicationModal)

            msg_box_res = msg_box.exec()
            if msg_box_res == QMessageBox.StandardButton.No:
                return False

            if delete_runpath_checkbox.checkState() == Qt.CheckState.Checked:
                delete = True

        if delete:
            try:
                with wait_cursor():
                    client.runpath_delete(config_id)
            except Exception as e:
                QMessageBox.warning(
                    self,
                    "Runpath deletion failed",
                    str(e),
                    QMessageBox.StandardButton.Ok,
                )
                msg_box = QMessageBox(self)
                msg_box.setObjectName("RUNPATH_ERROR_BOX")
                msg_box.setIcon(QMessageBox.Icon.Warning)
                msg_box.setText("ERT could not delete the existing runpath")
                msg_box.setInformativeText(
                    "Failed to delete the runpath.\n"
                    "Continue without deleting the runpath?"
                )
                msg_box.setStandardButtons(
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                )
                msg_box.setDefaultButton(QMessageBox.StandardButton.No)
                msg_box.setWindowModality(Qt.WindowModality.ApplicationModal)
                if msg_box.exec() == QMessageBox.StandardButton.No:
                    return False

        return True

    def run_experiment(self) -> None:
        panel = self._experiment_widgets[self.get_current_experiment_type()]
        if isinstance(panel, UtilityActionPanel):
            self._run_utility_action(panel)
            return

        args = self.get_experiment_arguments()
        client = self._ert_client
        try:
            config_id = client.register_ert_experiment(self.config, args)
        except httpx.RequestError as e:
            QMessageBox.warning(
                self,
                "Experiment registration failed",
                f"Failed to register the experiment: {e}",
                QMessageBox.StandardButton.Ok,
            )
            return
        started = False
        try:
            model_data = client.get_runmodel_data(config_id)
            if not self._prepare_runpath(client, config_id, model_data):
                return
            client.start_experiment_ert(config_id)
            started = True
        except httpx.RequestError as e:
            QMessageBox.warning(
                self,
                "Experiment start failed",
                f"Failed to start the experiment: {e}",
                QMessageBox.StandardButton.Ok,
            )
            return
        finally:
            if not started:
                try:
                    client.discard_registration(config_id)
                except httpx.RequestError as e:
                    QMessageBox.warning(
                        self,
                        "Experiment cleanup failed",
                        f"Failed to discard the registered experiment: {e}",
                        QMessageBox.StandardButton.Ok,
                    )

        self.configuration_summary.log_summary(
            args.mode, model_data["number_of_active_realizations"]
        )

        event_queue, thread = client.setup_event_queue_from_ws_endpoint(config_id)

        def dummy(
            evaluator_server_config: EvaluatorServerConfig,
            *,
            rerun_failed_realizations: bool = False,
        ) -> None: ...

        dummy_run_model_api = RunModelAPI(
            experiment_name=self._experiment_type_combo.currentText(),
            supports_rerunning_failed_realizations=model_data[
                "supports_rerunning_failed_realizations"
            ],
            start_simulations_thread=dummy,
            cancel=client.stop_server,  # type: ignore
            has_failed_realizations=lambda: any(
                client.get_failed_realizations(config_id)
            ),
        )
        self._dialog = RunDialog(
            f"Experiment - {self._config_file} {find_ert_info()}",
            dummy_run_model_api,
            event_queue,
            self._notifier,
            self.parent(),  # type: ignore
            output_path=self.config.analysis_config.log_path,
            runpath=Path(self.config.runpath_config.runpath_format_string),
            storage_path=self._notifier.storage.path,
        )
        self._dialog.queue_system.setText(
            f"Queue system:\n{self.config.queue_config.queue_system.formatted_name}"
        )
        self.experiment_started.emit(self._dialog)
        self._experiment_done = False
        self.run_button.setEnabled(self._experiment_done)
        self._dialog.setup_event_monitoring()
        thread.start()
        self._notifier.set_is_experiment_running(True)

        dialog = self._dialog

        def rerun_failed_realizations() -> None:
            try:
                client.start_experiment_ert(config_id, rerun_failed_realizations=True)
            except httpx.RequestError as e:
                dialog.restore_controls_after_failed_rerun_request()
                QMessageBox.warning(
                    self,
                    "Rerun failed",
                    f"Failed to rerun the failed realizations: {e}",
                    QMessageBox.StandardButton.Ok,
                )
                return
            _, rerun_thread = client.setup_event_queue_from_ws_endpoint(
                config_id, event_queue=event_queue
            )
            self._experiment_done = False
            self.run_button.setEnabled(False)
            self._notifier.set_is_experiment_running(True)
            dialog.setup_event_monitoring(rerun_failed_realizations=True)
            rerun_thread.start()

        dialog.rerun_failed_realizations_experiment.connect(rerun_failed_realizations)

        def simulation_done_handler() -> None:
            self._experiment_done = True
            self.run_button.setEnabled(self._experiment_done)
            self._notifier.emitErtChange()
            self.toggleExperimentType()

        self._dialog.experiment_done.connect(simulation_done_handler)

    def _run_utility_action(self, panel: UtilityActionPanel) -> None:
        name = panel.get_experiment_type().display_name()
        task = panel.create_task()

        def run_task() -> None:
            try:
                result = task.run()
            except Exception as err:
                logger.exception(f"{name} failed")
                result = UtilityActionResult(
                    title=f"{name} failed", message="", errors=[str(err)]
                )
            self._utility_task_done.emit(result)

        self._experiment_done = False
        self.run_button.setEnabled(False)
        self._utility_action_dialog = UtilityActionDialog(
            name, task.description, task.cancel, self
        )
        ErtThread(
            name="ert_gui_utility_action",
            target=run_task,
            daemon=True,
            should_raise=False,
        ).start()
        self._utility_action_dialog.show()

    def _on_utility_task_done(self, result: UtilityActionResult | None) -> None:
        assert self._utility_action_dialog is not None
        self._utility_action_dialog.accept()
        self._utility_action_dialog = None
        self._experiment_done = True
        self.validationStatusChanged()
        self._notifier.emitErtChange()
        if result is not None:
            self._show_utility_action_result(result)
        self.utility_action_finished.emit()

    def _show_utility_action_result(self, result: UtilityActionResult) -> None:
        if not result.errors and not result.warnings:
            QMessageBox.information(self, result.title, result.message)
            return
        suggestor = Suggestor(
            errors=[ErrorInfo(error) for error in result.errors],
            warnings=[WarningInfo(warning) for warning in result.warnings],
            widget_info=(
                f'<p style="font-size: 28px;">{result.title}</p>'
                f'<p style="font-size: 16px;">{result.message}</p>'
            ),
            parent=self,
        )
        suggestor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        suggestor.show()

    def toggleExperimentType(self) -> None:
        current_model = self.get_current_experiment_type()
        if current_model is not None:
            widget = self._experiment_widgets[self.get_current_experiment_type()]
            self._experiment_stack.setCurrentWidget(widget)
            self.validationStatusChanged()
            self._update_parameter_summary()
            self.experiment_type_changed.emit(widget)

    def _update_parameter_summary(self) -> None:
        # Experiment panels are added before the summary is created.
        if not hasattr(self, "configuration_summary"):
            return
        current_model = self.get_current_experiment_type()
        panel = self._experiment_widgets[current_model]
        summary = self.configuration_summary
        parameters = panel.get_parameter_configuration()
        ensemble = panel.get_selected_ensemble()

        if ensemble is None:
            summary.set_parameter_configuration(
                parameters
                if parameters is not None
                else self.config.parameter_configurations_with_design_matrix
            )
            summary.set_observations(ErtSummary(self.config).getObservations())
            return

        experiment = ensemble.experiment
        if parameters is None:
            parameters = list(experiment.parameter_configuration.values())
        source = DataSource.SELECTED_ENSEMBLE
        # Ensemble names are often generic (e.g. "iter-0"), so include the
        # experiment name like the ensemble selectors do.
        ensemble_name = f"{experiment.name} : {ensemble.name}"
        summary.set_parameter_configuration(parameters, source, ensemble_name)
        summary.set_observations(
            count_observations(
                (obs["name"], obs["type"])
                for obs in experiment.experiment_config.get("observations", [])
            ),
            source,
            ensemble_name,
        )

    def validationStatusChanged(self) -> None:
        widget = self._experiment_widgets[self.get_current_experiment_type()]
        self.run_button.setEnabled(
            self._experiment_done and widget.isConfigurationValid()
        )
