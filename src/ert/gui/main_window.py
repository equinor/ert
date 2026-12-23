from __future__ import annotations

import functools
import html
import logging
import webbrowser
from pathlib import Path
from typing import override

from PyQt6.QtCore import QCoreApplication, QEvent, QSize, Qt
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtCore import pyqtSlot as Slot
from PyQt6.QtGui import (
    QAction,
    QCloseEvent,
    QCursor,
    QIcon,
    QMouseEvent,
)
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ert.config import ErtConfig, ErtScriptWorkflow
from ert.gui.about_dialog import AboutDialog
from ert.gui.eds_colors import (
    BLUE_BACKGROUND,
    BLUE_TEXT,
    RED_BACKGROUND,
    RED_TEXT,
    YELLOW_BACKGROUND,
    YELLOW_TEXT,
)
from ert.gui.ertnotifier import ErtNotifier
from ert.gui.find_ert_info import find_ert_info
from ert.gui.plotting.plot_window import PlotWindow
from ert.gui.tools.event_viewer import EventViewerTool, GUILogHandler
from ert.gui.tools.manage_experiments import ManageExperimentsPanel
from ert.gui.tools.plugins import PluginHandler, PluginsTool
from ert.plugins import ErtRuntimePlugins, GuiMessage, MessageSeverity
from ert.trace import get_trace_id

from .eds_theme import theme_colors
from .experiments import ExperimentPanel, RunDialog
from .icon_utils import load_stateful_icon

logger = logging.getLogger(__name__)


_MESSAGE_COLORS = {
    MessageSeverity.INFO: (BLUE_BACKGROUND, BLUE_TEXT),
    MessageSeverity.WARNING: (YELLOW_BACKGROUND, YELLOW_TEXT),
    MessageSeverity.CRITICAL: (RED_BACKGROUND, RED_TEXT),
}


def _clicked_help_link(menu_label: str, link: str) -> None:
    logger.info(f"Gui utility: {menu_label} help link was used from main window")
    webbrowser.open(link)


class SidebarToolButton(QToolButton):
    right_clicked = Signal()

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event:
            if event.button() == Qt.MouseButton.RightButton:
                self.right_clicked.emit()
            super().mousePressEvent(event)


class ErtMainWindow(QMainWindow):
    close_signal = Signal()

    def __init__(
        self,
        config_file: str,
        ert_config: ErtConfig,
        runtime_plugins: ErtRuntimePlugins | None = None,
        log_handler: GUILogHandler | None = None,
        plugin_messages: list[GuiMessage] | None = None,
    ) -> None:
        QMainWindow.__init__(self)
        self.notifier = ErtNotifier()
        self.plugins_tool: PluginsTool | None = None
        self.ert_config = ert_config
        self.config_file = config_file
        self.log_handler = log_handler

        self.setWindowTitle(
            f"ERT - {config_file} - {find_ert_info()} - {get_trace_id()[:8]}"
        )
        self.runtime_plugins = runtime_plugins
        self.central_widget = QFrame(self)
        self.central_widget.setObjectName("central_widget")
        self.central_layout = QHBoxLayout(self.central_widget)
        self.central_layout.setContentsMargins(0, 0, 0, 0)
        self.central_layout.setSpacing(0)
        self.central_widget.setLayout(self.central_layout)
        self.side_frame = QFrame(self)
        self.button_group = QButtonGroup(self.side_frame)

        self.side_frame.setObjectName("side_frame")

        self.vbox_layout = QVBoxLayout(self.side_frame)
        self.vbox_layout.setContentsMargins(0, 0, 2, 0)
        self.vbox_layout.setSpacing(0)
        self.side_frame.setLayout(self.vbox_layout)

        self.central_panels_map: dict[str, QWidget] = {}
        self._experiment_panel: ExperimentPanel | None = None
        self._plot_window: PlotWindow | None = None
        self._manage_experiments_panel: ManageExperimentsPanel | None = None
        self.experiment_button = self._add_sidebar_button(
            "Start experiment", self._sidebar_icon("library_add.svg")
        )
        plot_button = self._add_sidebar_button(
            "Create plot", self._sidebar_icon("timeline.svg")
        )
        plot_button.setToolTip("Right click to open external window")
        self._add_sidebar_button(
            "Manage experiments", self._sidebar_icon("build_wrench.svg")
        )
        self.results_button = self._add_sidebar_button(
            "Experiment status", self._sidebar_icon("in_progress.svg")
        )
        self.results_button.setEnabled(False)
        self.experiment_button.click()
        self.run_dialog_counter = 0

        self.vbox_layout.addStretch()
        self.central_layout.addWidget(self.side_frame)

        self.central_widget.setMinimumWidth(1500)
        self.central_widget.setMinimumHeight(800)

        root_widget = QWidget(self)
        root_layout = QVBoxLayout(root_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        for message in plugin_messages or []:
            root_layout.addWidget(self._plugin_message_row(message))
        root_layout.addWidget(self.central_widget)
        self.setCentralWidget(root_widget)

        self.__add_tools_menu()
        self.__add_help_menu()

    def _plugin_message_row(self, message: GuiMessage) -> QFrame:
        background, color = _MESSAGE_COLORS[message.severity]
        row = QFrame(self)
        row.setObjectName(f"plugin_message_{message.severity}")
        row.setStyleSheet(f"background-color: {background}; color: {color};")
        text = f"<b>{message.severity.upper()}</b> {html.escape(message.text)}"
        if message.url:
            url = html.escape(message.url)
            text += f' <a href="{url}" style="color: {color};">{url}</a>'
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        label.setOpenExternalLinks(True)
        dismiss_button = QToolButton(row)
        dismiss_button.setObjectName("dismiss_plugin_message")
        dismiss_button.setText("\N{MULTIPLICATION X}")
        dismiss_button.clicked.connect(row.hide)
        layout = QHBoxLayout(row)
        layout.addWidget(label, stretch=1)
        layout.addWidget(dismiss_button)
        return row

    def right_clicked(self) -> None:
        actor = self.sender()
        if actor and actor.property("index") == "Create plot":
            pw = PlotWindow(
                self.config_file, Path(self.ert_config.ens_path).absolute(), None
            )
            pw.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            self.close_signal.connect(pw.close)
            pw.show()

    def select_central_widget(self) -> None:
        actor = self.sender()
        if actor:
            index_name = actor.property("index")

            for widget in self.central_panels_map.values():
                widget.setVisible(False)

            if (
                index_name == "Manage experiments"
                and not self._manage_experiments_panel
            ):
                self._manage_experiments_panel = ManageExperimentsPanel(
                    self.ert_config, self.notifier
                )

                self.central_panels_map["Manage experiments"] = (
                    self._manage_experiments_panel
                )
                self.central_layout.addWidget(self._manage_experiments_panel)

            if index_name == "Create plot":
                if self._plot_window:
                    self._plot_window.close()
                    self.central_layout.removeWidget(self._plot_window)
                    self._plot_window.deleteLater()
                self._plot_window = PlotWindow(
                    self.config_file, Path(self.ert_config.ens_path).absolute(), self
                )
                self.central_layout.addWidget(self._plot_window)
                self.central_panels_map["Create plot"] = self._plot_window

            if index_name == "Experiment status":
                # select the only available experiments
                for k, v in self.central_panels_map.items():
                    if isinstance(v, RunDialog):
                        index_name = k
                        break

            for i, widget in self.central_panels_map.items():
                widget.setVisible(i == index_name)

            if index_name not in [
                button.text().replace("\n", " ")
                for button in self.button_group.buttons()
            ]:
                self.results_button.setChecked(True)

    @Slot()
    def onMenuAboutToHide(self) -> None:
        QCoreApplication.sendEvent(self.results_button, QEvent(QEvent.Type.Leave))

    @Slot(RunDialog)
    def slot_add_widget(self, run_dialog: RunDialog) -> None:
        for widget in self.central_panels_map.values():
            widget.setVisible(False)

        run_dialog.setParent(self)
        experiment_name = run_dialog.property("experiment_name")

        # add a suffix when experiment name is not unqiue
        if experiment_name in self.central_panels_map:
            suffix = 2
            while f"{experiment_name} ({suffix})" in self.central_panels_map:
                suffix += 1
            experiment_name = f"{experiment_name} ({suffix})"
            run_dialog.set_experiment_name(experiment_name)

        self.central_panels_map[experiment_name] = run_dialog
        self.run_dialog_counter += 1
        self.central_layout.addWidget(run_dialog)

        def mark_action_bold(menu: QMenu, action_to_mark: QAction) -> None:
            for action in menu.actions():
                font = action.font()
                font.setBold(action is action_to_mark)
                action.setFont(font)

        def add_results_menu_item(experiment_name: str) -> None:
            menu = self.results_button.menu()
            if menu:
                action_list = menu.actions()
                act = QAction(text=experiment_name, parent=menu)
                act.setProperty("index", experiment_name)
                act.triggered.connect(self.select_central_widget)
                act.triggered.connect(lambda _: mark_action_bold(menu, act))

                if action_list:
                    menu.insertAction(action_list[0], act)
                else:
                    menu.addAction(act)
                mark_action_bold(menu, menu.actions()[0])

        if self.run_dialog_counter == 2:
            # swap from button to menu selection
            self.results_button.clicked.disconnect(self.select_central_widget)
            menu = QMenu(None)
            self.results_button.setMenu(menu)
            self.results_button.setPopupMode(
                QToolButton.ToolButtonPopupMode.InstantPopup
            )
            menu.aboutToHide.connect(self.onMenuAboutToHide)

            for prev_date_time, widget in self.central_panels_map.items():
                if isinstance(widget, RunDialog):
                    add_results_menu_item(prev_date_time)
        elif self.run_dialog_counter > 2:
            add_results_menu_item(experiment_name)

        self.results_button.setEnabled(True)

    def post_init(self) -> None:
        experiment_panel = ExperimentPanel(
            self.ert_config,
            self.notifier,
            self.config_file,
        )
        experiment_panel.experiment_started.connect(
            lambda _: self.results_button.setChecked(True)
        )
        self.central_layout.addWidget(experiment_panel)
        self._experiment_panel = experiment_panel
        self.central_panels_map["Start experiment"] = self._experiment_panel
        # Start with focus on the panel so no sidebar button shows its
        # keyboard focus outline on startup.
        experiment_panel.setFocus()

        experiment_panel.experiment_started.connect(self.slot_add_widget)

        plugin_handler = PluginHandler(
            self.notifier,
            [
                wfj
                for wfj in self.ert_config.workflow_jobs.values()
                if isinstance(wfj, ErtScriptWorkflow) and wfj.is_plugin()
            ],
            self,
        )
        self.plugins_tool = PluginsTool(plugin_handler, self.notifier, self.ert_config)
        if self.plugins_tool:
            self.plugins_tool.setParent(self)
            menubar = self.menuBar()
            if menubar:
                menubar.insertMenu(
                    self.help_menu.menuAction(), self.plugins_tool.get_menu()
                )

    @staticmethod
    def _sidebar_icon(name: str) -> QIcon:
        colors = theme_colors()
        return load_stateful_icon(
            name,
            resting=colors["TEXT_DEFAULT"],
            active=colors["MEDIUM_GREEN"],
            disabled=colors["DARK_GREY"],
        )

    def _add_sidebar_button(self, name: str, icon: QIcon) -> SidebarToolButton:
        button = SidebarToolButton(self.side_frame)
        button.setCheckable(True)
        button.setFixedSize(85, 95)
        button.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        # Only show the focus outline for keyboard focus, like :focus-visible.
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.setIconSize(QSize(32, 32))
        button.setIcon(icon)
        button.setToolTip(name)
        objname = name.replace(" ", "_")
        button_text = name.replace(" ", "\n")
        button.setObjectName(f"button_{objname}")
        button.setText(button_text)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.vbox_layout.addWidget(button)

        button.clicked.connect(self.select_central_widget)
        button.right_clicked.connect(self.right_clicked)
        button.setProperty("index", name)
        self.button_group.addButton(button)
        return button

    def __add_help_menu(self) -> None:
        menuBar = self.menuBar()
        assert menuBar is not None
        help_menu = menuBar.addMenu("&Help")
        assert help_menu is not None

        help_links = self.runtime_plugins.help_links if self.runtime_plugins else {}

        for menu_label, link in help_links.items():
            help_link_item = help_menu.addAction(menu_label)
            assert help_link_item is not None
            help_link_item.setMenuRole(QAction.MenuRole.ApplicationSpecificRole)
            help_link_item.triggered.connect(
                functools.partial(_clicked_help_link, menu_label, link)
            )
            help_link_item.triggered.connect(functools.partial(webbrowser.open, link))

        show_about = help_menu.addAction("About")
        assert show_about is not None
        show_about.setMenuRole(QAction.MenuRole.ApplicationSpecificRole)
        show_about.setObjectName("about_action")
        show_about.triggered.connect(self.__showAboutMessage)

        self.help_menu = help_menu

    def __add_tools_menu(self) -> None:
        menu_bar = self.menuBar()
        assert menu_bar is not None
        tools_menu = menu_bar.addMenu("&Tools")
        assert tools_menu is not None
        if self.log_handler:
            self._event_viewer_tool = EventViewerTool(
                self.log_handler, self.config_file
            )
            self._event_viewer_tool.setParent(self)
            tools_menu.addAction(self._event_viewer_tool.getAction())
            self.close_signal.connect(self._event_viewer_tool.close_wnd)

    @override
    def closeEvent(self, closeEvent: QCloseEvent | None) -> None:
        if closeEvent is not None:
            if self.notifier.is_experiment_running:
                closeEvent.ignore()
            else:
                self.close_signal.emit()
                QMainWindow.closeEvent(self, closeEvent)

    def __showAboutMessage(self) -> None:
        diag = AboutDialog(self)
        diag.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        diag.show()
