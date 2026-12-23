from __future__ import annotations

import logging
import os
import sys
import time
import traceback
import types
from collections import Counter
from importlib.resources import files
from pathlib import Path
from signal import SIG_DFL, SIGINT, signal

from opentelemetry.trace import Status, StatusCode
from PyQt6.QtCore import QDir, Qt
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication, QMessageBox, QProgressDialog, QWidget

from ert.config import (
    ErrorInfo,
    ErtConfig,
    capture_validation,
)
from ert.gui.eds_theme import apply_eds_theme
from ert.gui.main_window import ErtMainWindow
from ert.gui.tools.event_viewer import (
    GUILogHandler,
    add_gui_log_handler,
)
from ert.namespace import Namespace
from ert.plugins import (
    ErtRuntimePlugins,
    GuiMessage,
    get_gui_startup_messages,
    get_site_plugins,
)
from ert.services import ErtServerController
from ert.services.ert_server_controller import ServerAlreadyRunningError
from ert.storage import (
    ErtStorageException,
    LocalStorage,
    local_storage_set_ert_config,
)
from ert.storage.local_storage import _LOCAL_STORAGE_VERSION, _storage_version
from ert.trace import trace, tracer

from .ertwidgets import Suggestor

logger = logging.getLogger(__name__)


def _perform_migration_with_spinner(path: Path) -> None:
    progress = QProgressDialog("Migrating storage", "", 0, 0)
    progress.setCancelButton(None)
    progress.setWindowModality(Qt.WindowModality.ApplicationModal)
    progress.setMinimumDuration(0)
    progress.show()

    try:
        LocalStorage.perform_migration(path)
    finally:
        progress.close()


@tracer.start_as_current_span("ert.application.gui")
def run_gui(args: Namespace, plugins: ErtRuntimePlugins | None = None) -> int:
    span = trace.get_current_span()
    # Replace Python's exception handler for SIGINT with the system default.
    #
    # Python's SIGINT handler is the one that raises KeyboardInterrupt. This is
    # okay normally (if a bit ugly), but when control is given to Qt this
    # exception handler will either get deadlocked because Python never gets
    # control back, or gets eaten by Qt because it ignores exceptions that
    # happen in Qt slots.
    signal(SIGINT, SIG_DFL)

    QDir.addSearchPath("img", str(files("ert.gui").joinpath("resources/gui/img")))

    sys._excepthook = sys.excepthook  # type: ignore

    def custom_exception_hook(
        exctype: type[BaseException],
        value: BaseException,
        tb: types.TracebackType | None,
    ) -> None:
        """A custom exception hook is needed in order to fully propagate spans and logs
        through OpenTelemetry when exceptions happen in the Qt event loop.

        Note: Any exception occurring in this function will deadlock the application.
        """
        span.set_status(Status(StatusCode.ERROR))
        try:
            span.record_exception(value)
        except RuntimeError:
            # At least a NameError will yield a non-computable traceback
            value.__traceback__ = None
            span.record_exception(value)
        span.end()

        trace.get_tracer_provider().force_flush()  # type: ignore
        try:
            traceback_str = traceback.format_exception(exctype, value, tb)
        except RuntimeError:
            traceback_str = None

        logger.exception(f"ERT GUI crashed unexpectedly with: {value}\n{traceback_str}")  # ruff: ignore[log-exception-outside-except-handler]

        def recursive_logger_flush(logger: logging.Logger) -> None:
            for handler in logger.handlers:
                handler.flush()
            if logger.parent is not None:
                recursive_logger_flush(logger.parent)

        recursive_logger_flush(logger)

        # Pass on exception to original exception handler and exit
        sys._excepthook(exctype, value, traceback)  # type: ignore

        time.sleep(2)  # This gives a cleaner shutdown, but not required for logging
        os._exit(1)

    sys.excepthook = custom_exception_hook

    app = QApplication(["ert"])  # Early so that QT is initialized before other imports
    app.setWindowIcon(QIcon("img:ert_icon.svg"))
    apply_eds_theme(app)

    with add_gui_log_handler() as log_handler:
        window, ens_path = _start_initial_gui_window(args, log_handler, plugins)

        def show_window() -> int:
            window.show()
            window.activateWindow()
            window.raise_()
            return app.exec()

        # ens_path is None indicates that there was an error in the setup and
        # window is now just showing that error message, in which
        # case display it and don't show an error message
        if ens_path is None:
            return show_window()

        try:
            with ErtServerController.init_service(project=Path(ens_path).absolute()):
                return show_window()
        except PermissionError as pe:
            print(f"Error: {pe}", file=sys.stderr)
            print(
                "Cannot start or connect to storage service due to permission issues.",
                file=sys.stderr,
            )
            print(
                "This is most likely due to another user starting ERT "
                "with this storage.",
                file=sys.stderr,
            )
        except ServerAlreadyRunningError as e:
            print(f"Error: {e}", file=sys.stderr)
            print(
                "Cannot connect to storage service because it is already running.",
                file=sys.stderr,
            )
        return -1


def _start_initial_gui_window(
    args: Namespace,
    log_handler: GUILogHandler,
    runtime_plugins: ErtRuntimePlugins | None = None,
) -> tuple[QWidget, str | None]:
    # Create logger inside function to make sure all handlers have been added to
    # the root-logger.
    logger = logging.getLogger(__name__)
    ert_config = None

    with capture_validation() as validation_messages:
        os.chdir(Path(args.config).resolve().parent)
        # Changing current working directory means we need to update
        # the config file to be the base name of the original config
        args.config = Path(args.config).name

        if runtime_plugins is not None:
            ert_config = ErtConfig.with_plugins(runtime_plugins).from_file(args.config)
        else:
            ert_config = ErtConfig.with_plugins(get_site_plugins()).from_file(
                args.config
            )
        local_storage_set_ert_config(ert_config)

    storage_path = None
    if ert_config is not None:
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            if LocalStorage.check_migration_needed(Path(ert_config.ens_path)):
                storage_version = _storage_version(Path(ert_config.ens_path))
                current_version = _LOCAL_STORAGE_VERSION

                migrate_dialog = QMessageBox.warning(
                    None,
                    f"Migrate storage to version {current_version}?",
                    f"Ert storage is version {storage_version} and needs to be migrated"
                    f" to version {current_version} to be compatible with the current"
                    f" version of Ert\n\n"
                    f"After migration, this storage can only be opened with current or"
                    f" later versions of Ert\n\n"
                    "Do you wish to continue migrating storage?\n",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )

                if migrate_dialog == QMessageBox.StandardButton.Yes:
                    logger.info(
                        f"Migrating from version {storage_version} to"
                        f" version {current_version}"
                    )
                else:
                    logger.info("Storage migration cancelled by user")
                    os._exit(0)

                _perform_migration_with_spinner(Path(ert_config.ens_path))
            storage_path = ert_config.ens_path
        except ErtStorageException as err:
            validation_messages.errors.append(
                ErrorInfo(f"Error opening storage in ENSPATH: {err}").set_context(
                    ert_config.ens_path
                )
            )
    if validation_messages.errors:
        logger.info(f"Error in config file shown in gui: {validation_messages.errors}")
        return (
            Suggestor(
                validation_messages.errors,
                validation_messages.warnings,
                validation_messages.deprecations,
                None,
                (runtime_plugins.help_links if runtime_plugins is not None else {}),
                widget_info="""\
                    <p style="font-size: 28px;">Some errors detected</p>
                    <p style="font-size: 16px;">The following errors were detected
                    while reading the ert configuration file. </p>
                """,
            ),
            None,
        )
    counter_fm_steps = Counter(fms.name for fms in ert_config.forward_model_steps)

    for fm_step_name, count in counter_fm_steps.items():
        logger.info(
            f"Config contains forward model step {fm_step_name} {count} time(s)",
        )

    for msg in validation_messages.deprecations:
        logger.info(f"Suggestion shown in gui '{msg}'")
    for msg in validation_messages.warnings:
        logger.info(f"Warning shown in gui '{msg}'")

    assert storage_path is not None
    _run_ecosystem_gui_startup(ert_config, logger)
    main_window = _setup_main_window(
        ert_config,
        args,
        log_handler,
        storage_path,
        runtime_plugins,
        get_gui_startup_messages(),
    )

    if validation_messages.warnings or validation_messages.deprecations:

        def continue_action() -> None:
            main_window.show()
            main_window.activateWindow()
            main_window.raise_()
            main_window.adjustSize()

        suggestor = Suggestor(
            validation_messages.errors,
            validation_messages.warnings,
            validation_messages.deprecations,
            continue_action,
            runtime_plugins.help_links if runtime_plugins is not None else {},
            widget_info="""\
                <p style="font-size: 28px;">Some problems detected</p>
                <p style="font-size: 16px;">The following problems were detected
                while reading the ert configuration file. </p>
            """,
        )
        return (
            suggestor,
            ert_config.ens_path,
        )
    return (
        main_window,
        ert_config.ens_path,
    )


def _run_ecosystem_gui_startup(ert_config: ErtConfig, logger: logging.Logger) -> None:
    if ert_config.ecosystem is None:
        return
    plugin = ert_config.PREINSTALLED_ECOSYSTEM_PLUGINS.get(ert_config.ecosystem)
    if plugin is None:
        return
    try:
        plugin.on_gui_startup()
    except Exception:
        logger.exception(
            f"Ecosystem plugin {ert_config.ecosystem!r} failed during gui startup"
        )


def _setup_main_window(
    ert_config: ErtConfig,
    args: Namespace,
    log_handler: GUILogHandler,
    storage_path: str,
    runtime_plugins: ErtRuntimePlugins | None = None,
    plugin_messages: list[GuiMessage] | None = None,
) -> ErtMainWindow:
    # window reference must be kept until app.exec returns:
    window = ErtMainWindow(
        args.config, ert_config, runtime_plugins, log_handler, plugin_messages
    )
    window.notifier.set_storage(storage_path)
    window.post_init()
    window.adjustSize()
    return window
