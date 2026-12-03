from pathlib import Path
from signal import SIG_DFL, SIGINT, getsignal
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QWidget

import everest.gui.main_window as main_window_module
from everest.gui import main as gui_main
from everest.gui.main_window import EverestMainWindow


@pytest.fixture
def client(monkeypatch):
    client = MagicMock()
    client.experiment_ids.return_value = ["old_id", "latest_id"]
    client.experiment_config.return_value = {
        "config_path": "/some/dir/my_config.yml",
        "run_path": "/some/runpath",
        "storage_path": "/some/storage",
    }
    client.setup_event_queue_from_ws_endpoint.return_value = (
        MagicMock(),
        MagicMock(),
    )
    monkeypatch.setattr(
        main_window_module.ErtClient, "get_client", MagicMock(return_value=client)
    )
    run_dialog = QWidget()
    run_dialog.setup_event_monitoring = MagicMock()
    monkeypatch.setattr(
        main_window_module, "RunDialog", MagicMock(return_value=run_dialog)
    )
    return client


def test_that_run_connects_to_the_latest_experiment_and_titles_window_by_config_name(
    qtbot, client
):
    window = EverestMainWindow("output")
    qtbot.addWidget(window)

    window.run()

    client.experiment_config.assert_called_once_with("latest_id")
    assert (
        client.setup_event_queue_from_ws_endpoint.call_args.kwargs["experiment_id"]
        == "latest_id"
    )
    assert window.windowTitle() == "EVEREST - my_config.yml"


def test_that_run_dialog_is_given_run_and_storage_paths_and_started(qtbot, client):
    window = EverestMainWindow("output")
    qtbot.addWidget(window)
    _, event_monitor_thread = client.setup_event_queue_from_ws_endpoint.return_value

    window.run()

    run_dialog_kwargs = main_window_module.RunDialog.call_args.kwargs
    assert run_dialog_kwargs["runpath"] == Path("/some/runpath")
    assert run_dialog_kwargs["storage_path"] == Path("/some/storage")
    event_monitor_thread.start.assert_called_once()
    window._run_dialog.setup_event_monitoring.assert_called_once()


def test_that_run_gui_shows_window_and_restores_default_sigint_handler(monkeypatch):
    window = MagicMock()
    monkeypatch.setattr(gui_main, "QApplication", MagicMock())
    monkeypatch.setattr(gui_main, "EverestMainWindow", MagicMock(return_value=window))
    original_handler = getsignal(SIGINT)

    try:
        gui_main.run_gui("output")
        assert getsignal(SIGINT) == SIG_DFL
    finally:
        gui_main.signal(SIGINT, original_handler)

    gui_main.EverestMainWindow.assert_called_once_with("output")
    window.run.assert_called_once()
    window.show.assert_called_once()
