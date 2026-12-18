import logging
import signal
import threading
from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock

import pytest

from ert.services import ert_server_controller
from ert.services.ert_server_controller import (
    _ERT_SERVER_CONNECTION_INFO_FILE,
    ErtServerController,
    ServerBootFail,
    _delete_connection_files_then_call_previous_handler,
    create_ert_server_controller,
    poll_until_status_events_drained,
)
from ert.services.shared_client import Client, ErtClientConnectionInfo, SharedClient
from tests.ert.utils import wait_until


class _DummyService(ErtServerController):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **({"storage_path": ".", "timeout": 10} | kwargs))

    def start(self):
        """Helper function for non-singleton testing"""
        assert self._thread_that_starts_server_process is not None
        self._thread_that_starts_server_process.start()

    def join(self):
        """Helper function for non-singleton testing"""
        self.wait()


@pytest.fixture
def server_script(monkeypatch, tmp_path: Path, request):
    marker = request.node.get_closest_marker("script")
    if marker is None:
        return None

    monkeypatch.chdir(tmp_path)

    script = (
        dedent(
            """\
    #!/usr/bin/env python3
    import os
    import sys
    import time
    fd = os.environ.get("ERT_COMM_FD")
    if fd is not None: fd = int(fd)

    """
        )
        + marker.args[0]
    )
    path = tmp_path / "script"
    path.write_text(script)
    path.chmod(0o755)
    return path


@pytest.fixture
def server(monkeypatch, server_script):
    monkeypatch.setattr(
        ert_server_controller, "_ERT_SERVER_EXECUTABLE_FILE", server_script
    )
    proc = _DummyService()
    proc.start()
    yield proc
    proc.shutdown()


@pytest.mark.script("")
def test_init(server):
    server.join()


@pytest.mark.script("sys.exit(1)")
def test_fail(server):
    server.join()


@pytest.mark.script("")
def test_shutdown_after_finish(server):
    server.join()
    server.shutdown()


@pytest.mark.slow
@pytest.mark.script(
    """\
time.sleep(0.5)
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
"""
)
def test_info_slow(server):
    # fetch_connection_info() should block until this value is available
    assert server.fetch_connection_info() == {"authtoken": "test123", "urls": ["url"]}


@pytest.mark.script(
    """\
os.write(fd, b"This isn't valid json (I hope)")
"""
)
def test_authtoken_wrong_json(server):
    with pytest.raises(ServerBootFail):
        server.fetch_connection_info()


@pytest.mark.script(
    """\
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
os.close(fd)
time.sleep(10)
sys.exit(1)
"""
)
def test_long_lived(server, tmp_path):
    assert server.fetch_connection_info() == {"authtoken": "test123", "urls": ["url"]}
    assert server.shutdown() == -signal.SIGTERM
    assert not (tmp_path / _ERT_SERVER_CONNECTION_INFO_FILE).exists()


@pytest.mark.script(
    """\
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
os.close(fd)
time.sleep(10)
"""
)
def test_that_shutdown_closes_the_shared_client(server, monkeypatch):
    client = Client(ErtClientConnectionInfo(base_url="https://localhost"))
    monkeypatch.setattr(SharedClient, "_instance", SharedClient(Path(), client))
    server.shutdown()
    assert client.is_closed
    assert SharedClient._instance is None


@pytest.mark.script(
    """\
fd = int(os.environ["ERT_COMM_FD"])
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
os.close(fd)
"""
)
def test_that_shutdown_clears_the_singleton_and_lock_when_closing_the_client_fails(
    server_script, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        ert_server_controller, "_ERT_SERVER_EXECUTABLE_FILE", server_script
    )
    monkeypatch.setattr(
        ErtServerController, "_drain_status_events_before_shutdown", lambda self: None
    )
    monkeypatch.setattr(
        SharedClient, "close_client", MagicMock(side_effect=RuntimeError("boom"))
    )
    controller = ErtServerController.start_server(tmp_path).__enter__()
    server_process = controller._thread_that_starts_server_process
    assert server_process is not None
    try:
        with pytest.raises(RuntimeError, match="boom"):
            controller.shutdown()

        assert ErtServerController._instance is None
        assert controller._server_lock is None
        assert not (tmp_path / ert_server_controller._ERT_SERVER_LOCK_FILE).exists()
    finally:
        server_process.shutdown()


@pytest.mark.slow
@pytest.mark.script(
    """\
time.sleep(10)
sys.exit(2)
"""
)
def test_that_fetch_connection_info_times_out_when_server_does_not_respond(
    monkeypatch, server_script
):
    monkeypatch.setattr(
        ert_server_controller, "_ERT_SERVER_EXECUTABLE_FILE", server_script
    )
    server = _DummyService(timeout=2)
    server.start()
    try:
        with pytest.raises(TimeoutError):
            server.fetch_connection_info()
    finally:
        returncode = server.shutdown()
    assert returncode == -signal.SIGTERM


@pytest.mark.script(
    """\
sys.exit(1)
"""
)
def test_authtoken_fail(server):
    with pytest.raises(ServerBootFail):
        server.fetch_connection_info()


@pytest.mark.script(
    """\
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
os.close(fd)
time.sleep(10)  # Wait for the test to read the JSON file
"""
)
def test_json_created(server):
    server.fetch_connection_info()  # wait for it to start

    assert Path(_ERT_SERVER_CONNECTION_INFO_FILE).read_text(encoding="utf-8")


@pytest.mark.slow
@pytest.mark.script(
    """\
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
os.close(fd)
"""
)
def test_json_deleted(server):
    """
    ErtServer is responsible for deleting the JSON file after the
    subprocess is finished running.
    """
    server.fetch_connection_info()  # wait for it to start

    wait_until(lambda: not Path(_ERT_SERVER_CONNECTION_INFO_FILE).exists(), timeout=10)


@pytest.mark.script(
    """\
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
os.close(fd)
time.sleep(10) # ensure "server" doesn't exit before test
"""
)
def test_singleton_start(monkeypatch, server_script, tmp_path):
    monkeypatch.setattr(
        ert_server_controller, "_ERT_SERVER_EXECUTABLE_FILE", server_script
    )
    with _DummyService.start_server(".", timeout=10) as service:
        assert service.wait_until_ready()
        assert (tmp_path / _ERT_SERVER_CONNECTION_INFO_FILE).exists()

    assert not (tmp_path / _ERT_SERVER_CONNECTION_INFO_FILE).exists()


@pytest.mark.script(
    """\
time.sleep(1)
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
os.close(fd)
"""
)
def test_that_connect_logs_permission_error(tmp_path, caplog):
    tmp_path.chmod(0o000)
    caplog.clear()
    caplog.set_level("ERROR")
    with pytest.raises(PermissionError):
        create_ert_server_controller(project=tmp_path, timeout=30)

    tmp_path.chmod(0o755)

    assert len(caplog.records) == 1
    assert (
        "cannot connect to ert server service due to permission issues." in caplog.text
    )


@pytest.mark.slow
@pytest.mark.script(
    """\
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
os.close(fd)
time.sleep(10) # ensure "server" doesn't exit before test
"""
)
def test_singleton_connect_early(server_script, tmp_path, monkeypatch):
    """
    Tests that a connection can be attempted even if it's started _before_
    the server exists
    """
    start_event = threading.Event()
    ready_event = threading.Event()

    # .connect() will block while it tries to connect
    # Do it in a separate thread
    class ClientThread(threading.Thread):
        def run(self):
            start_event.set()
            try:
                self.controller = create_ert_server_controller(
                    project=tmp_path, timeout=30
                )
            except Exception as ex:
                self.exception = ex
            ready_event.set()

    client_thread = ClientThread()
    client_thread.start()

    start_event.wait()  # Client thread has started
    monkeypatch.setattr(
        ert_server_controller, "_ERT_SERVER_EXECUTABLE_FILE", server_script
    )
    with _DummyService.start_server(".") as server:
        ready_event.wait()  # Client thread has connected to server
        assert not getattr(client_thread, "exception", None), (
            f"Exception from connect: {client_thread.exception}"
        )
        client = client_thread.controller
        assert client is not server
        assert client.fetch_connection_info() == server.fetch_connection_info()

    assert not (tmp_path / _ERT_SERVER_CONNECTION_INFO_FILE).exists()


@pytest.mark.script(
    """\
os.write(fd, b"This isn't valid json (I hope)")
"""
)
def test_that_wait_until_ready_returns_false_on_boot_failure(server):
    assert server.wait_until_ready(timeout=10) is False


@pytest.mark.slow
@pytest.mark.script(
    """\
time.sleep(10)
sys.exit(2)
"""
)
def test_that_wait_until_ready_returns_false_on_timeout(monkeypatch, server_script):
    monkeypatch.setattr(
        ert_server_controller, "_ERT_SERVER_EXECUTABLE_FILE", server_script
    )
    server = _DummyService(timeout=2)
    server.start()
    try:
        assert server.wait_until_ready(timeout=1) is False
    finally:
        server.shutdown()


@pytest.mark.script(
    """\
os.write(fd, b'{"authtoken": "test123", "urls": ["url"]}')
os.close(fd)
time.sleep(10)
"""
)
def test_that_fetch_connection_info_raises_when_storage_path_does_not_exist(
    monkeypatch, server_script, tmp_path
):
    monkeypatch.setattr(
        ert_server_controller, "_ERT_SERVER_EXECUTABLE_FILE", server_script
    )
    nonexistent = str(tmp_path / "does_not_exist")
    proc = _DummyService(storage_path=nonexistent)
    proc.start()
    try:
        with pytest.raises(RuntimeError, match="No storage exists at"):
            proc.fetch_connection_info()
    finally:
        proc.shutdown()


def test_that_signal_handler_deletes_connection_files_and_calls_previous_handler(
    tmp_path, monkeypatch
):
    connection_file = tmp_path / "ert_server_connection.json"
    connection_file.write_text("info", encoding="utf-8")
    signals_received = []
    monkeypatch.setattr(
        "ert.services.ert_server_controller.SERVICE_CONF_PATHS",
        {str(connection_file)},
    )
    monkeypatch.setattr(
        "ert.services.ert_server_controller._previous_signal_handlers",
        {99: lambda signum, frame: signals_received.append(signum)},
    )

    _delete_connection_files_then_call_previous_handler(signum=99, frame=None)

    assert not connection_file.exists()
    assert signals_received == [99]


def test_that_waiting_for_status_events_stops_polling_once_none_are_pending():
    client = MagicMock()
    client.pending_status_events.side_effect = [2, 1, 0]

    poll_until_status_events_drained(client, timeout=5, poll_interval=0)

    assert client.pending_status_events.call_count == 3


def test_that_waiting_for_status_events_logs_the_pending_count_after_timeout(
    caplog: pytest.LogCaptureFixture,
):
    client = MagicMock()
    client.pending_status_events.return_value = 2

    with caplog.at_level(logging.WARNING):
        poll_until_status_events_drained(client, timeout=0, poll_interval=0)

    assert "2 status events not passed to the status event listener" in caplog.text


@pytest.mark.script(
    """\
os.write(fd, b'{"authtoken": "token", "urls": ["https://127.0.0.1:1"], "cert": false}')
os.close(fd)
time.sleep(10)
"""
)
def test_that_shutdown_terminates_server_when_pending_status_events_are_unreachable(
    server, caplog: pytest.LogCaptureFixture
):
    server.fetch_connection_info()

    with caplog.at_level(logging.WARNING):
        assert server.shutdown() == -signal.SIGTERM

    assert "Could not wait for status events" in caplog.text


@pytest.mark.script(
    """\
os.write(fd, b'{"authtoken": "token", "urls": ["https://127.0.0.1:1"], "cert": false}')
os.close(fd)
time.sleep(10)
"""
)
def test_that_shutdown_terminates_server_when_pending_status_events_request_fails(
    server, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    server.fetch_connection_info()
    monkeypatch.setattr(server, "fetch_url", lambda: "https://127.0.0.1:1")

    def fail_request(*_: object, **__: object) -> None:
        raise RuntimeError("request failed")

    monkeypatch.setattr(
        ert_server_controller, "poll_until_status_events_drained", fail_request
    )

    with caplog.at_level(logging.WARNING):
        assert server.shutdown() == -signal.SIGTERM

    assert "RuntimeError: request failed" in caplog.text
