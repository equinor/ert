import asyncio
import io
import json
import logging
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call

import httpx
import pandas as pd
import pytest
from websockets.exceptions import (
    ConnectionClosedError,
    ConnectionClosedOK,
    InvalidMessage,
    InvalidState,
)
from websockets.frames import Close

from ert.config import ErtConfig, GenKwConfig
from ert.ensemble_evaluator import ConnectionLostEvent, EndEvent
from ert.run_models.event import RunPathCreatedEvent
from ert.services.ert_client import (
    _WEBSOCKET_CONNECT_RETRIES,
    DEFAULT_TIMEOUT,
    ErtClient,
)
from ert.services.shared_client import SharedClient


class RecordingResponse:
    def __init__(self, payload: Any) -> None:
        self._payload = payload
        self.status_code = 200
        self.text = ""
        self.url = ""

    def json(self) -> Any:
        return self._payload

    @property
    def content(self) -> bytes:
        if isinstance(self._payload, bytes):
            return self._payload
        raise AssertionError("payload is not binary")


class RecordingClient:
    """Counts requests per url so tests can tell a cache hit from a refetch."""

    def __init__(self) -> None:
        self.requests: list[str] = []

    def request(self, method: str, url: str, **kwargs: Any) -> RecordingResponse:
        self.requests.append(url)
        return RecordingResponse(self._payload_for(url))

    def count_requests(self, fragment: str) -> int:
        return len([url for url in self.requests if fragment in url])

    @staticmethod
    def _payload_for(url: str) -> Any:
        if "/parameters/" in url or "/responses/" in url or "/gradients/" in url:
            stream = io.BytesIO()
            pd.DataFrame({"0": [1.0, 2.0, 3.0]}).to_parquet(stream)
            return stream.getvalue()
        if url == "/experiments":
            return [{"id": "exp_1", "ensemble_ids": ["ens_1"]}]
        return {"userdata": {"name": "ensemble"}}


@pytest.fixture
def client() -> RecordingClient:
    return RecordingClient()


@pytest.fixture
def api(client: RecordingClient) -> ErtClient:
    return ErtClient(client)  # type: ignore


def test_that_registration_serializes_parameter_configs_in_arguments():
    @dataclass
    class Arguments:
        mode: str
        parameter_configuration: list[GenKwConfig]

    parameter = GenKwConfig(
        name="COEFF", distribution={"name": "normal", "mean": 0, "std": 1}
    )
    args = Arguments(mode="manual_update", parameter_configuration=[parameter])
    config = MagicMock(spec=ErtConfig)
    config.model_dump.return_value = {}
    transport = MagicMock(spec=SharedClient)
    transport.conn_info.auth_token = "token"

    def request(method: str, url: str, **kwargs: Any) -> httpx.Response:
        assert method == "POST"
        assert url == "/experiment_runs/register"
        encoded = httpx.Request(method, f"https://localhost{url}", json=kwargs["json"])
        assert json.loads(encoded.content)["config"] == {}
        assert json.loads(encoded.content)["args"] == {
            "mode": "manual_update",
            "parameter_configuration": [parameter.model_dump(mode="json")],
        }
        return httpx.Response(
            200, json={"config_id": "registered-config"}, request=encoded
        )

    transport.request.side_effect = request
    assert (
        ErtClient(transport).register_ert_experiment(config, args)
        == "registered-config"
    )
    config.model_dump.assert_called_once_with(mode="json")
    transport.request.assert_called_once()


@pytest.mark.parametrize(
    ("status_code", "reason"),
    [
        (403, "Permission denied for storage"),
        (409, "Experiment already running"),
        (422, "Invalid weights: 0"),
        (423, "Storage is locked"),
    ],
)
def test_that_registration_rejected_by_the_server_raises_the_reason_as_the_message(
    status_code: int, reason: str
):
    config = MagicMock(spec=ErtConfig)
    config.model_dump.return_value = {}
    transport = MagicMock(spec=SharedClient)
    transport.conn_info.auth_token = "token"
    transport.request.return_value = httpx.Response(
        status_code,
        json={"detail": reason},
        request=httpx.Request("POST", "https://localhost/experiment_runs/register"),
    )

    with pytest.raises(httpx.RequestError, match=f"^{reason}$"):
        ErtClient(transport).register_ert_experiment(config, {"mode": "es_mda"})


@pytest.mark.parametrize(
    ("method_name", "http_method", "endpoint", "payload", "expected", "timeout"),
    [
        (
            "start_experiment_ert",
            "POST",
            "start_experiment_ert",
            None,
            None,
            DEFAULT_TIMEOUT,
        ),
        ("discard_registration", "DELETE", "register", None, None, DEFAULT_TIMEOUT),
        ("runpath_exists", "POST", "runpath", {}, True, DEFAULT_TIMEOUT),
        ("runpath_delete", "DELETE", "runpath", {}, None, None),
        (
            "get_runmodel_data",
            "POST",
            "runmodel",
            {"number_of_active_realizations": 2},
            {"number_of_active_realizations": 2},
            DEFAULT_TIMEOUT,
        ),
        (
            "get_failed_realizations",
            "GET",
            "failed_realizations",
            {"failed_realizations": [False, True]},
            [False, True],
            DEFAULT_TIMEOUT,
        ),
    ],
)
def test_that_registered_ert_requests_send_config_id_as_a_query_parameter(
    method_name: str,
    http_method: str,
    endpoint: str,
    payload: dict[str, object] | None,
    expected: object,
    timeout: float | None,
):
    transport = MagicMock(spec=SharedClient)
    transport.conn_info.auth_token = "token"
    transport.request.return_value = httpx.Response(200, json=payload)
    api = ErtClient(transport)

    assert getattr(api, method_name)("registered-config") == expected

    transport.request.assert_called_once_with(
        http_method,
        f"/experiment_runs/{endpoint}",
        auth=api._auth,
        params={"config_id": "registered-config"},
        timeout=timeout,
    )


def test_that_runpath_delete_raises_permission_error_with_the_server_detail():
    transport = MagicMock(spec=SharedClient)
    transport.conn_info.auth_token = "token"
    transport.request.return_value = httpx.Response(
        403, json={"detail": "[Errno 13] Permission denied: '/runpath/iter-0'"}
    )

    with pytest.raises(PermissionError) as error:
        ErtClient(transport).runpath_delete("registered-config")

    assert str(error.value) == "[Errno 13] Permission denied: '/runpath/iter-0'"


@pytest.mark.parametrize("status_code", [404, 409, 500])
def test_that_runpath_delete_raises_request_error_on_other_server_errors(
    status_code: int,
):
    transport = MagicMock(spec=SharedClient)
    transport.conn_info.auth_token = "token"
    transport.request.return_value = httpx.Response(status_code, text="not json")

    with pytest.raises(httpx.RequestError, match="Failed to delete runpath"):
        ErtClient(transport).runpath_delete("registered-config")


def test_that_active_event_streams_reads_the_server_stream_count():
    transport = MagicMock(spec=SharedClient)
    transport.conn_info.auth_token = "token"
    transport.request.return_value = httpx.Response(200, json={"active_streams": 2})
    api = ErtClient(transport)

    assert api.active_event_streams() == 2

    transport.request.assert_called_once_with(
        "GET",
        "/experiment_runs/active_streams",
        auth=api._auth,
        timeout=DEFAULT_TIMEOUT,
    )


def test_that_pending_status_events_reads_the_server_pending_event_count():
    transport = MagicMock(spec=SharedClient)
    transport.conn_info.auth_token = "token"
    transport.request.return_value = httpx.Response(
        200, json={"pending_status_events": 3}
    )
    api = ErtClient(transport)

    assert api.pending_status_events() == 3

    transport.request.assert_called_once_with(
        "GET",
        "/experiment_runs/pending_status_events",
        auth=api._auth,
        timeout=DEFAULT_TIMEOUT,
    )


def test_that_rerun_requests_send_the_flag_and_accept_an_empty_response():
    transport = MagicMock(spec=SharedClient)
    transport.conn_info.auth_token = "token"
    transport.request.return_value = httpx.Response(200)
    api = ErtClient(transport)

    assert (
        api.start_experiment_ert("registered-config", rerun_failed_realizations=True)
        is None
    )

    transport.request.assert_called_once_with(
        "POST",
        "/experiment_runs/start_experiment_ert",
        auth=api._auth,
        params={"config_id": "registered-config", "rerun_failed_realizations": True},
        timeout=DEFAULT_TIMEOUT,
    )


def test_that_repeated_parameter_calls_issue_a_single_request(api, client):
    for _ in range(5):
        api.parameter("1", "2")

    assert client.count_requests("/parameter") == 1


def test_that_experiments_are_cached_separately_per_experiment_id(api, client):
    api.experiment_observations("1")
    api.experiment_observations("1")
    api.experiment_observations("2")

    assert client.count_requests("/experiments/1/observations") == 1
    assert client.count_requests("/experiments/2/observations") == 1


def test_that_ert_response_calls_always_reach_the_server(api, client):
    for _ in range(3):
        api.ert_response("ens_1", "FOPR")

    assert client.count_requests("/responses/") == 3


def test_that_ert_response_observations_always_reach_the_server(api, client):
    for _ in range(3):
        api.response_observations("ens_1", "FOPR")

    assert client.count_requests("/ensembles/ens_1/response") == 3


def test_that_least_recently_used_entries_are_evicted_beyond_cache_size(client):
    api = ErtClient(client, cache_size=2)

    api.experiment_observations("ex_1")  # (1, )
    api.experiment_observations("ex_2")  # (2, 1)
    api.experiment_observations("ex_1")  # (1, 2)
    api.experiment_observations("ex_3")  # (3, 1)
    api.experiment_observations("ex_1")  # (1, 3)
    api.experiment_observations("ex_2")  # (1, 2)

    assert (
        client.count_requests("/experiments/ex_1/observations") == 1
    )  # Always in cache after first request
    assert (
        client.count_requests("/experiments/ex_2/observations") == 2
    )  # Evicted before second request.


def test_that_mutating_a_returned_parameter_frame_leaves_the_cache_intact(api, client):
    frame = api.parameter("ens_1", "gen_kw")

    # Assert that request was cached
    assert ("_parameter", ("ens_1", "gen_kw"), ()) in api._cache

    # Mutate the returned frame
    frame[0, 0] = -50.0

    # Assert that the cached value is not mutated.
    assert api.parameter("ens_1", "gen_kw")["0"].to_list() == [1.0, 2.0, 3.0]


@pytest.fixture
def event_client(monkeypatch):
    transport = MagicMock(spec=SharedClient)
    transport.conn_info.base_url = "https://localhost:1234"
    transport.conn_info.auth_token = "token"
    transport.conn_info.cert = False
    connect = AsyncMock()
    connection = connect.return_value
    monkeypatch.setattr("ert.services.ert_client.connect", connect)
    monkeypatch.setattr("ert.services.ert_client.asyncio.sleep", AsyncMock())
    return ErtClient(transport), connection, connect


def _invalid_message_from_eof() -> InvalidMessage:
    """Build the exact exception websockets raises when a TCP connection is
    reset before any handshake bytes are received, i.e. InvalidMessage caused
    by an EOFError. This is a failure observed in production and is
    to be treated as transient.
    """
    try:
        raise EOFError("stream ends after 0 bytes, before end of line")
    except EOFError as e:
        exc = InvalidMessage("did not receive a valid HTTP response")
        exc.__cause__ = e
    return exc


def test_that_closing_event_iterator_releases_connection(event_client):
    api, connection, _ = event_client
    event = EndEvent(failed=False, msg="completed")
    connection.recv.return_value = event.model_dump_json()
    events = api.iter_events("experiment")

    assert next(events) == event
    connection.close.assert_not_called()
    events.close()
    connection.close.assert_awaited_once()


def test_that_failure_to_close_websocket_does_not_mask_generator_exit(event_client):
    api, connection, _ = event_client
    event = EndEvent(failed=False, msg="completed")
    connection.recv.return_value = event.model_dump_json()
    connection.close.side_effect = InvalidState("connection is closing")
    events = api.iter_events("experiment")

    assert next(events) == event
    events.close()


def test_that_receive_timeout_does_not_end_the_event_stream(event_client):
    api, connection, connect = event_client
    event = EndEvent(failed=False, msg="completed")
    connection.recv.side_effect = [
        TimeoutError,
        event.model_dump_json(),
        ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True),
    ]

    assert list(api.iter_events("experiment")) == [event]
    connect.assert_awaited_once()
    assert connection.recv.await_count == 3
    connection.close.assert_awaited_once()


def test_that_event_stream_connects_without_a_message_size_limit(event_client):
    api, connection, connect = event_client
    connection.recv.side_effect = ConnectionClosedOK(
        Close(1000, ""), Close(1000, ""), True
    )

    assert list(api.iter_events("experiment")) == []
    assert connect.await_args.kwargs["max_size"] is None


def test_that_interrupting_event_iteration_closes_connection_and_event_loop(
    event_client,
):
    api, connection, _ = event_client
    event = EndEvent(failed=False, msg="completed")
    loops = []

    async def receive():
        loops.append(asyncio.get_running_loop())
        return event.model_dump_json()

    connection.recv.side_effect = receive
    events = api.iter_events("experiment")
    assert next(events) == event

    with pytest.raises(KeyboardInterrupt):
        events.throw(KeyboardInterrupt)

    connection.close.assert_awaited_once()
    assert loops[0].is_closed()


def test_that_monitor_thread_delivers_events_and_closes_connection(event_client):
    api, connection, _ = event_client
    event = EndEvent(failed=False, msg="completed")
    connection.recv.side_effect = [
        event.model_dump_json(),
        ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True),
    ]
    event_queue, monitor = api.setup_event_queue_from_ws_endpoint("experiment")

    monitor.start()
    monitor.join(timeout=5)

    assert not monitor.is_alive()
    assert event_queue.get_nowait() == event
    assert event_queue.empty()
    connection.close.assert_awaited_once()


def test_that_monitor_thread_reports_connection_loss_when_stream_ends_without_end_event(
    event_client,
):
    api, connection, _ = event_client
    connection.recv.side_effect = ConnectionClosedError(
        Close(1006, ""), Close(1006, ""), True
    )
    event_queue, monitor = api.setup_event_queue_from_ws_endpoint("experiment")

    monitor.start()
    monitor.join(timeout=5)

    assert isinstance(event_queue.get_nowait(), ConnectionLostEvent)
    assert event_queue.empty()


def test_that_monitor_thread_reports_connection_loss_when_connecting_fails(
    event_client,
):
    api, _, connect = event_client
    connect.side_effect = InvalidMessage("malformed handshake response")
    event_queue, monitor = api.setup_event_queue_from_ws_endpoint("experiment")

    monitor.start()
    monitor.join(timeout=5)

    assert isinstance(event_queue.get_nowait(), ConnectionLostEvent)
    assert event_queue.empty()


def test_that_transient_handshake_failure_is_retried_instead_of_ending_the_stream(
    event_client,
):
    api, connection, connect = event_client
    event = EndEvent(failed=False, msg="completed")
    connection.recv.side_effect = [
        event.model_dump_json(),
        ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True),
    ]
    connect.side_effect = [_invalid_message_from_eof(), connection]

    assert list(api.iter_events("experiment")) == [event]
    assert connect.await_count == 2


def test_that_fatal_handshake_failure_is_not_retried(event_client):
    api, _, connect = event_client
    connect.side_effect = InvalidMessage("malformed handshake response")

    assert list(api.iter_events("experiment")) == []
    assert connect.await_count == 1


def test_that_repeated_transient_handshake_failures_eventually_give_up(event_client):
    api, _, connect = event_client
    connect.side_effect = _invalid_message_from_eof()

    assert list(api.iter_events("experiment")) == []
    assert connect.await_count == _WEBSOCKET_CONNECT_RETRIES


def test_that_abnormal_event_stream_closure_logs_experiment_and_close_reason(
    event_client, caplog
):
    caplog.set_level(logging.INFO, logger="ert.services.ert_client")
    api, connection, _ = event_client
    connection.recv.side_effect = ConnectionClosedError(
        Close(1008, "unknown experiment"), Close(1008, "unknown experiment"), True
    )

    assert list(api.iter_events("experiment")) == []

    assert "WebSocket event stream for experiment experiment" in caplog.text
    assert "closed abnormally" in caplog.text
    assert "1008" in caplog.text
    assert "unknown experiment" in caplog.text
    assert "Connected to WebSocket event stream" in caplog.text
    assert "ended after 0 events" in caplog.text
    connection.close.assert_awaited_once()


def test_that_event_stream_logs_first_event_and_total_on_close(event_client, caplog):
    caplog.set_level(logging.INFO, logger="ert.services.ert_client")
    api, connection, _ = event_client
    event = EndEvent(failed=False, msg="completed")
    connection.recv.return_value = event.model_dump_json()
    events = api.iter_events("experiment")

    assert next(events) == event
    events.close()

    assert "Received first WebSocket event for experiment experiment: EndEvent" in (
        caplog.text
    )
    assert "ended after 1 events" in caplog.text


def _connection_receiving(*messages):
    connection = AsyncMock()
    connection.recv.side_effect = list(messages)
    return connection


def _abnormal_closure_without_close_frame() -> ConnectionClosedError:
    """What websockets raises when a TLS connection is reset or closed
    mid-stream without a close frame: no close frame received or sent (1006).
    """
    return ConnectionClosedError(None, None, None)


def test_that_mid_stream_connection_reset_reconnects_and_skips_replayed_events(
    event_client, caplog
):
    caplog.set_level(logging.INFO, logger="ert.services.ert_client")
    api, _, connect = event_client
    first, second = RunPathCreatedEvent(iens=0), RunPathCreatedEvent(iens=1)
    end = EndEvent(failed=False, msg="completed")
    dropped = _connection_receiving(
        first.model_dump_json(), _abnormal_closure_without_close_frame()
    )
    # The server replays the whole event history to every new subscriber.
    resumed = _connection_receiving(
        first.model_dump_json(),
        second.model_dump_json(),
        end.model_dump_json(),
        ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True),
    )
    connect.side_effect = [dropped, resumed]

    assert list(api.iter_events("experiment")) == [first, second, end]
    assert connect.await_count == 2
    dropped.close.assert_awaited_once()
    resumed.close.assert_awaited_once()
    assert "reconnecting" in caplog.text
    assert "ended after 3 events" in caplog.text


def test_that_monitor_thread_survives_a_mid_stream_connection_reset(event_client):
    api, _, connect = event_client
    first = RunPathCreatedEvent(iens=0)
    end = EndEvent(failed=False, msg="completed")
    connect.side_effect = [
        _connection_receiving(
            first.model_dump_json(), _abnormal_closure_without_close_frame()
        ),
        _connection_receiving(
            first.model_dump_json(),
            end.model_dump_json(),
            ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True),
        ),
    ]
    event_queue, monitor = api.setup_event_queue_from_ws_endpoint("experiment")

    monitor.start()
    monitor.join(timeout=5)

    assert event_queue.get_nowait() == first
    assert event_queue.get_nowait() == end
    assert event_queue.empty()


def test_that_events_after_a_diverging_replay_are_yielded_as_new(event_client):
    api, _, connect = event_client
    first, second, third = (RunPathCreatedEvent(iens=i) for i in range(3))
    connect.side_effect = [
        _connection_receiving(
            first.model_dump_json(),
            second.model_dump_json(),
            _abnormal_closure_without_close_frame(),
        ),
        _connection_receiving(
            first.model_dump_json(),
            third.model_dump_json(),
            ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True),
        ),
    ]

    assert list(api.iter_events("experiment")) == [first, second, third]


def test_that_repeated_mid_stream_resets_eventually_give_up(event_client):
    api, connection, connect = event_client
    connection.recv.side_effect = _abnormal_closure_without_close_frame()
    event_queue, monitor = api.setup_event_queue_from_ws_endpoint("experiment")

    monitor.start()
    monitor.join(timeout=5)

    assert connect.await_count == _WEBSOCKET_CONNECT_RETRIES + 1
    assert isinstance(event_queue.get_nowait(), ConnectionLostEvent)
    assert event_queue.empty()


def test_that_stream_making_progress_keeps_reconnecting(event_client):
    api, _, connect = event_client
    events = [
        RunPathCreatedEvent(iens=i) for i in range(_WEBSOCKET_CONNECT_RETRIES + 2)
    ]
    # Every connection replays the history, delivers one new event and drops,
    # more often in total than the reconnect limit, until the last one closes.
    connect.side_effect = [
        _connection_receiving(
            *(event.model_dump_json() for event in events[: i + 1]),
            _abnormal_closure_without_close_frame()
            if i < len(events) - 1
            else ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True),
        )
        for i in range(len(events))
    ]

    assert list(api.iter_events("experiment")) == events
    assert connect.await_count == len(events)


@pytest.mark.parametrize("code", [1006, 1012, 1013, 1014])
def test_that_transient_close_codes_from_the_server_are_retried(event_client, code):
    api, _, connect = event_client
    event = RunPathCreatedEvent(iens=0)
    connect.side_effect = [
        _connection_receiving(
            event.model_dump_json(),
            ConnectionClosedError(Close(code, ""), Close(code, ""), True),
        ),
        _connection_receiving(
            event.model_dump_json(),
            ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True),
        ),
    ]

    assert list(api.iter_events("experiment")) == [event]
    assert connect.await_count == 2


@pytest.mark.parametrize("code", [1002, 1008, 1011])
def test_that_explicit_server_closures_are_not_retried(event_client, code):
    api, connection, connect = event_client
    connection.recv.side_effect = ConnectionClosedError(
        Close(code, "reason"), Close(code, "reason"), True
    )

    assert list(api.iter_events("experiment")) == []
    assert connect.await_count == 1


def test_that_policy_violation_closure_is_not_retried(event_client):
    api, connection, connect = event_client
    connection.recv.side_effect = ConnectionClosedError(
        Close(1008, "unknown experiment"), Close(1008, "unknown experiment"), True
    )

    assert list(api.iter_events("experiment")) == []
    assert connect.await_count == 1


def test_that_connection_reset_after_end_event_is_not_retried(event_client):
    api, connection, connect = event_client
    end = EndEvent(failed=False, msg="completed")
    connection.recv.side_effect = [
        end.model_dump_json(),
        _abnormal_closure_without_close_frame(),
    ]

    assert list(api.iter_events("experiment")) == [end]
    assert connect.await_count == 1


@pytest.mark.parametrize("status_code", [200, 401, 503])
@pytest.mark.parametrize("timeout", [None, 1.0])
def test_that_server_probe_checks_authenticated_endpoint_with_requested_timeout(
    event_client, status_code, timeout
):
    api, _, _ = event_client
    api.client.request.return_value.status_code = status_code

    assert api.server_is_running(timeout=timeout) is (status_code == 200)

    api.client.request.assert_called_once_with(
        "GET",
        "/experiment_runs/",
        auth=("username", "token"),
        timeout=120 if timeout is None else timeout,
    )


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_that_server_probe_returns_false_on_transport_error(event_client, error_type):
    api, _, _ = event_client
    api.client.request.side_effect = error_type("unavailable")

    assert not api.server_is_running(timeout=1)


@pytest.fixture
def stop_client(event_client, monkeypatch):
    sleeps = MagicMock()
    monkeypatch.setattr("ert.services.ert_client.time.sleep", sleeps)
    api, _, _ = event_client
    return api, sleeps


def _respond_with(api, *status_codes):
    api.client.request.side_effect = [
        MagicMock(status_code=status_code) for status_code in status_codes
    ]


@pytest.mark.parametrize("status_code", [404, 500, 505])
def test_that_stop_server_returns_false_when_every_attempt_has_non_ok_status(
    stop_client, status_code
):
    api, _ = stop_client
    _respond_with(api, *[status_code] * 5)

    assert api.stop_server() is False

    assert api.client.request.call_count == 5


def test_that_stop_server_backs_off_with_increasing_delays_between_attempts(
    stop_client,
):
    api, sleeps = stop_client
    _respond_with(api, *[503] * 5)

    api.stop_server()

    assert sleeps.call_args_list == [call(n) for n in range(1, 6)]


def test_that_stop_server_returns_true_when_a_retry_gets_an_ok_response(stop_client):
    api, _ = stop_client
    _respond_with(api, 503, 404, 200)

    assert api.stop_server() is True

    assert api.client.request.call_count == 3


def test_that_stop_server_limits_attempts_to_the_requested_retries(stop_client):
    api, _ = stop_client
    _respond_with(api, 503, 503)

    assert api.stop_server(retries=2) is False

    assert api.client.request.call_count == 2


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_that_stop_server_propagates_transport_errors_when_server_is_unreachable(
    stop_client, error_type
):
    api, _ = stop_client
    api.client.request.side_effect = error_type("unavailable")

    with pytest.raises(error_type):
        api.stop_server()

    assert api.client.request.call_count == 1
