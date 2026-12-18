from __future__ import annotations

import asyncio
import io
import json
import logging
import queue
import ssl
import threading
import time
import traceback
from base64 import b64encode
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from functools import wraps
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Concatenate, cast
from urllib.parse import quote

import httpx
import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import ValidationError
from pydantic_core import to_jsonable_python
from websockets.asyncio.client import (
    ClientConnection,
    backoff,
    connect,
    process_exception,
)
from websockets.exceptions import (
    ConnectionClosedError,
    ConnectionClosedOK,
    WebSocketException,
)

from _ert.threading import ErtThread
from ert.config.ert_config import ErtConfig
from ert.ensemble_evaluator import ConnectionLostEvent, EndEvent
from ert.server.common import ErtRunnerEndpoints, EverEndpoints
from ert.shared.constants import LOCALHOST_IP

from .shared_client import Client, ErtClientConnectionInfo, Methods, SharedClient

if TYPE_CHECKING:
    from ert.run_models.event import StatusEvents

    from .ert_server_controller import ErtServerConnectionInfo

DEFAULT_TIMEOUT = 120
DEFAULT_CACHE_SIZE = 256

# Specifies how many times to try a http request within the specified timeout.
_HTTP_REQUEST_RETRY = 10

_WEBSOCKET_CONNECT_RETRIES = 5

_PARQUET = {"accept": "application/x-parquet"}
_EXPERIMENT_RUNS = "/experiment_runs"

logger = logging.getLogger(__name__)


def _escape(value: str) -> str:
    """Keys may contain slashes, and the server decodes the path segment once."""
    return quote(quote(value, safe=""))


# Close codes that mean the connection broke rather than that the server ended
# the stream on purpose: abnormal closure (no close frame, e.g. a TLS or TCP
# reset or a keepalive timeout), service restart, try again later and bad
# gateway. A closure without any close frame is treated the same way.
_TRANSIENT_WEBSOCKET_CLOSE_CODES = frozenset({1006, 1012, 1013, 1014})


def _is_transient_closure(error: ConnectionClosedError) -> bool:
    if error.rcvd is None:
        return True
    return error.rcvd.code in _TRANSIENT_WEBSOCKET_CLOSE_CODES


@dataclass
class _EventStreamState:
    """Progress of an event stream that survives reconnects."""

    # The server replays the whole event history to every new connection, so
    # fingerprints of the messages received so far are kept in order to
    # recognise and skip that replay after reconnecting.
    received: list[int] = field(default_factory=list)
    event_count: int = 0
    end_event_received: bool = False
    reconnects: int = 0
    delays: Generator[float] = field(default_factory=backoff)


def _should_reconnect(error: ConnectionClosedError, state: _EventStreamState) -> bool:
    return (
        not state.end_event_received
        and _is_transient_closure(error)
        and state.reconnects < _WEBSOCKET_CONNECT_RETRIES
    )


async def _recv_or_none(
    websocket: ClientConnection, recv_timeout: float
) -> str | bytes | None:
    try:
        async with asyncio.timeout(recv_timeout):
            return await websocket.recv()
    except TimeoutError:
        return None


def _skip_replayed(
    message: str | bytes,
    state: _EventStreamState,
    replayed: int,
    experiment_id: str,
) -> tuple[bool, int]:
    """Return whether the message repeats history and the updated replay count."""
    fingerprint = hash(message)
    if replayed < len(state.received):
        if state.received[replayed] == fingerprint:
            return True, replayed + 1
        # The server clears its event history when failed realizations are
        # rerun.
        logger.warning(
            "WebSocket event stream for experiment %s diverged "
            "from the events received before reconnecting, "
            "treating the remaining events as new",
            experiment_id,
        )
        del state.received[replayed:]
    state.received.append(fingerprint)
    return False, len(state.received)


async def _receive_events(
    websocket: ClientConnection,
    experiment_id: str,
    recv_timeout: float,
    state: _EventStreamState,
) -> AsyncGenerator[StatusEvents, None]:
    """Yield the new events of one connection, updating the shared state."""
    from ert.run_models.event import (  # ruff: ignore[import-outside-top-level]
        status_event_from_json,
    )

    replayed = 0
    while True:
        message = await _recv_or_none(websocket, recv_timeout)
        if not message:
            continue
        skip, replayed = _skip_replayed(message, state, replayed, experiment_id)
        if skip:
            continue
        if state.reconnects:
            state.reconnects = 0
            state.delays = backoff()
        try:
            event = status_event_from_json(message)
        except ValidationError as e:
            logger.error("Error when processing event %s", exc_info=e)
            continue
        state.event_count += 1
        if state.event_count == 1:
            logger.info(
                "Received first WebSocket event for experiment %s: %s",
                experiment_id,
                type(event).__name__,
            )
        state.end_event_received |= isinstance(event, EndEvent)
        yield event


def _uncached_copy[T](value: T) -> T:
    if isinstance(value, pd.DataFrame):
        return cast("T", value.copy())
    return deepcopy(value)


def _cached[**P, T](
    method: Callable[Concatenate[ErtClient, P], T],
) -> Callable[Concatenate[ErtClient, P], T]:
    """Memoize a method whose result cannot change while the server is up.

    Only apply this to endpoints serving data that is immutable once written.
    Responses grow while an experiment runs, so they must not be cached.
    """

    @wraps(method)
    def wrapper(self: ErtClient, /, *args: P.args, **kwargs: P.kwargs) -> T:
        key = (method.__name__, args, tuple(sorted(kwargs.items())))
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return _uncached_copy(self._cache[key])

        # Fetch outside the lock so that concurrent requests are not serialized.
        value = method(self, *args, **kwargs)

        with self._cache_lock:
            self._cache[key] = value
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return _uncached_copy(value)

    return wrapper


def _filter_params(filter_on: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if filter_on is None else {"filter_on": json.dumps(filter_on)}


def _check_response(response: httpx.Response) -> httpx.Response:
    if response.status_code == httpx.codes.UNAUTHORIZED:
        raise httpx.RequestError(message=f"{response.text}")
    if response.status_code != httpx.codes.OK:
        raise httpx.RequestError(
            f"Response status {response.status_code}: {response.text} "
            f"from url: {response.url}."
        )
    return response


def _response_to_parquet(response: httpx.Response) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(response.content))


class ErtClient:
    """Endpoint-level client for the ERT storage server."""

    def __init__(
        self,
        client: SharedClient,
        timeout: int = DEFAULT_TIMEOUT,
        cache_size: int = DEFAULT_CACHE_SIZE,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._cache_size = cache_size
        self._cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._cache_lock = threading.Lock()

    @classmethod
    def get_client(
        cls,
        project: PathLike[str],
        connect_timeout: int | None = None,
        request_timeout: int = DEFAULT_TIMEOUT,
    ) -> ErtClient:
        """Initialize and connect a client to `project`

        Args:
            project (PathLike[str]): Path to the project directory.
            connect_timeout (int | None, optional): Timeout for establishing connection.
            request_timeout (int, optional): Timeout for requests.

        Returns:
            ErtClient: An instance of the ErtClient connected to the specified project.
        """
        return cls(
            SharedClient.get_client(project, connect_timeout), timeout=request_timeout
        )

    @classmethod
    def get_localhost_client(
        cls,
        project: Path,
        connection_info: ErtServerConnectionInfo,
        request_timeout: int = DEFAULT_TIMEOUT,
    ) -> ErtClient:
        """Connect to a server on the local host, bypassing hostname lookup."""
        return cls(
            SharedClient(
                project,
                Client(
                    ErtClientConnectionInfo(
                        base_url=f"https://{LOCALHOST_IP}:{connection_info['port']}",
                        auth_token=connection_info["authtoken"],
                        cert=connection_info["cert"],
                    )
                ),
            ),
            timeout=request_timeout,
        )

    @property
    def client(self) -> SharedClient:
        return self._client

    @property
    def conn_info(self) -> ErtClientConnectionInfo:
        return self._client.conn_info

    # <-------------- General ------------------->

    def server_is_running(self, *, timeout: float | None = None) -> bool:
        try:
            response = self._request(
                "GET",
                f"{_EXPERIMENT_RUNS}/",
                auth=self._auth,
                timeout=timeout or self._timeout,
            )
        except Exception:
            return False
        return response.status_code == httpx.codes.OK

    def wait_for_server(self, timeout: float) -> None:
        """
        Polls server availability until timeout (measured in seconds).

        Raises an exception if no response within the timeout.
        """
        wait_start_time: float = time.monotonic()
        while time.monotonic() - wait_start_time <= timeout:
            if self.server_is_running(timeout=1):
                return
            until_timeout = max(0, timeout - (time.monotonic() - wait_start_time))
            time.sleep(min(1, until_timeout))
        raise RuntimeError(
            "Failed to get reply from server "
            f"within {time.monotonic() - wait_start_time:g} seconds"
        )

    def wait_for_server_to_stop(
        self, timeout: float, attempts: int = _HTTP_REQUEST_RETRY
    ) -> None:
        """
        Checks server has stopped `attempts` times. Waits
        progressively longer between each check.

        Raise an exception when the timeout is reached.
        """
        if self.server_is_running(timeout=1):
            sleep_time_increment = float(timeout) / (2**attempts - 1)
            for retry_count in range(attempts):
                sleep_time = sleep_time_increment * (2**retry_count)
                time.sleep(sleep_time)
                if not self.server_is_running(timeout=1):
                    return

        if self.server_is_running(timeout=1):
            raise Exception("Failed to stop server within configured timeout.")

    # <-------------- Storage -------------->

    def healthcheck(self) -> str:
        return str(self._get("/healthcheck").json())

    def version(self) -> str:
        return str(self._get("/version").json())

    def experiments(self) -> list[dict[str, Any]]:
        return self._get("/experiments").json()

    def ensemble(self, ensemble_id: str) -> dict[str, Any]:
        return dict(self._get(f"/ensembles/{ensemble_id}").json())

    def ensemble_blobs(self, ensemble_id: str) -> list[dict[str, Any]]:
        return list(self._get(f"/ensembles/{ensemble_id}/blobs").json())

    def parameter(self, ensemble_id: str, parameter_key: str) -> pd.DataFrame:
        return self._parameter(ensemble_id, parameter_key)

    @_cached
    def _parameter(self, ensemble_id: str, parameter_key: str) -> pd.DataFrame:
        return _response_to_parquet(
            self._get(
                f"/ensembles/{ensemble_id}/parameters/{_escape(parameter_key)}",
                headers=_PARQUET,
            )
        )

    def parameter_std_dev(
        self, ensemble_id: str, parameter_key: str, z: int
    ) -> npt.NDArray[np.float32]:
        response = self._request(
            "GET",
            f"/ensembles/{ensemble_id}/parameters/{_escape(parameter_key)}/std_dev",
            params={"z": z},
        )
        if response.status_code != httpx.codes.OK:
            return np.array([])
        return np.load(io.BytesIO(response.content))

    def parameter_mean(
        self, ensemble_id: str, parameter_key: str, z: int
    ) -> npt.NDArray[np.float32]:
        response = self._request(
            "GET",
            f"/ensembles/{ensemble_id}/parameters/{_escape(parameter_key)}/mean",
            params={"z": z},
        )
        if response.status_code != httpx.codes.OK:
            return np.array([])
        return np.load(io.BytesIO(response.content))

    def ert_response(
        self,
        ensemble_id: str,
        response_key: str,
        filter_on: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        return _response_to_parquet(
            self._get(
                f"/ensembles/{ensemble_id}/responses/{_escape(response_key)}",
                headers=_PARQUET,
                params=_filter_params(filter_on),
            )
        )

    def gradient(self, ensemble_id: str, response_key: str) -> pd.DataFrame:
        return self._gradient(ensemble_id, response_key)

    @_cached
    def _gradient(self, ensemble_id: str, response_key: str) -> pd.DataFrame:
        return _response_to_parquet(
            self._request(
                "GET",
                f"/ensembles/{ensemble_id}/gradients/{_escape(response_key)}",
                headers=_PARQUET,
            )
        )

    def waterfall_data(
        self, ensemble_id: str, parameter_key: str, nobservations: int = 10
    ) -> pd.DataFrame:
        return _response_to_parquet(
            self._request(
                "GET",
                f"/ensembles/{ensemble_id}/waterfall/{_escape(parameter_key)}",
                headers=_PARQUET,
                params={"nobservations": nobservations},
            )
        )

    @_cached
    def experiment_observations(self, experiment_id: str) -> list[dict[str, Any]]:
        return list(self._get(f"/experiments/{experiment_id}/observations").json())

    def response_observations(
        self,
        ensemble_id: str,
        response_key: str,
        filter_on: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return list(
            self._get(
                f"/ensembles/{ensemble_id}/responses/"
                f"{_escape(response_key)}/observations",
                params=_filter_params(filter_on),
            ).json()
        )

    # <------------- Experiment Server ------------->

    def experiment_ids(self) -> list[str]:
        response = self._experiment_runs_get(EverEndpoints.EXPERIMENTS)
        return list(response.json()["experiment_ids"])

    def active_event_streams(self) -> int:
        response = self._experiment_runs_get(EverEndpoints.ACTIVE_STREAMS)
        return int(response.json()["active_streams"])

    def pending_status_events(self) -> int:
        response = self._experiment_runs_get(EverEndpoints.PENDING_STATUS_EVENTS)
        return int(response.json()["pending_status_events"])

    def experiment_status(self, experiment_id: str) -> dict[str, Any]:
        return dict(
            self._experiment_runs_get(f"{EverEndpoints.STATUS}/{experiment_id}").json()
        )

    def experiment_config(self, experiment_id: str) -> dict[str, str]:
        return self._experiment_runs_get(
            f"{EverEndpoints.CONFIG_PATH}/{experiment_id}"
        ).json()

    def start_experiment(self, config: dict[str, Any]) -> str:
        """Starts an Everest experiment, returns the experiment ID."""
        response = self._request(
            "POST",
            f"{_EXPERIMENT_RUNS}/{EverEndpoints.START_EXPERIMENT}",
            auth=self._auth,
            json=config,
        )
        return str(_check_response(response).json()["experiment_id"])

    def register_ert_experiment(self, config: ErtConfig, args: Any) -> str:
        """Registers an ERT configuration, returns its config ID.

        A registration rejected by the server raises httpx.RequestError with
        the server's reason as the message.
        """
        response = self._request(
            "POST",
            f"{_EXPERIMENT_RUNS}/{ErtRunnerEndpoints.REGISTER}",
            auth=self._auth,
            json={
                "config": config.model_dump(mode="json"),
                "args": to_jsonable_python(args),
            },
        )
        if response.status_code in {
            httpx.codes.FORBIDDEN,
            httpx.codes.CONFLICT,
            httpx.codes.UNPROCESSABLE_ENTITY,
            httpx.codes.LOCKED,
        } and isinstance(reason := response.json().get("detail"), str):
            raise httpx.RequestError(reason)
        return str(_check_response(response).json()["config_id"])

    def discard_registration(self, config_id: str) -> None:
        _check_response(
            self._request(
                "DELETE",
                f"{_EXPERIMENT_RUNS}/{ErtRunnerEndpoints.REGISTER}",
                auth=self._auth,
                params={"config_id": config_id},
            )
        )

    def start_experiment_ert(
        self, config_id: str, *, rerun_failed_realizations: bool = False
    ) -> None:
        """Starts a registered ERT experiment."""
        params: dict[str, str | bool] = {"config_id": config_id}
        if rerun_failed_realizations:
            params["rerun_failed_realizations"] = True
        response = self._request(
            "POST",
            f"{_EXPERIMENT_RUNS}/{ErtRunnerEndpoints.START_EXPERIMENT_ERT}",
            auth=self._auth,
            params=params,
        )
        _check_response(response)

    def stop_server(self, retries: int = 5) -> bool:
        """Stops the experiment server, returns True if successful."""
        status_code, sleep = 400, retries
        while status_code != httpx.codes.OK and retries > 0:
            status_code = self._request(
                "POST",
                f"{_EXPERIMENT_RUNS}/{EverEndpoints.STOP}",
                auth=self._auth,
            ).status_code
            retries -= 1
            time.sleep(sleep - retries)
        return status_code == httpx.codes.OK

    def runpath_exists(self, config_id: str) -> bool:
        """
        Checks if the runpath for the given ERT experiment exists.
        Returns True if it does.
        """
        response = self._request(
            "POST",
            f"{_EXPERIMENT_RUNS}/{ErtRunnerEndpoints.RUNPATH}",
            auth=self._auth,
            params={"config_id": config_id},
        )
        if response.status_code == httpx.codes.NOT_FOUND:
            return False
        _check_response(response)
        return True

    def runpath_delete(self, config_id: str) -> None:
        """
        Deletes the runpath for the given ERT experiment.
        Raises an exception on failure.
        Timeout is set to None (no timeout)
        as the operation may take a significant amount of time.
        """
        response = self._request(
            "DELETE",
            f"{_EXPERIMENT_RUNS}/{ErtRunnerEndpoints.RUNPATH}",
            auth=self._auth,
            params={"config_id": config_id},
            timeout=None,
        )
        if response.is_success:
            return
        if response.status_code == httpx.codes.FORBIDDEN:
            raise PermissionError(response.json()["detail"])
        raise httpx.RequestError("Failed to delete runpath")

    def get_runmodel_data(self, config_id: str) -> dict[str, Any]:
        """Retrieves the runmodel data for the given ERT experiment."""
        response = self._request(
            "POST",
            f"{_EXPERIMENT_RUNS}/{ErtRunnerEndpoints.RUNMODEL}",
            auth=self._auth,
            params={"config_id": config_id},
        )
        return _check_response(response).json()

    def get_failed_realizations(self, config_id: str) -> list[bool]:
        response = self._request(
            "GET",
            f"{_EXPERIMENT_RUNS}/{ErtRunnerEndpoints.FAILED_REALIZATIONS}",
            auth=self._auth,
            params={"config_id": config_id},
        )
        return _check_response(response).json()["failed_realizations"]

    # <-------------- WebSocket -------------->

    def iter_events(
        self,
        experiment_id: str,
        open_timeout: float = 30.0,
        websocket_recv_timeout: float = 1.0,
    ) -> Generator[StatusEvents, None, None]:
        """Yield events synchronously until the event stream ends.

        Each iterator owns a separate connection and blocks only its consuming
        thread. A connection that breaks mid-stream is reopened a limited number
        of times, and the events the server replays on the new connection are
        not yielded again. Close the iterator when stopping consumption early.
        """
        with asyncio.Runner() as runner:
            events = self.iter_events_async(
                experiment_id,
                open_timeout,
                websocket_recv_timeout,
            )

            async def next_event() -> StatusEvents:
                return await anext(events)

            async def close_events() -> None:
                await events.aclose()

            try:
                while True:
                    try:
                        event = runner.run(next_event())
                    except StopAsyncIteration:
                        break
                    yield event
            finally:
                runner.run(close_events())

    async def iter_events_async(
        self,
        experiment_id: str,
        open_timeout: float = 30.0,
        websocket_recv_timeout: float = 1.0,
    ) -> AsyncGenerator[StatusEvents, None]:
        url = (
            self.conn_info.base_url.replace("https://", "wss://")
            + f"{_EXPERIMENT_RUNS}/{EverEndpoints.EVENTS}/{experiment_id}"
        )
        username, password = self._auth
        credentials = b64encode(f"{username}:{password}".encode()).decode()

        logger.info("Connecting to WebSocket event stream at %s", url)
        state = _EventStreamState()
        try:
            while True:
                if state.reconnects:
                    await asyncio.sleep(next(state.delays))
                websocket = await self._connect_with_retry(
                    url, open_timeout, credentials
                )
                if websocket is None:
                    return
                try:
                    logger.info("Connected to WebSocket event stream at %s", url)
                    async for event in _receive_events(
                        websocket, experiment_id, websocket_recv_timeout, state
                    ):
                        yield event
                except ConnectionClosedOK:
                    logger.debug("Connection closed by server")
                    return
                except ConnectionClosedError as error:
                    if not _should_reconnect(error, state):
                        logger.error(
                            "WebSocket event stream for experiment %s at %s "
                            "closed abnormally: %s",
                            experiment_id,
                            url,
                            error,
                        )
                        return
                    state.reconnects += 1
                    logger.warning(
                        "WebSocket event stream for experiment %s at %s closed "
                        "abnormally: %s; reconnecting (attempt %s/%s) and skipping "
                        "the %s messages already received",
                        experiment_id,
                        url,
                        error,
                        state.reconnects,
                        _WEBSOCKET_CONNECT_RETRIES,
                        len(state.received),
                    )
                except Exception:
                    logger.error(traceback.format_exc())
                    return
                finally:
                    with suppress(WebSocketException, OSError):
                        await websocket.close()
        finally:
            logger.info(
                "WebSocket event stream for experiment %s ended after %s events",
                experiment_id,
                state.event_count,
            )

    def setup_event_queue_from_ws_endpoint(
        self,
        experiment_id: str,
        open_timeout: float = 30,
        websocket_recv_timeout: float = 1.0,
        *,
        event_queue: queue.SimpleQueue[StatusEvents] | None = None,
    ) -> tuple[queue.SimpleQueue[StatusEvents], ErtThread]:
        """Return a queue of experiment events and the thread that fills it.

        The caller owns the thread and must start it.
        """
        if event_queue is None:
            event_queue = queue.SimpleQueue()

        def passthrough_ws_events() -> None:
            end_event_received = False
            for event in self.iter_events(
                experiment_id,
                open_timeout=open_timeout,
                websocket_recv_timeout=websocket_recv_timeout,
            ):
                end_event_received = isinstance(event, EndEvent)
                event_queue.put(event)
            if not end_event_received:
                event_queue.put(
                    ConnectionLostEvent(
                        failed=True,
                        msg="Lost connection to the ERT server before the "
                        "experiment finished.",
                    )
                )

        monitor_thread = ErtThread(
            name="ert_storage_api_event_monitor",
            target=passthrough_ws_events,
            daemon=True,
        )

        return event_queue, monitor_thread

    async def _connect_with_retry(
        self, url: str, open_timeout: float, credentials: str
    ) -> ClientConnection | None:
        """Open a WebSocket connection, retrying transient handshake failures.

        Uses websockets' own classification of which errors are worth
        retrying (network hiccups, an EOF during the handshake, 5xx from a
        proxy) so that a connection reset right as the everserver comes up
        does not permanently end monitoring for the rest of the run.
        """
        delays: Generator[float] = backoff()
        for attempt in range(1, _WEBSOCKET_CONNECT_RETRIES + 1):
            try:
                return await connect(
                    url,
                    ssl=self._ssl_context,
                    open_timeout=open_timeout,
                    max_size=None,
                    additional_headers={"Authorization": f"Basic {credentials}"},
                )
            except Exception as exc:
                if (
                    process_exception(exc) is not None
                    or attempt == _WEBSOCKET_CONNECT_RETRIES
                ):
                    logger.error(traceback.format_exc())
                    return None
                delay: float = next(delays)
                logger.warning(
                    f"Transient error connecting to {url} "
                    f"(attempt {attempt}/{_WEBSOCKET_CONNECT_RETRIES}), "
                    f"retrying in {delay:.1f}s. Exception: {exc}",
                )
                await asyncio.sleep(delay)
        return None

    # <-------------- Internals -------------->

    @property
    def _ssl_context(self) -> ssl.SSLContext | None:
        cert = self._client.conn_info.cert
        if not isinstance(cert, str):
            return None
        return ssl.create_default_context(cafile=cert)

    @property
    def _auth(self) -> tuple[str, str]:
        """Experiment-server routes authenticate with HTTP Basic, not the token
        header the storage routes use.
        """
        token = self._client.conn_info.auth_token
        if token is None:
            raise RuntimeError("No authentication token found in storage session")
        return ("username", token)

    def _experiment_runs_get(self, path: str) -> httpx.Response:
        return _check_response(
            self._request("GET", f"{_EXPERIMENT_RUNS}/{path}", auth=self._auth)
        )

    def _get(self, url: str, **kwargs: Any) -> httpx.Response:
        return _check_response(self._request("GET", url, **kwargs))

    def _request(self, method: Methods, url: str, **kwargs: Any) -> httpx.Response:
        kwargs.setdefault("timeout", self._timeout)
        return self._client.request(method, url, **kwargs)
