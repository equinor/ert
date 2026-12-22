from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Self

import zmq
import zmq.asyncio

from _ert.events import EnsembleEvaluationWarning
from _ert.forward_model_runner.client import (
    ACK_MSG,
    CONNECT_MSG,
    DISCONNECT_MSG,
    HEARTBEAT_MSG,
    TERMINATE_MSG,
)
from _ert.threading import ErtThread
from ert.scheduler.event import (
    FinishedEvent,
    StartedEvent,
)

if TYPE_CHECKING:
    from ert.scheduler.driver import Driver
    from ert.server.status_event_forwarder import StatusEventForwarder


import importlib.util
import sys
from collections.abc import Sequence
from copy import deepcopy
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from ert.ensemble_evaluator.snapshot import (
    EnsembleSnapshot,
    FMStepSnapshot,
    RealizationSnapshot,
    _filter_nones,
)


def local_max_running() -> int:
    """Calculate MAX_RUNNING for ert configs given possible parallelization at
    the pytest level and the number of available local CPU cores.

    The environment variable ERT_TESTS_MAX_RUNNING overrides the calculation.
    """
    if override := os.environ.get("ERT_TESTS_MAX_RUNNING"):
        return int(override)
    pytest_workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    return max(1, (os.cpu_count() or 1) // pytest_workers)


def import_from_location(name, location):
    spec = importlib.util.spec_from_file_location(name, location)
    if spec is None:
        raise ImportError(f"Could not find {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    if spec.loader is None:
        raise ImportError(f"No loader for {name}")
    spec.loader.exec_module(module)
    return module


class SnapshotBuilder(BaseModel):
    fm_steps: dict[str, FMStepSnapshot] = {}
    metadata: dict[str, Any] = {}

    def build(
        self,
        real_ids: Sequence[str],
        status: str | None,
        exec_hosts: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        message: str | None = None,
    ) -> EnsembleSnapshot:
        snapshot = EnsembleSnapshot()
        snapshot._ensemble_state = status
        snapshot._metadata = self.metadata

        for r_id in real_ids:
            snapshot.add_realization(
                r_id,
                RealizationSnapshot(
                    active=True,
                    fm_steps=deepcopy(self.fm_steps),
                    start_time=start_time,
                    end_time=end_time,
                    exec_hosts=exec_hosts,
                    status=status,
                    message=message,
                ),
            )
        return snapshot

    def add_fm_step(
        self,
        fm_step_id: str,
        index: str,
        name: str | None,
        status: str | None,
        current_memory_usage: str | None = None,
        max_memory_usage: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        stdout: str | None = None,
        stderr: str | None = None,
        error: str | None = None,
    ) -> SnapshotBuilder:
        self.fm_steps[fm_step_id] = _filter_nones(
            FMStepSnapshot(
                status=status,
                index=index,
                start_time=start_time,
                end_time=end_time,
                name=name,
                stdout=stdout,
                stderr=stderr,
                current_memory_usage=current_memory_usage,
                max_memory_usage=max_memory_usage,
                error=error,
            )
        )
        return self


def source_dir() -> Path:
    src = Path("@CMAKE_CURRENT_SOURCE_DIR@/../..")
    if src.is_dir():
        return src.relative_to(Path.cwd())

    # If the file was not correctly configured by cmake, look for the source
    # folder, assuming the build folder is inside the source folder.
    current_path = Path(__file__)
    while current_path != Path("/"):
        if (current_path / ".git").is_dir():
            return current_path
        # This is to find root dir for git worktrees
        if (current_path / ".git").is_file():
            with (current_path / ".git").open(encoding="utf-8") as f:
                for line in f:
                    if "gitdir:" in line:
                        return current_path

        current_path = current_path.parent
    raise RuntimeError("Cannot find the source folder")


SOURCE_DIR: Path = source_dir()


def wait_until(func, interval=0.05, timeout=30):
    """Waits until func returns True.

    Repeatedly calls 'func' until it returns true, waiting 'interval'
    seconds between invocations. If 'timeout' is reached, will raise
    the AssertionError.
    """
    deadline = time.monotonic() + timeout
    while not func():
        if time.monotonic() >= deadline:
            raise AssertionError(
                "Timeout reached in wait_until "
                f"(function {func.__name__}, timeout {timeout:g})."
            )
        time.sleep(interval)


class MockZMQServer:
    def __init__(
        self,
        *,
        store_messages: bool = True,
        filtered_message_types=(CONNECT_MSG, DISCONNECT_MSG),
        no_response: bool = False,
        dont_ack_disconnect: bool = False,
        dont_ack_messages: bool = False,
    ) -> None:
        """Mock ZMQ server for testing

        store_messages: whether to store messages in self.messages
        filtered_message_types: Collection of message types that gets filtered out.
        no_response: Server will not respond to any messages.
        dont_ack_disconnect: Server will ack, but not to disconnect messages.
        dont_ack_messages: Server will not send ack to messages that are not connect
           or disconnect (effected by the dont_ack_disconnect parameter).
        """
        self.messages = []
        self.loop = None
        self.server_task = None
        self.handler_task = None
        self.dealers = set()
        self.no_dealers = asyncio.Event()
        self.no_dealers.set()
        self.uri = f"ipc:///tmp/socket-{uuid.uuid4().hex[:8]}"

        # Used to deterministically synchronize tests with the server
        # avoiding race conditions:
        self.message_received = threading.Event()

        self.filtered_message_types = filtered_message_types
        self.store_messages = store_messages
        self.no_response = no_response
        self.ack_disconnect = not dont_ack_disconnect
        self.ack_messages = not dont_ack_messages

    def start_event_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self.mock_zmq_server())

    def __enter__(self) -> Self:
        self.loop = asyncio.new_event_loop()
        self.thread = ErtThread(target=self.start_event_loop)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self.handler_task and not self.handler_task.done():
            self.loop.call_soon_threadsafe(self.handler_task.cancel)
        self.thread.join()
        self.loop.close()

    async def __aenter__(self) -> Self:
        self.server_task = asyncio.create_task(self.mock_zmq_server())
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        if not self.server_task.done():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.no_dealers.wait(), timeout=2.0)
            self.server_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.server_task

    async def mock_zmq_server(self):
        zmq_context = zmq.asyncio.Context()
        self.router_socket = zmq_context.socket(zmq.ROUTER)
        self.router_socket.setsockopt(zmq.LINGER, 0)
        self.router_socket.bind(self.uri)

        self.handler_task = asyncio.create_task(self._handler())
        try:
            await self.handler_task
        finally:
            self.router_socket.close()
            zmq_context.term()

    async def do_heartbeat(self):
        for dealer in self.dealers:
            await self.router_socket.send_multipart([dealer, b"", HEARTBEAT_MSG])

    async def send_terminate_message(self):
        for dealer in self.dealers:
            await self.router_socket.send_multipart([dealer, b"", TERMINATE_MSG])

    async def _handler(self):
        while True:
            try:  # ruff: ignore[too-many-statements-in-try-clause]
                dealer, __, frame = await self.router_socket.recv_multipart()
                if frame not in self.filtered_message_types:
                    self.message_received.set()
                if self.store_messages and frame not in self.filtered_message_types:
                    self.messages.append(frame.decode("utf-8"))
                if self.no_response:
                    continue
                if frame == CONNECT_MSG:
                    self.dealers.add(dealer)
                    self.no_dealers.clear()
                    await self.router_socket.send_multipart([dealer, b"", ACK_MSG])
                elif frame == DISCONNECT_MSG:
                    self.dealers.discard(dealer)
                    if not self.dealers:
                        self.no_dealers.set()
                    if self.ack_disconnect:
                        await self.router_socket.send_multipart([dealer, b"", ACK_MSG])
                elif self.ack_messages:
                    await self.router_socket.send_multipart([dealer, b"", ACK_MSG])
            except asyncio.CancelledError:
                break


async def wait_until_all_status_events_are_delivered(
    forwarder: StatusEventForwarder | None,
) -> None:
    assert forwarder is not None
    async with asyncio.timeout(5):
        while forwarder.pending:  # ruff: ignore[async-busy-wait]
            await asyncio.sleep(0.001)


async def poll(
    driver: Driver,
    expected: set[int],
    *,
    started: Callable[[int], None] | None = None,
    finished=None,
    handle_warning: Callable[[EnsembleEvaluationWarning], None] | None = None,
):
    """Poll driver until expected realisations finish

    This function polls the given `driver` until realisations given by
    `expected` finish, either successfully or not, then returns. It is also
    possible to specify `started` and `finished` callbacks, for when a
    realisation starts and finishes, respectively. Blocks until all `expected`
    realisations finish.

    Parameters
    ----------
    driver : Driver
        Driver to poll
    expected : set[int]
        Set of realisation indices that we should wait for
    started : Callable[[int], None]
        Called for each job when it starts. Its associated realisation index is
        passed.
    finished : Callable[[int, int], None]
        Called for each job when it finishes. The first argument is the
        associated realisation index and the second is the returncode of the job
        process.
    handle_warning : Callable[[EnsembleEvaluationWarning], None]
        Called on EnsembleEvaluationWarnings from driver.

    """

    poll_task = asyncio.create_task(driver.poll())
    completed = set()
    try:
        while True:
            event = await driver.event_queue.get()
            if isinstance(event, StartedEvent):
                if started:
                    await started([event.iens])
            elif isinstance(event, FinishedEvent):
                if finished is not None:
                    await finished(event.iens, event.returncode)
                completed.add(event.iens)
                if completed == expected:
                    break
            elif (
                isinstance(event, EnsembleEvaluationWarning)
                and handle_warning is not None
            ):
                handle_warning(event)
    finally:
        poll_task.cancel()
        await driver.finish()
