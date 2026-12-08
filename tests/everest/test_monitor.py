import asyncio
import json
import os
import shutil
import string
from collections import defaultdict
from datetime import UTC, datetime
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.encoders import jsonable_encoder

from ert.ensemble_evaluator import (
    EndEvent,
    FullSnapshotEvent,
    SnapshotUpdateEvent,
    WarningEvent,
    state,
)
from ert.ensemble_evaluator.snapshot import EnsembleSnapshotMetadata
from ert.resources import all_shell_script_fm_steps
from ert.run_models.event import EverestBatchResultEvent, status_event_from_json
from ert.services import ErtClient
from everest.bin.monitor import (
    run_empty_server_monitor,
    run_server_monitor,
    run_server_monitor_async,
    start_monitor,
    start_monitor_async,
)
from everest.strings import SIM_PROGRESS_ID
from tests.ert.utils import SnapshotBuilder

METADATA = EnsembleSnapshotMetadata(
    fm_step_status=defaultdict(dict),
    real_status={},
    sorted_real_ids=[],
    sorted_fm_step_ids=defaultdict(list),
)


@pytest.fixture(autouse=True)
def fixed_terminal_width(monkeypatch):
    monkeypatch.setattr(
        shutil, "get_terminal_size", lambda *args, **kwargs: os.terminal_size((60, 24))
    )


@pytest.fixture
def monitor_client():
    return MagicMock(spec=ErtClient)


def test_that_monitor_delivers_events_after_end_event(monitor_client):
    events = [EndEvent(failed=False, msg="first"), EndEvent(failed=True, msg="last")]
    monitor_client.iter_events.return_value = (event for event in events)
    callback = MagicMock()

    end_event = start_monitor(monitor_client, callback, "experiment")

    monitor_client.iter_events.assert_called_once_with("experiment")
    assert [call.args[0][SIM_PROGRESS_ID] for call in callback.call_args_list] == events
    assert end_event is events[-1]


async def test_that_async_monitor_delivers_events_on_the_callers_event_loop(
    monitor_client,
):
    loop = asyncio.get_running_loop()
    events = [EndEvent(failed=False, msg="first"), EndEvent(failed=True, msg="last")]

    async def event_stream():
        assert asyncio.get_running_loop() is loop
        for event in events:
            yield event

    monitor_client.iter_events_async.return_value = event_stream()
    callback = MagicMock()

    end_event = await start_monitor_async(monitor_client, callback, "experiment")

    monitor_client.iter_events.assert_not_called()
    monitor_client.iter_events_async.assert_called_once_with("experiment")
    assert [call.args[0][SIM_PROGRESS_ID] for call in callback.call_args_list] == events
    assert end_event is events[-1]


@pytest.mark.parametrize("exception_type", [RuntimeError, asyncio.CancelledError])
async def test_that_async_monitor_closes_stream_when_callback_raises(
    monitor_client, exception_type
):
    closed = MagicMock()

    async def event_stream():
        try:
            yield EndEvent(failed=False, msg="completed")
        finally:
            closed()

    monitor_client.iter_events_async.return_value = event_stream()
    callback = MagicMock(side_effect=exception_type)

    with pytest.raises(exception_type):
        await start_monitor_async(monitor_client, callback, "experiment")

    closed.assert_called_once()


@pytest.mark.parametrize("disable_monitoring", [False, True])
async def test_that_async_server_monitor_consumes_events_with_optional_display(
    monitor_client, monkeypatch, disable_monitoring
):
    event = EndEvent(failed=False, msg="completed")
    consumed = MagicMock()
    update = MagicMock()
    monkeypatch.setattr("everest.bin.monitor._ServerMonitor.update", update)

    async def event_stream():
        yield event
        consumed()

    monitor_client.iter_events_async.return_value = event_stream()

    end_event = await run_server_monitor_async(
        monitor_client, "experiment", disable_monitoring=disable_monitoring
    )

    assert end_event is event
    consumed.assert_called_once()
    if disable_monitoring:
        update.assert_not_called()
    else:
        update.assert_called_once_with({SIM_PROGRESS_ID: event})


def test_that_empty_monitor_consumes_all_events_without_output(monitor_client, capsys):
    consumed = []

    def iter_events():
        for message in ["first", "last"]:
            yield EndEvent(failed=False, msg=message)
            consumed.append(message)

    monitor_client.iter_events.return_value = iter_events()

    end_event = run_empty_server_monitor(monitor_client, "experiment")

    assert consumed == ["first", "last"]
    assert not capsys.readouterr().out
    assert isinstance(end_event, EndEvent)
    assert end_event.msg == "last"


@pytest.mark.parametrize("exception_type", [RuntimeError, KeyboardInterrupt])
def test_that_callback_exception_propagates_from_monitor(
    monitor_client, exception_type
):
    monitor_client.iter_events.return_value = iter(
        [EndEvent(failed=False, msg="completed")]
    )
    callback = MagicMock(side_effect=exception_type)

    with pytest.raises(exception_type):
        start_monitor(monitor_client, callback, "experiment")


@pytest.fixture
def full_snapshot_event():
    snapshot = SnapshotBuilder(metadata=METADATA)
    snapshot.add_fm_step(
        fm_step_id="0",
        index="0",
        name="fm_step_0",
        status=state.FORWARD_MODEL_STATE_START,
        current_memory_usage="500",
        max_memory_usage="1000",
        stdout="job_fm_step_0.stdout",
        stderr="job_fm_step_0.stderr",
        start_time=datetime(1999, 1, 1, tzinfo=UTC),
    )
    for i, command in enumerate(all_shell_script_fm_steps):
        snapshot.add_fm_step(
            fm_step_id=str(i + 1),
            index=str(i + 1),
            name=command,
            status=state.FORWARD_MODEL_STATE_START,
            current_memory_usage="500",
            max_memory_usage="1000",
            stdout=None,
            stderr=None,
            start_time=datetime(1999, 1, 1, tzinfo=UTC),
        )
    event = FullSnapshotEvent(
        snapshot=snapshot.build(
            real_ids=["0", "1"],
            status=state.REALIZATION_STATE_PENDING,
            start_time=datetime(1999, 1, 1, tzinfo=UTC),
            exec_hosts="12121.121",
            message="",
        ),
        iteration_label="Foo",
        total_iterations=1,
        progress=0.25,
        realization_count=4,
        status_count={
            "Finished": 0,
            "Pending": len(all_shell_script_fm_steps),
            "Unknown": 0,
        },
        iteration=0,
        ensemble_id=uuid4(),
    )
    return json.dumps(jsonable_encoder(event))


@pytest.fixture
def snapshot_update_event():
    event = SnapshotUpdateEvent(
        snapshot=SnapshotBuilder(metadata=METADATA)
        .add_fm_step(
            fm_step_id="0",
            name=None,
            index="0",
            status=state.FORWARD_MODEL_STATE_FINISHED,
            end_time=datetime(2019, 1, 1, tzinfo=UTC),
        )
        .build(
            real_ids=["1"],
            status=state.REALIZATION_STATE_FINISHED,
        ),
        iteration_label="Foo",
        total_iterations=1,
        progress=0.5,
        realization_count=4,
        status_count={"Finished": 1, "Running": 0, "Unknown": 0},
        iteration=0,
        ensemble_id=uuid4(),
    )
    return json.dumps(jsonable_encoder(event))


@pytest.fixture
def everest_batch_result_event():
    event = EverestBatchResultEvent(
        batch=0,
        everest_event="OPTIMIZATION_RESULT",
        result_type="GradientResult",
        results={"dummy": "ignored"},
        failures={0: [-1], 1: [0, 1, 2]},
    )
    return json.dumps(jsonable_encoder(event))


@pytest.fixture
def snapshot_update_failure_event():
    event = SnapshotUpdateEvent(
        snapshot=SnapshotBuilder(metadata=METADATA)
        .add_fm_step(
            fm_step_id="0",
            name=None,
            index="0",
            status=state.FORWARD_MODEL_STATE_FAILURE,
            end_time=datetime(2019, 1, 1, tzinfo=UTC),
            error="The run is cancelled due to reaching MAX_RUNTIME",
        )
        .build(
            real_ids=["1"],
            status=state.REALIZATION_STATE_FAILED,
        ),
        iteration_label="Foo",
        total_iterations=1,
        progress=0.5,
        realization_count=4,
        status_count={"Finished": 0, "Running": 0, "Unknown": 0, "Failed": 1},
        iteration=0,
        ensemble_id=uuid4(),
    )
    return json.dumps(jsonable_encoder(event))


@pytest.fixture
def snapshot_update_event_with_fm_message():
    event = SnapshotUpdateEvent(
        snapshot=SnapshotBuilder(metadata=METADATA)
        .add_fm_step(
            fm_step_id="0",
            name=None,
            index="0",
            status=state.FORWARD_MODEL_STATE_FINISHED,
            end_time=datetime(2019, 1, 1, tzinfo=UTC),
        )
        .build(
            real_ids=["1"],
            status=state.REALIZATION_STATE_FINISHED,
            message="Something went wrong!",
        ),
        iteration_label="Foo",
        total_iterations=1,
        progress=0.5,
        realization_count=4,
        status_count={"Finished": 1, "Running": 0, "Unknown": 0},
        iteration=0,
        ensemble_id=uuid4(),
    )
    return json.dumps(jsonable_encoder(event))


def test_that_the_monitor_shows_failed_jobs(
    monitor_client, full_snapshot_event, snapshot_update_failure_event, capsys
):
    monitor_client.iter_events.return_value = (
        status_event_from_json(message)
        for message in [
            full_snapshot_event,
            snapshot_update_failure_event,
            json.dumps(jsonable_encoder(EndEvent(failed=True, msg="Failed"))),
        ]
    )
    run_server_monitor(
        monitor_client,
        experiment_id="test-experiment-id",
    )
    captured = capsys.readouterr()
    expected = [
        "============ Running forward models (Batch #0) =============\n",
        "  Waiting: 0 | Pending: 0 | Running: 0 | Finished: 0 | Failed: 1\n",
        (
            "  fm_step_0: 1/0/1"
            "  fm_step_0: The run is cancelled due to reaching MAX_RUNTIME\n"
        ),
    ]
    # Ignore whitespace
    output = captured.out.translate({ord(c): None for c in string.whitespace})
    assert output.startswith(
        "".join(expected).translate({ord(c): None for c in string.whitespace})
    )


def test_that_the_monitor_shows_running_jobs(
    monitor_client, full_snapshot_event, snapshot_update_event, capsys
):
    monitor_client.iter_events.return_value = (
        status_event_from_json(message)
        for message in [
            full_snapshot_event,
            snapshot_update_event,
            json.dumps(
                jsonable_encoder(EndEvent(failed=False, msg="Experiment completed"))
            ),
        ]
    )
    end_event = run_server_monitor(monitor_client, experiment_id="test-experiment-id")
    captured = capsys.readouterr()
    expected = [
        "============ Running forward models (Batch #0) =============\n",
        "  Waiting: 0 | Pending: 0 | Running: 0 | Finished: 1 | Failed: 0\n",
        "  fm_step_0: 1/1/0\n",
    ]
    expected.extend([f"{name}: 2/0/0" for name in all_shell_script_fm_steps])
    # Ignore whitespace
    assert captured.out.translate({ord(c): None for c in string.whitespace}) == "".join(
        expected
    ).translate({ord(c): None for c in string.whitespace})
    assert isinstance(end_event, EndEvent)
    assert end_event.msg == "Experiment completed"


def test_that_a_forward_model_message_reaches_the_cli(
    monitor_client, full_snapshot_event, snapshot_update_event_with_fm_message, capsys
):
    monitor_client.iter_events.return_value = (
        status_event_from_json(message)
        for message in [
            full_snapshot_event,
            snapshot_update_event_with_fm_message,
            json.dumps(jsonable_encoder(EndEvent(failed=True, msg="Failed"))),
        ]
    )
    run_server_monitor(
        monitor_client,
        experiment_id="test-experiment-id",
    )
    captured = capsys.readouterr()

    expected = [
        "============ Running forward models (Batch #0) =============\n",
        "  Waiting: 0 | Pending: 0 | Running: 0 | Finished: 1 | Failed: 0\n",
        "  fm_step_0: 1/1/0\n",
    ]
    expected.append("Something went wrong!\n")
    expected.extend(
        [
            f"{name}: 2/0/0\n Something went wrong!\n"
            for name in all_shell_script_fm_steps
        ]
    )

    # Ignore whitespace
    assert captured.out.translate({ord(c): None for c in string.whitespace}) == "".join(
        expected
    ).translate({ord(c): None for c in string.whitespace})


def test_that_a_failed_everest_batch_result_event_is_shown(
    monitor_client, everest_batch_result_event, capsys
):
    monitor_client.iter_events.return_value = (
        status_event_from_json(message)
        for message in [
            everest_batch_result_event,
            json.dumps(jsonable_encoder(EndEvent(failed=True, msg="Failed"))),
        ]
    )
    run_server_monitor(monitor_client, experiment_id="test-run-id")
    captured = capsys.readouterr()
    expected = [
        "============= Optimization progress (Batch #0) =============\n",
        "  Failed function evaluation for realization: 0\n",
        "  Failed perturbations for realization 1: 0-2\n",
    ]
    # Ignore whitespace
    output = captured.out.translate({ord(c): None for c in string.whitespace})
    assert output.startswith(
        "".join(expected).translate({ord(c): None for c in string.whitespace})
    )


def test_that_the_monitor_shows_warnings(monitor_client, capsys):
    monitor_client.iter_events.return_value = (
        status_event_from_json(json.dumps(jsonable_encoder(event)))
        for event in [
            WarningEvent(msg="Cannot reuse batch 1"),
            EndEvent(failed=False, msg="Experiment completed"),
        ]
    )
    run_server_monitor(monitor_client, experiment_id="test-run-id")
    assert "Warning: Cannot reuse batch 1\n" in capsys.readouterr().out


def test_that_the_monitor_marks_replayed_batches(monitor_client, capsys):
    monitor_client.iter_events.return_value = (
        status_event_from_json(json.dumps(jsonable_encoder(event)))
        for event in [
            EverestBatchResultEvent(
                batch=3,
                everest_event="OPTIMIZATION_RESULT",
                result_type="FunctionResult",
                replayed=True,
            ),
            EndEvent(failed=False, msg="Experiment completed"),
        ]
    )
    run_server_monitor(monitor_client, experiment_id="test-run-id")
    assert "Optimization progress (Batch #3, reused)" in capsys.readouterr().out
