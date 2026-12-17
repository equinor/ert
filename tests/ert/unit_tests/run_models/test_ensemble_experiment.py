from pathlib import Path
from queue import SimpleQueue
from textwrap import dedent
from unittest.mock import MagicMock

import pytest

from ert.config import ErtConfig
from ert.ensemble_evaluator import (
    EndEvent,
    EvaluatorServerConfig,
    FullSnapshotEvent,
    SnapshotUpdateEvent,
)
from ert.mode_definitions import ENSEMBLE_EXPERIMENT_MODE
from ert.run_models import StatusEvents, create_model
from ert.run_models.event import load_status_snapshot_event
from ert.storage import open_storage

FAIL_REALIZATION_1 = dedent(
    """\
    #!/usr/bin/env python3
    import os
    import sys

    if os.environ["_ERT_REALIZATION_NUMBER"] == "1":
        sys.exit(1)
    """
)


def _drain(status_queue: SimpleQueue[StatusEvents]) -> list[StatusEvents]:
    events = []
    while not status_queue.empty():
        events.append(status_queue.get())
    return events


def _rerun_failed_realization_of_ensemble_experiment() -> tuple[
    ErtConfig, list[StatusEvents]
]:
    """Runs realizations 0-2 of the poly case where realization 1 fails,
    and then reruns the failed realization so that it finishes.

    Returns:
        The config and the events sent during the rerun.
    """
    config = ErtConfig.from_file("poly.ert")
    status_queue: SimpleQueue[StatusEvents] = SimpleQueue()
    model = create_model(
        config,
        MagicMock(
            mode=ENSEMBLE_EXPERIMENT_MODE,
            realizations="0-2",
            experiment_name="experiment",
            current_ensemble="ensemble",
        ),
        status_queue,
    )
    evaluator_server_config = EvaluatorServerConfig(use_token=False)
    poly_eval = Path("poly_eval.py")
    working_poly_eval = poly_eval.read_text(encoding="utf-8")

    poly_eval.write_text(FAIL_REALIZATION_1 + working_poly_eval, encoding="utf-8")
    model.start_simulations_thread(evaluator_server_config)
    assert model.has_failed_realizations()
    _drain(status_queue)

    poly_eval.write_text(working_poly_eval, encoding="utf-8")
    model.start_simulations_thread(
        evaluator_server_config, rerun_failed_realizations=True
    )
    return config, _drain(status_queue)


@pytest.mark.slow
@pytest.mark.usefixtures("copy_poly_case")
def test_that_rerun_progress_includes_realizations_finished_in_the_first_run():
    _, rerun_events = _rerun_failed_realization_of_ensemble_experiment()

    final_progress = [
        event
        for event in rerun_events
        if isinstance(event, FullSnapshotEvent | SnapshotUpdateEvent)
    ][-1]
    assert final_progress.realization_count == 3
    assert final_progress.status_count == {"Finished": 3}


@pytest.mark.slow
@pytest.mark.usefixtures("copy_poly_case")
def test_that_rerunning_only_failed_realizations_meets_min_realizations():
    poly_config = Path("poly.ert")
    poly_config.write_text(
        poly_config.read_text(encoding="utf-8").replace(
            "MIN_REALIZATIONS 1", "MIN_REALIZATIONS 3"
        ),
        encoding="utf-8",
    )

    _, rerun_events = _rerun_failed_realization_of_ensemble_experiment()

    rerun_snapshot = next(
        event.snapshot for event in rerun_events if isinstance(event, FullSnapshotEvent)
    )
    assert set(rerun_snapshot.reals) == {"1"}
    end_event = rerun_events[-1]
    assert isinstance(end_event, EndEvent)
    assert not end_event.failed, end_event.msg


@pytest.mark.slow
@pytest.mark.usefixtures("copy_poly_case")
def test_that_rerunning_failed_realizations_completes_the_original_ensemble():
    config, _ = _rerun_failed_realization_of_ensemble_experiment()

    with open_storage(config.ens_path) as storage:
        ensembles = list(storage.ensembles)
        assert len(ensembles) == 1
        ensemble = ensembles[0]
        assert ensemble.get_realization_list_with_responses() == [0, 1, 2]
        assert ensemble.load_parameters("COEFFS").drop_nulls().height == 3


@pytest.mark.slow
@pytest.mark.usefixtures("copy_poly_case")
def test_that_stored_run_status_keeps_realizations_from_before_the_rerun():
    config, _ = _rerun_failed_realization_of_ensemble_experiment()

    with open_storage(config.ens_path) as storage:
        ensemble = next(storage.ensembles)
        stored_status = load_status_snapshot_event(
            ensemble.experiment.status_snapshot_path(ensemble.iteration)
        )

    assert stored_status is not None
    assert {
        realization: details["status"]
        for realization, details in stored_status.snapshot.reals.items()
    } == {"0": "Finished", "1": "Finished", "2": "Finished"}
