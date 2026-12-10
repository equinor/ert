#!/usr/bin/env python
import argparse
import asyncio
import json
import logging
import signal
import socket
import threading
import time
from functools import partial
from itertools import product
from pathlib import Path
from textwrap import dedent

import anyio
from opentelemetry.trace import Status, StatusCode

from _ert.threading import ErtThread
from ert.config import QueueSystem
from ert.ensemble_evaluator import EndEvent
from ert.scheduler import create_driver
from ert.scheduler.driver import Driver, FailedSubmit
from ert.scheduler.event import StartedEvent
from ert.services.ert_client import ErtClient
from ert.storage import ErtStorageException, open_storage
from ert.storage.local_experiment import (
    ExperimentState,
    ExperimentStatus,
    ExperimentType,
)
from ert.trace import get_traceparent, trace
from ert.utils import makedirs_if_needed
from everest.config import EverestConfig, ServerConfig
from everest.strings import EVEREST, STORAGE_DIR
from everest.util import (
    version_info,
)

from .monitor import (
    run_empty_server_monitor,
    run_server_monitor,
    run_server_monitor_async,
)
from .utils import (
    ArgParseFormatter,
    get_experiment_status,
    handle_keyboard_interrupt,
    log_enabled_flags,
    remove_show_scaling_warning_setting,
    setup_logging,
)

logger = logging.getLogger(__name__)

MAX_EVERSERVER_PENDING_TIME = 30 * 60  # 30 minutes

# Measured from process startup to everserver is answering endpoints:
MAX_EVERSERVER_READY_TIME = 10 * 60  # 10 minutes


async def start_server(config: EverestConfig) -> Driver:
    """Start an EVEREST server running the optimization defined in the config"""
    server_config = config.server
    if server_config.queue_system is None:
        raise ValueError("Server queue system is none.")
    driver = create_driver(
        server_config.queue_system,
        poll_period=0.1,
        max_runtime=server_config.max_runtime,
    )
    try:
        args = [
            "--output-dir",
            str(config.output_dir),
            "--traceparent",
            str(get_traceparent()),
        ]
        poll_task = asyncio.create_task(driver.poll(), name="poll_task")
        await driver.submit(
            0, "everserver", *args, name=f"{Path(config.config_file).stem}-server"
        )
    except FailedSubmit as err:
        raise ValueError(f"Failed to submit Everserver with error: {err}") from err
    status = await driver.event_queue.get()
    if not isinstance(status, StartedEvent):
        poll_task.cancel()
        raise ValueError(f"Everserver not started as expected, got status: {status}")
    poll_task.cancel()
    logger.debug(
        f"Everserver started. Events left in driver queue: {driver.event_queue.qsize()}"
    )
    return driver


def everest_entry(args: list[str] | None = None) -> None:
    """Entry point for running an optimization."""
    parser = _build_args_parser()

    options = parser.parse_args(args)

    try:
        _check_continue_from(options.config)
    except ValueError as err:
        parser.error(str(err))

    makedirs_if_needed(Path(options.config.output_dir), roll_if_exists=True)
    with setup_logging(options):
        logger.info(version_info())
        log_enabled_flags("run", options)
        remove_show_scaling_warning_setting()

        client_machine_hostname = socket.gethostname()
        server_queue_system = options.config.server.queue_system.name
        simulator_queue_system = options.config.simulator.queue_system.name

        server_info_str = "The optimization will be run by an experiment server on " + (
            f"this machine ({client_machine_hostname}). "
            f"Pressing Ctrl+C will stop the optimization and exit."
            if server_queue_system == QueueSystem.LOCAL
            else f"the {server_queue_system} queue."
        )

        simulator_info_str = (
            "The experiment server will submit the forward model to run on "
        ) + (
            f"this machine ({client_machine_hostname})"
            if simulator_queue_system == QueueSystem.LOCAL
            else f"the {simulator_queue_system} queue."
        )

        print(
            "=======You are now running everest=======\n"
            f"* Monitoring from this machine: {client_machine_hostname}.\n"
            f"* {server_info_str}\n"
            f"* {simulator_info_str}\n"
            "=========================================\n"
            + (
                ""
                if server_queue_system == QueueSystem.LOCAL
                else "*Since the server is running on the queue, "
                "pressing Ctrl+C will NOT stop the optimization, it will "
                f"only shut down the monitoring on this "
                f"machine ({client_machine_hostname}).\n"
            ),
        )

        logger.info(
            f"server runs on {server_queue_system}, "
            f"simulator runs on {simulator_queue_system}"
        )

        if threading.current_thread() is threading.main_thread():
            signal.signal(
                signal.SIGINT,
                signal.default_int_handler,
            )

        async def run_with_interrupt_handler() -> None:
            try:
                await run_everest(options)
            except asyncio.CancelledError:
                handle_keyboard_interrupt(signal.SIGINT, None, options)

        try:
            asyncio.run(run_with_interrupt_handler())
        except KeyboardInterrupt:
            handle_keyboard_interrupt(signal.SIGINT, None, options)


def _check_continue_from(config: EverestConfig) -> None:
    continue_from = config.continue_from_dir
    if continue_from is None:
        return

    old_output_dir = Path(continue_from).resolve()
    if not old_output_dir.is_dir():
        raise ValueError(f"The continue_from folder does not exist: {old_output_dir}")
    old_simulation_dir = _recorded_simulation_dir(old_output_dir / STORAGE_DIR)

    new_output_dir = Path(config.output_dir).resolve()
    if new_output_dir == old_output_dir:
        raise ValueError(
            "The output folder is the same as the continue_from folder: "
            f"{new_output_dir}\nSet environment.output_folder to a new folder."
        )

    new_dirs = (new_output_dir, Path(config.simulation_dir).resolve())
    old_dirs = (old_output_dir, old_simulation_dir)
    for new_dir, old_dir in product(new_dirs, old_dirs):
        if new_dir.is_relative_to(old_dir) or old_dir.is_relative_to(new_dir):
            raise ValueError(
                f"The folder {new_dir} of this run overlaps the folder {old_dir} "
                "of the run in continue_from."
            )


def _recorded_simulation_dir(storage_dir: Path) -> Path:
    if not storage_dir.is_dir():
        raise ValueError(f"No Everest results found in {storage_dir}")
    try:
        with open_storage(storage_dir, mode="r") as storage:
            experiment = next(
                (
                    experiment
                    for experiment in storage.experiments
                    if experiment.experiment_type == ExperimentType.EVEREST
                ),
                None,
            )
            simulation_dir = (
                None
                if experiment is None
                else experiment.experiment_config.get("simulation_dir")
            )
    except (ErtStorageException, OSError, NotImplementedError) as err:
        raise ValueError(
            f"Cannot read Everest results in {storage_dir}: {err}"
        ) from err
    if simulation_dir is None:
        raise ValueError(f"No Everest results found in {storage_dir}")
    return Path(simulation_dir).resolve()


def _build_args_parser() -> argparse.ArgumentParser:
    """Build arg parser"""

    arg_parser = argparse.ArgumentParser(
        description=dedent(
            """
            Start an optimization run.

            Closing the console or interrupting the `everest run` process does
            not terminate the optimization. To continue monitoring the running
            optimization, use `everest monitor config_file.yml`. To stop a
            running optimization, use `everest kill config_file.yml`.
            """
        ),
        formatter_class=ArgParseFormatter,
        usage="everest run <config_file> [arguments]",
    )
    arg_parser.add_argument(
        "config",
        type=partial(EverestConfig.load_file_with_argparser, parser=arg_parser),
        help="The path to the everest configuration file.",
    )
    arg_parser.add_argument(
        "--gui",
        action="store_true",
        help="Spawn a GUI monitoring simulation statuses.",
    )
    arg_parser.add_argument(
        "--debug",
        action="store_true",
        help="Display debug information in the terminal.",
    )
    arg_parser.add_argument(
        "--disable-monitoring",
        action="store_true",
        help=(
            "Disable monitoring of the optimization run. "
            "This will reduce the output to the terminal."
        ),
    )
    return arg_parser


async def run_everest(options: argparse.Namespace) -> None:

    if experiment_already_running(options):
        print(
            "An optimization is currently running.\n"
            "To monitor the running optimization use command:\n"
            f"  `everest monitor {options.config.config_file}`\n"
            "To kill the running optimization use command:\n"
            f"  `everest kill {options.config.config_file}`"
        )
        logger.error("Exiting everest as an experiment is already running")
        return

    config_dict = options.config.to_dict()
    logger.info("Running everest with the following config:")
    logger.info(json.dumps(config_dict, sort_keys=True, indent=2))
    for fm_job in options.config.forward_model_step_commands:
        job_name = fm_job.split()[0]
        logger.info(f"EVEREST forward model contains job {job_name}")

    async def directory_is_nonempty(path: Path) -> bool:
        try:
            async for _ in anyio.Path(path).iterdir():
                return True
        except OSError:  # Raised if the directory is empty
            return False
        else:
            return False

    if await anyio.Path(
        options.config.simulation_dir
    ).exists() and await directory_is_nonempty(options.config.simulation_dir):
        warn_user_that_runpath_is_nonempty()

    try:
        output_dir = Path(options.config.output_dir)
        options.config.write_to_file(
            output_dir / options.config.config_file, drop_config_path=True
        )
    except (OSError, LookupError) as e:
        logger.error(f"Failed to save optimization config: {e}")

    submit_msg = (
        "Submitting Everest server to the "
        f"{options.config.server.queue_system.name} queue ..."
    )
    print(submit_msg)
    logger.info(submit_msg)
    pend_start_time: float = time.monotonic()
    try:
        await asyncio.wait_for(
            start_server(options.config),
            timeout=MAX_EVERSERVER_PENDING_TIME,
        )
    except TimeoutError as e:
        timeout_msg = (
            "Everserver failed to start within the timeout "
            f"({MAX_EVERSERVER_PENDING_TIME / 60:g} minutes)"
        )
        logger.error(timeout_msg)
        raise SystemExit(timeout_msg) from e
    if options.config.server.queue_system.name != QueueSystem.LOCAL:
        start_msg = (
            "Everserver started, pending time was "
            f"{time.monotonic() - pend_start_time:g} seconds"
        )
        logger.info(start_msg)
        print(start_msg)

    print("Waiting for server to be ready...")
    logger.debug(
        f"Waiting up to {MAX_EVERSERVER_READY_TIME} "
        "seconds for response from everserver"
    )
    wait_start_time: float = time.monotonic()
    client = ErtClient.get_client(
        Path(ServerConfig.get_session_dir(options.config.output_dir))
    )
    client.wait_for_server(timeout=MAX_EVERSERVER_READY_TIME)
    print("Everest server ready - starting experiment")
    logger.info(
        "Got response from everserver after "
        f"waiting for {time.monotonic() - wait_start_time:g} seconds. "
        "Starting experiment"
    )
    experiment_id = client.start_experiment(config_dict)

    # blocks until the run is finished
    end_event: EndEvent | None
    if options.gui:
        from everest.gui.main import run_gui  # ruff: ignore[import-outside-top-level]

        monitor = (
            run_empty_server_monitor
            if options.disable_monitoring
            else run_server_monitor
        )
        end_events: list[EndEvent | None] = []
        monitor_thread = ErtThread(
            target=lambda: end_events.append(monitor(client, experiment_id)),
            name="EVEREST CLI monitor thread",
            daemon=True,
        )
        monitor_thread.start()
        run_gui(options.config.output_dir)
        monitor_thread.join()
        end_event = end_events[0] if end_events else None
    else:
        end_event = await run_server_monitor_async(
            client=client,
            experiment_id=experiment_id,
            disable_monitoring=options.disable_monitoring,
        )

    msg: str = ""
    experiment_status = get_experiment_status(options.config.storage_dir)
    failure_message = _get_failure_message(experiment_status, end_event)
    if failure_message is not None:
        msg = f"EVEREST run failed with: {failure_message}"
        logger.error(msg)
        err = SystemExit(msg)
        span = trace.get_current_span()
        span.set_status(Status(StatusCode.ERROR))
        span.record_exception(err)
        raise err
    if experiment_status:
        msg = (
            "EVEREST run finished with: "
            f"{experiment_status.message or 'Experiment completed successfully'}"
        )
        logger.info(msg)
        print(msg)


def _get_failure_message(
    experiment_status: ExperimentStatus | None, end_event: EndEvent | None
) -> str | None:
    if experiment_status is None:
        # Storage lists no experiment before its first batch is created.
        if isinstance(end_event, EndEvent) and end_event.failed:
            return end_event.msg or "Unknown error"
        return None
    if experiment_status.status == ExperimentState.failed:
        return experiment_status.message or "Unknown error"
    return None


def experiment_already_running(options: argparse.Namespace) -> bool:
    try:
        _ = ErtClient.get_client(
            Path(ServerConfig.get_session_dir(options.config.output_dir)),
            connect_timeout=1,
        )
    except TimeoutError:
        return False
    else:
        return True


def warn_user_that_runpath_is_nonempty() -> None:
    print(
        "EVEREST is running in an existing runpath.\n\n"
        "Please be aware of the following:\n"
        "- Previously generated results "
        "might be overwritten.\n"
        "- Previously generated files might "
        "be used if not configured correctly.\n"
    )
    logging.getLogger(EVEREST).warning("EVEREST is running in an existing runpath")


if __name__ == "__main__":
    everest_entry()
