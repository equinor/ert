#!/usr/bin/env python

import argparse
import signal
import threading
from functools import partial
from pathlib import Path
from textwrap import dedent

from ert.ensemble_evaluator import EndEvent
from ert.services.ert_client import ErtClient
from ert.storage import ErtStorageException, ExperimentState
from everest.config import EverestConfig, ServerConfig

from .monitor import run_server_monitor
from .utils import (
    ArgParseFormatter,
    get_experiment_status,
    handle_keyboard_interrupt,
    log_enabled_flags,
    setup_logging,
)


def monitor_entry(args: list[str] | None = None) -> None:
    """Entry point for monitoring an optimization."""
    parser = _build_args_parser()
    options = parser.parse_args(args)

    with setup_logging(options):
        log_enabled_flags("monitor", options)
        if threading.current_thread() is threading.main_thread():
            signal.signal(
                signal.SIGINT,
                partial(signal.default_int_handler),
            )

        try:
            monitor_everest(options)
        except KeyboardInterrupt:
            handle_keyboard_interrupt(signal.SIGINT, None, options)


def _build_args_parser() -> argparse.ArgumentParser:
    """Build arg parser"""

    arg_parser = argparse.ArgumentParser(
        description=dedent(
            """
            Monitor a running optimization process.

            Closing the console or interrupting the `everest run` process does
            not terminate the optimization process. To continue monitoring the
            running optimization, use `everest monitor config_file.yml`. To stop
            a running optimization, use `everest kill config_file.yml`.
            """
        ),
        formatter_class=ArgParseFormatter,
        usage="everest monitor <config_file>",
    )
    arg_parser.add_argument(
        "config",
        type=partial(EverestConfig.load_file_with_argparser, parser=arg_parser),
        help="The path to the everest configuration file.",
    )
    arg_parser.add_argument(
        "--debug",
        action="store_true",
        help="Display debug information in the terminal.",
    )

    return arg_parser


def monitor_everest(options: argparse.Namespace) -> None:
    config: EverestConfig = options.config
    try:  # ruff: ignore[too-many-statements-in-try-clause]
        client = ErtClient.get_client(
            Path(ServerConfig.get_session_dir(config.output_dir)), connect_timeout=1
        )
        experiment_id = client.experiment_ids()[-1]
        end_event = run_server_monitor(client=client, experiment_id=experiment_id)

        try:  # ruff: ignore[too-many-statements-in-try-clause]
            experiment_status = get_experiment_status(str(config.storage_dir))
            if experiment_status and experiment_status.status == ExperimentState.failed:
                raise SystemExit(experiment_status.message or "Optimization failed")
            if (
                experiment_status is None
                and isinstance(end_event, EndEvent)
                and end_event.failed
            ):
                raise SystemExit(end_event.msg or "Optimization failed")
            if experiment_status:
                print(
                    experiment_status.message or "Optimization completed successfully"
                )
        except ErtStorageException as err:
            print(f"Error reading experiment status: {err}")

    except TimeoutError:
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            experiment_status = get_experiment_status(str(config.storage_dir))
            if (
                experiment_status is None
                or experiment_status.status == ExperimentState.never_run
            ):
                print(
                    "The optimization has not run yet.\n"
                    "To run the optimization use command:\n"
                    f"  `everest run {config.config_file}`"
                )
            elif experiment_status.status == ExperimentState.failed:
                print(
                    "Optimization run failed, with error: "
                    f"{experiment_status.message}\n"
                )
            else:
                print(
                    "Optimization already completed.\n"
                    f"Results are stored in {config.optimization_output_dir}"
                )
        except ErtStorageException as err:
            print(f"Error reading experiment status: {err}")


if __name__ == "__main__":
    monitor_entry()
