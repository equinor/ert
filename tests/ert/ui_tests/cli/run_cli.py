import os
from argparse import ArgumentParser
from collections.abc import Generator
from contextlib import ExitStack, chdir, contextmanager, nullcontext
from pathlib import Path
from typing import Any

import pytest

from ert.__main__ import ert_parser
from ert.cli.main import run_cli as cli_runner
from ert.mode_definitions import (
    ENIF_MODE,
    ENSEMBLE_EXPERIMENT_MODE,
    ES_MDA_MODE,
    TEST_RUN_MODE,
    WORKFLOW_MODE,
)
from ert.plugins.plugin_manager import ErtRuntimePlugins, get_site_plugins
from ert.services import ErtServerController
from ert.services.ert_server_controller import ErtServerContext


@contextmanager
def running_server(storage_path: Path) -> Generator[ErtServerContext]:
    with ExitStack() as stack:
        with chdir(storage_path):
            server = stack.enter_context(
                ErtServerController.init_service(
                    project=storage_path,
                    ports=(20000, 22000),
                )
            )
            assert server.wait_until_ready()
        yield server


@contextmanager
def reusing_server(server: ErtServerContext, storage_path: Path) -> Generator[None]:
    """Makes run_cli use the given server instead of starting its own."""

    def reuse_server(*, project: Path, ports: range | None = None):
        assert project == storage_path
        return nullcontext(server)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ErtServerController, "init_service", reuse_server)
        yield


TEST_SERVER_PORT_RANGE = "20000-21999"


def _with_test_ports(args: tuple[str, ...] | list[str]) -> list[str]:
    if args and args[0] in {
        ENIF_MODE,
        ENSEMBLE_EXPERIMENT_MODE,
        ES_MDA_MODE,
        TEST_RUN_MODE,
        WORKFLOW_MODE,
    }:
        return [args[0], "--ports", TEST_SERVER_PORT_RANGE, *args[1:]]
    return list(args)


def run_cli(*args):
    parser = ArgumentParser(prog="test_main")
    parsed = ert_parser(parser, _with_test_ports(args))
    return cli_runner(parsed)


def run_cli_with_pm(args: list[Any], runtime_plugins: ErtRuntimePlugins | None = None):
    parser = ArgumentParser(prog="test_main")
    parsed = ert_parser(parser, _with_test_ports(args))
    if runtime_plugins:
        res = cli_runner(parsed, runtime_plugins)
    else:
        res = cli_runner(parsed, get_site_plugins())
    return res


def read_server_log() -> str:
    """Returns the logs of the ERT servers started by run_cli, oldest first."""
    log_dir = Path(os.environ.get("ERT_LOG_DIR", "."))
    log_files = sorted(log_dir.glob("api-log-storage-*.txt"))
    assert log_files, f"No ERT server log found in {log_dir.absolute()}"
    return "".join(log_file.read_text(encoding="utf-8") for log_file in log_files)
