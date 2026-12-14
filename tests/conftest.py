import gc
import json
import logging
import os
import statistics
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from tests.site_config_patch import patch_site_config_with_no_queue_options


@pytest.fixture
def mock_experiment_status_event_timestamp(
    monkeypatch: pytest.MonkeyPatch,
) -> datetime:
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(
        "ert.ensemble_evaluator.event.datetime",
        Mock(now=Mock(return_value=timestamp)),
    )
    return timestamp


def pytest_addoption(parser):
    parser.addoption(
        "--eclipse-simulator",
        action="store_true",
        default=False,
        help="Defaults to not running tests that require eclipse.",
    )
    parser.addoption(
        "--openpbs",
        action="store_true",
        default=False,
        help="Run OpenPBS tests against the real cluster",
    )
    parser.addoption(
        "--lsf",
        action="store_true",
        default=False,
        help="Run LSF tests against the real cluster.",
    )
    parser.addoption(
        "--slurm",
        action="store_true",
        default=False,
        help="Run Slurm tests against a real cluster.",
    )
    parser.addoption("--show-gui", action="store_true", default=False)
    parser.addoption(
        "--shard",
        default=None,
        metavar="INDEX/COUNT",
        help="Run only shard INDEX (1-based) of COUNT, balanced by the recorded "
        "durations in shard_durations.json files next to the tests.",
    )


def _shard_items(items, shard: str):
    index, count = (int(part) for part in shard.split("/"))
    if not 1 <= index <= count:
        raise pytest.UsageError(f"--shard {shard}: INDEX must be in 1..COUNT")

    durations: dict[str, float] = {}
    for duration_file in {Path(item.fspath).parent for item in items}:
        recorded = duration_file / "shard_durations.json"
        if recorded.exists():
            durations.update(json.loads(recorded.read_text()))
    default = statistics.median(durations.values()) if durations else 1.0

    def duration(item) -> float:
        return durations.get(item.nodeid, default)

    # Longest-processing-time-first greedy bin packing; the ordering is
    # deterministic so that all shards agree on the assignment.
    loads = [0.0] * count
    assignment: dict[str, int] = {}
    for item in sorted(items, key=lambda i: (-duration(i), i.nodeid)):
        lightest = loads.index(min(loads))
        loads[lightest] += duration(item)
        assignment[item.nodeid] = lightest
    return [item for item in items if assignment[item.nodeid] == index - 1]


def pytest_collection_modifyitems(config, items):
    if shard := config.getoption("--shard"):
        selected = _shard_items(items, shard)
        config.hook.pytest_deselected(items=[i for i in items if i not in selected])
        items[:] = selected

    for item in items:
        fixtures = getattr(item, "fixturenames", ())
        if "qtbot" in fixtures or "qapp" in fixtures or "qtmodeltester" in fixtures:
            item.add_marker("requires_window_manager")
        if "unused_tcp_port" in fixtures:
            item.add_marker(pytest.mark.flaky(rerun=3))
        if any(
            f in fixtures
            for f in [
                "tmpdir",
                "use_tmpdir",
                "tmp_path",
                "tmp_path_factory",
            ]
        ):
            item.add_marker("creates_tmpdir")

        if any(f in item.keywords for f in ["flaky", "skip_mac_ci"]):
            item.add_marker("unreliable")

        if any(f in item.keywords for f in ["memory_test", "limit_memory"]):
            item.add_marker("high_utilization")

        # Override Python's excepthook on all "requires_window_manager" tests
        if item.get_closest_marker("requires_window_manager"):
            item.fixturenames.append("_qt_excepthook")
            item.fixturenames.append("_qt_add_search_paths")
            item.fixturenames.append("_qt_apply_eds_theme")
        if item.get_closest_marker("requires_eclipse") and not config.getoption(
            "--eclipse-simulator"
        ):
            item.add_marker(pytest.mark.skip("Requires eclipse"))

        if "snapshot" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.snapshot_test)

    if os.environ.get("ERT_TESTS_RUN_ON_MAC_CI"):
        for item in items:
            if "skip_mac_ci" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="Skipped on mac ci"))


@pytest.fixture(autouse=True)
def print_system_load_on_test_failure(request):
    yield  # Run the actual test

    rep = getattr(request.node, "_rep_call", None)
    if rep and rep.failed:
        load1, load5, load15 = os.getloadavg()
        print(
            "System load after test failure (1/5/15min): "
            f"{load1:.2f}, {load5:.2f}, {load15:.2f}, cpu_count={os.cpu_count()}"
        )


@pytest.fixture(autouse=True)
def remove_root_log_handlers_added_by_test():
    """Site plugins attach remote log handlers to the root logger, which
    would otherwise forward log records from all subsequent tests.
    """
    root_logger = logging.getLogger()
    handlers_before = list(root_logger.handlers)
    yield
    added_handlers = [
        h
        for h in root_logger.handlers
        if h not in handlers_before and not type(h).__module__.startswith("_pytest")
    ]
    loggers = [root_logger] + [
        existing_logger
        for existing_logger in logging.Logger.manager.loggerDict.values()
        if isinstance(existing_logger, logging.Logger)
    ]
    for handler in added_handlers:
        for existing_logger in loggers:
            existing_logger.removeHandler(handler)


@pytest.fixture
def reset_server_plugin_manager():
    yield
    from ert.server.endpoints import experiment_runs  # ruff: ignore[import-outside-top-level]

    experiment_runs._create_plugin_manager.cache_clear()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if not item.get_closest_marker("requires_window_manager"):
        return (yield)
    # Reclaiming a Qt widget while Qt is dispatching events to it segfaults the
    # worker, so the test's cycles are collected between tests instead.
    gc.disable()
    try:
        return (yield)
    finally:
        gc.enable()
        gc.collect(0)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Make the result of an individual test available in an item"""
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"_rep_{rep.when}", rep)


@pytest.fixture
def use_tmpdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def use_site_configurations_with_no_site_logging():
    with patch("ert.__main__.setup_site_logging", lambda *args, **kwargs: None):
        yield


@pytest.fixture
def use_site_configurations_with_no_queue_options(monkeypatch: pytest.MonkeyPatch):
    no_queue_options_dir = (
        Path(__file__).parent / "ert_server_no_queue_options_site_config"
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            filter(None, [str(no_queue_options_dir), os.environ.get("PYTHONPATH")])
        ),
    )

    with patch_site_config_with_no_queue_options():
        yield
