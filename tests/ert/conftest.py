import fileinput
import io
import logging
import multiprocessing
import os
import resource
import shutil
import stat
import sys
import warnings
from argparse import ArgumentParser
from collections.abc import Callable
from importlib.resources import files
from io import BytesIO, StringIO
from pathlib import Path
from textwrap import dedent
from urllib.parse import quote

import numpy as np
import polars as pl
import pytest
import resfo
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from lark import Token
from PyQt6.QtCore import QDir
from PyQt6.QtWidgets import QApplication
from starlette.testclient import TestClient
from xlsxwriter import Workbook

import _ert.forward_model_runner.fm_dispatch
from _ert.threading import set_signal_handler
from ert.__main__ import ert_parser
from ert.cli.main import run_cli
from ert.config import ConfigWarning, ErtConfig
from ert.config.parsing.file_context_token import FileContextToken
from ert.config.rft_config import _get_zonemap, _read_egrid
from ert.gui.eds_theme import apply_eds_theme
from ert.mode_definitions import (
    ENIF_MODE,
    ENSEMBLE_EXPERIMENT_MODE,
    ES_MDA_MODE,
)
from ert.server.app import app
from ert.services import ert_client
from ert.services.ert_client import ErtClient
from ert.storage import RealizationStorageState, open_storage

from .utils import SOURCE_DIR, local_max_running

st.register_type_strategy(Path, st.builds(Path, st.text().map(lambda x: "/tmp/" + x)))


@pytest.fixture
def patch_ertclient_to_testclient(monkeypatch):
    client = TestClient(app)

    class TestClientAdapter:
        def request(self, method, url, **kwargs):
            kwargs.pop("timeout", None)
            return client.request(method, url, **kwargs)

    monkeypatch.setattr(
        ErtClient,
        "get_client",
        classmethod(lambda cls, *args, **kwargs: cls(TestClientAdapter())),
    )

    def test_escape(s: str) -> str:
        """
        Workaround for issue with TestClient:
        https://github.com/encode/starlette/issues/1060
        """
        return quote(quote(quote(s, safe="")))

    monkeypatch.setattr(ert_client, "_escape", test_escape)


@pytest.fixture(autouse=True)
def no_jobs_file_retry(monkeypatch):
    monkeypatch.setattr(_ert.forward_model_runner.fm_dispatch, "FILE_RETRY_TIME", 0)


@pytest.fixture(autouse=True)
def log_check():
    logger = logging.getLogger()
    logger.setLevel(logging.WARNING)
    yield
    logger_after = logging.getLogger()
    level_after = logger_after.getEffectiveLevel()
    assert level_after == logging.WARNING, (
        f"Detected differences in log environment: Changed to {level_after}"
    )


@pytest.fixture(scope="session", autouse=True)
def _reraise_thread_exceptions_on_main_thread():
    """Allow `_ert.threading.ErtThread` to re-raise exceptions on main thread"""
    set_signal_handler()


@pytest.fixture(autouse=True)
def _clear_rft_caches():
    """Reset the module-level EGRID and zonemap caches so cached entries from
    previous tests do not leak into tests that expect a missing or different file.
    """
    _read_egrid.cache_clear()
    _get_zonemap.cache_clear()
    yield
    _read_egrid.cache_clear()
    _get_zonemap.cache_clear()


@pytest.fixture
def _qt_add_search_paths(qapp):
    "Ensure that icons and such are found by the tests"
    QDir.addSearchPath("img", str(files("ert.gui").joinpath("resources/gui/img")))


@pytest.fixture
def _qt_apply_eds_theme(qapp):
    "Style the tested GUI as ert.gui.main does"
    if not qapp.styleSheet():
        apply_eds_theme(qapp)


# Timeout settings are unreliable both on CI and
# when running pytest with xdist so we disable it
settings.register_profile(
    "no_timeouts",
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    print_blob=True,
)
settings.load_profile("no_timeouts")

settings.register_profile(
    "fast",
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    print_blob=True,
    max_examples=1,
)

settings.register_profile(
    "fuzz",
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    print_blob=True,
    max_examples=300,
)


@pytest.fixture(scope="session", name="source_root")
def fixture_source_root() -> Path:
    return SOURCE_DIR


@pytest.fixture(scope="class")
def class_source_root(request, source_root):
    request.cls.SOURCE_ROOT = source_root
    request.cls.TESTDATA_ROOT = source_root / "test-data" / "ert"


@pytest.fixture(scope="session", autouse=True)
def maximize_ulimits():
    """
    Bumps the soft-limit for max number of files up to its max-value
    since we know that the tests may open lots of files simultaneously.
    Resets to original when session ends.
    """
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (limits[1], limits[1]))
    yield
    resource.setrlimit(resource.RLIMIT_NOFILE, limits)


@pytest.fixture(name="setup_case")
def fixture_setup_case(tmp_path_factory, source_root: Path, monkeypatch):
    def copy_case(path, config_file):
        tmp_path = tmp_path_factory.mktemp(path.replace("/", "-"))
        shutil.copytree(
            source_root / "test-data" / "ert" / path, tmp_path / "test_data"
        )
        monkeypatch.chdir(tmp_path / "test_data")
        return ErtConfig.from_file(config_file)

    return copy_case


@pytest.fixture
def poly_case(setup_case):
    return setup_case("poly_example", "poly.ert")


@pytest.fixture
def snake_oil_case_storage(copy_snake_oil_case_storage):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConfigWarning)
        # Avoiding ConfigWarning on SUMMARY key with no known forward model
        return ErtConfig.from_file("snake_oil.ert")


@pytest.fixture
def symlinked_snake_oil_case_storage(symlink_snake_oil_case_storage):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConfigWarning)
        # Avoiding ConfigWarning on SUMMARY key with no known forward model
        return ErtConfig.from_file("snake_oil.ert")


@pytest.fixture
def symlinked_heat_equation_storage_es(symlink_heat_equation_storage_es):
    return ErtConfig.from_file("config.ert")


@pytest.fixture
def symlinked_heat_equation_storage_esmda(symlink_heat_equation_storage_esmda):
    return ErtConfig.from_file("config.ert")


@pytest.fixture
def symlinked_heat_equation_storage_enif(symlink_heat_equation_storage_enif):
    return ErtConfig.from_file("config.ert")


@pytest.fixture
def snake_oil_case(setup_case):
    return setup_case("snake_oil", "snake_oil.ert")


@pytest.fixture
def minimum_case(use_tmpdir):
    Path("minimum_config").write_text("NUM_REALIZATIONS 1", encoding="utf-8")
    return ErtConfig.from_file("minimum_config")


@pytest.fixture(name="copy_case")
def fixture_copy_case(tmp_path_factory, source_root: Path, monkeypatch):
    def _copy_case(path):
        tmp_path = tmp_path_factory.mktemp(path.replace("/", "-"))
        shutil.copytree(
            source_root / "test-data" / "ert" / path,
            tmp_path / "test_data",
            ignore=shutil.ignore_patterns("storage", "poly_out"),
        )
        monkeypatch.chdir(tmp_path / "test_data")

    return _copy_case


def _create_design_matrix(filename, design_sheet_df, default_sheet_df=None):
    with Workbook(filename) as wb:
        design_sheet_df.write_excel(wb, worksheet="DesignSheet")
        if default_sheet_df is not None:
            default_sheet_df.write_excel(
                wb, worksheet="DefaultSheet", include_header=False
            )


@pytest.fixture
def copy_poly_case(copy_case):
    copy_case("poly_example")
    with Path("poly.ert").open("a", encoding="utf-8") as fh:
        fh.write(f"QUEUE_OPTION LOCAL MAX_RUNNING {local_max_running()}\n")


@pytest.fixture
def copy_poly_case_with_design_matrix(copy_case):
    def _create_poly_design_case(design_dict, default_list):
        copy_case("poly_example")
        num_realizations = len(design_dict["REAL"])
        _create_design_matrix(
            "poly_design.xlsx",
            pl.DataFrame(design_dict),
            pl.DataFrame(default_list, orient="row"),
        )
        Path("poly.ert").write_text(
            dedent(
                f"""\
                    QUEUE_OPTION LOCAL MAX_RUNNING {local_max_running()}
                    RUNPATH poly_out/realization-<IENS>/iter-<ITER>
                    NUM_REALIZATIONS {num_realizations}
                    MIN_REALIZATIONS 1
                    GEN_DATA POLY_RES RESULT_FILE:poly.out
                    DESIGN_MATRIX poly_design.xlsx DEFAULT_SHEET:DefaultSheet
                    INSTALL_JOB poly_eval POLY_EVAL
                    FORWARD_MODEL poly_eval
                    OBS_CONFIG observations
                    """
            ),
            encoding="utf-8",
        )

        poly_py = Path("poly_eval.py")
        poly_py.write_text(
            dedent(
                """\
                    #!/usr/bin/env python
                    import json

                    def _load_coeffs(filename):
                        with open(filename, encoding="utf-8") as f:
                            return json.load(f)

                    def _evaluate(coeffs, x):
                        return (coeffs["a"]["value"] * x**2 +
                                coeffs["b"]["value"] * x + coeffs["c"]["value"])

                    if __name__ == "__main__":
                        coeffs = _load_coeffs("parameters.json")
                        output = [_evaluate(coeffs, x) for x in range(10)]
                        with open("poly.out", "w", encoding="utf-8") as f:
                            f.write("\\n".join(map(str, output)))
                    """
            ),
            encoding="utf-8",
        )

        poly_py.chmod(
            poly_py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )

    return _create_poly_design_case


@pytest.fixture
def copy_snake_oil_field(copy_case):
    copy_case("snake_oil")
    with Path("snake_oil_field.ert").open("a", encoding="utf-8") as fh:
        fh.write(f"QUEUE_OPTION LOCAL MAX_RUNNING {local_max_running()}\n")


@pytest.fixture
def copy_snake_oil_case(copy_case):
    copy_case("snake_oil")
    with Path("snake_oil.ert").open("a", encoding="utf-8") as fh:
        fh.write(f"QUEUE_OPTION LOCAL MAX_RUNNING {local_max_running()}\n")


@pytest.fixture
def copy_heat_equation(copy_case):
    copy_case("heat_equation")
    with Path("config.ert").open("a", encoding="utf-8") as fh:
        fh.write(f"QUEUE_OPTION LOCAL MAX_RUNNING {local_max_running()}\n")


@pytest.fixture(scope="session")
def waterflood_case(tmp_path_factory, source_root: Path) -> Callable[[], Path]:
    def _copy() -> Path:
        case = tmp_path_factory.mktemp("waterflood") / "test_data"
        shutil.copytree(
            source_root / "test-data" / "ert" / "waterflood",
            case,
            ignore=shutil.ignore_patterns("storage"),
        )
        with (case / "config.ert").open("a", encoding="utf-8") as fh:
            fh.write(f"QUEUE_OPTION LOCAL MAX_RUNNING {local_max_running()}\n")
        return case

    return _copy


@pytest.fixture
def copy_waterflood(waterflood_case, monkeypatch):
    monkeypatch.chdir(waterflood_case())


@pytest.fixture(
    name="copy_snake_oil_case_storage",
    params=[
        pytest.param(0, marks=pytest.mark.xdist_group(name="snake_oil_case_storage"))
    ],
)
def fixture_copy_snake_oil_case_storage(_shared_snake_oil_case, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(_shared_snake_oil_case, "test_data")
    monkeypatch.chdir("test_data")


@pytest.fixture
def symlink_snake_oil_case_storage(_shared_snake_oil_case, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("test_data").symlink_to(_shared_snake_oil_case)
    monkeypatch.chdir("test_data")


@pytest.fixture
def symlink_heat_equation_storage_es(_shared_heat_equation_es, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("heat_equation").symlink_to(_shared_heat_equation_es)
    monkeypatch.chdir("heat_equation")


@pytest.fixture
def symlink_heat_equation_storage_esmda(
    _shared_heat_equation_esmda, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    Path("heat_equation").symlink_to(_shared_heat_equation_esmda)
    monkeypatch.chdir("heat_equation")


@pytest.fixture
def symlink_heat_equation_storage_enif(
    _shared_heat_equation_enif, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    Path("heat_equation_enif").symlink_to(_shared_heat_equation_enif)
    monkeypatch.chdir("heat_equation_enif")


@pytest.fixture
def copy_minimum_case(copy_case):
    copy_case("simple_config")


@pytest.fixture(scope="session", autouse=True)
def hide_window(request):
    if request.config.getoption("--show-gui"):
        yield
        return

    old_value = os.environ.get("QT_QPA_PLATFORM")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    yield
    if old_value is None:
        os.environ.pop("QT_QPA_PLATFORM", None)
    else:
        os.environ["QT_QPA_PLATFORM"] = old_value


@pytest.fixture
def _qt_excepthook(monkeypatch):
    """Hook into Python's unhandled exception handler and quit Qt if it's
    running. This will prevent a stall in the event that a Python exception
    occurs inside a Qt slot.

    """
    next_excepthook = sys.excepthook

    def excepthook(cls, exc, tb):
        if app := QApplication.instance():
            app.quit()
        next_excepthook(cls, exc, tb)

    monkeypatch.setattr(sys, "excepthook", excepthook)


def _assert_run_completed(config_file: str):
    # ctrl-c can interrupt run_cli, and the KeyboardInterrupt is swallowed
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConfigWarning)
        ens_path = ErtConfig.from_file(config_file).ens_path
    with open_storage(ens_path, mode="r") as storage:
        ensembles = list(storage.ensembles)
        incomplete = [
            (ensemble.name, realization)
            for ensemble in ensembles
            for realization, states in enumerate(ensemble.get_ensemble_state())
            if RealizationStorageState.RESPONSES_LOADED not in states
        ]
    if not ensembles or incomplete:
        raise RuntimeError(
            "run did not complete, missing responses for "
            f"(ensemble, realization): {incomplete}"
        )


def _run_snake_oil(source_root: Path, monkeypatch: pytest.MonkeyPatch):
    shutil.copytree(source_root / "test-data" / "ert" / "snake_oil", "test_data")
    monkeypatch.chdir("test_data")
    with fileinput.input("snake_oil.ert", inplace=True) as fin:
        for line in fin:
            if "NUM_REALIZATIONS 25" in line:
                print("NUM_REALIZATIONS 5", end="")
            else:
                print(line, end="")

    parser = ArgumentParser(prog="test_main")
    parsed = ert_parser(
        parser,
        [
            ENSEMBLE_EXPERIMENT_MODE,
            "--disable-monitoring",
            "--current-ensemble",
            "default_0",
            "snake_oil.ert",
        ],
    )

    run_cli(parsed)

    _assert_run_completed("snake_oil.ert")


def _run_heat_equation(
    source_root: Path, run_mode, monkeypatch: pytest.MonkeyPatch, *extra_args: str
):
    shutil.copytree(source_root / "test-data" / "ert" / "heat_equation", "test_data")
    monkeypatch.chdir("test_data")
    with Path("config.ert").open("a", encoding="utf-8") as fh:
        fh.write(f"QUEUE_OPTION LOCAL MAX_RUNNING {local_max_running()}\n")
    parser = ArgumentParser(prog="test_main")
    parsed = ert_parser(
        parser,
        [
            run_mode,
            *extra_args,
            "--disable-monitoring",
            "config.ert",
        ],
    )

    run_cli(parsed)
    _assert_run_completed("config.ert")


def _populate_cache_once(
    cache_path: Path, monkeypatch: pytest.MonkeyPatch, populate: Callable[[], None]
) -> Path:
    """Run populate in cache_path unless an earlier run completed there.

    A marker file is only written after populate succeeds, so a run that was
    interrupted or failed is discarded instead of being served from the cache.
    """
    completed_marker = cache_path / ".populated"
    if not completed_marker.exists():
        for leftover in cache_path.iterdir():
            if leftover.is_dir():
                shutil.rmtree(leftover)
            else:
                leftover.unlink()
        monkeypatch.chdir(cache_path)
        populate()
        completed_marker.touch()
    monkeypatch.chdir(cache_path / "test_data")
    return Path.cwd()


@pytest.fixture
def _shared_snake_oil_case(request, monkeypatch, source_root: Path):
    """This fixture will run the snake_oil case to populate storage,
    this is quite slow, but the results will be cached. If something comes
    out of sync, clear the cache and start again.
    """
    cache_path = request.config.cache.mkdir(
        "snake_oil_data" + os.environ.get("PYTEST_XDIST_WORKER", "")
    )
    return _populate_cache_once(
        cache_path, monkeypatch, lambda: _run_snake_oil(source_root, monkeypatch)
    )


@pytest.fixture
def _shared_heat_equation_es(request, monkeypatch, source_root: Path):
    """This fixture will run the heat_equation case to populate storage,
    this is quite slow, but the results will be cached. If something comes
    out of sync, clear the cache and start again.
    """
    cache_path = request.config.cache.mkdir(
        "heat_equation_data_es" + os.environ.get("PYTEST_XDIST_WORKER", "")
    )
    return _populate_cache_once(
        cache_path,
        monkeypatch,
        lambda: _run_heat_equation(
            source_root, ES_MDA_MODE, monkeypatch, "--single-update"
        ),
    )


@pytest.fixture
def _shared_heat_equation_esmda(request, monkeypatch, source_root: Path):
    """This fixture will run the heat_equation case to populate storage,
    this is quite slow, but the results will be cached. If something comes
    out of sync, clear the cache and start again.
    """
    cache_path = request.config.cache.mkdir(
        "heat_equation_data_esmda" + os.environ.get("PYTEST_XDIST_WORKER", "")
    )
    return _populate_cache_once(
        cache_path,
        monkeypatch,
        lambda: _run_heat_equation(source_root, ES_MDA_MODE, monkeypatch),
    )


@pytest.fixture
def _shared_heat_equation_enif(request, monkeypatch, source_root: Path):
    """This fixture will run the heat_equation case to populate storage,
    this is quite slow, but the results will be cached. If something comes
    out of sync, clear the cache and start again.
    """
    cache_path = request.config.cache.mkdir(
        "heat_equation_data_enif" + os.environ.get("PYTEST_XDIST_WORKER", "")
    )
    return _populate_cache_once(
        cache_path,
        monkeypatch,
        lambda: _run_heat_equation(source_root, ENIF_MODE, monkeypatch),
    )


@pytest.fixture
def storage(tmp_path):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        yield storage


@pytest.fixture
def new_ensemble(storage):
    experiment_id = storage.create_experiment()
    return storage.create_ensemble(
        experiment_id, name="new_ensemble", ensemble_size=100
    )


@pytest.fixture
def snake_oil_storage(snake_oil_case_storage):
    with open_storage(snake_oil_case_storage.ens_path, mode="w") as storage:
        yield storage


@pytest.fixture
def snake_oil_default_storage(snake_oil_case_storage):
    with open_storage(snake_oil_case_storage.ens_path) as storage:
        experiment = storage.get_experiment_by_name("ensemble-experiment")
        yield experiment.get_ensemble_by_name("default_0")


@pytest.fixture(scope="session")
def block_storage_path(source_root: Path):
    path = source_root / "test-data" / "ert" / "block_storage" / "snake_oil"
    if not path.is_dir():
        pytest.skip(
            "'test-data/ert/block_storage' has not been checked out.\n"
            "Make sure you have git-lfs installed and run: "
            "git submodule update --init --recursive"
        )
    return path.parent


@pytest.fixture(autouse=True)
def no_hostname_on_mac(monkeypatch):
    def mock_get_machine_name() -> str:
        return "localhost"

    if sys.platform != "linux":
        monkeypatch.setattr(
            "ert.ensemble_evaluator.evaluator.get_machine_name", mock_get_machine_name
        )


@pytest.fixture(scope="session", autouse=True)
def set_multiprocessing_method():
    if (
        sys.platform == "linux"
        and multiprocessing.get_start_method(allow_none=True) != "forkserver"
    ):
        multiprocessing.set_start_method("forkserver")


@pytest.fixture
def file_context_token():
    def _file_context_token(obs_type="SUMMARY_OBSERVATION"):
        return FileContextToken(
            Token(type="foo", line=2, column=5, end_column=13, value=obs_type),
            "observations.txt",
        )

    return _file_context_token


original_open = open
original_io_open = io.open
original_stat = os.stat
original_pl_read_csv = pl.read_csv
original_pl_read_parquet = pl.read_parquet
original_np_loadtxt = np.loadtxt


@pytest.fixture
def mocked_files(mocker):
    mocked_files = {}

    def _fresh_buffer(data):
        if isinstance(data, bytes):
            return BytesIO(data)
        return StringIO(data)

    def mock_open(*args, **kwargs):
        path = args[0] if args else kwargs.get("file")
        data = mocked_files.get(str(path))
        if data is not None:
            return _fresh_buffer(data)
        return original_open(*args, **kwargs)

    def mock_io_open(*args, **kwargs):
        path = args[0] if args else kwargs.get("file")
        data = mocked_files.get(str(path))
        if data is not None:
            return _fresh_buffer(data)
        return original_io_open(*args, **kwargs)

    def mock_stat(*args, **kwargs):
        path = args[0] if args else kwargs.get("path")
        if str(path) in mocked_files:
            return os.stat_result([0x777, *([1] * 10)])
        return original_stat(*args, **kwargs)

    def mock_pl_read_csv(*args, **kwargs):
        path = args[0] if args else kwargs.get("source")
        data = mocked_files.get(str(path))
        if data is not None:
            new_kwargs = {**kwargs}
            new_kwargs.pop("source", None)
            return original_pl_read_csv(_fresh_buffer(data), *args[1:], **new_kwargs)
        return original_pl_read_csv(*args, **kwargs)

    def mock_pl_read_parquet(*args, **kwargs):
        path = args[0] if args else kwargs.get("source")
        data = mocked_files.get(str(path))
        if data is not None:
            new_kwargs = {**kwargs}
            new_kwargs.pop("source", None)
            if isinstance(data, str):
                data = data.encode()
            return original_pl_read_parquet(BytesIO(data), *args[1:], **new_kwargs)
        return original_pl_read_parquet(*args, **kwargs)

    def mock_np_loadtxt(*args, **kwargs):
        path = args[0] if args else kwargs.get("fname")
        data = mocked_files.get(str(path))
        if data is not None:
            new_kwargs = {**kwargs}
            new_kwargs.pop("fname", None)
            return original_np_loadtxt(_fresh_buffer(data), *args[1:], **new_kwargs)
        return original_np_loadtxt(*args, **kwargs)

    mocker.patch("builtins.open", mock_open)
    mocker.patch("io.open", mock_io_open)
    mocker.patch("os.stat", mock_stat)
    mocker.patch("polars.read_csv", mock_pl_read_csv)
    mocker.patch("polars.read_parquet", mock_pl_read_parquet)
    mocker.patch("numpy.loadtxt", mock_np_loadtxt)

    return mocked_files


@pytest.fixture
def mock_resfo_file(mocked_files):
    def inner(filename, contents):
        buffer = BytesIO()
        resfo.write(buffer, contents)
        mocked_files[filename] = buffer.getvalue()

    return inner


@pytest.fixture
def install_plugin(tmp_path, monkeypatch):
    """Installs python source as an ert plugin for the ERT server that run_cli
    starts and, unless server_only is given, for this process.

    The server imports the module when it loads its plugins, so a server_only
    module can also patch code that runs in the server.
    """
    imported_modules = []

    def install(module_name: str, source: str, *, server_only: bool = False) -> None:
        site_packages = tmp_path / (
            "server-site-packages" if server_only else "site-packages"
        )
        dist_info = site_packages / f"{module_name}-1.0.dist-info"
        dist_info.mkdir(parents=True)
        (site_packages / f"{module_name}.py").write_text(
            dedent(source), encoding="utf-8"
        )
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {module_name}\nVersion: 1.0\n",
            encoding="utf-8",
        )
        (dist_info / "entry_points.txt").write_text(
            f"[ert]\n{module_name} = {module_name}\n", encoding="utf-8"
        )
        monkeypatch.setenv("PYTHONPATH", str(site_packages), prepend=os.pathsep)
        if not server_only:
            monkeypatch.syspath_prepend(site_packages)
            imported_modules.append(module_name)

    yield install
    for module_name in imported_modules:
        sys.modules.pop(module_name, None)
