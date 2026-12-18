import asyncio
import contextlib
import fileinput
import json
import logging
import os
import signal
import stat
import sys
import time
import warnings
from pathlib import Path
from queue import SimpleQueue
from textwrap import dedent
from unittest.mock import Mock, patch

import httpx
import numpy as np
import polars as pl
import pytest
import xtgeo
from psutil import (
    STATUS_ZOMBIE,
    NoSuchProcess,
    Popen,
    Process,
    ZombieProcess,
    wait_procs,
)

import _ert.threading
from ert.cli.main import ErtCliError
from ert.cli.monitor import Monitor
from ert.config import ConfigValidationError, ConfigWarning, ErtConfig
from ert.ensemble_evaluator import ConnectionLostEvent, EndEvent, WarningEvent
from ert.mode_definitions import (
    ENIF_MODE,
    ENSEMBLE_EXPERIMENT_MODE,
    ES_MDA_MODE,
    TEST_RUN_MODE,
)
from ert.run_models.event import WorkflowEvent
from ert.sample_prior import sample_prior
from ert.services import ErtClient, ErtServerController
from ert.services.ert_server_controller import ErtServerContext
from ert.storage import open_storage

from . import run_cli as cli_test_helper
from .run_cli import TEST_SERVER_PORT_RANGE, read_server_log, run_cli


@pytest.mark.parametrize("with_plugins", [False, True])
@pytest.mark.parametrize(
    ("extra_args", "expected_ports"),
    [
        ([], range(20000, 22000)),
        (["--ports", "30000-30001"], range(30000, 30002)),
    ],
)
def test_that_cli_test_helpers_apply_default_ports_and_preserve_explicit_ports(
    tmp_path, monkeypatch, with_plugins, extra_args, expected_ports
):
    config = tmp_path / "test.ert"
    config.touch()
    runner = Mock()
    monkeypatch.setattr(cli_test_helper, "cli_runner", runner)
    args = [TEST_RUN_MODE, *extra_args, str(config)]

    if with_plugins:
        cli_test_helper.run_cli_with_pm(args)
    else:
        cli_test_helper.run_cli(*args)

    assert runner.call_args.args[0].ports == expected_ports


def test_test_run_on_lsf_configuration_works_with_no_errors(tmp_path):
    (tmp_path / "test.ert").write_text(
        "NUM_REALIZATIONS 1\nQUEUE_SYSTEM LSF", encoding="utf-8"
    )
    run_cli(TEST_RUN_MODE, "--disable-monitoring", str(tmp_path / "test.ert"))


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(ES_MDA_MODE),
        pytest.param(ENIF_MODE),
    ],
)
@pytest.mark.usefixtures("copy_poly_case")
def test_that_the_cli_raises_exceptions_when_parameters_are_missing(mode):
    with (
        Path("poly.ert").open(encoding="utf-8") as fin,
        Path("poly-no-gen-kw.ert").open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            if "GEN_KW" not in line:
                fout.write(line)

    with pytest.raises(
        ErtCliError,
        match="No parameters to update as no GEN_KW, FIELD or SURFACE "
        "parameters are configured!",
    ):
        run_cli(
            mode,
            "--disable-monitoring",
            "poly-no-gen-kw.ert",
            "--target-ensemble",
            "testensemble-%d",
        )


def test_that_the_cli_raises_exceptions_when_config_is_missing_for_api(
    capsys: pytest.CaptureFixture[str],
):
    with pytest.raises(SystemExit, match="2"):
        run_cli("api")
    assert "the following arguments are required: config" in capsys.readouterr().err


@pytest.mark.usefixtures("copy_poly_case")
def test_that_the_cli_raises_exceptions_when_no_weight_provided_for_es_mda():
    with pytest.raises(
        ErtCliError,
        match="Invalid weights: 0",
    ):
        run_cli(
            ES_MDA_MODE,
            "--disable-monitoring",
            "poly.ert",
            "--target-ensemble",
            "testensemble-%d",
            "--weights",
            "0",
        )


@pytest.mark.usefixtures("copy_poly_case")
def test_that_es_mda_arguments_are_forwarded_to_the_ert_server():
    run_cli(
        ES_MDA_MODE,
        "--disable-monitoring",
        "--realizations",
        "1,2,4,8,16",
        "--weights",
        "1",
        "--target-ensemble",
        "served-%d",
        "--experiment-name",
        "served-es-mda",
        "poly.ert",
    )

    with open_storage("storage", "r") as storage:
        experiment = storage.get_experiment_by_name("served-es-mda")
        ensembles = sorted(
            experiment.ensembles, key=lambda ensemble: ensemble.iteration
        )
        assert [ensemble.name for ensemble in ensembles] == ["served-0", "served-1"]
        assert experiment.relative_weights == "1"
        for ensemble in ensembles:
            assert np.flatnonzero(
                ensemble.get_realization_mask_with_responses()
            ).tolist() == [1, 2, 4, 8, 16]


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit, OSError])
def test_that_interrupting_the_cli_cancels_the_experiment_on_the_server(
    monkeypatch,
    interrupt: type[BaseException],
):
    interrupted_monitor = Mock(side_effect=interrupt)
    monkeypatch.setattr(Monitor, "monitor", interrupted_monitor)

    run_cli(ENSEMBLE_EXPERIMENT_MODE, "poly.ert")

    event_queue = interrupted_monitor.call_args.args[0]
    events = []
    while not event_queue.empty():
        events.append(event_queue.get_nowait())
    assert isinstance(events[-1], EndEvent)
    assert events[-1].failed
    assert "cancelled" in events[-1].msg


def test_that_sigint_to_cli_process_group_cancels_the_forward_model(tmp_path: Path):
    (tmp_path / "JOB").write_text("EXECUTABLE long_running.py\n", encoding="utf-8")
    script = tmp_path / "long_running.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os\n"
        "import time\n"
        "from pathlib import Path\n"
        "Path('ready.tmp').write_text(str(os.getpid()))\n"
        "Path('ready.tmp').rename('ready')\n"
        "time.sleep(120)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    (tmp_path / "test.ert").write_text(
        "QUEUE_SYSTEM LOCAL\n"
        "NUM_REALIZATIONS 1\n"
        "RUNPATH run/realization-<IENS>/iter-<ITER>\n"
        "INSTALL_JOB LONG_RUNNING JOB\n"
        "FORWARD_MODEL LONG_RUNNING\n",
        encoding="utf-8",
    )
    ready = tmp_path / "run/realization-0/iter-0/ready"
    output = tmp_path / "cli-output.txt"
    processes: list[Process] = []
    with output.open("w+", encoding="utf-8") as log:
        cli = Popen(
            ["ert", TEST_RUN_MODE, "--ports", TEST_SERVER_PORT_RANGE, "test.ert"],
            cwd=tmp_path,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 60
            while (
                not ready.exists()
                and cli.poll() is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.1)
            log.flush()
            assert ready.exists(), output.read_text(encoding="utf-8")
            processes = cli.children(recursive=True)
            server = next(
                process
                for process in processes
                if any("_ert_server_main.py" in arg for arg in process.cmdline())
            )
            forward_model = Process(int(ready.read_text(encoding="utf-8")))
            assert forward_model in processes
            assert os.getpgid(cli.pid) == cli.pid == os.getpgid(server.pid)
            assert os.getpgid(forward_model.pid) != cli.pid

            os.killpg(cli.pid, signal.SIGINT)
            cli.wait(timeout=45)
            deadline = time.monotonic() + 10
            alive = [server, forward_model]
            while time.monotonic() < deadline:
                alive = []
                for process in (server, forward_model):
                    with contextlib.suppress(NoSuchProcess):
                        if process.is_running() and process.status() != STATUS_ZOMBIE:
                            alive.append(process)
                if not alive:
                    break
                time.sleep(0.1)
            log.flush()
            cli_output = output.read_text(encoding="utf-8")
            assert not alive, f"Processes still running: {alive}\n{cli_output}"
            assert cli.returncode == 0, cli_output
            assert "Killing simulations..." in cli_output
        finally:
            with contextlib.suppress(NoSuchProcess):
                processes.extend(cli.children(recursive=True))
            killed = []
            for process in reversed(processes):
                with contextlib.suppress(NoSuchProcess):
                    if process.is_running() and process.status() != STATUS_ZOMBIE:
                        process.kill()
                        killed.append(process)
            with contextlib.suppress(NoSuchProcess):
                if cli.is_running():
                    cli.kill()
            cli.wait(timeout=10)
            wait_procs(killed, timeout=10)


@pytest.mark.usefixtures("use_tmpdir")
def test_that_unreadable_field_init_file_gives_permission_error():
    xtgeo.create_box_grid(dimension=(2, 2, 2)).to_file("CASE.EGRID", "egrid")
    Path("permx0.grdecl").write_text(
        "PERMX\n" + " ".join(["1.0"] * 8) + " /\n", encoding="utf-8"
    )
    Path("permx0.grdecl").chmod(0o000)
    Path("config.ert").write_text(
        dedent(
            """\
            NUM_REALIZATIONS 1
            GRID CASE.EGRID
            FIELD PERMX PARAMETER permx.grdecl INIT_FILES:permx<IENS>.grdecl
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ErtCliError, match="Permission denied:"):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "config.ert")


def test_that_non_existent_forward_init_surface_file_fails_gracefully(
    tmp_path,
):
    nx = 5
    ny = 10
    xtgeo.RegularSurface(
        ncol=nx,
        nrow=ny,
        xinc=1.0,
        yinc=1.0,
        values=np.random.default_rng().standard_normal(size=(nx, ny)),
    ).to_file(tmp_path / "surf_init_0.irap", fformat="irap_binary")
    parameter_name = "TOP"
    (config_file := tmp_path / "config.ert").write_text(f"""
        NUM_REALIZATIONS 1
        SURFACE {parameter_name}\
                INIT_FILES:surf_init_<IENS>.irap\
                OUTPUT_FILE:surf_updated.irap\
                BASE_SURFACE:surf_init_0.irap\
                FORWARD_INIT:True
        """)
    with pytest.raises(
        ErtCliError, match=f"Failed to initialize parameter {parameter_name!r}"
    ):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", str(config_file))


@pytest.mark.usefixtures("use_tmpdir")
def test_that_unreadable_observation_config_gives_config_validation_error():
    config_file_name = "config.ert"
    observation_config_abs_path = Path.cwd() / "observations.txt"
    Path(config_file_name).write_text(
        "NUM_REALIZATIONS 1\nOBS_CONFIG observations.txt\n", encoding="utf-8"
    )
    observation_config_abs_path.write_text("", encoding="utf-8")
    observation_config_abs_path.chmod(0o000)

    with pytest.raises(
        ConfigValidationError,
        match=f'File "{observation_config_abs_path}" '
        f"is not readable; please check read access.",
    ):
        run_cli(TEST_RUN_MODE, config_file_name)


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(ES_MDA_MODE),
    ],
)
@pytest.mark.usefixtures("copy_poly_case")
def test_that_successful_realizations_less_than_minimum_realizations_fails_gracefully(
    mode,
):
    with (
        Path("poly.ert").open(encoding="utf-8") as fin,
        Path("failing_realizations.ert").open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            if "MIN_REALIZATIONS" in line:
                fout.write("MIN_REALIZATIONS 2\n")
            elif "NUM_REALIZATIONS" in line:
                fout.write("NUM_REALIZATIONS 2\n")
            else:
                fout.write(line)
        fout.write(
            dedent(
                """
            INSTALL_JOB failing_fm FAILING_FM
            FORWARD_MODEL failing_fm
            """
            )
        )
    Path("FAILING_FM").write_text("EXECUTABLE failing_fm.py", encoding="utf-8")
    Path("failing_fm.py").write_text(
        "#!/usr/bin/env python3\nraise RuntimeError('fm failed')", encoding="utf-8"
    )
    Path("failing_fm.py").chmod(0o755)

    with pytest.raises(
        ErtCliError,
        match="Number of successful realizations",
    ):
        run_cli(mode, "--disable-monitoring", "failing_realizations.ert")


@pytest.fixture
def setenv_config(tmp_path):
    config = tmp_path / "test.ert"

    # Given that environment variables are set in the config
    config.write_text(
        """
        NUM_REALIZATIONS 1
        SETENV FIRST first:$PATH
        SETENV SECOND $MYVAR
        SETENV MYVAR foo
        SETENV THIRD  TheThirdValue
        SETENV FOURTH fourth:$MYVAR
        INSTALL_JOB ECHO ECHO.txt
        FORWARD_MODEL ECHO
        """,
        encoding="utf-8",
    )
    run_script = tmp_path / "run.py"
    run_script.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        'print(os.environ["FIRST"])\n'
        'print(os.environ["SECOND"])\n'
        'print(os.environ["THIRD"])\n'
        'print(os.environ["FOURTH"])\n',
        encoding="utf-8",
    )
    Path(run_script).chmod(0o755)

    (tmp_path / "ECHO.txt").write_text(
        dedent(
            """
        EXECUTABLE run.py
        """
        )
    )
    return config


expected_vars = {
    "FIRST": "first:$PATH",
    "SECOND": "$MYVAR",
    "MYVAR": "foo",
    "THIRD": "TheThirdValue",
    "FOURTH": "fourth:$MYVAR",
}


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_setenv_config_is_parsed_correctly(setenv_config):
    config = ErtConfig.from_file(str(setenv_config))
    # then res config should read the SETENV as is
    assert config.env_vars == expected_vars


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_that_setenv_sets_environment_variables_in_steps(setenv_config):
    # When running the jobs
    run_cli(
        TEST_RUN_MODE,
        "--disable-monitoring",
        str(setenv_config),
    )

    # Then the environment variables are put into jobs.json
    with Path("simulations/realization-0/iter-0/jobs.json").open(encoding="utf-8") as f:
        data = json.load(f)
        global_env = data["global_environment"]
        for key in ["_ERT_ENSEMBLE_ID", "_ERT_EXPERIMENT_ID"]:
            assert key in global_env
        assert global_env["_ERT_SIMULATION_MODE"] == TEST_RUN_MODE
        assert {key: global_env.get(key) for key in expected_vars} == expected_vars

    path = os.environ["PATH"]

    # and then fm_dispatch should expand the variables on the compute side
    with Path("simulations/realization-0/iter-0/ECHO.stdout.0").open(
        encoding="utf-8"
    ) as f:
        lines = f.readlines()
        assert len(lines) == 4
        # the compute-nodes path is the same since it's running locally,
        # so we can test that we can prepend to it
        assert lines[0].strip() == f"first:{path}"
        # MYVAR is not set in the compyte node yet, so it should not be expanded
        assert lines[1].strip() == "$MYVAR"
        # THIRD is just a simple value
        assert lines[2].strip() == "TheThirdValue"
        # now MYVAR now set, so should be expanded inside the value of FOURTH
        assert lines[3].strip() == "fourth:foo"


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize(
    (
        "workflow_job_config_content",
        "file_extension",
        "script_content",
        "expect_stopped",
    ),
    [
        pytest.param(
            dedent(
                """
                    STOP_ON_FAIL True

                    EXECUTABLE failing_script.sh
                """
            ),
            "sh",
            dedent(
                """\
                    #!/bin/bash
                    set -e
                    ekho helo wordl
                """
            ),
            True,
            id="external_bash_script__stop_on_fail_enabled",
        ),
        pytest.param(
            dedent(
                """
                   STOP_ON_FAIL False

                   EXECUTABLE failing_script.sh
                """
            ),
            "sh",
            dedent(
                """\
                   #!/bin/bash
                   set -e
                   ekho helo wordl
               """
            ),
            False,
            id="external_bash_script__stop_on_fail_disabled",
        ),
        pytest.param(
            dedent(
                """

                    EXECUTABLE failing_script.sh
                """
            ),
            "sh",
            dedent(
                """\
                    #!/bin/bash
                    set -e
                    ekho helo wordl
                """
            ),
            False,
            id="external_bash_script__stop_on_fail_disabled_by_default",
        ),
        pytest.param(
            dedent(
                """
                    INTERNAL True
                    SCRIPT failing_script.py
                """
            ),
            "py",
            dedent(
                """
                    from ert import ErtScript
                    class AScript(ErtScript):

                        def run(self):
                            assert False, "failure"
                """
            ),
            False,
            id="internal_python_script__stop_on_fail_disabled_by_default",
        ),
        pytest.param(
            dedent(
                """
                    INTERNAL True
                    SCRIPT failing_script.py
                    STOP_ON_FAIL False
                """
            ),
            "py",
            dedent(
                """
                    from ert import ErtScript
                    class AScript(ErtScript):

                        def run(self):
                            assert False, "failure"
                """
            ),
            False,
            id="internal_python_script__stop_on_failed_disabled",
        ),
        pytest.param(
            dedent(
                """
                    INTERNAL True
                    SCRIPT failing_script.py
                    STOP_ON_FAIL True
                """
            ),
            "py",
            dedent(
                """
                    from ert import ErtScript
                    class AScript(ErtScript):

                        def run(self):
                            assert False, "failure"

                """
            ),
            True,
            id="internal_python_script__stop_on_failed_enabled_in_config",
        ),
        pytest.param(
            dedent(
                """
                    INTERNAL True
                    SCRIPT failing_script.py
                """
            ),
            "py",
            dedent(
                """
                    from ert import ErtScript
                    class AScript(ErtScript):
                        stop_on_fail = True
                        def run(self):
                            assert False, "failure"

                """
            ),
            True,
            id="internal_python_script__stop_on_fail_enabled_in_script",
        ),
        pytest.param(
            dedent(
                """
                    INTERNAL True
                    SCRIPT failing_script.py
                """
            ),
            "py",
            dedent(
                """
                    from ert import ErtScript
                    class AScript(ErtScript):
                        stop_on_fail = False
                        def run(self):
                            assert False, "failure"

                """
            ),
            False,
            id="internal_python_script__stop_on_fail_disabled_in_script",
        ),
    ],
)
def test_that_stop_on_fail_workflow_jobs_stop_ert(
    workflow_job_config_content,
    file_extension,
    script_content,
    expect_stopped,
    monkeypatch,
):
    script = Path(f"failing_script.{file_extension}")
    monkeypatch.setattr(_ert.threading, "_can_raise", False)

    Path("failing_job").write_text(workflow_job_config_content, encoding="utf-8")

    script.write_text(script_content, encoding="utf-8")

    script.chmod(script.stat().st_mode | 0o111)

    Path("dump_failing_workflow").write_text("failjob", encoding="utf-8")

    with Path("poly.ert").open(mode="a", encoding="utf-8") as fh:
        fh.write(
            dedent(
                """
                   LOAD_WORKFLOW_JOB failing_job failjob
                   LOAD_WORKFLOW dump_failing_workflow wffail
                   HOOK_WORKFLOW wffail POST_SIMULATION
                """
            )
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConfigWarning)
        if expect_stopped:
            with pytest.raises(
                Exception, match=r"Workflow job .* failed: "
            ) as exc_info:
                run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")
            assert "Traceback" not in str(exc_info.value)
            assert len(str(exc_info.value).strip().splitlines()) == 1
        else:
            run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")


@pytest.mark.usefixtures("copy_poly_case")
def test_that_workflow_output_is_written_to_experiment_in_storage():
    Path("print_job").write_text("EXECUTABLE print_script.sh\n", encoding="utf-8")
    print_sh = Path("print_script.sh")
    print_sh.write_text(
        dedent(
            """\
                #!/bin/bash
                echo hello from the workflow
                echo problem from the workflow >&2
            """
        ),
        encoding="utf-8",
    )
    print_sh.chmod(print_sh.stat().st_mode | 0o111)
    Path("print_workflow").write_text("printjob\n", encoding="utf-8")

    with Path("poly.ert").open(mode="a", encoding="utf-8") as fh:
        fh.write(
            dedent(
                """
                   LOAD_WORKFLOW_JOB print_job printjob
                   LOAD_WORKFLOW print_workflow wfprint
                   HOOK_WORKFLOW wfprint PRE_SIMULATION
                """
            )
        )

    run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    with open_storage("storage", "r") as storage:
        (experiment,) = storage.experiments
        (line,) = experiment.workflow_events_path.read_text(
            encoding="utf-8"
        ).splitlines()
    event = WorkflowEvent.model_validate_json(line)
    assert event.hook == "PRE_SIMULATION"
    assert event.workflow_name == "wfprint"
    assert event.job_name == "printjob"
    assert event.job_index == 0
    assert event.stdout == "hello from the workflow\n"
    assert event.stderr == "problem from the workflow\n"


@pytest.mark.usefixtures("copy_poly_case")
def test_that_es_mda_on_poly_case_matches_snapshot(snapshot):
    with fileinput.input("poly.ert", inplace=True) as fin:
        for line_nr, line in enumerate(fin):
            if line_nr == 1:
                print("RANDOM_SEED 1234")
            print(line, end="")

    run_cli(
        ES_MDA_MODE,
        "--disable-monitoring",
        "--target-ensemble",
        "iter-%d",
        "--realizations",
        "1,2,4,8,16",
        "poly.ert",
    )

    with open_storage("storage", "r") as storage:
        data: list[pl.DataFrame] = []
        experiment = storage.get_experiment_by_name("es-mda")
        for iter_nr in range(4):
            ensemble = experiment.get_ensemble_by_name(f"iter-{iter_nr}")
            ensemble_data = ensemble.load_scalars()
            ensemble_data = ensemble_data.with_columns(
                pl.lit(f"iter-{iter_nr}").alias("iteration")
            )
            data.append(ensemble_data)
    result = pl.concat(
        data,
    )

    numpy_suffix = ""
    if np.__version__.startswith("1."):
        numpy_suffix = "_numpy1"

    snapshot.assert_match(
        result.write_csv(float_precision=12),
        f"es_mda_integration_snapshot{numpy_suffix}",
    )


@pytest.mark.usefixtures("copy_poly_case")
def test_that_enif_on_poly_case_matches_snapshot(snapshot):
    with fileinput.input("poly.ert", inplace=True) as fin:
        for line_nr, line in enumerate(fin):
            if line_nr == 1:
                print("RANDOM_SEED 1234")
            print(line, end="")

    run_cli(
        ENIF_MODE,
        "--disable-monitoring",
        "poly.ert",
    )

    with open_storage("storage", "r") as storage:
        data: list[pl.DataFrame] = []
        experiment = storage.get_experiment_by_name("enif")
        for iter_nr in range(2):
            ensemble = experiment.get_ensemble_by_name(f"iter-{iter_nr}")
            ensemble_data = ensemble.load_scalars()
            ensemble_data = ensemble_data.with_columns(
                pl.lit(f"iter-{iter_nr}").alias("iteration")
            )
            data.append(ensemble_data)
    result = pl.concat(
        data,
    )
    snapshot.assert_match(result.write_csv(float_precision=5), "enif_snapshot.csv")


def _remove_linestartswith(file_name: str, startswith: str):
    lines = Path(file_name).read_text(encoding="utf-8").split("\n")
    lines = [line for line in lines if not line.startswith(startswith)]
    Path(file_name).write_text("\n".join(lines), encoding="utf-8")


@pytest.mark.parametrize(
    ("mode", "target"),
    [
        pytest.param(ES_MDA_MODE, "iter-%d", id=f"{ES_MDA_MODE}"),
        pytest.param(ENIF_MODE, "target_%d", id=f"{ENIF_MODE}"),
    ],
)
@pytest.mark.usefixtures("copy_poly_case")
def test_cli_does_not_run_update_modes_without_observations(mode, target):
    # Remove observations from config file
    _remove_linestartswith("poly.ert", "OBS_CONFIG")

    with pytest.raises(ErtCliError, match=f"To run {mode}, observations are needed."):
        run_cli(mode, "--disable-monitoring", "--target-ensemble", target, "poly.ert")


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(TEST_RUN_MODE),
        pytest.param(ENSEMBLE_EXPERIMENT_MODE),
    ],
)
@pytest.mark.usefixtures("copy_poly_case")
def test_cli_runs_without_observations_for_non_update_modes(mode):
    # Remove observations from config file
    _remove_linestartswith("poly.ert", "OBS_CONFIG")

    run_cli(mode, "--disable-monitoring", "poly.ert")


def get_default_mock_client() -> Mock:
    client = Mock(spec=ErtClient)
    client.register_ert_experiment.return_value = "registered-config"
    client.get_runmodel_data.return_value = {
        "number_of_existing_runpaths": 0,
        "number_of_active_realizations": 1,
    }
    client.runpath_exists.return_value = False
    return client


@pytest.mark.usefixtures("copy_poly_case")
def test_that_test_run_starts_the_registered_experiment_and_monitors_its_events(
    monkeypatch,
):
    server = Mock(spec=ErtServerController)
    client = get_default_mock_client()
    event_queue = SimpleQueue()
    event_thread = Mock()
    event_thread.is_alive.return_value = False
    client.setup_event_queue_from_ws_endpoint.return_value = event_queue, event_thread
    monitor = Mock(return_value=EndEvent(failed=False, msg=""))
    monkeypatch.setattr(Monitor, "monitor", monitor)

    with (
        patch.object(
            ErtServerController, "init_service", return_value=ErtServerContext(server)
        ),
        patch.object(ErtClient, "get_client", return_value=client),
    ):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    client.register_ert_experiment.assert_called_once()
    assert client.register_ert_experiment.call_args.args[1] == {
        "mode": TEST_RUN_MODE,
        "current_ensemble": "default",
    }
    client.start_experiment_ert.assert_called_once_with("registered-config")
    client.discard_registration.assert_not_called()
    client.setup_event_queue_from_ws_endpoint.assert_called_once_with(
        "registered-config"
    )
    event_thread.start.assert_called_once_with()
    monitor.assert_called_once()
    assert monitor.call_args.args[0] is event_queue
    event_thread.join.assert_called_once_with()
    server.shutdown.assert_called_once_with()


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize("disable_monitoring", [False, True])
def test_that_cli_prints_run_warnings_only_when_monitoring_is_enabled(
    capsys, disable_monitoring: bool
):
    server = Mock(spec=ErtServerController)
    client = get_default_mock_client()
    event_queue = SimpleQueue()
    event_queue.put(WarningEvent(msg="NUM_CPU overspending"))
    event_queue.put(WarningEvent(msg="REALIZATION_MEMORY overspending"))
    event_queue.put(EndEvent(failed=False, msg=""))
    event_thread = Mock()
    event_thread.is_alive.return_value = False
    client.setup_event_queue_from_ws_endpoint.return_value = event_queue, event_thread
    args = [TEST_RUN_MODE]
    if disable_monitoring:
        args.append("--disable-monitoring")
    args.append("poly.ert")

    with (
        patch.object(
            ErtServerController, "init_service", return_value=ErtServerContext(server)
        ),
        patch.object(ErtClient, "get_client", return_value=client),
    ):
        run_cli(*args)

    output = capsys.readouterr()
    assert ("NUM_CPU overspending" in output.err) is not disable_monitoring
    assert ("REALIZATION_MEMORY overspending" in output.err) is not disable_monitoring
    assert "overspending" not in output.out


@pytest.mark.usefixtures("copy_poly_case")
def test_that_server_startup_permission_error_is_reported_as_cli_error():
    with (
        patch.object(
            ErtServerController,
            "init_service",
            side_effect=PermissionError("Permission denied for the lock file"),
        ),
        pytest.raises(
            ErtCliError,
            match="Failed to start the ERT server: Permission denied for the lock file",
        ) as exc_info,
    ):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    assert isinstance(exc_info.value.__cause__, PermissionError)


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize("interrupt_at", ["setup", "thread_start"])
def test_that_interrupted_event_stream_setup_discards_the_unstarted_experiment(
    interrupt_at: str,
):
    server = Mock(spec=ErtServerController)
    client = get_default_mock_client()
    event_thread = Mock()
    event_thread.is_alive.return_value = False
    if interrupt_at == "setup":
        client.setup_event_queue_from_ws_endpoint.side_effect = KeyboardInterrupt
    else:
        event_thread.start.side_effect = KeyboardInterrupt
        client.setup_event_queue_from_ws_endpoint.return_value = (
            SimpleQueue(),
            event_thread,
        )

    with (
        patch.object(
            ErtServerController, "init_service", return_value=ErtServerContext(server)
        ),
        patch.object(ErtClient, "get_client", return_value=client),
        pytest.raises(KeyboardInterrupt),
    ):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    client.start_experiment_ert.assert_not_called()
    client.stop_server.assert_not_called()
    client.discard_registration.assert_called_once_with("registered-config")
    server.shutdown.assert_called_once_with()


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize(
    "start_error", [KeyboardInterrupt(), httpx.ConnectError("start disconnected")]
)
def test_that_interrupted_start_cancels_or_discards_before_server_shutdown(
    accepted, start_error: BaseException
):
    server = Mock(spec=ErtServerController)
    client = get_default_mock_client()
    client.start_experiment_ert.side_effect = start_error
    client.stop_server.return_value = True
    if accepted:
        client.discard_registration.side_effect = httpx.RequestError(
            "ERT experiment already started"
        )
    event_queue = SimpleQueue()
    if accepted:
        event_queue.put(EndEvent(failed=True, msg="Experiment cancelled"))
    event_thread = Mock()
    event_thread.is_alive.return_value = False
    client.setup_event_queue_from_ws_endpoint.return_value = event_queue, event_thread

    def wait_for_cancellation():
        client.stop_server.assert_called_once_with()
        server.shutdown.assert_not_called()

    event_thread.join.side_effect = wait_for_cancellation
    with (
        patch.object(
            ErtServerController, "init_service", return_value=ErtServerContext(server)
        ),
        patch.object(ErtClient, "get_client", return_value=client),
        pytest.raises(
            ErtCliError
            if isinstance(start_error, httpx.RequestError)
            else KeyboardInterrupt
        ),
    ):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    client.stop_server.assert_called_once_with()
    client.discard_registration.assert_called_once_with("registered-config")
    assert event_thread.join.call_count == int(accepted)
    server.shutdown.assert_called_once_with()


@pytest.mark.usefixtures("copy_poly_case")
def test_that_interrupted_start_reports_discard_errors_other_than_already_started():
    server = Mock(spec=ErtServerController)
    client = get_default_mock_client()
    client.start_experiment_ert.side_effect = KeyboardInterrupt
    client.stop_server.return_value = True
    client.discard_registration.side_effect = httpx.RequestError(
        "ERT experiment is being started, discarded or has its runpath deleted"
    )
    event_thread = Mock()
    event_thread.is_alive.return_value = False
    client.setup_event_queue_from_ws_endpoint.return_value = SimpleQueue(), event_thread

    with (
        patch.object(
            ErtServerController, "init_service", return_value=ErtServerContext(server)
        ),
        patch.object(ErtClient, "get_client", return_value=client),
        pytest.raises(
            ErtCliError, match="Failed to determine whether the experiment started"
        ),
    ):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    event_thread.join.assert_not_called()
    server.shutdown.assert_called_once_with()


@pytest.mark.usefixtures("copy_poly_case")
def test_that_interrupted_start_reports_lost_connection_before_cancellation():
    server = Mock(spec=ErtServerController)
    client = get_default_mock_client()
    client.start_experiment_ert.side_effect = KeyboardInterrupt
    client.stop_server.return_value = True
    client.discard_registration.side_effect = httpx.RequestError(
        "ERT experiment already started"
    )
    event_queue = SimpleQueue()
    event_queue.put(ConnectionLostEvent(failed=True, msg="Connection lost"))
    event_thread = Mock()
    event_thread.is_alive.return_value = False
    client.setup_event_queue_from_ws_endpoint.return_value = event_queue, event_thread

    with (
        patch.object(
            ErtServerController, "init_service", return_value=ErtServerContext(server)
        ),
        patch.object(ErtClient, "get_client", return_value=client),
        pytest.raises(ErtCliError, match="Lost connection before the cancelled"),
    ):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    server.shutdown.assert_called_once_with()


@pytest.mark.usefixtures("copy_poly_case")
def test_that_interrupted_accepted_start_waits_for_real_server_cancellation(
    monkeypatch,
):
    original_start = ErtClient.start_experiment_ert
    original_events = ErtClient.iter_events
    events = []

    def interrupt_after_start(client, config_id):
        original_start(client, config_id)
        raise KeyboardInterrupt

    def record_events(client, *args, **kwargs):
        for event in original_events(client, *args, **kwargs):
            events.append(event)
            yield event

    monkeypatch.setattr(ErtClient, "start_experiment_ert", interrupt_after_start)
    monkeypatch.setattr(ErtClient, "iter_events", record_events)
    with pytest.raises(KeyboardInterrupt):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    assert isinstance(events[-1], EndEvent)
    assert events[-1].failed
    assert "cancelled" in events[-1].msg.lower()
    assert ErtServerController._instance is None


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize(
    "stop_result", [False, httpx.ConnectError("server unavailable")]
)
@pytest.mark.parametrize("thread_remains_alive", [False, True])
def test_that_failed_cancellation_exits_server_before_waiting_for_event_thread_to_join(
    monkeypatch,
    caplog,
    stop_result: bool | httpx.RequestError,
    thread_remains_alive: bool,
):
    server = Mock(spec=ErtServerController)
    client = get_default_mock_client()
    if isinstance(stop_result, Exception):
        client.stop_server.side_effect = stop_result
    else:
        client.stop_server.return_value = stop_result
    event_thread = Mock()
    event_thread.is_alive.side_effect = [True, thread_remains_alive]
    client.setup_event_queue_from_ws_endpoint.return_value = SimpleQueue(), event_thread
    monkeypatch.setattr(Monitor, "monitor", Mock(side_effect=KeyboardInterrupt))

    def join_after_shutdown(*args, **kwargs):
        server.shutdown.assert_called_once_with()
        assert 0 < kwargs["timeout"] <= 5

    event_thread.join.side_effect = join_after_shutdown
    with (
        patch.object(
            ErtServerController, "init_service", return_value=ErtServerContext(server)
        ),
        patch.object(ErtClient, "get_client", return_value=client),
        pytest.raises(ErtCliError, match="Failed to stop the experiment"),
    ):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    event_thread.join.assert_called_once()
    assert ("event thread did not stop after shutdown" in caplog.text) == (
        thread_remains_alive
    )


@pytest.mark.usefixtures("copy_poly_case")
def test_that_rejected_cancellation_shuts_down_the_real_server(monkeypatch):
    monkeypatch.setattr(Monitor, "monitor", Mock(side_effect=KeyboardInterrupt))
    monkeypatch.setattr(ErtClient, "stop_server", Mock(return_value=False))

    with pytest.raises(ErtCliError, match="Failed to stop the experiment"):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")

    assert ErtServerController._instance is None


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.parametrize(
    ("prior_mask", "reals_rerun_option"),
    [
        pytest.param(range(5), "0-4", id="All realisations first, subset second run"),
        pytest.param(
            [1, 2, 3, 4],
            "2-3",
            id="Subset of realisation first run, subs-subset second run",
        ),
    ],
)
def test_that_prior_is_not_overwritten_in_ensemble_experiment(
    prior_mask,
    reals_rerun_option,
):
    ert_config = ErtConfig.from_file("poly.ert")
    num_realizations = ert_config.runpath_config.num_realizations
    with open_storage(ert_config.ens_path, mode="w") as storage:
        experiment_id = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    pc.model_dump(mode="json")
                    for pc in ert_config.ensemble_config.parameter_configuration
                ]
            },
            name="test-experiment",
        )
        ensemble = storage.create_ensemble(
            experiment_id, name="iter-0", ensemble_size=num_realizations
        )
        sample_prior(ensemble, prior_mask, ert_config.random_seed, num_realizations)
        experiment = storage.get_experiment_by_name("test-experiment")
        prior_values = experiment.get_ensemble_by_name(
            ensemble.name
        ).load_parameters_numpy("COEFFS", np.arange(num_realizations))
    run_cli(
        ENSEMBLE_EXPERIMENT_MODE,
        "--disable-monitoring",
        "poly.ert",
        "--current-ensemble=iter-0",
        "--realizations",
        reals_rerun_option,
    )

    with open_storage(ert_config.ens_path, mode="r") as storage:
        parameter_values = storage.get_ensemble(ensemble.id).load_parameters_numpy(
            "COEFFS", np.arange(num_realizations)
        )
        np.testing.assert_array_equal(parameter_values, prior_values)
    assert read_server_log().count("RANDOM_SEED") == 1


@pytest.mark.usefixtures("copy_poly_case")
def test_failing_step_cli_error_message():
    # modify poly_eval.py
    with Path("poly_eval.py").open(mode="a", encoding="utf-8") as poly_script:
        poly_script.writelines(["    raise RuntimeError('Argh')"])

    expected_substrings = [
        "Realization: 0 failed after reaching max submit (1)",
        "Step poly_eval failed",
        "Process exited with status code 1",
        "Traceback",
        "raise RuntimeError('Argh')",
        "RuntimeError: Argh",
    ]
    try:
        run_cli(TEST_RUN_MODE, "--disable-monitoring", "poly.ert")
    except ErtCliError as error:
        for substring in expected_substrings:
            assert substring in f"{error}"  # ruff: ignore[pytest-assert-in-except]
    else:
        pytest.fail(msg="Expected run cli to raise ErtCliError!")


@pytest.mark.usefixtures("copy_poly_case")
def test_exclude_parameter_from_update():
    with fileinput.input("poly.ert", inplace=True) as fin:
        for line in fin:
            if "GEN_KW" in line:
                print("GEN_KW ANOTHER_KW distribution.txt UPDATE:FALSE")
            print(line, end="")
    with Path("distribution.txt").open(mode="w", encoding="utf-8") as fh:
        fh.writelines("MY_KEYWORD NORMAL 0 1")

    run_cli(
        ES_MDA_MODE,
        "--single-update",
        "--disable-monitoring",
        "--realizations",
        "0-5",
        "poly.ert",
    )
    with open_storage("storage", "r") as storage:
        experiment = storage.get_experiment_by_name("es-mda")
        prior = experiment.get_ensemble_by_name("iter-0")
        posterior = experiment.get_ensemble_by_name("iter-1")
        np.allclose(
            prior.load_parameters_numpy("ANOTHER_KW", np.arange(6)),
            posterior.load_parameters_numpy("ANOTHER_KW", np.arange(6)),
        )

    log_paths = list(Path("update_log").iterdir())
    assert log_paths
    assert (log_paths[0] / "Report.report").exists()
    assert (log_paths[0] / "Report.csv").exists()


@pytest.mark.timeout(15)
@pytest.mark.usefixtures("copy_poly_case")
def test_that_driver__init__exceptions_are_propagated(install_plugin, capsys):
    install_plugin(
        "failing_driver_init",
        """
        from ert.scheduler.driver import Driver


        def failing_init(*args, **kwargs):
            raise ValueError("Foobar error")


        Driver.__init__ = failing_init
        """,
        server_only=True,
    )
    with pytest.raises(
        ErtCliError,
    ):
        run_cli(
            TEST_RUN_MODE,
            "poly.ert",
        )
    captured = capsys.readouterr()
    assert "Foobar error" in captured.err


@pytest.mark.usefixtures("copy_poly_case")
def test_that_log_is_cleaned_up_from_repeated_forward_model_steps(caplog):
    """Verify that the run model now gereneates a cleanup log when
    there are repeated forward models
    """
    with (
        Path("poly.ert").open(encoding="utf-8") as fin,
        Path("poly_repeated_forward_model_steps.ert").open(
            "w", encoding="utf-8"
        ) as fout,
    ):
        forward_model_steps = ["FORWARD_MODEL poly_eval\n"] * 5
        lines = fin.readlines() + forward_model_steps
        fout.writelines(lines)

    expected_msg = "Config contains forward model step poly_eval 6 time(s)"

    with caplog.at_level(logging.INFO):
        run_cli(
            "ensemble_experiment",
            "--disable-monitoring",
            "poly_repeated_forward_model_steps.ert",
            "--realizations",
            "0-4",
        )
    assert len([msg for msg in caplog.messages if expected_msg in msg]) == 1


@pytest.mark.usefixtures("use_tmpdir")
def test_that_a_custom_eclrun_can_be_activated_through_setenv():
    """Mock an eclrun binary that will output the list of valid versions and also
    mock Eclipse100 output
    """
    Path("bin").mkdir()
    eclrun = Path("bin") / "eclrun"
    eclrun.write_text(
        dedent(
            """
            #!/bin/sh
            if [ "$2" = "--report-versions" ]; then
                echo "I_AM_VERSION_2044"
            else
                # Mock Eclipse100 output
                touch FOO.UNSMRY
                echo "Errors 0" > FOO.PRT
                echo "Bugs 0" >> FOO.PRT
            fi
            """
        ).strip(),
        encoding="utf-8",
    )
    eclrun.chmod(eclrun.stat().st_mode | stat.S_IEXEC)

    Path("FOO.DATA").touch()
    config_file = Path("config.ert")
    config_file.write_text(
        dedent(
            f"""
            NUM_REALIZATIONS 1
            DATA_FILE FOO.DATA
            ECLBASE FOO
            SETENV ECLRUN_PATH {eclrun.parent.absolute()}
            FORWARD_MODEL ECLIPSE100(<VERSION>=I_AM_VERSION_2044)
            """
        ).strip(),
        encoding="utf-8",
    )
    run_cli(
        TEST_RUN_MODE,
        str(config_file),
        "--disable-monitoring",
    )


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.filterwarnings(
    "ignore:Config contains a SUMMARY key but no forward model steps"
)
def test_that_missing_summary_files_fails_gracefully():
    (config_file := Path("config.ert")).write_text(
        """
        NUM_REALIZATIONS 2
        ECLBASE ECLIPSE_CASE
        SUMMARY *
        MAX_SUBMIT 1 -- will fail first and every time
        """
    )
    with pytest.raises(ErtCliError):
        run_cli(TEST_RUN_MODE, "--disable-monitoring", str(config_file))
    server_log = read_server_log()
    assert (
        f"Realization: 0 failed after reaching max submit (1):\n\t\n"
        "status from done callback: "
        "Could not find any "
        f"summary files matching "
        f"{Path().absolute()}/simulations/realization-0/"
        "iter-0/ECLIPSE_CASE"
    ) in server_log

    case = f"{Path().absolute()}/simulations/realization-0/iter-0/ECLIPSE_CASE"
    assert (
        f"Expected file {case}.UNSMRY not created by forward model!\nExpected "
        f"file {case}.SMSPEC not created by forward model!"
    ) in server_log


@pytest.mark.timeout(15)
@pytest.mark.usefixtures("copy_poly_case")
def test_that_connection_errors_do_not_affect_final_result(install_plugin):
    install_plugin(
        "inject_evaluator_connection_error",
        """
        import zmq

        from ert.ensemble_evaluator import evaluator
        from ert.scheduler.job import Job

        Job.DEFAULT_FILE_VERIFICATION_TIMEOUT = 0

        def raise_connection_error(*args, **kwargs):
            raise zmq.ZMQError("injected evaluator connection error")

        evaluator.dispatcher_event_from_json = raise_connection_error
        """,
        server_only=True,
    )
    run_cli(
        TEST_RUN_MODE,
        "--disable-monitoring",
        "poly.ert",
    )
    assert (
        "Unexpected error when listening to messages: "
        "injected evaluator connection error"
    ) in read_server_log()


@pytest.mark.usefixtures("copy_poly_case")
@pytest.mark.skipif(
    sys.platform.startswith("darwin"), reason="Currently failing on mac"
)
async def test_that_killed_ert_does_not_leave_storage_server_process():
    ert_subprocess = Popen(["ert", "gui", "poly.ert"])
    assert ert_subprocess.is_running()

    async def _find_storage_process_pid() -> int:
        while True:
            for ert_child_process in ert_subprocess.children():
                try:
                    if "storage" in "".join(ert_child_process.cmdline()):
                        return ert_child_process.pid
                except (ZombieProcess, NoSuchProcess):
                    pass
            await asyncio.sleep(0.05)

    storage_process_pid = await asyncio.wait_for(
        _find_storage_process_pid(), timeout=120
    )
    # wait for storage server to have connected to ert
    await asyncio.sleep(5)
    storage_process = Process(storage_process_pid)

    assert ert_subprocess.is_running()
    assert storage_process.is_running()
    kill_ert_subprocess = await asyncio.create_subprocess_exec(
        "kill", "-9", f"{ert_subprocess.pid}"
    )
    await kill_ert_subprocess.wait()

    async def _wait_for_storage_process_to_shut_down():
        storage_server_has_shutdown = asyncio.Event()
        while not storage_server_has_shutdown.is_set():
            if not storage_process.is_running():
                storage_server_has_shutdown.set()
            await asyncio.sleep(0.1)
        print(
            f"Waiting for killed ert:{ert_subprocess.pid} "
            f"to stop storage:{storage_process.pid}"
        )

    await asyncio.wait_for(_wait_for_storage_process_to_shut_down(), timeout=90)
    assert not storage_process.is_running()
