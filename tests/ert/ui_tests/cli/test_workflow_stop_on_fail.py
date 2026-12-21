import warnings
from collections.abc import Iterator
from pathlib import Path
from textwrap import dedent

import pytest

import _ert.threading
from ert.config import ConfigWarning
from ert.mode_definitions import TEST_RUN_MODE
from ert.services.ert_server_controller import ErtServerContext

from .run_cli import reusing_server, run_cli, running_server

FAILING_BASH_SCRIPT = dedent(
    """\
    #!/bin/bash
    set -e
    ekho helo wordl
    """
)

FAILING_PYTHON_SCRIPT = dedent(
    """
    from ert import ErtScript
    class AScript(ErtScript):

        def run(self):
            assert False, "failure"
    """
)

FAILING_PYTHON_SCRIPT_STOP_ON_FAIL_ENABLED = dedent(
    """
    from ert import ErtScript
    class AScript(ErtScript):
        stop_on_fail = True
        def run(self):
            assert False, "failure"

    """
)

FAILING_PYTHON_SCRIPT_STOP_ON_FAIL_DISABLED = dedent(
    """
    from ert import ErtScript
    class AScript(ErtScript):
        stop_on_fail = False
        def run(self):
            assert False, "failure"

    """
)


@pytest.fixture(scope="module")
def shared_server(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[Path, ErtServerContext]]:
    storage_path = tmp_path_factory.mktemp("shared_server")
    with running_server(storage_path) as server:
        yield storage_path, server


@pytest.fixture
def shared_server_storage(
    shared_server: tuple[Path, ErtServerContext],
) -> Iterator[Path]:
    storage_path, server = shared_server
    with reusing_server(server, storage_path):
        yield storage_path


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
            FAILING_BASH_SCRIPT,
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
            FAILING_BASH_SCRIPT,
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
            FAILING_BASH_SCRIPT,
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
            FAILING_PYTHON_SCRIPT,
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
            FAILING_PYTHON_SCRIPT,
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
            FAILING_PYTHON_SCRIPT_STOP_ON_FAIL_ENABLED,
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
            FAILING_PYTHON_SCRIPT_STOP_ON_FAIL_ENABLED,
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
            FAILING_PYTHON_SCRIPT_STOP_ON_FAIL_DISABLED,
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
    shared_server_storage,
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
                f"""
                   LOAD_WORKFLOW_JOB failing_job failjob
                   LOAD_WORKFLOW dump_failing_workflow wffail
                   HOOK_WORKFLOW wffail POST_SIMULATION
                   ENSPATH {shared_server_storage}
                """
            )
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConfigWarning)
        cli_args = (TEST_RUN_MODE, "--disable-monitoring", "poly.ert")
        if expect_stopped:
            with pytest.raises(
                Exception, match=r"Workflow job .* failed: "
            ) as exc_info:
                run_cli(*cli_args)
            assert "Traceback" not in str(exc_info.value)
            assert len(str(exc_info.value).strip().splitlines()) == 1
        else:
            run_cli(*cli_args)
