import asyncio
import logging
import os
import signal
import sys
from pathlib import Path

import pytest

from _ert.events import EnsembleEvaluationWarning
from ert.scheduler._tail_textfile import tail_textfile
from ert.scheduler.driver import SIGNAL_OFFSET, Driver
from ert.scheduler.local_driver import LocalDriver
from ert.scheduler.lsf_driver import LsfDriver
from ert.scheduler.openpbs_driver import OpenPBSDriver
from ert.scheduler.slurm_driver import SlurmDriver
from tests.ert.utils import poll

from .conftest import mock_bin


@pytest.fixture(params=[LocalDriver, LsfDriver, OpenPBSDriver, SlurmDriver])
def driver(request, pytestconfig, monkeypatch, tmp_path):
    class_ = request.param
    queue_name = None

    # It's not possible to dynamically choose a pytest fixture in a fixture, so
    # we copy some code here
    if class_ is OpenPBSDriver and pytestconfig.getoption("openpbs"):
        # User provided --openpbs, which means we should use the actual OpenPBS
        # cluster without mocking anything.
        if str(tmp_path).startswith("/tmp"):
            print(
                "Please use --basetemp option to pytest, PBS tests needs a shared disk"
            )
            sys.exit(1)
        queue_name = os.getenv("_ERT_TESTS_DEFAULT_QUEUE_NAME")
    elif class_ is LsfDriver and pytestconfig.getoption("lsf"):
        # User provided --lsf, which means we should use the actual LSF
        # cluster without mocking anything.""
        if str(tmp_path).startswith("/tmp"):
            print(
                "Please use --basetemp option to pytest, "
                "the real LSF cluster needs a shared disk"
            )
            sys.exit(1)
    elif class_ is SlurmDriver and pytestconfig.getoption("slurm"):
        pass
    else:
        mock_bin(monkeypatch, tmp_path)

    if class_ is LocalDriver:
        return class_()
    return class_(queue_name=queue_name)


@pytest.mark.slow
async def test_submit(driver: Driver, tmp_path, job_name, monkeypatch):
    monkeypatch.chdir(tmp_path)
    driver._poll_period = 0.01
    await driver.submit(0, "sh", "-c", f"echo test > {tmp_path}/test", name=job_name)
    await poll(driver, {0})

    assert (tmp_path / "test").read_text(encoding="utf-8") == "test\n"


@pytest.mark.slow
async def test_submit_something_that_fails(
    driver: Driver, tmp_path, job_name, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    finished_called = False

    expected_returncode = 42

    async def finished(iens, returncode):
        assert iens == 0
        assert returncode == expected_returncode

        nonlocal finished_called
        finished_called = True

    driver._poll_period = 0.01
    await driver.submit(
        0,
        "sh",
        "-c",
        f"exit {expected_returncode}",
        runpath=tmp_path,
        name=job_name,
    )
    await poll(driver, {0}, finished=finished)

    assert finished_called


@pytest.mark.slow
async def test_kill_gives_correct_state(driver: Driver, use_tmpdir, request):
    aborted_called = False
    driver._poll_period = 0.01

    if isinstance(driver, SlurmDriver):
        expected_returncodes = [
            0,  # real Slurm
            271,  # mocked Slurm
        ]
    else:
        expected_returncodes = [
            signal.SIGTERM,
            SIGNAL_OFFSET + signal.SIGINT,
            SIGNAL_OFFSET + signal.SIGTERM,
            256 + signal.SIGKILL,
            256 + signal.SIGTERM,
        ]

    async def started(realizations: list[int]):
        nonlocal driver
        await driver.kill(realizations)

    async def finished(iens, returncode):
        assert iens == 0
        assert returncode in expected_returncodes

        nonlocal aborted_called
        aborted_called = True

    job_name: str = request.node.name.replace("[", "__").replace("]", "__")
    await driver.submit(0, "sh", "-c", "sleep 60; exit 2", name=job_name)
    await poll(driver, {0}, started=started, finished=finished)
    assert aborted_called


@pytest.mark.slow
@pytest.mark.flaky(reruns=10)
async def test_repeated_submit_same_iens(driver: Driver, tmp_path, monkeypatch):
    """Submits are allowed to be repeated for the same iens, and are to be
    handled according to FIFO, but this order cannot be guaranteed as it depends
    on the host operating system.
    """
    monkeypatch.chdir(tmp_path)
    await driver.submit(
        0,
        "sh",
        "-c",
        f"echo submit1 > {tmp_path}/submissionrace; touch {tmp_path}/submit1",
        name="submit1",
    )
    await driver.submit(
        0,
        "sh",
        "-c",
        f"echo submit2 > {tmp_path}/submissionrace; touch {tmp_path}/submit2",
        name="submit2",
    )
    # Wait until both submissions have done their thing:
    while not Path("submit1").exists() or not Path("submit2").exists():  # ruff: ignore[async-busy-wait]
        await asyncio.sleep(0.1)
    assert Path("submissionrace").read_text(encoding="utf-8") == "submit2\n"


@pytest.mark.flaky(reruns=5)
async def test_kill_actually_kills(driver: Driver, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    realizations = {0, 1}
    iens_status = {
        realization: {"finished": False, "started": False}
        for realization in realizations
    }

    driver._poll_period = 0.01

    async def kill_jobs_once_all_started(realizations):
        nonlocal driver, iens_status
        for realization in realizations:
            iens_status[realization]["started"] = True
        if all(realization["started"] for realization in iens_status.values()):
            await driver.kill(iens_status.keys())

    async def mark_as_finished(iens, code):
        nonlocal iens_status
        iens_status[iens]["finished"] = True

    for realization_id in realizations:
        await driver.submit(
            realization_id,
            "sh",
            "-c",
            f"sleep 10; touch {tmp_path}/{realization_id}",
            name=f"kill_me_{realization_id}",
        )

    await poll(
        driver,
        realizations,
        started=kill_jobs_once_all_started,
        finished=mark_as_finished,
    )
    for realization_id in realizations:
        assert iens_status[realization_id]["finished"]
        assert not Path(f"survived_{realization_id}").exists(), (
            "Job should have been killed"
        )


@pytest.mark.slow
async def test_num_cpu_sets_env_variables(
    driver: Driver, tmp_path, job_name, monkeypatch
):
    """The intention of this check is to verify that the driver sets up
    the num_cpu requirement correctly for the relevant queue system.

    How this can be verified depends on the queue system, there is no single
    environment variable that they all set.
    """
    if isinstance(driver, LocalDriver):
        pytest.skip("LocalDriver has no NUM_CPU concept")
    monkeypatch.chdir(tmp_path)
    driver._poll_period = 0.01
    await driver.submit(
        0,
        "sh",
        "-c",
        f"env | grep -e PROCESS -e CPU -e THREAD > {tmp_path}/env",
        name=job_name,
        num_cpu=2,
    )
    await poll(driver, {0})

    env_lines = Path(f"{tmp_path}/env").read_text(encoding="utf-8").splitlines()
    if isinstance(driver, SlurmDriver):
        assert "SLURM_JOB_CPUS_PER_NODE=2" in env_lines
        assert "SLURM_CPUS_ON_NODE=2" in env_lines
    elif isinstance(driver, LsfDriver):
        assert "LSB_MAX_NUM_PROCESSORS=2" in env_lines
    elif isinstance(driver, OpenPBSDriver):
        assert "OMP_NUM_THREADS=2" in env_lines
        assert "NCPUS=2" in env_lines


async def test_execute_with_retry_exits_on_filenotfounderror(driver: Driver, caplog):
    caplog.set_level(logging.DEBUG)
    invalid_cmd = ["/usr/bin/foo", "bar"]
    (succeeded, message) = await driver._execute_with_retry(
        invalid_cmd, total_attempts=3
    )

    # We log a retry message every time we retry
    assert "retry" not in str(caplog.text)
    assert not succeeded
    assert "No such file or directory" in message
    assert "/usr/bin/foo" in message


@pytest.mark.slow
async def test_poll_ignores_filenotfounderror(driver: Driver, caplog):
    if isinstance(driver, LocalDriver):
        pytest.skip("LocalDriver does not poll")
    driver._poll_period = 0.01
    caplog.set_level(logging.DEBUG)
    invalid_cmd = ["/usr/bin/foo", "bar"]
    driver._bjobs_cmd = invalid_cmd
    driver._qstat_cmd = invalid_cmd
    driver._squeue = invalid_cmd
    driver._jobs = {"foo": "bar"}
    driver._non_finished_job_ids = ["foo"]
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(driver.poll(), timeout=0.1)

    assert "retry" not in str(caplog.text), (
        "_execute_with_retry() should not be invoked in poll()"
    )
    assert "No such file or directory" in str(caplog.text)
    assert "/usr/bin/foo" in str(caplog.text)


@pytest.mark.slow
async def test_that_driver_emits_warning_event_when_polling_fails_for_timeout_period(
    driver: Driver, tmp_path, job_name, monkeypatch, caplog
):
    """This test is to make sure that a WarningEvent from driver is emitted in case
    polling fails completely, and does not get back on its feet within the set
    period
    """
    if isinstance(driver, LocalDriver):
        pytest.skip("LocalDriver has no polling concept")
    monkeypatch.chdir(tmp_path)
    driver._poll_period = 0.01
    old_poll_cmd = ""
    non_existent_cmd = "/usr/bin/foo_bar_cmd"
    expected_error_msg = f"No such file or directory: '{non_existent_cmd}'"
    # Set the polling command to a non existent one, so it will fail consistently
    if isinstance(driver, LsfDriver):
        old_poll_cmd = driver._bjobs_cmd
        driver._bjobs_cmd = non_existent_cmd
    elif isinstance(driver, OpenPBSDriver):
        old_poll_cmd = driver._qstat_cmd
        driver._qstat_cmd = non_existent_cmd
    elif isinstance(driver, SlurmDriver):
        old_poll_cmd = driver._squeue
        driver._squeue = non_existent_cmd
    else:
        raise ValueError("Invalid Driver")

    await driver.submit(
        0,
        "sh",
        "-c",
        "echo 'foo'",
        name=job_name,
    )

    warning_event: asyncio.Future[EnsembleEvaluationWarning] = asyncio.Future()

    def handle_warning(event: EnsembleEvaluationWarning) -> None:
        nonlocal warning_event
        if warning_event.done():
            return
        warning_event.set_result(event)

    poll_task = asyncio.create_task(poll(driver, {0}, handle_warning=handle_warning))

    async def wait_for_warning_message():
        nonlocal driver
        while True:
            if expected_error_msg in caplog.text:
                return
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait_for_warning_message(), timeout=5.0)
    # Set the timeout to 0 after getting the first warning message
    driver._polling_timeout_period = 0
    received_event = await asyncio.wait_for(warning_event, timeout=5.0)

    assert expected_error_msg in received_event.warning_message
    # Reset command so it can finish correctly
    if isinstance(driver, LsfDriver):
        driver._bjobs_cmd = old_poll_cmd
    elif isinstance(driver, OpenPBSDriver):
        driver._qstat_cmd = old_poll_cmd
    elif isinstance(driver, SlurmDriver):
        driver._squeue = old_poll_cmd
    await poll_task


def test_that_tail_textfile_replaces_non_utf8_bytes(tmp_path):
    file = tmp_path / "job.stderr"
    file.write_bytes("Størrelse på blokk\n".encode("latin-1"))

    assert tail_textfile(file, 100).startswith("St\ufffdrrelse p\ufffd blokk")
