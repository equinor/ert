from pathlib import Path
from textwrap import dedent

import hypothesis.strategies as st
import pytest
from hypothesis import given

from ert.config import ConfigValidationError, ErtConfig
from ert.config._get_num_cpu import get_num_cpu_from_data_file
from ert.config.parsing import ConfigKeys, ConfigWarning


def test_default_num_cpu():
    ert_config = ErtConfig.from_file_contents("NUM_REALIZATIONS 1")
    assert ert_config.queue_config.queue_options.num_cpu == 1


@pytest.mark.usefixtures("use_tmpdir")
def test_that_num_cpu_from_config_is_preferred_over_parallel_from_data_file():
    data_file = "dfile"
    config_num_cpu = 17
    data_file_num_cpu = 4
    Path(data_file).write_text(
        dedent(f"""\
            PARALLEL
            {data_file_num_cpu} DISTRIBUTED/
        """),
        encoding="utf-8",
    )
    assert (
        ErtConfig.from_dict(
            {
                ConfigKeys.NUM_CPU: config_num_cpu,
                ConfigKeys.NUM_REALIZATIONS: 1,
                ConfigKeys.DATA_FILE: data_file,
            }
        ).queue_config.queue_options.num_cpu
        == config_num_cpu
    )


@pytest.mark.filterwarnings("ignore::ert.config.ConfigWarning")
@given(st.text())
@pytest.mark.usefixtures("use_tmpdir")
def test_that_reading_num_cpu_from_invalid_data_file_does_not_crash(data_file_contents):
    data_file = "case.data"
    Path(data_file).write_text(data_file_contents, encoding="utf-8")
    _ = ErtConfig.from_dict(
        {
            ConfigKeys.NUM_REALIZATIONS: 1,
            ConfigKeys.DATA_FILE: data_file,
        }
    )


@pytest.mark.filterwarnings("ignore::ert.config.ConfigWarning")
@given(st.binary())
@pytest.mark.usefixtures("use_tmpdir")
def test_that_reading_num_cpu_from_non_textual_file_does_not_crash(data_file_contents):
    data_file = "case.data"
    Path(data_file).write_bytes(data_file_contents)
    _ = ErtConfig.from_dict(
        {
            ConfigKeys.NUM_REALIZATIONS: 1,
            ConfigKeys.DATA_FILE: data_file,
        }
    )


@pytest.mark.parametrize(
    "parallelsuffix", [("/"), (" /"), (" DISTRIBUTED/"), (" DISTRIBUTED /")]
)
@pytest.mark.parametrize(
    "casetitle",
    [
        "CASE",
        "-- A CASE --",
        "PARALLEL Tutorial Case",
        "",  # Not valid input in some reservoir simulators
    ],
)
@pytest.mark.usefixtures("use_tmpdir")
def test_that_num_cpu_from_data_file_is_used_if_config_num_cpu_is_not_set(
    parallelsuffix, casetitle
):
    data_file_num_cpu = 4
    data_file = "case.data"
    Path(data_file).write_text(
        dedent(
            f"""\
        RUNSPEC
        --comment
        TITLE
        {casetitle}
        PARALLEL
         {data_file_num_cpu}{parallelsuffix}
    """,
        ),
        encoding="utf-8",
    )

    assert (
        ErtConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: 1,
                ConfigKeys.DATA_FILE: data_file,
            }
        ).queue_config.queue_options.num_cpu
        == data_file_num_cpu
    )


@pytest.mark.parametrize(
    ("num_cpu_value", "error_msg"),
    [
        (-1, "must have a positive integer value as argument"),
        (0, "must have a positive integer value as argument"),
        (1.5, "must have an integer value as argument"),
    ],
)
def test_that_invalid_num_cpu_raises_validation_error(num_cpu_value, error_msg):
    with pytest.raises(ConfigValidationError, match=error_msg):
        ErtConfig.from_file_contents(
            f"{ConfigKeys.NUM_REALIZATIONS} 1\n{ConfigKeys.NUM_CPU} {num_cpu_value}\n"
        )


@pytest.mark.usefixtures("use_tmpdir")
def test_that_num_cpu_parse_failure_warning_reports_the_one_based_line_number():
    data_file = "dfile"
    Path(data_file).write_text(
        dedent("""\
            -- a comment
            PARALLEL
            not_a_number /
        """),
        encoding="utf-8",
    )
    with pytest.warns(ConfigWarning, match=r"Failed to read NUM_CPU .* Line 3:"):
        get_num_cpu_from_data_file(data_file)
