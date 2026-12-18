from argparse import ArgumentTypeError
from unittest.mock import Mock

import pytest
from packaging.version import Version

import ert.shared
from ert.__main__ import convert_port, ert_parser, valid_port_range
from ert.mode_definitions import (
    ENSEMBLE_EXPERIMENT_MODE,
    ES_MDA_MODE,
    TEST_RUN_MODE,
    WORKFLOW_MODE,
)
from ert.utils import DEFAULT_TARGET_ENSEMBLE_FORMAT


@pytest.fixture(autouse=True)
def mocked_valid_file(monkeypatch):
    monkeypatch.setattr(
        ert.__main__, "valid_file", Mock(return_value="path/to/config.ert")
    )


def test_argparse_exec_gui():
    parsed = ert_parser(None, ["gui", "path/to/config.ert"])
    assert parsed.func.__name__ == "run_gui_wrapper"


@pytest.mark.parametrize("input_path", ["a/path/config.ert", "another/path/config.ert"])
def test_parsed_config(monkeypatch, input_path):
    monkeypatch.setattr(
        ert.__main__, "valid_file", Mock(side_effect=lambda x: input_path)
    )
    parsed = ert_parser(None, [TEST_RUN_MODE, input_path])
    assert parsed.config == input_path


def test_argparse_exec_test_run_valid_case():
    parsed = ert_parser(None, [TEST_RUN_MODE, "path/to/config.ert"])
    assert parsed.mode == TEST_RUN_MODE
    assert parsed.func.__name__ == "run_ert_cli"


@pytest.mark.parametrize("value", ["-1", "65536"])
def test_that_convert_port_rejects_values_outside_the_port_range(value: str):
    with pytest.raises(ArgumentTypeError, match="valid port range 0-65535"):
        convert_port(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0-65535", (0, 65536)),
        ("8000-8010", (8000, 8011)),
        ("65535-65535", (65535, 65536)),
    ],
)
def test_that_valid_port_range_returns_exclusive_upper_bound(
    value: str, expected: tuple[int, int]
):
    assert valid_port_range(value) == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("8000", "Port range must contain two integers"),
        ("8000-7999", r"Invalid port range \[8000,7999\]"),
        ("65536-65536", "valid port range 0-65535"),
        ("0-65536", "valid port range 0-65535"),
    ],
)
def test_that_invalid_port_ranges_raise_argument_type_error(value: str, message: str):
    with pytest.raises(ArgumentTypeError, match=message):
        valid_port_range(value)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("a-2", "invalid literal for int"),
        ("1-b", "invalid literal for int"),
        ("1-2-3", "too many values to unpack"),
        ("-1-2", "too many values to unpack"),
        ("1-", "invalid literal for int"),
    ],
)
def test_that_malformed_port_ranges_raise_value_error(value: str, message: str):
    with pytest.raises(ValueError, match=message):
        valid_port_range(value)


@pytest.mark.parametrize("value", ["8000", "8000-7999", "0-65536", "1-2-3"])
def test_that_cli_rejects_invalid_port_ranges(value: str, capsys):
    with pytest.raises(SystemExit) as exc_info:
        ert_parser(None, [TEST_RUN_MODE, "--ports", value, "path/to/config.ert"])
    assert exc_info.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_argparse_exec_ensemble_experiment_valid_case():
    parsed = ert_parser(
        None,
        [ENSEMBLE_EXPERIMENT_MODE, "--realizations", "1-4,7,8", "path/to/config.ert"],
    )
    assert parsed.mode == ENSEMBLE_EXPERIMENT_MODE
    assert parsed.realizations == "1-4,7,8"
    assert parsed.func.__name__ == "run_ert_cli"


def test_argparse_exec_ensemble_experiment_current_case():
    with pytest.warns(UserWarning, match="current-case is deprecated"):
        parsed = ert_parser(
            None,
            [
                ENSEMBLE_EXPERIMENT_MODE,
                "--current-case",
                "test_case",
                "path/to/config.ert",
            ],
        )
    assert parsed.mode == ENSEMBLE_EXPERIMENT_MODE
    assert parsed.current_ensemble == "test_case"
    assert parsed.func.__name__ == "run_ert_cli"


def test_argparse_exec_ensemble_experiment_current_ensemble():
    parsed = ert_parser(
        None,
        [
            ENSEMBLE_EXPERIMENT_MODE,
            "--current-ensemble",
            "test_ensemble",
            "path/to/config.ert",
        ],
    )
    assert parsed.mode == ENSEMBLE_EXPERIMENT_MODE
    assert parsed.current_ensemble == "test_ensemble"
    assert parsed.func.__name__ == "run_ert_cli"


def test_argparse_exec_ensemble_experiment_faulty_realizations():
    with pytest.raises(SystemExit):
        ert_parser(
            None,
            [
                ENSEMBLE_EXPERIMENT_MODE,
                "--realizations",
                "1~4,7,",
                "path/to/config.ert",
            ],
        )


def test_argparse_exec_es_mda_valid_case():
    parsed = ert_parser(
        None,
        [
            ES_MDA_MODE,
            "--target-ensemble",
            "some_ensemble%d",
            "--realizations",
            "1-10",
            "--weights",
            "1, 2, 4",
            "path/to/config.ert",
        ],
    )
    assert parsed.mode == ES_MDA_MODE
    assert parsed.target_ensemble == "some_ensemble%d"
    assert parsed.realizations == "1-10"
    assert parsed.weights == "1, 2, 4"
    assert parsed.func.__name__ == "run_ert_cli"


def test_that_es_mda_parses_prior_ensemble_id():
    parsed = ert_parser(
        None,
        [ES_MDA_MODE, "--prior-ensemble-id", "test_ensemble", "path/to/config.ert"],
    )
    assert parsed.mode == ES_MDA_MODE
    assert parsed.prior_ensemble_id == "test_ensemble"
    assert parsed.func.__name__ == "run_ert_cli"


@pytest.mark.parametrize(
    "deprecated_option",
    ["--restart-case", "--restart-ensemble", "--restart-ensemble-id"],
)
def test_that_deprecated_es_mda_options_warn_and_set_prior_ensemble_id(
    deprecated_option: str,
):
    with pytest.warns(
        UserWarning,
        match=rf"{deprecated_option} is deprecated.*Use --prior-ensemble-id instead\.",
    ):
        parsed = ert_parser(
            None,
            [ES_MDA_MODE, deprecated_option, "test_ensemble", "path/to/config.ert"],
        )
    assert parsed.prior_ensemble_id == "test_ensemble"


def test_argparse_exec_workflow():
    parsed = ert_parser(None, [WORKFLOW_MODE, "workflow_name", "path/to/config.ert"])
    assert parsed.mode == WORKFLOW_MODE
    assert parsed.name == "workflow_name"
    assert parsed.func.__name__ == "run_ert_cli"


@pytest.mark.parametrize(
    ("flag_val", "expected_value"), [("--verbose", True), (None, False)]
)
def test_verbose_flag(flag_val, expected_value):
    args = [TEST_RUN_MODE, " path/to/config.ert"]
    if flag_val:
        args.append(flag_val)
    parsed = ert_parser(None, args)
    assert parsed.verbose == expected_value


def test_version_valid_Version(capsys):
    with pytest.raises(SystemExit) as exc_info:
        ert_parser(None, ["--version"])
    assert exc_info.value.code == 0

    ert_version, _ = capsys.readouterr()
    ert_version = ert_version.rstrip("\n")

    assert Version(ert_version)


def test_version_mocked(capsys, monkeypatch):
    monkeypatch.setattr(ert.shared, "__version__", "1.0.3")

    with pytest.raises(SystemExit) as exc_info:
        ert_parser(None, ["--version"])
    assert exc_info.value.code == 0

    ert_version, _ = capsys.readouterr()
    ert_version = ert_version.rstrip("\n")

    assert ert_version == "1.0.3"


def test_that_es_mda_single_update_flag_sets_weights_to_one():
    parsed = ert_parser(None, [ES_MDA_MODE, "--single-update", "path/to/config.ert"])
    assert parsed.weights == "1"


def test_that_es_mda_target_ensemble_defaults_to_iter_format():
    parsed = ert_parser(None, [ES_MDA_MODE, "path/to/config.ert"])
    assert parsed.target_ensemble == DEFAULT_TARGET_ENSEMBLE_FORMAT


def test_that_es_mda_single_update_flag_cannot_be_combined_with_weights():
    with pytest.raises(SystemExit):
        ert_parser(
            None,
            [
                ES_MDA_MODE,
                "--single-update",
                "--weights",
                "4,2,1",
                "path/to/config.ert",
            ],
        )
