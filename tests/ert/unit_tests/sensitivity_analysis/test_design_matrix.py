from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from xlsxwriter import Workbook

from ert.config import (
    ConfigValidationError,
    DataSource,
    DesignMatrix,
    DesignMatrixConfig,
    GenKwConfig,
    LocalizationType,
)
from ert.config.design_matrix import DESIGN_MATRIX_GROUP
from ert.config.parsing.config_errors import ConfigWarning
from fmudesign.utils import read_default_values
from tests.ert.conftest import _create_design_matrix


@pytest.mark.parametrize(
    ("design_sheet_pd", "default_sheet_pd", "error_msg"),
    [
        pytest.param(
            pl.DataFrame(
                {
                    "REAL": [0, 1, 2],
                    "c": [9, 10, 11.1],
                    "d": [0, 2, 0],
                },
                strict=False,
            ),
            pl.DataFrame([["e", 1]], orient="row"),
            "",
            id="ok_merge",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "REAL": [0, 1, 2],
                    "a": [1, 2, 4],
                }
            ),
            pl.DataFrame([["e", 1]], orient="row"),
            (
                "Design Matrices .* and .* contains "
                r"columns with the same name: \{'a'\}!"
            ),
            id="not_unique_keys",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "REAL": [1, 2],
                    "d": [1, 2],
                }
            ),
            pl.DataFrame([["e", 1]], orient="row"),
            "ok_merge_with_different_realizations",
            id="not_same_active_realizations",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "REAL": [3, 4],
                    "d": [1, 2],
                }
            ),
            pl.DataFrame([["e", 1]], orient="row"),
            "Design Matrices .* and .* do not have any active realizations in common!",
            id="no_overlap_in_active_realizations",
        ),
    ],
)
def test_merge_multiple_occurrences(
    tmp_path, design_sheet_pd, default_sheet_pd, error_msg
):
    _create_design_matrix(
        tmp_path / "design_matrix_1.xlsx",
        pl.DataFrame(
            {
                "REAL": [0, 1, 2],
                "a": [1, 2, 3],
                "b": [0, 2, 0],
                " ": ["", "", ""],
            },
        ),
        pl.DataFrame([["a", 1], ["b", 4]], orient="row"),
    )
    design_matrix_1 = DesignMatrix.from_config(
        DesignMatrixConfig(
            tmp_path / "design_matrix_1.xlsx", "DesignSheet", "DefaultSheet", "sampled"
        )
    )
    assert design_matrix_1.parameter_priority == {
        "a": DataSource.SAMPLED,
        "b": DataSource.SAMPLED,
    }
    _create_design_matrix(
        tmp_path / "design_matrix_2.xlsx", design_sheet_pd, default_sheet_pd
    )
    design_matrix_2 = DesignMatrix.from_config(
        DesignMatrixConfig(
            tmp_path / "design_matrix_2.xlsx",
            "DesignSheet",
            "DefaultSheet",
            "design_matrix",
        )
    )
    assert set(design_matrix_2.parameter_priority.values()) == {
        DataSource.DESIGN_MATRIX
    }
    if error_msg == "ok_merge_with_different_realizations":
        with pytest.warns(
            ConfigWarning,
            match=(
                "do not have the same active realizations. The merged design "
                "matrix will only contain the realizations that are active "
                "in all instances."
            ),
        ):
            design_matrix_1.merge_with_other(design_matrix_2)
        design_params = [cfg.name for cfg in design_matrix_1.parameter_configurations]
        assert all(param in design_params for param in ("a", "b", "d"))
        assert design_matrix_1.active_realizations == [False, True, True]
        df = design_matrix_1.design_matrix_df
        np.testing.assert_equal(df["a"], np.array([2, 3]))
        np.testing.assert_equal(df["b"], np.array([2, 0]))
        np.testing.assert_equal(df["d"], np.array([1, 2]))

        expected_priority = {
            "a": (
                DataSource.DESIGN_MATRIX
                if "a" in design_sheet_pd.columns
                else DataSource.SAMPLED
            ),
            "b": DataSource.SAMPLED,
            "d": DataSource.DESIGN_MATRIX,
            "e": DataSource.DESIGN_MATRIX,
        }
        assert design_matrix_1.parameter_priority == expected_priority
    elif error_msg:
        with pytest.raises(ValueError, match=error_msg):
            design_matrix_1.merge_with_other(design_matrix_2)
    else:
        design_matrix_1.merge_with_other(design_matrix_2)
        design_params = [cfg.name for cfg in design_matrix_1.parameter_configurations]
        assert all(param in design_params for param in ("a", "b", "c", "d"))
        assert design_matrix_1.active_realizations == [True, True, True]
        df = design_matrix_1.design_matrix_df
        np.testing.assert_equal(df["a"], np.array([1, 2, 3]))
        np.testing.assert_equal(df["b"], np.array([0, 2, 0]))
        np.testing.assert_equal(df["c"], np.array([9, 10, 11.1]))
        np.testing.assert_equal(df["d"], np.array([0, 2, 0]))

        expected_priority = {
            "a": (
                DataSource.DESIGN_MATRIX
                if "a" in design_sheet_pd.columns
                else DataSource.SAMPLED
            ),
            "b": DataSource.SAMPLED,
            "c": DataSource.DESIGN_MATRIX,
            "d": DataSource.DESIGN_MATRIX,
            "e": DataSource.DESIGN_MATRIX,
        }
        assert design_matrix_1.parameter_priority == expected_priority


@pytest.mark.parametrize(
    ("parameters", "priority", "num_configs", "input_source", "group_name"),
    [
        pytest.param(
            ["a", "b"],
            "design_matrix",
            2,
            {"a": DataSource.DESIGN_MATRIX, "b": DataSource.DESIGN_MATRIX},
            {"a": DESIGN_MATRIX_GROUP, "b": DESIGN_MATRIX_GROUP},
            id="overlap_priority_design_matrix",
        ),
        pytest.param(
            ["a", "b"],
            "sampled",
            2,
            {"a": DataSource.SAMPLED, "b": DataSource.SAMPLED},
            {"a": "COEFFS", "b": "COEFFS"},
            id="overlap_priority_sampled",
        ),
    ],
)
def test_merge_with_existing_parameters_with_custom_priorities(
    tmp_path, priority, parameters, num_configs, input_source, group_name
):
    genkw_configs = [
        GenKwConfig(
            name=param,
            group="COEFFS",
            distribution={"name": "uniform", "min": 0, "max": 1},
        )
        for param in parameters
    ]

    realizations = [0, 1, 2]
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(
        {
            "REAL": realizations,
            "a": [1, 2, 3],
            "b": [0, 2, 0],
        }
    )
    default_sheet_df = pl.DataFrame([["a", 1], ["b", 4]], orient="row")
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)
    design_matrix = DesignMatrix.from_config(
        DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet", priority)
    )
    new_config_parameters = design_matrix.merge_with_existing_parameters(genkw_configs)
    assert len(new_config_parameters) == num_configs
    for config in new_config_parameters:
        assert config.name in input_source
        assert config.input_source == input_source[config.name], (
            f"{config} mismatch in input source"
        )
        assert config.group == group_name[config.name], (
            f"{config} mismatch in group name"
        )


@pytest.mark.parametrize(
    (
        "parameters",
        "num_configs",
        "priority_source",
        "res_input_source",
        "res_group_name",
    ),
    [
        pytest.param(
            ["a", "b"],
            2,
            "design_matrix",
            {"a": DataSource.DESIGN_MATRIX, "b": DataSource.DESIGN_MATRIX},
            {"a": DESIGN_MATRIX_GROUP, "b": DESIGN_MATRIX_GROUP},
            id="genkw_overlap_design_matrix",
        ),
        pytest.param(
            ["a", "b"],
            2,
            "sampled",
            {"a": DataSource.SAMPLED, "b": DataSource.SAMPLED},
            {"a": "COEFFS", "b": "COEFFS"},
            id="genkw_overlap_sampled",
        ),
        pytest.param(
            ["aa", "bb"],
            4,
            "design_matrix",
            {
                "a": DataSource.DESIGN_MATRIX,
                "b": DataSource.DESIGN_MATRIX,
                "aa": DataSource.SAMPLED,
                "bb": DataSource.SAMPLED,
            },
            {
                "a": DESIGN_MATRIX_GROUP,
                "b": DESIGN_MATRIX_GROUP,
                "aa": "COEFFS",
                "bb": "COEFFS",
            },
            id="genkw_added",
        ),
        pytest.param(
            ["a", "bb"],
            3,
            "design_matrix",
            {
                "a": DataSource.DESIGN_MATRIX,
                "b": DataSource.DESIGN_MATRIX,
                "bb": DataSource.SAMPLED,
            },
            {
                "a": DESIGN_MATRIX_GROUP,
                "b": DESIGN_MATRIX_GROUP,
                "bb": "COEFFS",
            },
            id="genkw_added_and_overlap",
        ),
    ],
)
def test_read_and_merge_with_existing_parameters(
    tmp_path, parameters, num_configs, priority_source, res_input_source, res_group_name
):
    genkw_configs = [
        GenKwConfig(
            name=param,
            group="COEFFS",
            distribution={"name": "uniform", "min": 0, "max": 1},
        )
        for param in parameters
    ]

    realizations = [0, 1, 2]
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(
        {
            "REAL": realizations,
            "a": [1, 2, 3],
            "b": [0, 2, 0],
        }
    )
    default_sheet_df = pl.DataFrame([["a", 1], ["b", 4]], orient="row")
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)
    design_matrix = DesignMatrix.from_config(
        DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet", priority_source)
    )
    new_config_parameters = design_matrix.merge_with_existing_parameters(genkw_configs)
    assert len(new_config_parameters) == num_configs
    for config in new_config_parameters:
        assert config.name in res_input_source
        assert config.input_source == res_input_source[config.name], (
            f"{config} mismatch in input source"
        )
        assert config.group == res_group_name[config.name], (
            f"{config} mismatch in group name"
        )


@pytest.mark.parametrize(
    ("update_1", "update_2", "expected"),
    [
        pytest.param(
            True,
            False,
            {"a": LocalizationType.GLOBAL, "b": None},
            id="update_true_then_false",
        ),
        pytest.param(
            False,
            True,
            {"a": None, "b": LocalizationType.GLOBAL},
            id="update_false_then_true",
        ),
    ],
)
def test_that_merging_design_matrices_preserves_each_matrix_update_setting(
    tmp_path, update_1, update_2, expected
):
    _create_design_matrix(
        tmp_path / "design_matrix_1.xlsx",
        pl.DataFrame({"REAL": [0, 1, 2], "a": [1, 2, 3]}),
        pl.DataFrame(),
    )
    design_matrix_1 = DesignMatrix.from_config(
        DesignMatrixConfig(
            tmp_path / "design_matrix_1.xlsx",
            "DesignSheet",
            "DefaultSheet",
            update=update_1,
        ),
        gen_kw_update_strategy=LocalizationType.GLOBAL,
    )
    _create_design_matrix(
        tmp_path / "design_matrix_2.xlsx",
        pl.DataFrame({"REAL": [0, 1, 2], "b": [4, 5, 6]}),
        pl.DataFrame(),
    )
    design_matrix_2 = DesignMatrix.from_config(
        DesignMatrixConfig(
            tmp_path / "design_matrix_2.xlsx",
            "DesignSheet",
            "DefaultSheet",
            update=update_2,
        )
    )

    design_matrix_1.merge_with_other(design_matrix_2)

    new_config_parameters = design_matrix_1.merge_with_existing_parameters([])
    update_strategies = {cfg.name: cfg.update_strategy for cfg in new_config_parameters}
    assert update_strategies == expected


def test_reading_design_matrix(tmp_path):
    realizations = [0, 1, 4]
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(
        {
            "REAL": realizations,
            "a": [1, 2, 3],
            "b": [0, 2, 0],
            "c": ["low", "high", "medium"],
        }
    )
    default_sheet_df = pl.DataFrame(
        [["one", 1, ""], ["b", 4, ""], ["d", "case_name", 3]], orient="row"
    )
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)
    design_matrix = DesignMatrix.from_config(
        DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
    )
    design_params = [cfg.name for cfg in design_matrix.parameter_configurations]
    assert all(param in design_params for param in ("a", "b", "c", "one", "d"))
    assert design_matrix.active_realizations == [True, True, False, False, True]


@pytest.mark.parametrize(
    ("real_column", "error_msg"),
    [
        pytest.param(
            [0, 1, 1],
            "REAL column must only contain unique positive integers",
            id="duplicate entries",
        ),
        pytest.param(
            [0, 1.1, 2],
            "REAL column must only contain unique positive integers",
            id="invalid float values",
        ),
        pytest.param(
            [0, "a", 10],
            "REAL column must only contain unique positive integers",
            id="invalid types",
        ),
    ],
)
def test_reading_design_matrix_validate_reals(tmp_path, real_column, error_msg):
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(
        {
            "REAL": real_column,
            "a": [1, 2, 3],
            "b": [0, 2, 0],
            "c": [3, 1, 3],
        },
        strict=False,
    )
    default_sheet_df = pl.DataFrame()
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)

    with pytest.raises(ValueError, match=error_msg):
        DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
        )


@pytest.mark.parametrize(
    ("column_names", "error_msg"),
    [
        pytest.param(
            ["a", "b", "a"],
            "Duplicate parameter names found in design sheet",
            id="duplicate entries",
        ),
        pytest.param(
            ["a   ", "b", "       a"],
            "Duplicate parameter names found in design sheet",
            id="duplicate entries with whitespaces",
        ),
        pytest.param(
            ["a", "b", "parameter name with spaces"],
            "Multiple words in parameter name found in column 2.",
            id="multiple words in parameter name",
        ),
        pytest.param(
            ["a", "b", " "],
            "Empty parameter name found in column 2",
            id="dataframe loads parameter name as whitespace",
        ),
        pytest.param(["a", "b", "3"], "Numeric parameter name found in column 2"),
        pytest.param(
            ["a", "b c d e", 33],
            (
                "Multiple words in parameter name found in column 1 "
                r"\(b c d e\)\.\nNumeric parameter name found in column 2"
            ),
            id="multiple errors",
        ),
    ],
)
def test_reading_design_matrix_validate_headers(tmp_path, column_names, error_msg):
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    default_sheet_df = pl.DataFrame([["one", 1], ["b", 4], ["d", 6]], orient="row")
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)

    with Workbook(design_path) as xl_write:
        design_matrix_df.write_excel(xl_write, worksheet="DesignSheet")
        default_sheet_df.write_excel(
            xl_write, worksheet="DefaultSheet", include_header=False
        )
        ws = xl_write.get_worksheet_by_name("DesignSheet")
        for col_idx, header in enumerate(column_names):
            ws.write(0, col_idx, header)
    with pytest.raises(ValueError, match=error_msg):
        DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
        )


@pytest.mark.parametrize(
    ("values", "error_msg"),
    [
        pytest.param(
            [0, None, 1],
            r"Design matrix contains empty cells or cells with a disallowed value "
            r"\['Row 3, column a'\]",
            id="duplicate entries",
        ),
        pytest.param(
            [0, "      ", 1],
            r"Design matrix contains empty cells or cells with a disallowed value "
            r"\['Row 3, column a'\]",
            id="whitespace entries",
        ),
        pytest.param(
            [0, "some", np.nan],
            r"Design matrix contains empty cells or cells with a disallowed value "
            r"\['Row 4, column a'\]",
            id="invalid float values",
        ),
    ],
)
def test_reading_design_matrix_validate_cells(tmp_path, values, error_msg):
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(
        {
            "REAL": [1, 5, 7],
            "a": values,
            "b": [0, 2, 0],
            "c": [3, 1, 3],
        },
        strict=False,
    )
    default_sheet_df = pl.DataFrame()
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)

    with pytest.raises(ValueError, match=error_msg):
        DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
        )


@pytest.mark.parametrize(
    ("data", "error_msg"),
    [
        pytest.param(
            [["one"], ["b"], ["d"]],
            "Defaults sheet must have at least two columns",
            id="Too few columns",
        ),
        pytest.param(
            [["one", 1], ["b", ""], ["d", 6]],
            r"Default sheet contains empty cells or cells with a disallowed value "
            r"\['Row 2, column 1'\]",
            id="empty cells",
        ),
        pytest.param(
            [["something", 1], ["b", "          "], ["d", 6]],
            r"Default sheet contains empty cells or cells with a disallowed value "
            r"\['Row 2, column 1'\]",
            id="whitespace entries",
        ),
        pytest.param(
            [["something", 1], ["b", "None"], ["d", 6]],
            r"Default sheet contains empty cells or cells with a disallowed value "
            r"\['Row 2, column 1'\]",
            id="None entries",
        ),
        pytest.param(
            [["one", "1"], ["nonfinite", "inf"], ["d", "6"]],
            r"Default sheet contains empty cells or cells with a disallowed value "
            r"\['Row 2, column 1'\]",
            id="infinite_numeric_string",
        ),
        pytest.param(
            [["one", "1"], ["nonfinite", "1e309"], ["d", "6"]],
            r"Default sheet contains empty cells or cells with a disallowed value "
            r"\['Row 2, column 1'\]",
            id="overflowing_numeric_string",
        ),
        pytest.param(
            [["  b", 1], ["b   ", 2], [" a", 3], ["a ", 4]],
            r"Default sheet 'DefaultSheet' contains duplicate parameter names: a, b",
            id="duplicate parameter names",
        ),
        pytest.param(
            [["realization", 1], ["a ", "some"], ["d", 6]],
            r"'realization' is a reserved internal keyword in ERT"
            " and cannot be used as a parameter name.",
            id="realization in default values",
        ),
    ],
)
def test_reading_default_sheet_validation(tmp_path, data, error_msg):
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(
        {
            "REAL": [0, 1, 2],
            "a": [1, 2, 3],
            "b": [0, 2, 0],
            "c": [3, 1, 3],
        }
    )
    default_sheet_df = pl.DataFrame(data, orient="row")
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)

    with pytest.raises(ValueError, match=error_msg):
        DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
        )


def test_that_whitespace_param_names_from_default_sheet_raises_config_error(
    use_tmpdir,
):
    design_path = "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame({"REAL": [0, 1], "a": [1, 2]})
    default_sheet_df = pl.DataFrame([["b c", 1], ["d", 2]], orient="row")
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)

    with pytest.raises(
        ConfigValidationError,
        match=r"parameter names with whitespace: 'b c'",
    ):
        DesignMatrix.from_config(
            DesignMatrixConfig(Path(design_path), "DesignSheet", "DefaultSheet")
        )


def test_default_values_used(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(
        {
            "REAL": [0, 1, 2, 3],
            "a": [1, 2, 3, 4],
            "b": [0, 2, 0, 1],
            "c": ["low", "high", "medium", "low"],
        }
    )
    default_sheet_df = pl.DataFrame(
        [["one", 1], ["b", 4], ["d", "case_name"]], orient="row"
    )
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)
    design_matrix = DesignMatrix.from_config(
        DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
    )
    df = design_matrix.design_matrix_df
    np.testing.assert_equal(df["one"], np.array([1, 1, 1, 1]))
    np.testing.assert_equal(df["b"], np.array([0, 2, 0, 1]))
    np.testing.assert_equal(df["c"], np.array(["low", "high", "medium", "low"]))
    np.testing.assert_equal(
        df["d"],
        np.array(["case_name", "case_name", "case_name", "case_name"]),
    )


def test_that_default_values_preserve_numeric_precision_and_scalar_types(tmp_path):
    expected = {
        "tiny": 1e-10,
        "precise": 1.234567890123,
        "enabled": True,
        "disabled": False,
        "boolean_text": "true",
        "zero": 0,
        "iterations": 42,
        "offset": -3,
    }
    design_path = tmp_path / "defaults.xlsx"
    with Workbook(design_path) as workbook:
        sheet = workbook.add_worksheet("DefaultSheet")
        for row, values in enumerate(expected.items()):
            sheet.write_row(row, 0, values)

    actual = read_default_values(design_path, "DefaultSheet", has_header=False)

    assert actual == expected
    for name, value in expected.items():
        assert type(actual[name]) is type(value), name


def test_whitespace_is_stripped_from_string_parameters(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(
        {
            "REAL": [0, 1, 2, 3],
            "a": [1, 2, 3, 4],
            "b": [0, 2, 0, 1],
            "c": [" low", "high  ", "     medium", "\nlow"],
        }
    )
    default_sheet_df = pl.DataFrame(
        [["one", 1], ["b", 4], ["d", " case_name   "]], orient="row"
    )
    _create_design_matrix(design_path, design_matrix_df, default_sheet_df)
    design_matrix = DesignMatrix.from_config(
        DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
    )
    df = design_matrix.design_matrix_df
    np.testing.assert_equal(df["one"], np.array([1, 1, 1, 1]))
    np.testing.assert_equal(df["b"], np.array([0, 2, 0, 1]))
    np.testing.assert_equal(df["c"], np.array(["low", "high", "medium", "low"]))
    np.testing.assert_equal(
        df["d"],
        np.array(["case_name", "case_name", "case_name", "case_name"]),
    )


def test_that_numeric_string_columns_are_converted(tmp_path):
    realizations = [0, 1, 4]
    design_path = tmp_path / "design_matrix.xlsx"
    design_matrix_df = pl.DataFrame(
        {
            "REAL": realizations,
            "a": ["1", "2", "3"],
            "b": [0, "2.2", "0.1"],
            "c": [10, "high", "medium"],
        },
        strict=False,
    )
    _create_design_matrix(design_path, design_matrix_df)
    design_matrix = DesignMatrix.from_config(
        DesignMatrixConfig(design_path, "DesignSheet", None)
    )
    df = design_matrix.design_matrix_df
    assert df.schema["a"] == pl.Int64
    assert df.schema["b"] == pl.Float64
    assert df.schema["c"] == pl.String
    np.testing.assert_equal(df["a"], np.array([1, 2, 3]))
    np.testing.assert_equal(df["b"], np.array([0, 2.2, 0.1]))
    np.testing.assert_equal(df["c"], np.array(["10", "high", "medium"]))


def test_that_excel_datetime_columns_are_converted_to_strings_with_warning(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    with Workbook(design_path) as wb:
        ws = wb.add_worksheet("DesignSheet")
        date_format = wb.add_format({"num_format": "yyyy-mm-dd"})

        ws.write(0, 0, "REAL")
        ws.write(0, 1, "date_col")
        ws.write(0, 2, "value")

        ws.write(1, 0, 0)
        ws.write_datetime(1, 1, date(2026, 3, 1), date_format)  # type: ignore[arg-type]
        ws.write(1, 2, 1.5)

        ws.write(2, 0, 1)
        ws.write_datetime(2, 1, datetime(2026, 3, 2, 10, 30), date_format)  # ruff: ignore[call-datetime-without-tzinfo]
        ws.write(2, 2, 2.5)

    with pytest.warns(
        ConfigWarning,
        match="The design matrix contains date/datetime columns",
    ):
        design_matrix = DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", None)
        )

    df = design_matrix.design_matrix_df
    assert df.schema["date_col"] == pl.String
    assert "2026-03-01" in df["date_col"][0]
    assert "2026-03-02" in df["date_col"][1]


def test_that_design_sheet_excel_error_cells_raise_config_validation_error(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    with Workbook(design_path) as wb:
        ws = wb.add_worksheet("DesignSheet")

        ws.write(0, 0, "REAL")
        ws.write(0, 1, "a")
        ws.write(0, 11, "")

        ws.write(1, 0, 0)
        ws.write(1, 1, 1)
        ws.write_formula(1, 11, "=DOES_NOT_EXIST()", None, "#NAME?")

    with pytest.raises(
        ConfigValidationError,
        match=(
            r"Design sheet 'DesignSheet' contains invalid Excel cell values: "
            r".*#NAME\?"
        ),
    ):
        DesignMatrix.from_config(DesignMatrixConfig(design_path, "DesignSheet", None))


def test_that_default_sheet_excel_error_cells_raise_config_validation_error(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    with Workbook(design_path) as wb:
        design_sheet = wb.add_worksheet("DesignSheet")
        design_sheet.write(0, 0, "REAL")
        design_sheet.write(0, 1, "a")
        design_sheet.write(1, 0, 0)
        design_sheet.write(1, 1, 1)
        design_sheet.write(2, 0, 1)
        design_sheet.write(2, 1, 2)

        default_sheet = wb.add_worksheet("DefaultSheet")
        default_sheet.write(0, 0, "b")
        default_sheet.write(0, 1, "2")
        default_sheet.write(1, 0, "c")
        default_sheet.write_formula(1, 1, "=DOES_NOT_EXIST()", None, "#NAME?")

    with pytest.raises(
        ConfigValidationError,
        match=r"Default sheet contains empty cells or cells with a disallowed value",
    ):
        DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
        )


def test_that_missing_default_sheet_raises_config_validation_error(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    _write_sheets(design_path, design_rows=[("REAL", "a"), (0, 1)])

    with pytest.raises(ConfigValidationError, match="MissingDefaults"):
        DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", "MissingDefaults")
        )


def test_that_design_sheet_without_parameters_raises_config_validation_error(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    _write_sheets(design_path, design_rows=[(" ",), ("NULL",)])

    with pytest.raises(ConfigValidationError, match="contains no parameters"):
        DesignMatrix.from_config(DesignMatrixConfig(design_path, "DesignSheet", None))


def _write_sheets(
    design_path, design_rows, default_rows=(("dummy_default", 1),)
) -> None:
    """Write sheets cell by cell so that blank rows can be expressed as None."""
    with Workbook(design_path) as xl_write:
        for sheet_name, rows in (
            ("DesignSheet", design_rows),
            ("DefaultSheet", default_rows),
        ):
            worksheet = xl_write.add_worksheet(sheet_name)
            for row_index, row in enumerate(rows):
                for col_index, value in enumerate(row):
                    if value is not None:
                        worksheet.write(row_index, col_index, value)


def test_that_blank_rows_do_not_shift_reported_design_sheet_row(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    _write_sheets(
        design_path,
        design_rows=[
            ("REAL", "a", "b"),
            (1, 0, 0),
            (None, None, None),
            (None, None, None),
            (5, None, 2),  # spreadsheet row 5, empty cell in column a
            (7, 1, 3),
        ],
    )

    with pytest.raises(
        ConfigValidationError,
        match=r"Design matrix contains empty cells or cells with a disallowed value "
        r"\['Row 5, column a'\]",
    ):
        DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
        )


def test_that_blank_rows_do_not_shift_reported_default_sheet_row(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    _write_sheets(
        design_path,
        design_rows=[("REAL", "a"), (0, 1), (1, 2)],
        default_rows=[
            ("one", 1),
            (None, None),
            ("  ", "\t "),
            ("b", "   "),  # spreadsheet row 4, empty cell
            ("d", 6),
        ],
    )

    with pytest.raises(
        ConfigValidationError,
        match=r"Default sheet contains empty cells or cells with a disallowed value "
        r"\['Row 4, column 1'\]",
    ):
        DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
        )


def test_that_empty_and_whitespace_only_default_rows_are_ignored(tmp_path):
    design_path = tmp_path / "design_matrix.xlsx"
    _write_sheets(
        design_path,
        design_rows=[
            ("REAL", "a"),
            (0, 1),
            (None, None),
            (1, 2),
            (None, None),
        ],
        default_rows=[("one", 1), (None, None), ("  ", "\t "), ("d", 6)],
    )

    design_matrix = DesignMatrix.from_config(
        DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
    )

    assert design_matrix.design_matrix_df["realization"].to_list() == [0, 1]
    assert design_matrix.design_matrix_df["a"].to_list() == [1, 2]
    assert design_matrix.design_matrix_df["one"].to_list() == [1, 1]
    assert design_matrix.design_matrix_df["d"].to_list() == [6, 6]


@pytest.mark.parametrize("leading_blank_rows", [0, 1, 2, 3])
def test_that_blank_rows_above_the_data_do_not_shift_reported_rows_in_default_sheet(
    tmp_path, leading_blank_rows
):
    design_path = tmp_path / "design_matrix.xlsx"
    blank = [(None, None)] * leading_blank_rows
    _write_sheets(
        design_path,
        design_rows=[("REAL", "a"), (0, 1), (1, 2)],
        default_rows=[*blank, ("one", 1), ("b", None)],
    )

    bad_row = leading_blank_rows + 2
    with pytest.raises(
        ConfigValidationError,
        match=r"Default sheet contains empty cells or cells with a disallowed value "
        rf"\['Row {bad_row}, column 1'\]",
    ):
        DesignMatrix.from_config(
            DesignMatrixConfig(design_path, "DesignSheet", "DefaultSheet")
        )
