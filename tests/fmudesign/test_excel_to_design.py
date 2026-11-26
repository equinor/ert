import re
from datetime import date
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest
from ruamel.yaml import YAML

from fmudesign import (
    DesignConfig,
    FmudesignError,
    config_to_yaml,
    excel_to_config,
)
from fmudesign._excel_to_design import (
    _assert_no_merged_cells,
)
from fmudesign.design_input import _read_dependencies
from fmudesign.utils import _has_value, map_dependencies
from tests.fmudesign._configurations import full_mc_configuration

MOCK_GENERAL_INPUT = pd.DataFrame(
    data=[
        ["designtype", "onebyone"],
        ["repeats", "10"],
        ["rms_seeds", "default"],
        ["background", "None"],
        ["distribution_seed", 42],
    ]
)

MOCK_DESIGNINPUT = pd.DataFrame(
    data=[["sensname", "numreal", "type", "param_name"], ["rms_seed", "", "seed", ""]]
)


def _write_config_workbook(
    path,
    *,
    general_input=MOCK_GENERAL_INPUT,
    design_input=MOCK_DESIGNINPUT,
    defaultvalues=None,
    background=None,
    correlations=None,
    general_sheet="general_input",
    design_sheet="designinput",
    default_sheet="defaultvalues",
    background_sheet="backgroundsheet",
    correlation_sheet="corr1",
):
    if defaultvalues is None:
        defaultvalues = pd.DataFrame()
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        general_input.to_excel(
            writer, sheet_name=general_sheet, index=False, header=None
        )
        design_input.to_excel(writer, sheet_name=design_sheet, index=False, header=None)
        defaultvalues.to_excel(
            writer, sheet_name=default_sheet, index=False, header=None
        )
        if background is not None:
            background.to_excel(
                writer, sheet_name=background_sheet, index=False, header=None
            )
        if correlations is not None:
            correlations.to_excel(
                writer, sheet_name=correlation_sheet, index=False, header=None
            )
    return path


def test_that_excel_to_design_parses_workbook_into_configuration_dictionary(use_tmpdir):
    input_path = _write_config_workbook("designinput.xlsx")
    design_config = excel_to_config(input_path)

    assert isinstance(design_config, DesignConfig)
    assert design_config.designtype == "onebyone"
    assert design_config.distribution_seed == 42
    assert design_config.defaultvalues == {}
    assert isinstance(design_config.sensitivities, dict)

    sens = design_config.sensitivities
    assert sens["rms_seed"]["seedname"] == "RMS_SEED"
    assert sens["rms_seed"]["senstype"] == "seed"

    alternate_path = _write_config_workbook(
        "designinput2.xlsx",
        general_sheet="Generalinput",
        design_sheet="Design_input",
        default_sheet="DefaultValues",
    )
    design_config = excel_to_config(alternate_path)
    assert isinstance(design_config, DesignConfig)
    assert design_config.sensitivities["rms_seed"]["senstype"] == "seed"

    yaml_file = "dictdesign.yaml"
    config_to_yaml(design_config, yaml_file)
    assert "RMS_SEED" in Path(yaml_file).read_text(encoding="utf-8")


def test_that_duplicate_sensitivity_names_raise_value_error(use_tmpdir):
    mock_erroneous_designinput = pd.DataFrame(
        data=[
            ["sensname", "numreal", "type", "param_name"],
            ["rms_seed", "", "seed", None],
            ["rms_seed", "", "seed", None],
            [np.nan, "", "seed", None],  # NaN sensname - should be ignored
            ["", "", "seed", None],  # Empty string - should be ignored
            ["valid_name", "", "seed", None],  # Valid unique name
        ]
    )
    input_path = _write_config_workbook(
        "designinput.xlsx", design_input=mock_erroneous_designinput
    )

    with pytest.raises(
        FmudesignError, match="Two sensitivities cannot share the same sensname"
    ):
        excel_to_config(input_path)


@pytest.mark.parametrize("first_name", ["faults", 1])
def test_that_numeric_sensitivity_names_are_read_as_text(use_tmpdir, first_name):
    design_input = pd.DataFrame(
        data=[
            ["sensname", "numreal", "type", "param_name"],
            [first_name, "", "seed", ""],
            [2, "", "seed", ""],
        ]
    )
    input_path = _write_config_workbook("designinput.xlsx", design_input=design_input)

    assert list(excel_to_config(input_path).sensitivities) == [str(first_name), "2"]


@pytest.mark.parametrize(
    ("first_name", "named_rows"),
    [("", []), ("", [["rms_seed", "", "seed", ""]]), ("   ", [])],
    ids=["empty column", "unnamed leading row", "whitespace-only name"],
)
def test_that_first_design_input_row_without_sensname_raises_error(
    use_tmpdir, first_name, named_rows
):
    design_input = pd.DataFrame(
        data=[
            ["sensname", "numreal", "type", "param_name"],
            [first_name, "", "seed", ""],
            *named_rows,
        ]
    )
    input_path = _write_config_workbook("designinput.xlsx", design_input=design_input)

    with pytest.raises(FmudesignError, match="first row of the designinput sheet"):
        excel_to_config(input_path)


def test_that_whitespace_only_sensname_continues_the_sensitivity_above(use_tmpdir):
    design_input = pd.DataFrame(
        data=[
            ["sensname", "type", "param_name", "dist_name", "dist_param1"],
            ["rms_seed", "seed", "A", "const", 1],
            ["   ", "", "B", "const", 2],
        ]
    )
    input_path = _write_config_workbook("designinput.xlsx", design_input=design_input)

    sensitivities = excel_to_config(input_path).sensitivities
    assert list(sensitivities) == ["rms_seed"]
    assert list(sensitivities["rms_seed"]["parameters"]) == ["A", "B"]


@pytest.mark.parametrize(
    "blank_row",
    [["   ", "", "", "", ""], ["", "", "   ", "", ""]],
    ids=["whitespace sensname", "whitespace param_name"],
)
def test_that_rows_holding_only_whitespace_are_ignored(use_tmpdir, blank_row):
    design_input = pd.DataFrame(
        data=[
            ["sensname", "type", "param_name", "dist_name", "dist_param1"],
            blank_row,
            ["rms_seed", "seed", "A", "const", 1],
            blank_row,
            ["", "", "B", "const", 2],
        ]
    )
    input_path = _write_config_workbook("designinput.xlsx", design_input=design_input)

    sensitivities = excel_to_config(input_path).sensitivities
    assert list(sensitivities) == ["rms_seed"]
    assert list(sensitivities["rms_seed"]["parameters"]) == ["A", "B"]


def test_that_whitespace_around_design_input_text_is_stripped(use_tmpdir):
    design_input = pd.DataFrame(
        data=[
            ["sensname", "type", "param_name", "dist_name", "dist_param1"],
            ["rms_seed", " seed ", " A ", " const ", 1],
        ]
    )
    input_path = _write_config_workbook("designinput.xlsx", design_input=design_input)

    sensitivities = excel_to_config(input_path).sensitivities
    assert sensitivities["rms_seed"]["parameters"] == {"A": ["const", 1]}


def test_that_whitespace_only_cell_in_a_populated_row_counts_as_empty(use_tmpdir):
    design_input = pd.DataFrame(
        data=[
            ["sensname", "type", "param_name", "dist_name", "dist_param1"],
            ["rms_seed", "seed", "A", "const", "   "],
            ["", "", "B", "const", "low"],
            ["", "", "C", "const", 3],
        ]
    )
    input_path = _write_config_workbook("designinput.xlsx", design_input=design_input)

    with pytest.raises(FmudesignError, match='a value in "dist_param1"'):
        excel_to_config(input_path)


def test_that_excel_to_design_strips_sensitivity_and_parameter_name_whitespace(
    use_tmpdir,
):
    """Spaces before and after parameter names are probably
    invisible user errors in Excel sheets. Remove them.
    """
    mock_spacious_designinput = pd.DataFrame(
        data=[
            ["sensname", "numreal", "type", "param_name"],
            ["rms_seed   ", "", "seed", ""],
        ]
    )
    defaultvalues_spacious = pd.DataFrame(
        data=[
            ["parametername", "value"],
            ["  spacious_multiplier", 1.2],
            ["spacious2  ", 3.3],
        ]
    )
    input_path = _write_config_workbook(
        "designinput.xlsx",
        design_input=mock_spacious_designinput,
        defaultvalues=defaultvalues_spacious,
    )

    design_config = excel_to_config(input_path)
    assert next(iter(design_config.sensitivities.keys())) == "rms_seed"
    assert design_config.defaultvalues == {
        "spacious_multiplier": 1.2,
        "spacious2": 3.3,
    }


def test_that_excel_to_design_rejects_duplicate_default_names_after_trimming(
    use_tmpdir,
):
    input_path = _write_config_workbook(
        "designinput.xlsx",
        defaultvalues=pd.DataFrame(
            [
                ["parametername", "value"],
                ["  a", 1],
                ["a   ", 2],
            ]
        ),
    )

    with pytest.raises(FmudesignError, match="duplicate parameter names"):
        excel_to_config(input_path)


def test_that_whitespace_param_names_from_default_sheet_raises_fmudesign_error(
    use_tmpdir,
):
    input_path = _write_config_workbook(
        "designinput.xlsx",
        defaultvalues=pd.DataFrame(
            [
                ["parametername", "value"],
                ["a", 1],
                ["b c", 2],
            ]
        ),
    )

    with pytest.raises(
        FmudesignError,
        match=r"parameter names with whitespace: 'b c'",
    ):
        excel_to_config(input_path)


def test_that_mixed_sensitivity_types_raise_value_error(use_tmpdir):
    mock_erroneous_designinput = pd.DataFrame(
        data=[
            ["sensname", "numreal", "type", "param_name"],
            ["rms_seed", "", "seed", ""],
            ["", "", "dist", ""],
        ]
    )
    input_path = _write_config_workbook(
        "designinput.xlsx", design_input=mock_erroneous_designinput
    )

    with pytest.raises(FmudesignError, match="contains more than one sensitivity type"):
        excel_to_config(input_path)


@pytest.mark.parametrize(
    ("sens_type", "problem"),
    [
        ("montecarlo", "has invalid type 'montecarlo'"),
        ("", "has no type on its first row"),
    ],
)
def test_that_invalid_sensitivity_type_error_lists_valid_types(
    use_tmpdir, sens_type, problem
):
    design_input = pd.DataFrame(
        data=[
            ["sensname", "numreal", "type", "param_name"],
            ["Sens_1", "", sens_type, ""],
        ]
    )
    input_path = _write_config_workbook("designinput.xlsx", design_input=design_input)

    with pytest.raises(
        FmudesignError,
        match=(
            rf"Sensitivity 'Sens_1' in the design input sheet {problem}\. "
            r"Valid types are: seed, scenario, dist, ref, background, extern\."
        ),
    ):
        excel_to_config(input_path)


@pytest.mark.parametrize(
    ("value", "expected"), [(1, True), (np.nan, False), (None, True)]
)
def test_that_has_value_treats_only_nan_as_missing(value, expected):
    assert _has_value(value) is expected


def test_that_excel_to_design_parses_background_sheet(use_tmpdir):
    general_input = pd.DataFrame(
        data=[
            ["designtype", "onebyone"],
            ["repeats", 3],
            ["rms_seeds", "default"],
            ["background", "backgroundsheet"],
            ["distribution_seed", 42],
        ]
    )
    defaultvalues = pd.DataFrame(
        data=[["param_name", "default_value"], ["extraseed", "0"]]
    )
    background = pd.DataFrame(
        data=[
            ["param_name", "dist_name", "dist_param1"],
            ["extraseed", "scenario", "30,40,50"],
        ]
    )

    input_path = _write_config_workbook(
        "designinput.xlsx",
        general_input=general_input,
        defaultvalues=defaultvalues,
        background=background,
        design_sheet="design_input",
    )

    design_config = excel_to_config(input_path)

    # Assert it has been interpreted correctly from input files:
    assert design_config.background["parameters"]["extraseed"] == [
        "scenario",
        ["30,40,50"],
        None,
    ]
    assert design_config.repeats == 3
    assert design_config.defaultvalues["extraseed"] == 0


def _write_background_workbook(path, background, corr_matrix, background_name):
    general_input = pd.DataFrame(
        data=[
            ["designtype", "onebyone"],
            ["repeats", 3],
            ["rms_seeds", "default"],
            ["background", background_name],
            ["distribution_seed", 42],
        ]
    )
    defaultvalues = pd.DataFrame(
        columns=["param_name", "default_value"], data=[["PARAM_A", 0], ["PARAM_B", 0]]
    )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        general_input.to_excel(
            writer, sheet_name="general_input", index=False, header=None
        )
        MOCK_DESIGNINPUT.to_excel(
            writer, sheet_name="designinput", index=False, header=None
        )
        defaultvalues.to_excel(writer, sheet_name="defaultvalues", index=False)
        background.to_excel(
            writer, sheet_name="backgroundsheet", index=False, header=None
        )
        if corr_matrix is not None:
            corr_matrix.to_excel(writer, sheet_name="bgcorr")
    return path


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.parametrize("sheet", ["designinput", "backgroundsheet"])
@pytest.mark.parametrize(
    ("missing_field", "error"),
    [
        (
            "param_name",
            (
                r"(Dist sensitivity uncertainty|Background parameters)"
                r".*empty parameter name"
            ),
        ),
        (
            "dist_param1",
            r"Parameter PARAM_A .*empty first distribution parameter",
        ),
        (
            "dist_param2",
            r'Parameter PARAM_A .*"dist_param3" while "dist_param2" is empty',
        ),
        (
            "dist_param3",
            r'Parameter PARAM_A .*"dist_param4" while "dist_param3" is empty',
        ),
    ],
    ids=[
        "missing-name",
        "missing-first-argument",
        "gap-before-third",
        "gap-before-fourth",
    ],
)
def test_that_missing_distribution_fields_report_the_field_and_source(
    sheet, missing_field, error
):
    row = {
        "param_name": "PARAM_A",
        "dist_name": "normal",
        "dist_param1": 0,
        "dist_param2": 1,
        "dist_param3": -1,
        "dist_param4": 1,
    }
    row[missing_field] = None
    if sheet == "designinput":
        row = {"sensname": "uncertainty", "type": "dist", **row}
    distribution_rows = pd.DataFrame([list(row), list(row.values())])
    input_path = "designinput.xlsx"

    if sheet == "designinput":
        _write_config_workbook(input_path, design_input=distribution_rows)
    else:
        _write_background_workbook(input_path, distribution_rows, None, sheet)

    with pytest.raises(FmudesignError, match=error) as exc_info:
        excel_to_config(input_path)

    message = str(exc_info.value).lower()
    if sheet == "backgroundsheet":
        assert "background" in message
    else:
        assert "background" not in message


BACKGROUND_WITH_CORR = pd.DataFrame(
    data=[
        ["param_name", "dist_name", "dist_param1", "dist_param2", "corr_sheet"],
        ["PARAM_A", "uniform", 0, 1, "bgcorr"],
        ["PARAM_B", "uniform", 0, 1, "bgcorr"],
    ]
)


@pytest.mark.parametrize(
    ("index", "columns", "error"),
    [
        (
            ["PARAM_A", "PARAM_B"],
            ["PARAM_A", "PARAM_TYPO"],
            "Mismatch between column and index in correlation",
        ),
        (
            ["PARAM_A", "PARAM_TYPO"],
            ["PARAM_A", "PARAM_TYPO"],
            "Mismatch between parameters",
        ),
    ],
)
def test_that_invalid_background_correlation_sheet_raises_value_error(
    use_tmpdir, index, columns, error
):
    corr_matrix = pd.DataFrame(
        [[1.0, np.nan], [0.5, 1.0]],
        index=index,
        columns=columns,
    )
    input_path = _write_background_workbook(
        "designinput.xlsx",
        BACKGROUND_WITH_CORR,
        corr_matrix,
        "backgroundsheet",
    )

    with pytest.raises(FmudesignError, match=error):
        excel_to_config(input_path)


def test_that_missing_correlation_sheet_raises_fmudesign_error(use_tmpdir):
    input_path = _write_background_workbook(
        "designinput.xlsx", BACKGROUND_WITH_CORR, None, "backgroundsheet"
    )

    with pytest.raises(
        FmudesignError,
        match=(
            r"Correlation sheet 'bgcorr' could not be read from 'designinput.xlsx'"
            r".*\nSheets in workbook: \['general_input', 'designinput', "
            r"'defaultvalues', 'backgroundsheet'\]"
        ),
    ):
        excel_to_config(input_path)


def test_that_non_numeric_correlation_entry_raises_fmudesign_error(use_tmpdir):
    corr_matrix = pd.DataFrame(
        [[1.0, np.nan], ["0,5", 1.0]],
        index=["PARAM_A", "PARAM_B"],
        columns=["PARAM_A", "PARAM_B"],
    )
    input_path = _write_background_workbook(
        "designinput.xlsx", BACKGROUND_WITH_CORR, corr_matrix, "backgroundsheet"
    )

    with pytest.raises(
        FmudesignError,
        match=(
            r"All elements in matrix in corr sheet bgcorr must be numbers or "
            r"blank, got: .*'0,5'"
        ),
    ):
        excel_to_config(input_path)


def test_that_missing_background_sheet_error_lists_available_sheets(use_tmpdir):
    input_path = _write_background_workbook(
        "designinput.xlsx", BACKGROUND_WITH_CORR, None, "typo_sheet"
    )

    with pytest.raises(FmudesignError, match="Sheets in workbook") as exc_info:
        excel_to_config(input_path)

    message = str(exc_info.value)
    assert "typo_sheet" in message
    assert "backgroundsheet" in message
    assert "Use 'None' as background" in message


@pytest.mark.parametrize(
    "background_name", ["Backgroundsheet", "background_sheet", " backgroundsheet "]
)
def test_that_background_sheet_matching_ignores_case_underscores_and_whitespace(
    use_tmpdir, background_name
):
    corr_matrix = pd.DataFrame(
        [[1.0, np.nan], [0.5, 1.0]],
        index=["PARAM_A", "PARAM_B"],
        columns=["PARAM_A", "PARAM_B"],
    )
    input_path = _write_background_workbook(
        "designinput.xlsx",
        BACKGROUND_WITH_CORR,
        corr_matrix,
        background_name,
    )

    background = excel_to_config(input_path).background
    assert list(background["parameters"]) == ["PARAM_A", "PARAM_B"]
    assert background["correlations"]["sheetnames"] == ["bgcorr"]


def test_that_whitespace_around_background_sheet_text_is_stripped(use_tmpdir):
    background = pd.DataFrame(
        data=[
            ["param_name", "dist_name", "dist_param1"],
            [" PARAM_A ", " const ", " high "],
        ]
    )
    input_path = _write_background_workbook(
        "designinput.xlsx", background, None, "backgroundsheet"
    )

    assert excel_to_config(input_path).background["parameters"] == {
        "PARAM_A": ["const", ["high"], None]
    }


def test_that_missing_background_csv_file_raises_value_error(use_tmpdir):
    input_path = _write_background_workbook(
        "designinput.xlsx",
        BACKGROUND_WITH_CORR,
        None,
        "missing_background.csv",
    )

    with pytest.raises(
        FmudesignError,
        match=r"Sheet 'missing_background.csv' with background parameters, "
        "specified in the general input sheet, "
        "was not found in 'designinput.xlsx'.",
    ):
        excel_to_config(input_path)


@pytest.mark.parametrize("background_name", ["None", "none", np.nan])
def test_that_none_like_background_names_disable_background(
    use_tmpdir, background_name
):
    input_path = _write_background_workbook(
        "designinput.xlsx", BACKGROUND_WITH_CORR, None, background_name
    )

    assert excel_to_config(input_path).background is None


def test_that_assert_no_merged_cells_rejects_merged_cells(tmp_path):
    input_path = tmp_path / "test_file.xlsx"
    test_data = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    test_data.to_excel(input_path, sheet_name="sheet1", index=False)

    workbook = openpyxl.load_workbook(input_path)
    workbook["sheet1"].merge_cells("A1:B1")
    workbook.save(input_path)
    workbook.close()

    with pytest.raises(FmudesignError, match="Merged cells"):
        _assert_no_merged_cells(input_path)


def test_that_excel_to_design_preserves_seed_strategy(use_tmpdir):
    general = pd.DataFrame(
        data=[
            ["designtype", "onebyone"],
            ["repeats", "10"],
            ["rms_seeds", "default"],
            ["background", "None"],
            ["distribution_seed", 42],
            ["seed_strategy", "independent"],
        ]
    )
    designinput = pd.DataFrame(
        data=[
            ["sensname", "numreal", "type", "param_name"],
            ["rms_seed", "", "seed", ""],
        ]
    )
    input_path = _write_config_workbook(
        "designinput.xlsx",
        general_input=general,
        design_input=designinput,
    )
    dict_design = excel_to_config(input_path)
    assert dict_design.seed_strategy == "independent"


def _write_dependency_workbook(path, rows):
    workbook = openpyxl.Workbook()
    sheet = workbook.create_sheet("dependencies")
    for row in rows:
        sheet.append(row)
    workbook.save(path)
    workbook.close()
    return path


def test_that_dependency_columns_map_by_parameter_name_and_source_value(tmp_path):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx",
        [
            ["MULTIPLIER", "SOURCE", "LABEL"],
            [1, "high", "sand"],
            [2.5, 2, "mixed"],
            [-3, "low", "shale"],
        ],
    )
    dependencies = _read_dependencies(
        filename=str(input_path), sheetname="dependencies", from_parameter="SOURCE"
    )

    result = map_dependencies(
        pd.DataFrame({"SOURCE": ["low", 2, "high"]}),
        dependencies={"SOURCE": dependencies},
    )

    assert result.to_dict(orient="list") == {
        "SOURCE": ["low", 2, "high"],
        "MULTIPLIER": [-3, 2.5, 1],
        "LABEL": ["shale", "mixed", "sand"],
    }


def test_that_whitespace_around_dependency_sheet_text_is_stripped(tmp_path):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx",
        [[" SOURCE ", " TARGET "], [" high ", " upper "]],
    )

    assert _read_dependencies(
        filename=str(input_path), sheetname="dependencies", from_parameter="SOURCE"
    ) == {"from_values": ["high"], "to_params": {"TARGET": ["upper"]}}


def test_that_numeric_dependency_keys_and_targets_preserve_precision(tmp_path):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx",
        [
            ["SOURCE", "TARGET"],
            [1.9999999999, 1e-10],
            [2, 0.123456789012345],
            ["other", -1e-10],
        ],
    )
    dependencies = _read_dependencies(
        filename=str(input_path), sheetname="dependencies", from_parameter="SOURCE"
    )

    result = map_dependencies(
        pd.DataFrame({"SOURCE": [2, "other", 1.9999999999]}),
        dependencies={"SOURCE": dependencies},
    )

    assert result.to_dict(orient="list") == {
        "SOURCE": [2, "other", 1.9999999999],
        "TARGET": [0.123456789012345, -1e-10, 1e-10],
    }


def test_that_native_excel_dates_and_text_timestamps_map_to_distinct_values(tmp_path):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx",
        [
            ["SOURCE", "TARGET"],
            [date(2018, 11, 2), "native-date"],
            ["2018-11-02 00:00:00", "text-timestamp"],
        ],
    )
    dependencies = _read_dependencies(
        filename=str(input_path), sheetname="dependencies", from_parameter="SOURCE"
    )

    result = map_dependencies(
        pd.DataFrame({"SOURCE": ["2018-11-02 00:00:00", "2018-11-02"]}),
        dependencies={"SOURCE": dependencies},
    )

    assert result.to_dict(orient="list") == {
        "SOURCE": ["2018-11-02 00:00:00", "2018-11-02"],
        "TARGET": ["text-timestamp", "native-date"],
    }


def test_that_excel_booleans_match_title_case_dependency_categories(tmp_path):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx",
        [
            ["SOURCE", "TARGET"],
            [True, False],
            ["true", "false"],
            ["TRUE", "FALSE"],
        ],
    )
    dependencies = _read_dependencies(
        filename=str(input_path), sheetname="dependencies", from_parameter="SOURCE"
    )

    result = map_dependencies(
        pd.DataFrame({"SOURCE": ["True", "true", "TRUE"]}),
        dependencies={"SOURCE": dependencies},
    )

    assert result.to_dict(orient="list") == {
        "SOURCE": ["True", "true", "TRUE"],
        "TARGET": ["False", "false", "FALSE"],
    }


def test_that_unnamed_dependency_columns_and_blank_rows_are_ignored(tmp_path):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx",
        [
            ["SOURCE", None, "TARGET", "", " \t "],
            ["high", "note", "upper", "note", "note"],
            [None, None, None, None, None],
            [None, "note", None, "note", "note"],
            [" \t", "note", "\n ", "note", "note"],
            ["low", "note", "lower", "note", "note"],
        ],
    )

    assert _read_dependencies(
        filename=str(input_path), sheetname="dependencies", from_parameter="SOURCE"
    ) == {
        "from_values": ["high", "low"],
        "to_params": {"TARGET": ["upper", "lower"]},
    }


@pytest.mark.parametrize(
    ("row", "missing_parameter"),
    [
        pytest.param([None, 0], "SOURCE", id="missing-source"),
        pytest.param([" \t", 0], "SOURCE", id="whitespace-source"),
        pytest.param(["middle", None], "TARGET", id="missing-target"),
        pytest.param(["middle", ""], "TARGET", id="empty-target"),
        pytest.param(["middle", " \t"], "TARGET", id="whitespace-target"),
        pytest.param(["middle", "#N/A"], "TARGET", id="excel-error"),
    ],
)
def test_that_incomplete_dependency_rows_raise_a_configuration_error(
    tmp_path, row, missing_parameter
):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx",
        [["SOURCE", "TARGET"], ["high", 20], [None, None], row],
    )

    with pytest.raises(
        FmudesignError,
        match=f"Missing dependency value for parameter '{missing_parameter}' "
        "in sheet 'dependencies', row 4",
    ):
        _read_dependencies(
            filename=str(input_path), sheetname="dependencies", from_parameter="SOURCE"
        )


def test_that_dependency_headers_without_rows_copy_source_values(tmp_path):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx", [["SOURCE", None, "COPY", ""]]
    )
    dependencies = _read_dependencies(
        filename=str(input_path), sheetname="dependencies", from_parameter="SOURCE"
    )

    result = map_dependencies(
        pd.DataFrame({"SOURCE": ["C1", "C2"]}),
        dependencies={"SOURCE": dependencies},
    )

    assert result.to_dict(orient="list") == {
        "SOURCE": ["C1", "C2"],
        "COPY": ["C1", "C2"],
    }


@pytest.mark.parametrize("duplicate_parameter", ["SOURCE", "TARGET"])
def test_that_duplicate_dependency_parameter_names_raise_value_error(
    tmp_path, duplicate_parameter
):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx",
        [["SOURCE", "TARGET", duplicate_parameter]],
    )

    with pytest.raises(
        FmudesignError,
        match="Duplicate parameter names in dependency sheet 'dependencies'",
    ):
        _read_dependencies(
            filename=str(input_path), sheetname="dependencies", from_parameter="SOURCE"
        )


def test_that_missing_dependency_worksheet_raises_value_error(tmp_path):
    input_path = _write_dependency_workbook(
        tmp_path / "dependencies.xlsx", [["SOURCE", "TARGET"]]
    )

    with pytest.raises(FmudesignError, match="Worksheet 'missing' not found"):
        _read_dependencies(
            filename=str(input_path), sheetname="missing", from_parameter="SOURCE"
        )


@pytest.mark.parametrize(
    "rows", [[], [["OTHER"], [1]]], ids=["empty-sheet", "missing-source"]
)
def test_that_dependency_sheet_without_source_parameter_raises_value_error(
    tmp_path, rows
):
    input_path = _write_dependency_workbook(tmp_path / "dependencies.xlsx", rows)

    with pytest.raises(
        FmudesignError,
        match=r"Parameter SOURCE.*sheet specifying the dependencies dependencies.*"
        r"does not contain the input parameter",
    ):
        _read_dependencies(
            filename=str(input_path),
            sheetname="dependencies",
            from_parameter="SOURCE",
        )


def test_that_config_to_yaml_does_not_dump_python_specific_content(use_tmpdir):
    design_config = full_mc_configuration(Path("foo.xlsx"))
    config_to_yaml(design_config, "dump.yaml")
    yaml_content = Path("dump.yaml").read_text(encoding="utf-8")
    assert "SeedStrategy" not in yaml_content
    assert "!!python/object" not in yaml_content
    assert "design_config.DesignConfig" not in yaml_content
    assert "_pydantic_" not in yaml_content


def test_that_config_to_roundtrip_recreates_design_config(use_tmpdir):
    design_config = full_mc_configuration(Path("foo.xlsx"))
    config_to_yaml(design_config, "dump.yaml")
    yaml = YAML()
    yaml_content = yaml.load(Path("dump.yaml").read_text(encoding="utf-8"))
    assert design_config == DesignConfig(**yaml_content)


def test_that_empty_rms_seeds_file_raises_value_error(use_tmpdir):
    empty_file = "seeds.txt"
    Path(empty_file).touch()
    general_input = MOCK_GENERAL_INPUT.copy()
    general_input.loc[len(MOCK_GENERAL_INPUT)] = ["rms_seeds", empty_file]

    design_file = "foo.xlsx"
    _write_config_workbook(path=design_file, general_input=general_input)

    with pytest.raises(FmudesignError, match="at least one seed"):
        excel_to_config(design_file)


def test_that_empty_parameter_name_with_decimals_is_dropped_in_config(use_tmpdir):
    wb_path = "design.xlsx"
    design_input = pd.DataFrame(
        [
            ["sensname", "numreal", "type", "param_name", "decimals"],
            ["rms_seed", "", "seed", "", 2],
            ["default", 1, "ref", "foo", 3],
        ]
    )
    _write_config_workbook(wb_path, design_input=design_input)
    config = excel_to_config(wb_path)
    assert config.decimals == {"foo": 3}


def test_that_missing_sensname_column_in_designinput_raises_error(use_tmpdir):
    design_input = pd.DataFrame(
        data=[
            ["name", "numreal", "type", "param_name"],
            ["rms_seed", "", "seed", ""],
        ]
    )
    input_path = _write_config_workbook("designinput.xlsx", design_input=design_input)

    with pytest.raises(
        FmudesignError,
        match=re.escape("The designinput sheet is missing required 'sensname' column."),
    ):
        excel_to_config(input_path)


def test_that_non_existent_input_file_raises_fmudesign_error(use_tmpdir):
    file = "design.xlsx"

    with pytest.raises(FmudesignError, match=re.escape(f"{file}' is not a file")):
        excel_to_config(str(file))


def test_that_invalid_input_file_extension_raises_fmudesign_error(tmp_path):
    input_path = tmp_path / "design.txt"
    input_path.touch()

    with pytest.raises(
        FmudesignError, match=re.escape("must have file extension .xlsx")
    ):
        excel_to_config(str(input_path))


def test_that_empty_input_file_raises_fmudesign_error(tmp_path):
    input_path = tmp_path / "design.xlsx"
    input_path.touch()

    with pytest.raises(FmudesignError, match=re.escape("is not a valid .xlsx file")):
        excel_to_config(str(input_path))


def test_that_corrupted_xlsx_file_raises_fmudesign_error(tmp_path):
    input_path = tmp_path / "design.xlsx"
    input_path.write_bytes(b"foo bar")

    with pytest.raises(FmudesignError, match=re.escape("is not a valid .xlsx file")):
        excel_to_config(str(input_path))


def test_that_workbook_distribution_seed_takes_precedence_over_fallback_seed(
    use_tmpdir,
):
    input_path = _write_config_workbook("designinput.xlsx")

    design_config = excel_to_config(input_path, fallback_distribution_seed=7)

    assert design_config.distribution_seed == 42


def test_that_fallback_distribution_seed_is_used_when_workbook_has_none(use_tmpdir):
    general_input = MOCK_GENERAL_INPUT.copy()
    general_input.loc[general_input[0] == "distribution_seed", 1] = "None"
    input_path = _write_config_workbook("designinput.xlsx", general_input=general_input)

    design_config = excel_to_config(input_path, fallback_distribution_seed=7)

    assert design_config.distribution_seed == 7


def test_that_negative_fallback_distribution_seed_raises_fmudesign_error(use_tmpdir):
    general_input = MOCK_GENERAL_INPUT.copy()
    general_input.loc[general_input[0] == "distribution_seed", 1] = "None"
    input_path = _write_config_workbook("designinput.xlsx", general_input=general_input)

    with pytest.raises(
        FmudesignError, match="must be a non-negative integer, was '-1'"
    ):
        excel_to_config(input_path, fallback_distribution_seed=-1)
