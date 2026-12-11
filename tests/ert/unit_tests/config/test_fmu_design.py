import re
import shutil
import warnings
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from textwrap import dedent

import openpyxl
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import fmudesign
from ert.config import ConfigValidationError, ConfigWarning, ErtConfig
from fmudesign import DesignMatrix as FmudesignDesignMatrix
from fmudesign import excel_to_config
from fmudesign.fmudesignrunner import EXAMPLES


def write_fmu_design_workbook(
    path: str | Path,
    *,
    general_sheet: str = "general_input",
    design_sheet: str = "designinput",
    default_sheet: str = "defaultvalues",
    design_values: str = "faults,,scenario,FAULT_POSITION,east,-1,west,1",
    default_values: str = "FAULT_POSITION,0\nOWC,2650",
    rms_seeds: str = "None",
    distribution_seed: str = "None",
) -> None:
    sheets = {
        general_sheet: dedent(
            f"""\
            designtype,onebyone
            repeats,1
            rms_seeds,{rms_seeds}
            background,None
            distribution_seed,{distribution_seed}"""
        ),
        design_sheet: (
            "sensname,numreal,type,param_name,senscase1,value1,senscase2,value2,"
            f"dist_name,dist_param1,dist_param2\n{design_values}"
        ),
        default_sheet: f"param_name,default_values\n{default_values}",
    }

    workbook = openpyxl.Workbook(write_only=True)
    for sheet_name, csv in sheets.items():
        sheet = workbook.create_sheet(sheet_name)
        for line in csv.splitlines():
            sheet.append(line.split(","))
    workbook.save(path)


def parse_ert_config_with_fmu_design(
    fmu_design_line: str = "FMU_DESIGN design.xlsx",
) -> ErtConfig:
    Path("config.ert").write_text(
        f"""
        NUM_REALIZATIONS 2
        {fmu_design_line}
        """,
        encoding="utf-8",
    )
    return ErtConfig.from_file("config.ert")


def test_that_sheet_names_can_be_provided_to_fmu_design_config_keyword(use_tmpdir):
    design_file = "design.xlsx"
    custom_general_sheet = "foo"
    custom_design_sheet = "bar"
    custom_default_sheet = "baz"
    write_fmu_design_workbook(
        design_file,
        general_sheet=custom_general_sheet,
        design_sheet=custom_design_sheet,
        default_sheet=custom_default_sheet,
    )

    ert_config = parse_ert_config_with_fmu_design(
        f"FMU_DESIGN {design_file} GENERAL_SHEET:{custom_general_sheet} "
        f"DESIGN_SHEET:{custom_design_sheet} DEFAULT_SHEET:{custom_default_sheet}"
    )

    design_matrix = ert_config.analysis_config.design_matrix
    assert (
        design_matrix.origin == f"{design_file} "
        f"({custom_general_sheet} {custom_design_sheet} {custom_default_sheet})"
    )


def test_that_fmu_design_with_all_options_doesnt_exceed_arg_limit(use_tmpdir):
    write_fmu_design_workbook(
        "design.xlsx", general_sheet="foo", design_sheet="bar", default_sheet="baz"
    )

    design_matrix = parse_ert_config_with_fmu_design(
        "FMU_DESIGN design.xlsx GENERAL_SHEET:foo DESIGN_SHEET:bar "
        "DEFAULT_SHEET:baz PRIORITY:sampled UPDATE:TRUE"
    ).analysis_config.design_matrix

    assert design_matrix.origin == "design.xlsx (foo bar baz)"
    assert set(design_matrix.parameter_priority.values()) == {"sampled"}
    assert set(design_matrix.updatable_parameters.values()) == {True}


def test_that_missing_fmu_design_sheet_raises_config_validation_error(use_tmpdir):
    write_fmu_design_workbook("design.xlsx")

    with pytest.raises(ConfigValidationError, match="nosuchsheet"):
        parse_ert_config_with_fmu_design(
            "FMU_DESIGN design.xlsx DESIGN_SHEET:nosuchsheet"
        )


def test_that_realization_row_in_fmu_design_default_sheet_raises_config_error(
    use_tmpdir,
):
    design_file = "design.xlsx"
    write_fmu_design_workbook(
        design_file, default_values="FAULT_POSITION,0\nrealization,100"
    )

    with pytest.raises(ConfigValidationError, match="reserved internal keyword"):
        parse_ert_config_with_fmu_design()


def test_that_mix_typed_colum_in_fmu_design_design_matrix_is_cast_to_str(
    use_tmpdir,
):
    design_file = "design.xlsx"
    write_fmu_design_workbook(
        design_file,
        design_values="faults,,scenario,FAULT_POSITION,east,-1,west,west",
    )

    ert_config = parse_ert_config_with_fmu_design()

    design_matrix = ert_config.analysis_config.design_matrix

    fault_position = design_matrix.design_matrix_df.get_column("FAULT_POSITION")
    assert fault_position.dtype == pl.String
    assert fault_position.to_list() == ["-1", "west"]
    assert "FAULT_POSITION" in design_matrix.categorical_parameters


def test_that_non_existing_design_file_raises_config_validation_error(use_tmpdir):
    with pytest.raises(
        ConfigValidationError,
        match=re.escape('Cannot find file or directory "design.xlsx"'),
    ):
        parse_ert_config_with_fmu_design()


def test_that_invalid_fmu_design_file_extension_raises_config_validation_error(
    use_tmpdir,
):
    design_file = "design.txt"
    Path(design_file).touch()

    with pytest.raises(
        ConfigValidationError, match=f"must have file extension .xlsx; .*{design_file}"
    ):
        parse_ert_config_with_fmu_design("FMU_DESIGN design.txt")


def test_that_whole_number_columns_in_fmu_design_design_matrix_are_int64(
    use_tmpdir,
):
    design_file = "design.xlsx"
    write_fmu_design_workbook(
        design_file,
        design_values=(
            "faults,,scenario,FAULT_POSITION,east,-1,west,1\nreference,,ref"
        ),
    )

    ert_config = parse_ert_config_with_fmu_design()

    fault_position = ert_config.analysis_config.design_matrix.design_matrix_df[
        "FAULT_POSITION"
    ]
    assert fault_position.dtype == pl.Int64
    assert fault_position.to_list() == [-1, 1, 0]


def test_that_date_columns_in_fmu_design_are_converted_to_strings_with_warning(
    use_tmpdir,
):
    design_file = "design.xlsx"
    write_fmu_design_workbook(design_file)
    workbook = openpyxl.load_workbook(design_file)
    # senscase value 1 and 2 are located at F2 and H2 in designinput
    workbook["designinput"]["F2"] = date(2024, 1, 1)
    workbook["designinput"]["H2"] = date(2025, 1, 1)
    workbook["defaultvalues"]["B2"] = date(2020, 1, 1)
    workbook.save(design_file)

    with pytest.warns(
        ConfigWarning,
        match="The following columns will be converted to strings: FAULT_POSITION.",
    ):
        ert_config = parse_ert_config_with_fmu_design()

    fault_position = ert_config.analysis_config.design_matrix.design_matrix_df[
        "FAULT_POSITION"
    ]
    assert fault_position.dtype == pl.String


@pytest.mark.parametrize(
    ("date1", "date2"),
    [
        pytest.param(
            datetime(2000, 1, 1, 1, 1, 1),  # ruff: ignore[call-datetime-without-tzinfo]
            date(2001, 1, 1),
            id="datetime_and_date",
        ),
        pytest.param(
            datetime(2002, 1, 1, 0, 0, 0),  # ruff: ignore[call-datetime-without-tzinfo]
            date(2003, 1, 1),
            id="midnight_datetime_and_date",
        ),
        pytest.param(date(2004, 1, 1), date(2005, 1, 1), id="only_dates"),
        pytest.param(
            datetime(2006, 1, 1, 0, 0, 0),  # ruff: ignore[call-datetime-without-tzinfo]
            datetime(2007, 1, 1, 0, 0, 0),  # ruff: ignore[call-datetime-without-tzinfo]
            id="only_midnight_datetimes",
        ),
    ],
)
def test_that_date_columns_in_fmu_design_are_parsed_identically_to_design_matrix(
    use_tmpdir, date1, date2
):
    random_seed = "123"
    design_file = "design.xlsx"
    write_fmu_design_workbook(
        design_file,
        design_values="breakthrough,,scenario,BREAKTHROUGH_DATE,early,-1,late,1",
        default_values="BREAKTHROUGH_DATE,0",
        distribution_seed=random_seed,
    )
    workbook = openpyxl.load_workbook(design_file)
    # senscase value 1 and 2 are located at F2 and H2 in designinput
    workbook["designinput"]["F2"] = date1
    workbook["designinput"]["H2"] = date2
    workbook.save(design_file)

    generated_file = "foo.xlsx"
    FmudesignDesignMatrix(excel_to_config(design_file)).to_xlsx(generated_file)

    design_matrix = parse_ert_config_with_fmu_design(
        f"DESIGN_MATRIX {generated_file} "
        "DESIGN_SHEET:DesignSheet01 DEFAULT_SHEET:DefaultValues\n"
    ).analysis_config.design_matrix
    fmu_design = parse_ert_config_with_fmu_design(
        f"FMU_DESIGN {design_file}\nRANDOM_SEED {random_seed}"
    ).analysis_config.design_matrix

    assert_frame_equal(fmu_design.design_matrix_df, design_matrix.design_matrix_df)
    assert replace(fmu_design, origin="") == replace(design_matrix, origin="")


def test_that_millisecond_datetime_precision_is_preserved_when_using_fmudesign_keyword(
    use_tmpdir,
):
    design_file = "design.xlsx"
    write_fmu_design_workbook(
        design_file,
        design_values="faults,,scenario,BREAKTHROUGH_DATE,early,-1,late,1",
        default_values="BREAKTHROUGH_DATE,0",
    )
    workbook = openpyxl.load_workbook(design_file)
    # senscase value 1 and 2 are located at F2 and H2 in designinput
    workbook["designinput"]["F2"] = datetime(2010, 1, 1, 0, 0, 0, 500000)  # ruff: ignore[call-datetime-without-tzinfo]
    workbook["designinput"]["H2"] = datetime(2010, 1, 1, 0, 0, 0, 800000)  # ruff: ignore[call-datetime-without-tzinfo]
    workbook.save(design_file)

    fmu_design = parse_ert_config_with_fmu_design(
        f"FMU_DESIGN {design_file}"
    ).analysis_config.design_matrix
    datetimes = fmu_design.design_matrix_df["BREAKTHROUGH_DATE"].to_list()
    # microseconds are rounded to milliseconds
    assert datetimes == ["2010-01-01 00:00:00.500", "2010-01-01 00:00:00.800"]


def test_that_fmu_design_samples_are_reproducible_with_ert_random_seed(use_tmpdir):
    design_file = "design.xlsx"
    write_fmu_design_workbook(
        design_file,
        design_values="perm,2,dist,PERM,,,,,normal,0,1",
        default_values="PERM,0",
    )

    dm1, dm2 = (
        parse_ert_config_with_fmu_design(
            "FMU_DESIGN design.xlsx\nRANDOM_SEED 123"
        ).analysis_config.design_matrix.design_matrix_df
        for _ in range(2)
    )

    assert dm1.equals(dm2)


def test_that_multiple_fmu_design_keywords_raises_config_validation_error(
    use_tmpdir,
):
    design_file = "design.xlsx"
    Path(design_file).touch()

    with pytest.raises(ConfigValidationError, match="occurred '2' times"):
        parse_ert_config_with_fmu_design("FMU_DESIGN design.xlsx\n" * 2)


def test_that_missing_random_seed_in_fmudesign_and_ert_config_raises_warning(
    use_tmpdir,
):
    write_fmu_design_workbook("design.xlsx")

    with pytest.warns(ConfigWarning, match="Consider adding a random seed"):
        parse_ert_config_with_fmu_design()


@pytest.mark.parametrize(
    ("dist_seed", "ert_seed"), [("123", ""), ("", "123"), ("123", "123")]
)
def test_that_provided_seed_to_fmudesign_does_not_warn(use_tmpdir, dist_seed, ert_seed):
    write_fmu_design_workbook("design.xlsx", distribution_seed=dist_seed or "None")
    ert_config = "FMU_DESIGN design.xlsx\n" + (
        f"RANDOM_SEED {ert_seed}" if ert_seed else ""
    )
    with warnings.catch_warnings(record=True) as warnings_:
        parse_ert_config_with_fmu_design(ert_config)

    assert not any("Consider adding a random seed" in str(w.message) for w in warnings_)


@pytest.mark.slow
@pytest.mark.parametrize(
    "example", EXAMPLES, ids=[example.filename for example in EXAMPLES]
)
def test_that_fmudesign_examples_are_parsed_identical_by_fmudesign_and_design_matrix(
    use_tmpdir, monkeypatch, example
):
    """Tests that all examples under fmudesign/examples produces the same ErtConfig
    when generated by fmudesign + DESIGN_MATRIX keyword vs FMU_DESIGN keyword.
    Requires the same random seed in both cases to be comparable.
    """
    examples_dir = Path(fmudesign.__file__).parent / "examples"
    shutil.copytree(examples_dir, ".", dirs_exist_ok=True)

    generated_file = f"generated_{example.filename}"
    config = excel_to_config(example.filename)
    # If fmudesign have no seed, we must give it ert's.
    # If fmudesign has a seed, we must give it to ert.
    random_seed = (
        config.distribution_seed if config.distribution_seed is not None else 123
    )
    config.distribution_seed = random_seed
    FmudesignDesignMatrix(config).to_xlsx(generated_file)

    design_matrix = parse_ert_config_with_fmu_design(
        f"DESIGN_MATRIX {generated_file} "
        "DESIGN_SHEET:DesignSheet01 DEFAULT_SHEET:DefaultValues\n"
    ).analysis_config.design_matrix
    fmu_design = parse_ert_config_with_fmu_design(
        f"FMU_DESIGN {example.filename}\nRANDOM_SEED {random_seed}"
    ).analysis_config.design_matrix

    assert_frame_equal(fmu_design.design_matrix_df, design_matrix.design_matrix_df)
    assert replace(fmu_design, origin="") == replace(design_matrix, origin="")
