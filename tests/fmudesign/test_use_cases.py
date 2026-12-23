"""Example use cases for fmudesign."""

import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from fmudesign import DesignMatrix, excel_to_config
from fmudesign.fmudesignrunner import EXAMPLES
from fmudesign.utils import map_dependencies

EXAMPLE_FILES = [example.filename for example in EXAMPLES]


def _run_cli(*args, capture_output=False):
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    return subprocess.run(
        ["fmudesign", *map(str, args)],
        check=True,
        capture_output=capture_output,
        text=True,
        env=env,
    )


def test_that_prediction_rejection_reuses_background_ensemble_per_sensitivity(
    use_tmpdir,
):
    general_input = pd.DataFrame(
        data=[
            ["designtype", "onebyone"],
            ["repeats", 3],
            ["rms_seeds", "default"],
            ["background", "hmrealizations.xlsx"],
            ["distribution_seed", 42],
        ]
    )
    defaultvalues = pd.DataFrame(
        columns=["param_name", "default_value"],
        data=[
            ["HMREAL", "-1"],
            ["ORAT", 6000],
            ["RESTARTPATH", "FOO"],
            ["HMITER", "-1"],
            ["RMS_SEED", "2000"],
        ],
    )
    pd.DataFrame(
        columns=["RESTARTPATH", "HMREAL", "HMITER"],
        data=[
            ["/scratch/foo/2020a_hm3/", 31, 3],
            ["/scratch/foo/2020a_hm3/", 38, 3],
            ["/scratch/foo/2020a_hm3/", 54, 3],
        ],
    ).to_excel("hmrealizations.xlsx")

    input_path = "designinput.xlsx"
    with pd.ExcelWriter(input_path, engine="openpyxl") as writer:
        general_input.to_excel(
            writer, sheet_name="general_input", index=False, header=None
        )
        pd.DataFrame(
            columns=[
                "sensname",
                "numreal",
                "type",
                "param_name",
                "dist_name",
                "dist_param1",
                "dist_param2",
            ],
            data=[
                ["ref", None, "background", None, None, None, None],
                ["oil_rate", None, "dist", "ORAT", "uniform", 5000, 9000],
            ],
        ).to_excel(writer, sheet_name="design_input", index=False)
        defaultvalues.to_excel(writer, sheet_name="defaultvalues", index=False)

    design = DesignMatrix(excel_to_config(input_path))

    assert set(design.designvalues["RESTARTPATH"]) == {"/scratch/foo/2020a_hm3/"}
    assert set(design.designvalues["HMITER"]) == {3}
    assert design.designvalues["REAL"].tolist() == list(range(6))
    assert design.designvalues["SENSNAME"].tolist() == ["ref"] * 3 + ["oil_rate"] * 3
    assert design.designvalues["HMREAL"].tolist() == [31, 38, 54] * 2


@pytest.mark.parametrize(
    "gen_input_sheet", ["general_input", "General_Input", "GENERALINPUT"]
)
def test_that_constant_distribution_generates_identical_parameter_values(
    use_tmpdir, gen_input_sheet
):
    general_input = pd.DataFrame(
        data=[
            ["designtype", "onebyone"],
            ["repeats", 1],
            ["rms_seeds", "default"],
            ["distribution_seed", 42],
        ]
    )
    defaultvalues = pd.DataFrame(
        columns=["param_name", "default_value"], data=[["a", 1.0]]
    )
    design_input = pd.DataFrame(
        columns=[
            "sensname",
            "numreal",
            "type",
            "param_name",
            "dist_name",
            "dist_param1",
        ],
        data=[["montecarlo", 100, "dist", "a", "const", 1.0]],
    )

    input_path = "designinput.xlsx"
    with pd.ExcelWriter(input_path, engine="openpyxl") as writer:
        general_input.to_excel(
            writer, sheet_name=gen_input_sheet, index=False, header=None
        )
        design_input.to_excel(writer, sheet_name="designinput", index=False)
        defaultvalues.to_excel(writer, sheet_name="defaultvalues", index=False)

    design = DesignMatrix(excel_to_config(input_path, gen_input_sheet="generalinput"))

    assert len(design.designvalues) == 100
    assert set(design.designvalues["a"]) == {1.0}
    assert set(design.designvalues["SENSNAME"]) == {"montecarlo"}


def test_that_dates_typed_in_excel_stay_dates_in_the_design_matrix(tmp_path):
    case_date = pd.Timestamp("2027-01-01")
    default_date = pd.Timestamp("2027-06-01")
    input_path = tmp_path / "designinput.xlsx"
    with pd.ExcelWriter(input_path, engine="openpyxl") as writer:
        pd.DataFrame(
            data=[
                ["designtype", "onebyone"],
                ["repeats", 1],
                ["rms_seeds", None],
                ["distribution_seed", None],
            ]
        ).to_excel(writer, sheet_name="general_input", index=False, header=False)
        pd.DataFrame(
            columns=[
                "sensname",
                "numreal",
                "type",
                "param_name",
                "senscase1",
                "value1",
                "senscase2",
                "value2",
            ],
            data=[
                [
                    "wellstart",
                    None,
                    "scenario",
                    "WELL_DATE",
                    "early",
                    case_date,
                    None,
                    None,
                ],
                ["other", None, "scenario", "X", "low", 0, "high", 1],
            ],
        ).to_excel(writer, sheet_name="designinput", index=False)
        pd.DataFrame(
            columns=["param_name", "default_value"],
            data=[["WELL_DATE", default_date], ["X", 0]],
        ).to_excel(writer, sheet_name="defaultvalues", index=False)

    design = DesignMatrix(excel_to_config(input_path))

    assert design.designvalues["WELL_DATE"].tolist() == [
        case_date,
        default_date,
        default_date,
    ]


@pytest.mark.slow
@pytest.mark.parametrize("verbosity", [1, 2])
def test_that_cli_verbosity_controls_sensitivity_plot_generation(
    tmp_path, monkeypatch, verbosity
):
    monkeypatch.chdir(tmp_path)
    designfile = "ex4_background_parameters.xlsx"
    _run_cli("init", designfile)
    result = _run_cli(
        "run",
        designfile,
        "analysis/design.v2",
        *(["--verbose"] * verbosity),
        capture_output=True,
    )

    assert (tmp_path / "analysis/design.v2.xlsx").is_file()
    assert "CONTINUOUS PARAMETERS" in result.stdout
    assert "CORRELATION_GROUP 'corr1'" in result.stdout
    assert (tmp_path / "analysis/design.v2/background/PARAM17.png").is_file()
    sensitivity_plot = tmp_path / "analysis/design.v2/sens7/PARAM9.png"
    if verbosity == 2:
        assert sensitivity_plot.is_file()
    else:
        assert not sensitivity_plot.exists()


@pytest.mark.slow
def test_that_advanced_examples_preserve_correlations_and_dependencies(
    use_tmpdir, monkeypatch
):
    _run_cli("init", "ex2_correlations.xlsx")
    _run_cli("init", "ex8_mc_with_correls.xlsx")

    correlation_config = excel_to_config("ex2_correlations.xlsx")
    assert Path(correlation_config.background["extern"]).is_file()
    assert Path(correlation_config.sensitivities["sens8"]["extern_file"]).is_file()
    assert correlation_config.sensitivities["sens7"]["correlations"]["sheetnames"] == [
        "corr1"
    ]
    assert correlation_config.sensitivities["contacts"]["cases"] == {
        "shallow": {"PARAM2": -1, "PARAM3": -1, "PARAM4": -1},
        "deep": {"PARAM2": 1.0, "PARAM3": 1.0, "PARAM4": 1.0},
    }

    monte_carlo = excel_to_config("ex8_mc_with_correls.xlsx").sensitivities[
        "montecarlo"
    ]
    assert monte_carlo["correlations"]["sheetnames"] == [
        "corr1",
        "corr2",
        "corr3",
    ]
    derived_values = map_dependencies(
        pd.DataFrame({"DATO": ["2018-11-02", "2018-11-03", "2018-11-04"]}),
        dependencies=monte_carlo["dependencies"],
    )
    assert derived_values.to_dict(orient="list") == {
        "DATO": ["2018-11-02", "2018-11-03", "2018-11-04"],
        "DERIVED_PARAM1": [1, 2, 3],
        "DERIVED_PARAM2": ["a", "b", "c"],
    }


@pytest.mark.slow
@pytest.mark.parametrize("designfile", EXAMPLE_FILES, ids=EXAMPLE_FILES)
def test_that_each_example_initializes_and_generates_a_design_matrix(
    tmp_path, monkeypatch, designfile
):
    monkeypatch.chdir(tmp_path)
    _run_cli("init", designfile)
    _run_cli("run", designfile)

    design_values = pd.read_excel("generateddesignmatrix.xlsx", engine="openpyxl")
    assert not design_values.empty
    assert design_values.columns[:3].tolist() == ["REAL", "SENSNAME", "SENSCASE"]
    assert design_values["REAL"].tolist() == list(range(len(design_values)))
    assert not design_values.isna().any().any()
