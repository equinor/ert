import logging
import re
from pathlib import Path
from textwrap import dedent

import hypothesis.strategies as st
import pandas as pd
import pytest
from hypothesis import given

from ert.config import (
    AnalysisConfig,
    ConfigValidationError,
    ErtConfig,
    ESSettings,
    LocalizationType,
    ParameterType,
)
from ert.config.parsing import ConfigKeys, ConfigWarning


def test_analysis_config_from_file_is_same_as_from_dict(monkeypatch, tmp_path):
    with pd.ExcelWriter(tmp_path / "my_design_matrix.xlsx") as xl_write:
        design_matrix_df = pd.DataFrame(
            {
                "REAL": [0, 1, 2],
                "a": [1, 2, 3],
                "b": [0, 2, 0],
            }
        )
        default_sheet_df = pd.DataFrame([["a", 1], ["b", 4]])
        design_matrix_df.to_excel(xl_write, index=False, sheet_name="my_sheet")
        default_sheet_df.to_excel(
            xl_write, index=False, sheet_name="my_default_sheet", header=False
        )
    monkeypatch.chdir(tmp_path)
    assert ErtConfig.from_file_contents(
        dedent(
            """
                NUM_REALIZATIONS 3
                MIN_REALIZATIONS 3
                ANALYSIS_SET_VAR STD_ENKF ENKF_TRUNCATION 0.8
                DESIGN_MATRIX my_design_matrix.xlsx DESIGN_SHEET:my_sheet \
                    DEFAULT_SHEET:my_default_sheet
                """
        )
    ).analysis_config == AnalysisConfig.from_dict(
        {
            ConfigKeys.NUM_REALIZATIONS: 3,
            ConfigKeys.MIN_REALIZATIONS: "3",
            ConfigKeys.ANALYSIS_SET_VAR: [
                ("STD_ENKF", "ENKF_TRUNCATION", 0.8),
            ],
            ConfigKeys.UPDATE_LOG_PATH: str(tmp_path / "update_log"),
            ConfigKeys.DESIGN_MATRIX: [
                [
                    str(Path("my_design_matrix.xlsx").resolve()),
                    {
                        "DESIGN_SHEET": "my_sheet",
                        "DEFAULT_SHEET": "my_default_sheet",
                    },
                ]
            ],
        }
    )


def test_design_matrix_keyword_with_no_args_gives_validation_error():
    with pytest.raises(ConfigValidationError, match="DESIGN_MATRIX must have at least"):
        ErtConfig.from_file_contents(
            dedent(
                """
                NUM_REALIZATIONS 1
                DESIGN_MATRIX
                """
            )
        )


def test_merging_ignores_identical_design_matrices(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    with pd.ExcelWriter(tmp_path / "my_design_matrix.xlsx") as xl_write:
        design_matrix_df = pd.DataFrame(
            {
                "REAL": [0, 1, 2],
                "a": [1, 2, 3],
                "b": [0, 2, 0],
            }
        )
        default_sheet_df = pd.DataFrame()
        design_matrix_df.to_excel(xl_write, index=False, sheet_name="my_sheet")
        default_sheet_df.to_excel(
            xl_write, index=False, sheet_name="my_default_sheet", header=False
        )
    monkeypatch.chdir(tmp_path)
    AnalysisConfig.from_dict(
        {
            ConfigKeys.NUM_REALIZATIONS: 3,
            ConfigKeys.DESIGN_MATRIX: [
                [
                    "my_design_matrix.xlsx",
                    {
                        "DESIGN_SHEET": "my_sheet",
                        "DEFAULT_SHEET": "my_default_sheet",
                    },
                ],
                [
                    "my_design_matrix.xlsx",
                    {
                        "DESIGN_SHEET": "my_sheet",
                        "DEFAULT_SHEET": "my_default_sheet",
                    },
                ],
            ],
        }
    )
    assert (
        "Duplicate DESIGN_MATRIX entries "
        "'my_design_matrix.xlsx (my_sheet my_default_sheet)', only reading once."
    ) in caplog.text


def test_that_a_repeated_design_matrix_that_is_not_listed_first_is_read_once(
    tmp_path, caplog
):
    caplog.set_level(logging.WARNING)
    for name, parameter in [("first", "a"), ("second", "b")]:
        pd.DataFrame({"REAL": [0, 1], parameter: [1, 2]}).to_excel(
            tmp_path / f"{name}.xlsx", index=False, sheet_name="DesignSheet"
        )

    analysis_config = AnalysisConfig.from_dict(
        {
            ConfigKeys.DESIGN_MATRIX: [
                [str(tmp_path / f"{name}.xlsx"), {}]
                for name in ["first", "second", "second"]
            ]
        }
    )

    design_matrix = analysis_config.design_matrix
    assert design_matrix is not None
    assert design_matrix.design_matrix_df.columns == ["realization", "a", "b"]
    assert "Duplicate DESIGN_MATRIX entries" in caplog.text


def test_that_same_named_design_matrix_files_in_different_directories_conflict(
    tmp_path,
):
    for directory, values in [("a", [1, 2]), ("b", [3, 4])]:
        (tmp_path / directory).mkdir()
        pd.DataFrame({"REAL": [0, 1], "x": values}).to_excel(
            tmp_path / directory / "design.xlsx", index=False, sheet_name="DesignSheet"
        )
    with pytest.raises(ConfigValidationError, match="same name"):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.DESIGN_MATRIX: [
                    [str(tmp_path / "a" / "design.xlsx"), {}],
                    [str(tmp_path / "b" / "design.xlsx"), {}],
                ]
            }
        )


def test_that_design_matrix_merge_errors_name_all_previously_merged_files(tmp_path):
    for name, parameter in [("first", "a"), ("second", "b"), ("third", "b")]:
        pd.DataFrame({"REAL": [0, 1], parameter: [1, 2]}).to_excel(
            tmp_path / f"{name}.xlsx", index=False, sheet_name="DesignSheet"
        )
    with pytest.raises(
        ConfigValidationError,
        match=re.escape(
            "'first.xlsx (DesignSheet), second.xlsx (DesignSheet)' and "
            "'third.xlsx (DesignSheet)'"
        ),
    ):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.DESIGN_MATRIX: [
                    [str(tmp_path / f"{name}.xlsx"), {}]
                    for name in ["first", "second", "third"]
                ]
            }
        )


@pytest.mark.filterwarnings(
    "ignore:.*MIN_REALIZATIONS is set to more "
    "than NUM_REALIZATIONS.*:ert.config.ConfigWarning"
)
@pytest.mark.parametrize(
    ("num_realization", "min_realizations", "expected_min_real"),
    [
        (80, "10%", 8),
        (5, "2%", 1),
        (8, "50%", 4),
        (8, "100%", 8),
        (8, "10%", 1),
        (80, "0", 80),
        (900, "10", 10),
        (80, "50", 50),
        (80, "80", 80),
        (80, "100", 80),
    ],
)
def test_analysis_config_min_realizations(
    num_realization, min_realizations, expected_min_real
):
    assert (
        AnalysisConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: num_realization,
                ConfigKeys.MIN_REALIZATIONS: min_realizations,
            }
        ).minimum_required_realizations
        == expected_min_real
    )


def test_invalid_min_realization_raises_config_validation_error():
    with pytest.raises(
        ConfigValidationError, match="MIN_REALIZATIONS value is not integer"
    ):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: 1,
                ConfigKeys.MIN_REALIZATIONS: "1s",
            }
        )


@pytest.mark.parametrize("extension", ["txt", "xls"])
def test_that_design_matrix_rejects_non_xlsx_files(extension):
    with pytest.raises(
        ConfigValidationError,
        match=(
            r"DESIGN_MATRIX must have file extension \.xlsx; "
            rf"is 'my_matrix\.{extension}'"
        ),
    ):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: 1,
                ConfigKeys.DESIGN_MATRIX: [
                    [
                        f"my_matrix.{extension}",
                        {
                            "DESIGN_SHEET": "sheet1",
                            "DEFAULT_SHEET": "sheet2",
                        },
                    ],
                ],
            }
        )


def test_invalid_design_matrix_priority_setting_raises_validation_error():
    with pytest.raises(
        ConfigValidationError,
        match="PRIORITY must be either 'design_matrix' or 'sampled'",
    ):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: 1,
                ConfigKeys.DESIGN_MATRIX: [
                    [
                        "my_matrix.txt",
                        {
                            "DESIGN_SHEET": "sheet1",
                            "DEFAULT_SHEET": "sheet2",
                            "PRIORITY": "invalid_value",
                        },
                    ],
                ],
            }
        )


def test_invalid_min_realization_percentage_raises_config_validation_error():
    with pytest.raises(
        ConfigValidationError,
        match="MIN_REALIZATIONS 'd%s' contained % but was not a valid percentage",
    ):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: 1,
                ConfigKeys.MIN_REALIZATIONS: "d%s",
            }
        )


@pytest.mark.parametrize(
    ("value", "expected"), [("100%", 50), ("+34", 34), ("-1", -1), ("50.5%", 26)]
)
def test_valid_min_realization(value, expected):
    assert (
        AnalysisConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: 50,
                ConfigKeys.MIN_REALIZATIONS: value,
            }
        ).minimum_required_realizations
        == expected
    )


@pytest.mark.parametrize(
    "analysis_config", [AnalysisConfig(), AnalysisConfig.from_dict({})]
)
def test_analysis_config_modules(analysis_config):
    assert isinstance(analysis_config.es_settings, ESSettings)


def test_unknown_variable_raises_validation_error():
    with pytest.raises(ConfigValidationError, match="Extra inputs are not permitted"):
        _ = AnalysisConfig.from_dict(
            {
                ConfigKeys.ANALYSIS_SET_VAR: [["STD_ENKF", "BAR", "1"]],
            }
        )


def test_default_alpha_is_three():
    """This test is testing that missing alpha in OutlierSettings
    defaults to some value, but also that the value should be the same as the
    documented value, guarding against unintentional changes.
    """
    DEFAULT_ALPHA = 3.0
    assert (
        AnalysisConfig.from_dict({}).observation_settings.outlier_settings.alpha
        == DEFAULT_ALPHA
    )


@given(st.floats(allow_nan=False, allow_infinity=False))
def test_alpha_is_set_from_corresponding_key(value):
    assert (
        AnalysisConfig.from_dict(
            {ConfigKeys.ENKF_ALPHA: value}
        ).observation_settings.outlier_settings.alpha
        == value
    )


def test_default_std_cutoff_is_one_millionth():
    """This test is testing that missing std_cutoff in OutlierSettings
    defaults to some value, but also that the value should be the same as the
    documented value, guarding against unintentional changes.
    """
    DEFAULT_STD_CUTOFF = 1e-6
    assert (
        AnalysisConfig.from_dict({}).observation_settings.outlier_settings.std_cutoff
        == DEFAULT_STD_CUTOFF
    )


@given(st.floats(allow_nan=False, allow_infinity=False, min_value=1e-12))
def test_std_cutoff_is_set_from_corresponding_key(value):
    assert (
        AnalysisConfig.from_dict(
            {ConfigKeys.STD_CUTOFF: value}
        ).observation_settings.outlier_settings.std_cutoff
        == value
    )


@given(st.integers(min_value=1))
def test_that_the_default_min_realizations_is_all_realizations(value):
    assert (
        AnalysisConfig.from_dict(
            {ConfigKeys.NUM_REALIZATIONS: value}
        ).minimum_required_realizations
        == value
    )


@given(st.integers(min_value=1))
def test_min_realization_is_set_from_corresponding_keyword(value):
    assert (
        AnalysisConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: value + 1,
                ConfigKeys.MIN_REALIZATIONS: str(value),
            }
        ).minimum_required_realizations
        == value
    )
    assert (
        AnalysisConfig(
            minimum_required_realizations=value
        ).minimum_required_realizations
        == value
    )


def test_giving_larger_min_than_num_realizations_warns():
    with pytest.warns(
        ConfigWarning, match="MIN_REALIZATIONS is set to more than NUM_REALIZATIONS"
    ):
        _ = AnalysisConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: 1,
                ConfigKeys.MIN_REALIZATIONS: "2",
            }
        )


def test_num_realizations_0_means_all():
    """For legacy reasons, `NUM_REALIZATIONS 0` means all must pass."""
    assert (
        AnalysisConfig.from_dict(
            {
                ConfigKeys.NUM_REALIZATIONS: 100,
                ConfigKeys.MIN_REALIZATIONS: "0",
            }
        ).minimum_required_realizations
        == 100
    )


@pytest.mark.parametrize(
    ("config", "expected_truncation"),
    [
        ("exact", 1.0),
        ("0", 1.0),
        ("EXACT", 1.0),
        ("subspace", 0.98),
        ("1", 0.98),
        ("subspace_exact_r", 0.98),
        ("SUBSPACE_EXACT_R", 0.98),
        ("SUBSPACE", 0.98),
    ],
)
def test_that_inversion_keyword_is_deprecated(config, expected_truncation):
    with pytest.warns(match="The INVERSION keyword is deprecated"):
        analysis_config = AnalysisConfig.from_dict(
            {
                ConfigKeys.ANALYSIS_SET_VAR: [["STD_ENKF", "INVERSION", config]],
            }
        )
    assert analysis_config.es_settings.enkf_truncation == expected_truncation


@pytest.mark.parametrize(
    "config",
    ["2", "3", "SUBSPACE_RE", "SUBSPACE_EE_R", "subspace_re", "subspace_ee_r"],
)
def test_that_invalid_inversion_value_gives_error(config):
    with (
        pytest.warns(ConfigWarning, match="The INVERSION keyword is deprecated"),
        pytest.raises(ConfigValidationError, match="Invalid INVERSION value"),
    ):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.ANALYSIS_SET_VAR: [["STD_ENKF", "INVERSION", config]],
            }
        )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ([["OBSERVATIONS", "AUTO_SCALE", "OBS_*"]], [["OBS_*"]]),
        ([["OBSERVATIONS", "AUTO_SCALE", "ONE,TWO"]], [["ONE", "TWO"]]),
        (
            [["OBSERVATIONS", "AUTO_SCALE", "ONE, TWO ,   THREE"]],
            [["ONE", "TWO", "THREE"]],
        ),
        (
            [
                ["OBSERVATIONS", "AUTO_SCALE", "OBS_*"],
                ["OBSERVATIONS", "AUTO_SCALE", "SINGLE"],
            ],
            [["OBS_*"], ["SINGLE"]],
        ),
    ],
)
def test_misfit_configuration(config, expected):
    analysis_config = AnalysisConfig.from_dict(
        {
            ConfigKeys.ANALYSIS_SET_VAR: config,
        }
    )
    assert analysis_config.observation_settings.auto_scale_observations == expected


@pytest.mark.parametrize(
    ("config", "expectation"),
    [
        (
            [["OBSERVATIONS", "SAUTO_SCALE", "OBS_*"]],
            pytest.raises(ConfigValidationError, match="Unknown variable"),
        ),
        (
            [["NOT_A_THING", "AUTO_SCALE", "OBS_*"]],
            pytest.raises(ConfigValidationError, match="ANALYSIS_SET_VAR NOT_A_THING"),
        ),
        (
            [["FOO", "INVERSION", "EXACT"]],
            pytest.raises(
                ConfigValidationError,
                match="ANALYSIS_SET_VAR FOO INVERSION",
            ),
        ),
    ],
)
def test_config_wrong_module(config, expectation):
    with expectation:
        AnalysisConfig.from_dict(
            {
                ConfigKeys.ANALYSIS_SET_VAR: config,
            }
        )


def test_that_parameters_analysis_set_var_sets_strategy_per_parameter_type():

    strategies = AnalysisConfig.from_dict(
        {
            ConfigKeys.ANALYSIS_SET_VAR: [
                ["PARAMETERS", "FIELD", "DISTANCE"],
                ["PARAMETERS", "GEN_KW", "ADAPTIVE"],
            ],
        }
    ).parameter_type_update_strategies

    assert strategies == {
        ParameterType.FIELD: LocalizationType.DISTANCE,
        ParameterType.GEN_KW: LocalizationType.ADAPTIVE,
    }
    assert all(isinstance(key, ParameterType) for key in strategies)


def test_that_legacy_localization_true_selects_adaptive_strategies_and_warns():
    with pytest.warns(ConfigWarning, match="LOCALIZATION has been removed") as warnings:
        analysis_config = AnalysisConfig.from_dict(
            {
                ConfigKeys.ANALYSIS_SET_VAR: [
                    ["STD_ENKF", "LOCALIZATION", "TRUE"],
                ],
            }
        )

    assert warnings[0].message.info.is_deprecation
    assert analysis_config.parameter_type_update_strategies == {
        ParameterType.FIELD: LocalizationType.ADAPTIVE,
        ParameterType.SURFACE: LocalizationType.ADAPTIVE,
        ParameterType.GEN_KW: LocalizationType.ADAPTIVE,
    }


def test_that_legacy_localization_false_selects_no_strategies_or_warning(recwarn):
    analysis_config = AnalysisConfig.from_dict(
        {
            ConfigKeys.ANALYSIS_SET_VAR: [
                ["STD_ENKF", "LOCALIZATION", "FALSE"],
            ],
        }
    )

    assert analysis_config.parameter_type_update_strategies == {}
    assert len(recwarn) == 0


def test_that_invalid_legacy_localization_value_raises_validation_error():
    with pytest.raises(ConfigValidationError, match="Invalid LOCALIZATION value"):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.ANALYSIS_SET_VAR: [
                    ["STD_ENKF", "LOCALIZATION", "INVALID"],
                ],
            }
        )


@pytest.mark.parametrize(
    ("parameter_type", "localization_type"),
    [(ParameterType.GEN_KW, LocalizationType.DISTANCE)],
)
def test_that_unsupported_strategy_for_parameter_type_raises_validation_error(
    parameter_type: ParameterType, localization_type: LocalizationType
):
    with pytest.raises(
        ConfigValidationError,
        match=(
            f"{localization_type.name} strategy is not supported for "
            f"{parameter_type.name} parameters"
        ),
    ):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.ANALYSIS_SET_VAR: [
                    ["PARAMETERS", parameter_type.name, localization_type.name],
                ],
            }
        )


def test_that_parameter_strategy_with_unknown_strategy_raises_validation_error():
    with pytest.raises(
        ConfigValidationError, match="Invalid strategy name 'UNKNOWN_STRATEGY'"
    ):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.ANALYSIS_SET_VAR: [
                    ["PARAMETERS", "FIELD", "DISTANCE"],
                    ["PARAMETERS", "GEN_KW", "UNKNOWN_STRATEGY"],
                ],
            }
        )


def test_that_parameter_strategy_with_unknown_parameter_type_raises_validation_error():
    with pytest.raises(
        ConfigValidationError, match="Invalid parameter type 'UNKNOWN_TYPE'"
    ):
        AnalysisConfig.from_dict(
            {
                ConfigKeys.ANALYSIS_SET_VAR: [
                    ["PARAMETERS", "UNKNOWN_TYPE", "ADAPTIVE"],
                    ["PARAMETERS", "FIELD", "DISTANCE"],
                ],
            }
        )
