from __future__ import annotations

import dataclasses
import io
import logging
from contextlib import redirect_stdout
from dataclasses import field
from math import ceil
from os.path import realpath
from pathlib import Path
from typing import Any, Final

from pydantic import Field, PositiveFloat, ValidationError
from pydantic.dataclasses import dataclass

from ert.config.parameter_config import LocalizationType, ParameterType
from fmudesign import DesignMatrix as FmudesignDesignMatrix
from fmudesign import excel_to_config

from .analysis_module import ESSettings
from .design_matrix import DesignMatrix, DesignMatrixConfig, DesignMatrixOptions
from .parsing import (
    ConfigDict,
    ConfigKeys,
    ConfigValidationError,
    ConfigWarning,
)

logger = logging.getLogger(__name__)

ObservationGroups = list[str]


DEFAULT_UPDATE_LOG_PATH: Final = "update_log"


@dataclass
class OutlierSettings:
    alpha: float = Field(default=3.0)
    std_cutoff: PositiveFloat = Field(default=1e-6)


@dataclass
class ObservationSettings:
    outlier_settings: OutlierSettings = Field(default_factory=OutlierSettings)
    auto_scale_observations: list[ObservationGroups] | None = Field(
        default_factory=list
    )


@dataclasses.dataclass
class AnalysisConfig:
    minimum_required_realizations: int = 0
    update_log_path: str | Path = DEFAULT_UPDATE_LOG_PATH
    es_settings: ESSettings = field(default_factory=ESSettings)
    observation_settings: ObservationSettings = field(
        default_factory=ObservationSettings
    )
    num_iterations: int = 1
    design_matrix: DesignMatrix | None = None
    parameter_type_update_strategies: dict[ParameterType, LocalizationType] = field(
        default_factory=dict
    )

    @classmethod
    def from_dict(cls, config_dict: ConfigDict) -> AnalysisConfig:
        num_realization: int = config_dict.get(ConfigKeys.NUM_REALIZATIONS, 1)
        min_realization_str: str = config_dict.get(ConfigKeys.MIN_REALIZATIONS, "0")
        if "%" in min_realization_str:
            try:
                min_realization = ceil(
                    num_realization * float(min_realization_str.strip("%")) / 100
                )
            except ValueError as err:
                raise ConfigValidationError.with_context(
                    f"MIN_REALIZATIONS {min_realization_str!r} contained %"
                    " but was not a valid percentage",
                    min_realization_str,
                ) from err
        else:
            try:
                min_realization = int(min_realization_str)
            except ValueError as err:
                raise ConfigValidationError.with_context(
                    f"MIN_REALIZATIONS value is not integer {min_realization_str!r}",
                    min_realization_str,
                ) from err
        # Make sure min_realization is not greater than num_realization
        if min_realization == 0:
            min_realization = num_realization

        if min_realization > num_realization:
            ConfigWarning.warn(
                "MIN_REALIZATIONS is set to more than NUM_REALIZATIONS. "
                "Will continue with required number of successful "
                "realizations set to NUM_REALIZATIONS. "
                "For more flexibility, you can use e.g. 'MIN_REALIZATIONS 80%'.",
                min_realization_str,
            )

        min_realization = min(min_realization, num_realization)

        options: dict[str, dict[str, Any]] = {"STD_ENKF": {}}

        auto_scale_observations: list[ObservationGroups] = []
        analysis_set_var = config_dict.get(ConfigKeys.ANALYSIS_SET_VAR, [])
        inversion_str_map: Final = {
            "STD_ENKF": {
                **dict.fromkeys(["exact", "0"], "EXACT"),
                **dict.fromkeys(
                    ["subspace", "subspace_exact_r", "SUBSPACE_EXACT_R", "1"],
                    "SUBSPACE",
                ),
            }
        }
        deprecated_keys = ["ENKF_NCOMP", "ENKF_SUBSPACE_DIMENSION"]
        errors = []
        all_errors = []
        parameter_type_update_strategies: dict[ParameterType, LocalizationType] = {}
        es_mda_weights: str | None = None

        for module_name, var_name, value in analysis_set_var:
            if var_name == "DISTANCE_LOCALIZATION" and value.upper() == "TRUE":
                parameter_type_update_strategies[ParameterType.FIELD] = (
                    LocalizationType.DISTANCE
                )
                parameter_type_update_strategies[ParameterType.SURFACE] = (
                    LocalizationType.DISTANCE
                )
                parameter_type_update_strategies[ParameterType.GEN_KW] = (
                    LocalizationType.ADAPTIVE
                )

                ConfigWarning.deprecation_warn(
                    "DISTANCE_LOCALIZATION is deprecated and will be removed in a "
                    "future version. Use ANALYSIS_SET_VAR PARAMETERS ... to set the "
                    "strategy for each parameter type instead."
                )

            if module_name == "STD_ENKF" and var_name == "LOCALIZATION":
                if value.upper() == "TRUE":
                    parameter_type_update_strategies[ParameterType.FIELD] = (
                        LocalizationType.ADAPTIVE
                    )
                    parameter_type_update_strategies[ParameterType.SURFACE] = (
                        LocalizationType.ADAPTIVE
                    )
                    parameter_type_update_strategies[ParameterType.GEN_KW] = (
                        LocalizationType.ADAPTIVE
                    )

                    ConfigWarning.deprecation_warn(
                        "LOCALIZATION has been removed, and is equivalent to:\n"
                        "ANALYSIS_SET_VAR PARAMETERS FIELD ADAPTIVE\n"
                        "ANALYSIS_SET_VAR PARAMETERS GEN_KW ADAPTIVE\n"
                        "ANALYSIS_SET_VAR PARAMETERS SURFACE ADAPTIVE\n"
                        "Note that for other parameter types than GEN_KW other "
                        "localization"
                        " options are preferred, see: "
                        "https://ert.readthedocs.io/en/latest/reference/configuration/keywords.html#parameters"
                    )
                elif value.upper() != "FALSE":
                    all_errors.append(
                        ConfigValidationError(
                            f"Invalid LOCALIZATION value {value!r}; "
                            "expected TRUE or FALSE"
                        )
                    )
                continue

            if module_name == "PARAMETERS":
                parameter_type_name = var_name
                strategy_name = value

                if parameter_type_name not in ParameterType.__members__:
                    all_errors.append(
                        ConfigValidationError(
                            f"Invalid parameter type {parameter_type_name!r} for "
                            "ANALYSIS_SET_VAR PARAMETERS TYPE\nValid options are: "
                            f"{tuple(ParameterType.__members__)}"
                        )
                    )
                    continue

                if strategy_name not in LocalizationType.__members__:
                    all_errors.append(
                        ConfigValidationError(
                            f"Invalid strategy name {strategy_name!r} for "
                            "ANALYSIS_SET_VAR PARAMETERS STRATEGY\nValid options are: "
                            f"{tuple(LocalizationType.__members__)}"
                        )
                    )
                    continue

                parameter_type = ParameterType[parameter_type_name]
                localization_type = LocalizationType[strategy_name]
                supported = parameter_type.supported_localization_types
                if localization_type not in supported:
                    all_errors.append(
                        ConfigValidationError(
                            f"{localization_type.name} strategy is not supported for "
                            f"{parameter_type.name} parameters. Valid strategies for "
                            f"{parameter_type.name} are: "
                            f"{', '.join(lt.name for lt in supported)}"
                        )
                    )
                    continue

                parameter_type_update_strategies[parameter_type] = localization_type
                continue

            if module_name == "IES_ENKF":
                ConfigWarning.warn(
                    f"{module_name} has been removed and has no effect, valid "
                    "options are:\nANALYSIS_SET_VAR STD_ENKF ..."
                )
                continue
            if module_name == "OBSERVATIONS":
                if var_name == "AUTO_SCALE":
                    auto_scale_observations.append(
                        [observation.strip() for observation in value.split(",")]
                    )
                else:
                    all_errors.append(
                        ConfigValidationError(
                            f"Unknown variable: {var_name} for: ANALYSIS_SET_VAR "
                            f"OBSERVATIONS {var_name}\nValid options: AUTO_SCALE"
                        )
                    )
                continue

            if module_name == "STD_ENKF" and var_name == "WEIGHTS":
                try:
                    parse_es_mda_weights(value)
                except ValueError as err:
                    all_errors.append(ConfigValidationError(str(err)))
                    continue
                es_mda_weights = value
                continue

            module_options = options.get(module_name)
            if module_options is None:
                all_errors.append(
                    ConfigValidationError(
                        "Invalid configuration: ANALYSIS_SET_VAR "
                        f"{module_name} {var_name}"
                    )
                )
                continue

            if var_name in deprecated_keys:
                errors.append(var_name)
                continue
            if var_name == "INVERSION":
                mapped_value = inversion_str_map.get(module_name, {}).get(value, value)
                ConfigWarning.warn(
                    "The INVERSION keyword is deprecated and will be "
                    "removed in a future version. "
                    "Use ENKF_TRUNCATION instead: "
                    "truncation = 1.0 gives the same result as EXACT "
                    "inversion, and truncation < 1.0 (default 0.98) gives "
                    "the same result as SUBSPACE inversion."
                )
                if mapped_value.upper() == "EXACT":
                    module_options.setdefault("enkf_truncation", 1.0)
                    module_options["inversion"] = "EXACT"
                elif mapped_value.upper() == "SUBSPACE":
                    module_options.setdefault("enkf_truncation", 0.98)
                    module_options["inversion"] = "SUBSPACE"
                else:
                    all_errors.append(
                        ConfigValidationError(
                            f"Invalid INVERSION value '{mapped_value}'. "
                            "Valid (but deprecated) values are "
                            "EXACT and SUBSPACE."
                        )
                    )
                continue
            key = var_name.lower()
            module_options[key] = value

        if errors:
            all_errors.append(
                ConfigValidationError(
                    f"The {', '.join(errors)} keyword(s) has been removed and "
                    "functionality replaced with the ENKF_TRUNCATION keyword. "
                    "Please see "
                    "https://ert.readthedocs.io/en/latest/reference/configuration/keywords.html#enkf-truncation "  # ruff: ignore[line-too-long]
                    "for documentation how to use this instead."
                )
            )

        es_settings: ESSettings | None = None
        try:
            es_settings = ESSettings(**options["STD_ENKF"])
            outlier_settings: dict[str, Any] = {
                "alpha": config_dict.get(ConfigKeys.ENKF_ALPHA),
                "std_cutoff": config_dict.get(ConfigKeys.STD_CUTOFF),
            }

            obs_settings = ObservationSettings(
                outlier_settings=OutlierSettings(
                    **{k: v for k, v in outlier_settings.items() if v is not None}
                ),
                auto_scale_observations=auto_scale_observations,
            )
        except ValidationError as err:
            for error in err.errors():
                error["loc"] = tuple(
                    val.upper() for val in error["loc"] if isinstance(val, str)
                )
                all_errors.append(ConfigValidationError(str(error)))

        if all_errors:
            raise ConfigValidationError.from_collected(all_errors)

        if es_mda_weights is not None and es_settings is not None:
            es_settings.weights = es_mda_weights

        design_matrix_configs: list[DesignMatrixConfig] = []
        for design_matrix_config_list in config_dict.get(ConfigKeys.DESIGN_MATRIX, []):
            dm_config = DesignMatrixConfig.from_config_list(design_matrix_config_list)
            if dm_config in design_matrix_configs:
                logger.warning(
                    "Duplicate DESIGN_MATRIX entries "
                    f"'{dm_config.file_and_sheets}', only reading once."
                )
            else:
                design_matrix_configs.append(dm_config)
        design_matrices = [
            DesignMatrix.from_config(
                dm_config, parameter_type_update_strategies.get(ParameterType.GEN_KW)
            )
            for dm_config in design_matrix_configs
        ]

        fmu_design_configuration = config_dict.get(ConfigKeys.FMU_DESIGN, [])
        if fmu_design_configuration:
            fmu_design_file = fmu_design_configuration[0]
            fmu_design_options = DesignMatrixOptions.from_config_list(
                ConfigKeys.FMU_DESIGN, fmu_design_configuration
            )
            sheet_arguments = {
                "design_input_sheet": fmu_design_options.design_sheet,
                "default_val_sheet": fmu_design_options.default_sheet,
            }
            try:
                with redirect_stdout(io.StringIO()):
                    design = FmudesignDesignMatrix(
                        excel_to_config(
                            fmu_design_file,
                            **{
                                k: v
                                for k, v in sheet_arguments.items()
                                if v is not None
                            },
                            fallback_distribution_seed=config_dict.get(
                                ConfigKeys.RANDOM_SEED
                            ),
                        )
                    )
            except ValueError as err:
                raise ConfigValidationError(
                    f"Error when generating design matrix with FMU_DESIGN:\n{err}",
                    fmu_design_file,
                ) from err
            origin = (
                f"{Path(fmu_design_file).name} "
                f"({sheet_arguments['design_input_sheet'] or 'designinput'} "
                f"{sheet_arguments['default_val_sheet'] or 'defaultvalues'})"
            )
            design_matrices.append(
                DesignMatrix.from_design(
                    design,
                    origin=origin,
                    priority_source=fmu_design_options.priority_source,
                    update=fmu_design_options.update,
                    gen_kw_update_strategy=parameter_type_update_strategies.get(
                        ParameterType.GEN_KW
                    ),
                )
            )

        design_matrix: DesignMatrix | None = None

        if design_matrices:
            design_matrix = design_matrices[0]
            for dm_other in design_matrices[1:]:
                design_matrix.merge_with_other(dm_other)
            logger.info("Running ERT with DESIGN_MATRIX")
        return cls(
            minimum_required_realizations=min_realization,
            update_log_path=config_dict.get(
                ConfigKeys.UPDATE_LOG_PATH, DEFAULT_UPDATE_LOG_PATH
            ),
            observation_settings=obs_settings,
            es_settings=es_settings if es_settings is not None else ESSettings(),
            design_matrix=design_matrix,
            parameter_type_update_strategies=parameter_type_update_strategies,
        )

    @property
    def log_path(self) -> Path:
        return Path(realpath(self.update_log_path))


def parse_es_mda_weights(weights: str) -> list[float]:
    if not weights:
        raise ValueError(f"Must provide weights, got {weights}")

    result = []
    for element in [element.strip() for element in weights.split(",")]:
        if not element:
            continue
        weight = float(element)
        if weight <= 0:
            raise ValueError(
                f"Invalid weights: {weights}. "
                "Weights must be positive non zero numbers."
            )
        result.append(weight)

    if not result:
        raise ValueError(f"Invalid weights: {weights}")

    length = sum(1.0 / x for x in result)
    return [x * length for x in result]
