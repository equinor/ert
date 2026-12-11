from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self, cast

import numpy as np
import polars as pl
from fastexcel import CalamineCellError, CalamineError
from polars.exceptions import InvalidOperationError

from ert.config.parameter_config import LocalizationType
from ert.config.parsing.config_errors import ConfigWarning
from fmudesign import DesignMatrix as FmudesignDesignMatrix
from fmudesign import excel_to_config
from fmudesign.utils import DISALLOWED_CELL_VALUES, read_default_values

from .dict_encoded_dataframe import SerializableDataFrame
from .distribution import RawSettings
from .gen_kw_config import DataSource, GenKwConfig
from .parsing import ConfigKeys, ConfigValidationError, ErrorInfo

if TYPE_CHECKING:
    from ert.config import ParameterConfig


DESIGN_MATRIX_GROUP = "DESIGN_MATRIX"


@dataclass(kw_only=True)
class DesignMatrix:
    origin: str
    categorical_parameters: frozenset[str]
    gen_kw_update_strategy: LocalizationType | None
    updatable_parameters: dict[str, bool]
    design_matrix_df: SerializableDataFrame = field(compare=False, repr=False)
    active_realizations: list[bool]
    parameter_configurations: list[GenKwConfig]
    parameter_priority: dict[str, str]

    @classmethod
    def from_config(
        cls,
        config: DesignMatrixConfig,
        gen_kw_update_strategy: LocalizationType | None = None,
    ) -> DesignMatrix:
        return cls.from_dataframe(
            config.read(),
            origin=config.file_and_sheets,
            priority_source=config.priority_source,
            update=config.update,
            gen_kw_update_strategy=gen_kw_update_strategy,
        )

    @classmethod
    def from_dataframe(
        cls,
        design_matrix_df: pl.DataFrame,
        *,
        origin: str,
        priority_source: str = DataSource.DESIGN_MATRIX,
        update: bool = False,
        gen_kw_update_strategy: LocalizationType | None = None,
    ) -> DesignMatrix:
        """Create a design matrix from a dataframe with a 'realization' column
        and one column for each parameter.

        The dataframe must already be validated, like the one returned by
        DesignMatrixConfig.read().
        """
        schema = design_matrix_df.schema
        parameter_names = [col for col in schema if col != "realization"]
        reals = design_matrix_df.get_column("realization").to_list()
        return cls(
            origin=origin,
            categorical_parameters=frozenset(
                name for name in parameter_names if not schema[name].is_numeric()
            ),
            gen_kw_update_strategy=gen_kw_update_strategy,
            updatable_parameters=dict.fromkeys(parameter_names, update),
            design_matrix_df=design_matrix_df,
            active_realizations=[x in reals for x in range(max(reals) + 1)],
            parameter_configurations=[
                GenKwConfig(
                    name=name,
                    update_strategy=None,
                    group=DESIGN_MATRIX_GROUP,
                    input_source=DataSource.DESIGN_MATRIX,
                    distribution=RawSettings(name="raw"),
                )
                for name in parameter_names
            ],
            parameter_priority=dict.fromkeys(parameter_names, priority_source),
        )

    @classmethod
    def from_fmu_design_config(
        cls,
        config: FmuDesignConfig,
        random_seed: int | None,
        gen_kw_update_strategy: LocalizationType | None = None,
    ) -> DesignMatrix:
        try:
            fmudesign_config = excel_to_config(
                input_filename=str(config.filename),
                gen_input_sheet=config.general_sheet,
                design_input_sheet=config.design_sheet,
                default_val_sheet=config.default_sheet,
            )
            if fmudesign_config.distribution_seed is None:
                fmudesign_config.distribution_seed = random_seed
            design = FmudesignDesignMatrix(fmudesign_config)
        except ValueError as err:
            raise ConfigValidationError(
                f"Error when generating design matrix with {config.keyword}:\n{err}",
                str(config.filename),
            ) from err

        if fmudesign_config.distribution_seed is None:
            ConfigWarning.warn(
                f"Neither 'distribution_seed' in fmudesign general input sheet "
                f"'{config.general_sheet}' or RANDOM_SEED in the ert configuration was "
                f"provided.\n"
                "Consider adding a random seed to make the fmudesign sampling "
                "reproducible.",
                config.filename,
            )

        mix_typed_cols = [
            col
            for col in design.designvalues.columns
            if design.designvalues[col].dropna().map(type).nunique() > 1
        ]
        for col in mix_typed_cols:
            design.designvalues[col] = design.designvalues[col].map(
                lambda v: int(v) if isinstance(v, float) and v.is_integer() else v
            )
        design_df = design.designvalues.convert_dtypes().astype(
            dict.fromkeys(mix_typed_cols, "string")
        )

        try:
            design_df = pl.from_pandas(design_df)
            design_df = _validate_design_values(
                design_df,
                tuple(design_df.columns),
                [f"Realization {i}" for i in range(design_df.height)],
            )
            design_matrix_df = _complete_design_matrix(design_df, design.defaultvalues)
            return cls.from_dataframe(
                design_matrix_df,
                origin=config.file_and_sheets,
                priority_source=config.priority_source,
                update=config.update,
                gen_kw_update_strategy=gen_kw_update_strategy,
            )
        except ValueError as exc:
            raise ConfigValidationError(
                f"Error reading {config.keyword} design matrix "
                f"{config.file_and_sheets}:\n{exc}",
            ) from exc

    def merge_with_other(self, dm_other: DesignMatrix) -> None:
        errors = []
        common_keys = set(
            self.design_matrix_df.select(pl.exclude("realization")).columns
        ) & set(dm_other.design_matrix_df.columns)
        if common_keys:
            errors.append(
                ErrorInfo(
                    f"Design Matrices '{self.origin}' and '{dm_other.origin}' "
                    "contains columns with the same name: "
                    f"{common_keys}!"
                )
            )
        if self.active_realizations != dm_other.active_realizations:
            real_intersection = [
                real_a and real_b
                for real_a, real_b in zip(
                    self.active_realizations, dm_other.active_realizations, strict=False
                )
            ]
            if not any(real_intersection):
                errors.append(
                    ErrorInfo(
                        f"Design Matrices '{self.origin}' and '{dm_other.origin}' "
                        "do not have any active realizations in common!"
                    )
                )
            else:
                ConfigWarning.warn(
                    f"Design Matrices '{self.origin}' and '{dm_other.origin}' "
                    "do not have the same active realizations. The merged design "
                    "matrix will only contain the realizations that are active "
                    "in all instances."
                )
        if errors:
            raise ConfigValidationError.from_collected(errors)

        try:
            self.design_matrix_df = self.design_matrix_df.join(
                dm_other.design_matrix_df,
                on="realization",
                how="inner",
            )
        except ValueError as exc:
            raise ConfigValidationError(
                f"Error when merging design matrices "
                f"'{self.origin}' and '{dm_other.origin}': {exc}!"
            ) from exc

        reals = self.design_matrix_df.get_column("realization").to_list()
        self.active_realizations = [x in reals for x in range(max(reals) + 1)]

        self.parameter_configurations.extend(
            cfg
            for cfg in dm_other.parameter_configurations
            if cfg.name not in common_keys
        )
        self.parameter_priority.update(dm_other.parameter_priority)
        self.categorical_parameters |= dm_other.categorical_parameters - common_keys
        self.updatable_parameters.update(dm_other.updatable_parameters)
        self.origin = f"{self.origin}, {dm_other.origin}"

    def get_ensemble_size(self, num_realizations: int) -> int:
        return min(num_realizations, len(self.active_realizations))

    def get_active_realization_count(self, ensemble_size: int) -> int:
        return sum(self.active_realizations[:ensemble_size])

    def merge_with_existing_parameters(
        self, existing_parameters: list[ParameterConfig]
    ) -> list[ParameterConfig]:
        """
        Resolve the update strategy for the design matrix parameters and
        merge them with existing parameters.
        """
        new_param_configs: list[ParameterConfig] = []
        design_matrix_cfgs = {cfg.name: cfg for cfg in self.parameter_configurations}
        fallback_update_strategy = (
            self.gen_kw_update_strategy or LocalizationType.GLOBAL
        )

        updatable_categorical_parameters = sorted(
            name
            for name in self.categorical_parameters
            if self.updatable_parameters.get(name)
        )
        if updatable_categorical_parameters:
            ConfigWarning.warn(
                "Design matrix parameters with categorical values are not "
                "supported by the update step and will not be updated: "
                f"{', '.join(updatable_categorical_parameters)}."
            )

        for param_cfg in existing_parameters:
            if (
                isinstance(param_cfg, GenKwConfig)
                and param_cfg.name in design_matrix_cfgs
            ):
                input_source = DataSource(
                    self.parameter_priority.get(
                        param_cfg.name, DataSource.DESIGN_MATRIX.value
                    )
                )

                update_strategy: LocalizationType | None = None
                if input_source == DataSource.SAMPLED:
                    update_strategy = param_cfg.update_strategy
                elif (
                    self.updatable_parameters.get(param_cfg.name)
                    and param_cfg.name not in self.categorical_parameters
                ):
                    update_strategy = fallback_update_strategy

                new_param_configs += [
                    GenKwConfig(
                        name=param_cfg.name,
                        update_strategy=update_strategy,
                        distribution=(
                            RawSettings()
                            if input_source == DataSource.DESIGN_MATRIX
                            else param_cfg.distribution
                        ),
                        group=(
                            DESIGN_MATRIX_GROUP
                            if input_source == DataSource.DESIGN_MATRIX
                            else param_cfg.group
                        ),
                        input_source=input_source,
                    ),
                ]
                del design_matrix_cfgs[param_cfg.name]
            else:
                new_param_configs += [param_cfg]

        if design_matrix_cfgs.values():
            for cfg in design_matrix_cfgs.values():
                if cfg.name not in self.categorical_parameters:
                    cfg.update_strategy = (
                        fallback_update_strategy
                        if self.updatable_parameters.get(cfg.name)
                        else None
                    )
            new_param_configs += list(design_matrix_cfgs.values())

        return new_param_configs


@dataclass(frozen=True)
class BaseDesignMatrixConfig:
    """A design matrix keyword: a spreadsheet and its options."""

    keyword: ClassVar[str]
    valid_sheets: ClassVar[tuple[str, ...]]
    valid_options: ClassVar[tuple[str, ...]] = ("PRIORITY", "UPDATE")

    filename: Path
    design_sheet: str
    default_sheet: str | None
    priority_source: str = DataSource.DESIGN_MATRIX
    update: bool = False

    @classmethod
    def from_config_list(cls, config_list: list[str | dict[str, str]]) -> Self:
        filename = Path(cast(str, config_list[0]))
        options = cast(dict[str, str], config_list[1])
        option_errors = [
            ErrorInfo(
                f"Option {option} is not a valid {cls.keyword} option. "
                f"Valid options are {', '.join(cls.valid_sheets + cls.valid_options)}."
            ).set_context(config_list)
            for option in options
            if option not in cls.valid_sheets + cls.valid_options
        ]

        if option_errors:
            raise ConfigValidationError.from_collected(option_errors)

        priority_source = options.get("PRIORITY", DataSource.DESIGN_MATRIX)
        update_value = options.get("UPDATE", "FALSE").upper()
        errors = []
        if filename.suffix != ".xlsx":
            errors.append(
                ErrorInfo(
                    f"{cls.keyword} must have file extension .xlsx; is '{filename}'"
                ).set_context(config_list)
            )
        if priority_source not in {DataSource.DESIGN_MATRIX, DataSource.SAMPLED}:
            errors.append(
                ErrorInfo(
                    f"{cls.keyword}: PRIORITY must be either "
                    f"'{DataSource.DESIGN_MATRIX}' or '{DataSource.SAMPLED}' "
                    f"priority is '{priority_source}'"
                ).set_context(config_list)
            )
        if update_value not in {"TRUE", "FALSE"}:
            errors.append(
                ErrorInfo(
                    f"{cls.keyword}: UPDATE must be either 'TRUE' or 'FALSE'; "
                    f"is '{update_value}'"
                ).set_context(config_list)
            )

        sheet_options = {
            o.lower(): v for o, v in options.items() if o in cls.valid_sheets
        }
        config = cls(
            filename=filename,
            priority_source=priority_source,
            update=update_value == "TRUE",
            **sheet_options,
        )
        sheet_names = {
            sheet: getattr(config, sheet.lower()) for sheet in cls.valid_sheets
        }
        for name, count in Counter(sheet_names.values()).items():
            if name is not None and count > 1:
                same_sheet_options = [o for o, n in sheet_names.items() if n == name]
                errors.append(
                    ErrorInfo(
                        f"{cls.keyword}: {' and '.join(same_sheet_options)} "
                        f"can not point to the same sheet '{name}'."
                    ).set_context(config_list)
                )
        if errors:
            raise ConfigValidationError.from_collected(errors)
        return config

    @property
    def file_and_sheets(self) -> str:
        return f"{self.filename.name} ({self._sheets})"

    @property
    def _sheets(self) -> str:
        return " ".join(
            filter(None, (getattr(self, s.lower()) for s in self.valid_sheets))
        )


@dataclass(frozen=True)
class FmuDesignConfig(BaseDesignMatrixConfig):
    """An FMU_DESIGN keyword: an fmudesign input spreadsheet and its options."""

    keyword: ClassVar[str] = ConfigKeys.FMU_DESIGN
    valid_sheets: ClassVar[tuple[str, ...]] = (
        "GENERAL_SHEET",
        "DESIGN_SHEET",
        "DEFAULT_SHEET",
    )

    design_sheet: str = "designinput"
    default_sheet: str = "defaultvalues"
    general_sheet: str = "general_input"


@dataclass(frozen=True)
class DesignMatrixConfig(BaseDesignMatrixConfig):
    """A DESIGN_MATRIX keyword: a spreadsheet with a design matrix and its options."""

    keyword: ClassVar[str] = ConfigKeys.DESIGN_MATRIX
    valid_sheets: ClassVar[tuple[str, ...]] = ("DESIGN_SHEET", "DEFAULT_SHEET")

    design_sheet: str = "DesignSheet"
    default_sheet: str | None = None

    def read(self) -> pl.DataFrame:
        """Read a dataframe with a 'realization' column and one column for
        each parameter.
        """
        try:
            param_names, design_matrix_df, row_labels = self._read_design_sheet()
            design_matrix_df = _validate_design_values(
                design_matrix_df, param_names, row_labels
            )
            defaults = (
                read_default_values(self.filename, self.default_sheet, has_header=False)
                if self.default_sheet is not None
                else {}
            )
            return _complete_design_matrix(design_matrix_df, defaults)
        except (ValueError, AttributeError) as exc:
            raise ConfigValidationError.with_context(
                f"Error reading {self.keyword} {self.file_and_sheets}: {exc}",
                str(self.filename),
            ) from exc

    def _read_design_sheet(
        self,
    ) -> tuple[tuple[str | None, ...], pl.DataFrame, list[str]]:
        """Read the parameter names, the rows of the design sheet and a label
        for each row to use in error messages.
        """
        # Read the parameter names (first row) as strings to prevent polars from
        # modifying them. This ensures that duplicate or empty column names are
        # preserved exactly as they appear in the Excel sheet. By doing this, we
        # can properly validate variable names, including detecting duplicates or
        # missing names.
        sheet_name_errors: list[str] = []
        MAX_EXCEL_SHEET_NAME_LENGTH = 31
        if len(self.design_sheet) > MAX_EXCEL_SHEET_NAME_LENGTH:
            sheet_name_errors.append(
                f"Design sheet name '{self.design_sheet}' exceeds maximum length of "
                f"{MAX_EXCEL_SHEET_NAME_LENGTH} characters."
            )
        if (
            self.default_sheet is not None
            and len(self.default_sheet) > MAX_EXCEL_SHEET_NAME_LENGTH
        ):
            sheet_name_errors.append(
                f"Default sheet name '{self.default_sheet}' exceeds maximum length of "
                f"{MAX_EXCEL_SHEET_NAME_LENGTH} characters."
            )
        if sheet_name_errors:
            error_msg = "\n".join(sheet_name_errors)
            raise ValueError(f"Excel sheet name error(s):\n{error_msg}")

        try:
            param_names = (
                _read_excel(
                    lambda: pl.read_excel(
                        self.filename,
                        sheet_name=self.design_sheet,
                        has_header=False,
                        read_options={"n_rows": 1, "dtypes": "string"},
                    ),
                    f"Design sheet '{self.design_sheet}' header row",
                )
                .select(pl.all().str.strip_chars())
                .row(0)
            )
        except pl.exceptions.NoDataError as err:
            raise ValueError("Design sheet headers are empty.") from err
        design_matrix_df = _read_excel(
            lambda: pl.read_excel(
                self.filename,
                sheet_name=self.design_sheet,
                has_header=False,
                drop_empty_cols=False,
                drop_empty_rows=False,
                raise_if_empty=False,
                infer_schema_length=None,
                read_options={"skip_rows": 1},
            ),
            f"Design sheet '{self.design_sheet}'",
        )
        # The header row (row 1 in the Excel sheet) is skipped while reading
        # due to `"skip_rows": 1`, so the first row read into the dataframe
        # corresponds to row 2 in the spreadsheet.
        design_matrix_df, excel_row_numbers = _drop_empty_rows(
            design_matrix_df, first_excel_row=2
        )
        return (
            param_names,
            design_matrix_df,
            [f"Row {row_number}" for row_number in excel_row_numbers],
        )


def _validate_design_values(
    design_matrix_df: pl.DataFrame,
    param_names: tuple[str | None, ...],
    row_labels: list[str],
) -> pl.DataFrame:
    design_matrix_df = design_matrix_df.with_columns(
        pl.col(pl.Float32, pl.Float64).fill_nan(None)
    ).with_columns(pl.col(pl.String).str.strip_chars())
    if design_matrix_df.is_empty():
        raise ValueError("Design sheet body is empty.")

    # Design matrix does not support datetime columns,
    # so we convert them to strings and warn the user.
    datetime_cols = design_matrix_df.select(pl.col(pl.Date, pl.Datetime)).columns
    if len(datetime_cols) > 0:
        datetime_col_indices = [
            design_matrix_df.columns.index(col) for col in datetime_cols
        ]
        affected_param_names = [param_names[i] for i in datetime_col_indices]
        ConfigWarning.warn(
            "The design matrix contains date/datetime columns which are not "
            "supported and will be converted to strings for internal use. "
            "The following columns will be converted to strings: "
            f"{', '.join(map(str, affected_param_names))}."
        )
        design_matrix_df = design_matrix_df.with_columns(
            pl.col(series.name).cast(pl.Date)
            for series in design_matrix_df.select(pl.col(pl.Datetime))
            if (series.dt.truncate("1d") == series).all()
        )
        design_matrix_df = design_matrix_df.with_columns(
            pl.col(pl.Datetime).dt.cast_time_unit("ms")
        )
        design_matrix_df = design_matrix_df.with_columns(
            pl.col(pl.Date, pl.Datetime).cast(pl.String)
        )

    string_cols = [
        col for col, dtype in design_matrix_df.schema.items() if dtype == pl.String
    ]
    design_matrix_df = design_matrix_df.with_columns(
        [
            pl.when(pl.col(col).str.to_lowercase().is_in(DISALLOWED_CELL_VALUES))
            .then(None)
            .otherwise(pl.col(col))
            .alias(col)
            for col in string_cols
        ]
    )
    # We drop the columns that are empty and have an empty parameter name
    columns_to_keep = [
        i
        for i, s in enumerate(design_matrix_df)
        if s.null_count() != design_matrix_df.height or param_names[i]
    ]

    design_matrix_df = design_matrix_df.select(
        design_matrix_df.columns[i] for i in columns_to_keep
    )
    param_names = tuple(param_names[i] for i in columns_to_keep)
    if design_matrix_df.width == 0:
        raise ValueError("Design sheet contains no parameters.")

    if errors := _validate_design_matrix(design_matrix_df, param_names, row_labels):
        error_msg = "\n".join(errors)
        raise ValueError(f"Design matrix is not valid, error(s):\n{error_msg}")

    # Empty parameter names are rejected by _validate_design_matrix
    design_matrix_df.columns = cast(list[str], list(param_names))
    return design_matrix_df


def _complete_design_matrix(
    design_matrix_df: pl.DataFrame,
    defaults: dict[str, str | float | int | bool],
) -> pl.DataFrame:
    design_matrix_df = design_matrix_df.with_columns(
        pl.lit(value).alias(name)
        for name, value in defaults.items()
        if name not in design_matrix_df.columns
    )

    if "realization" in design_matrix_df.schema:
        raise ValueError(
            "'realization' is a reserved internal keyword in ERT"
            " and cannot be used as a parameter name."
        )
    if "REAL" in design_matrix_df.schema:
        design_matrix_df = design_matrix_df.rename({"REAL": "realization"})
        real_dt = design_matrix_df.schema.get("realization")
        assert real_dt is not None
        if (
            not real_dt.is_integer()
            or (
                design_matrix_df.get_column("realization").lt(0)
                | design_matrix_df.get_column("realization").is_duplicated()
            ).any()
        ):
            raise ValueError("REAL column must only contain unique positive integers")
    else:
        design_matrix_df = design_matrix_df.with_row_index(name="realization")

    return convert_numeric_string_columns(design_matrix_df)


def _validate_design_matrix(
    design_matrix: pl.DataFrame,
    param_names: tuple[str | None, ...],
    row_labels: list[str],
) -> list[str]:
    """Return errors for invalid parameter names and empty cells."""
    errors = []
    param_name_count = Counter(p for p in param_names if p is not None)
    duplicate_param_names = [(n, c) for n, c in param_name_count.items() if c > 1]
    if duplicate_param_names:
        duplicates_formatted = ", ".join(
            f"{name}({count})" for name, count in duplicate_param_names
        )
        errors.append(
            f"Duplicate parameter names found in design sheet: {duplicates_formatted}"
        )
    empties = [
        f"{row_labels[i]}, column {param_names[j]}"
        for i, j in zip(
            *np.where(design_matrix.select(pl.all().is_null())),
            strict=False,
        )
    ]
    if len(empties) > 0:
        errors.append(
            "Design matrix contains empty cells or cells with a "
            f"disallowed value {empties}"
        )

    for column_num, param_name in enumerate(param_names):
        if param_name is None or len(param_name.split()) == 0:
            errors.append(f"Empty parameter name found in column {column_num}.")
        elif len(param_name.split()) > 1:
            errors.append(
                "Multiple words in parameter name found in column "
                f"{column_num} ({param_name})."
            )
        elif param_name.isnumeric():
            errors.append(f"Numeric parameter name found in column {column_num}.")
    return errors


def _drop_empty_rows(
    df: pl.DataFrame, first_excel_row: int
) -> tuple[pl.DataFrame, list[int]]:
    """
    Drop rows where every cell is empty, equivalently to polars'
    ``drop_empty_rows`` read option, while keeping track of which spreadsheet
    row each surviving row originated from.

    Callers must anchor their read with the ``skip_rows`` read option, otherwise
    the Excel reader trims blank rows above the first non-empty row and
    ``first_excel_row`` no longer describes the first row of ``df``.

    :param first_excel_row: spreadsheet row number of the first row in ``df``.
    :returns: the filtered dataframe and the spreadsheet row number of each of
        its rows.
    """
    if df.height == 0 or df.width == 0:
        return df, []
    keep_row = df.select(
        ~pl.all_horizontal(pl.all().is_null()).alias("keep")
    ).to_series()
    excel_row_numbers = [
        row_index + first_excel_row for row_index, keep in enumerate(keep_row) if keep
    ]
    return df.filter(keep_row), excel_row_numbers


def _read_excel(
    read_excel: Callable[[], pl.DataFrame], sheet_description: str
) -> pl.DataFrame:
    try:
        return read_excel()
    except CalamineCellError as err:
        raise ValueError(
            f"{sheet_description} contains invalid Excel cell values: {err}"
        ) from err
    except CalamineError as err:
        raise ValueError(
            "File could not be loaded. It seems to be either invalid or corrupted."
        ) from err


def convert_numeric_string_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Automatically convert string columns to numeric (int or float) where possible"""
    for col, dtype in zip(df.columns, df.dtypes, strict=False):
        if dtype == pl.String:
            try:
                df = df.with_columns(pl.col(col).cast(pl.Int64, strict=True).alias(col))
                continue
            except InvalidOperationError:
                pass

            try:  # ruff: ignore[suppressible-exception]
                df = df.with_columns(
                    pl.col(col).cast(pl.Float64, strict=True).alias(col)
                )
            except InvalidOperationError:
                pass

    return df
