"""Module for utility functions that do not belong elsewhere."""

import math
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from polars.exceptions import NoDataError
from python_calamine import CalamineError, CalamineWorkbook

from fmudesign.exceptions import FmudesignError

DISALLOWED_CELL_VALUES = ["nan", "null", "none", ""]


def excel_sheet_names(filename: Path | str) -> list[str]:
    with CalamineWorkbook.from_path(filename) as workbook:
        return workbook.sheet_names


def convert_to_numeric(x: str) -> str | float | int:
    try:
        return int(x)
    except ValueError:
        try:
            return float(x)

        except ValueError:
            return x


def read_default_values(
    filename: Path, sheet_name: str, *, has_header: bool
) -> dict[str, str | float | int | bool]:
    """
    Construct a dict of keys and values to be used as defaults from the
    first two columns in a spreadsheet.
    """
    try:
        with CalamineWorkbook.from_path(filename) as workbook:
            rows = workbook.get_sheet_by_name(sheet_name).to_python(
                skip_empty_area=False
            )
    except CalamineError as err:
        raise ValueError(
            f"The default sheet '{sheet_name}' in '{filename}' could not be read: {err}"
        ) from err

    defaults: dict[str, str | float | int | bool] = {}
    empty_cells: list[str] = []
    duplicate_names: set[str] = set()
    whitespace_names: set[str] = set()
    for row_number, row in enumerate(
        rows[int(has_header) :], start=1 + int(has_header)
    ):
        if all(isinstance(cell, str) and not cell.strip() for cell in row):
            continue
        if len(row) < 2:
            raise ValueError("Defaults sheet must have at least two columns")

        name = str(row[0]).strip()
        value = row[1]
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        elif not isinstance(value, (int, float)):
            value = convert_to_numeric(str(value).strip())
        empty_cells.extend(
            f"Row {row_number}, column {column}"
            for column, cell in enumerate((name, value))
            if str(cell).lower() in DISALLOWED_CELL_VALUES
            or (isinstance(cell, float) and not math.isfinite(cell))
        )
        if any(char.isspace() for char in name):
            whitespace_names.add(f"'{name}'")
        if name in defaults:
            duplicate_names.add(name)
        defaults[name] = value

    if empty_cells:
        raise ValueError(
            "Default sheet contains empty cells or cells with a "
            f"disallowed value {empty_cells}"
        )
    if whitespace_names:
        raise ValueError(
            f"Default sheet '{sheet_name}' contains parameter names with "
            f"whitespace: {', '.join(sorted(whitespace_names))}"
        )
    if duplicate_names:
        raise ValueError(
            f"Default sheet '{sheet_name}' contains duplicate parameter names: "
            f"{', '.join(sorted(duplicate_names))}"
        )
    return defaults


def read_excel_sheet(
    filename: str,
    sheet_name: str | int = 0,
    *,
    dtype: Mapping[str, type] | None = None,
) -> pd.DataFrame:
    """Read an Excel sheet, dropping empty rows and unnamed columns, which
    formatting of empty cells can introduce.
    """
    return (
        pd.read_excel(filename, sheet_name, engine="openpyxl", dtype=dtype)
        .dropna(axis=0, how="all")
        .loc[:, lambda df: ~df.columns.astype(str).str.contains("^Unnamed")]
    )


def strip_text_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace around text cells. Whitespace-only cells count as
    empty, and rows left without any value are dropped.
    """
    df = df.map(lambda cell: cell.strip() if isinstance(cell, str) else cell)
    return df.mask(df.eq("")).dropna(how="all")


def parameters_from_extern(filename: str) -> pd.DataFrame:
    """Read parameter values or background values
    from specified file. Format either Excel ('xlsx')
    or csv.

    Args:
        filename (str): name of file
    """
    if not Path(filename).is_file():
        raise FmudesignError(f"External file '{filename}' does not exist.")

    if str(filename).endswith(".xlsx"):
        return read_excel_sheet(filename)

    if str(filename).endswith(".csv"):
        return pd.read_csv(filename)

    raise FmudesignError(
        "External file with parameter values should "
        "be on Excel or csv format "
        "and end with .xlsx or .csv"
    )


def seeds_from_extern(filename: Path | str) -> list[int]:
    """Read integer seed values from the first column of an Excel ('xlsx')
    or csv/txt file. Blank cells and lines are skipped.

    Args:
        filename (Path | str): name of file
    """
    if str(filename).endswith(".xlsx"):
        reader: Callable[..., pl.DataFrame] = pl.read_excel
        kwargs: dict[str, Any] = {"read_options": {"dtypes": "string"}}
    elif str(filename).endswith((".csv", ".txt")):
        reader = pl.read_csv
        kwargs = {"infer_schema": False}
    else:
        raise FmudesignError(
            "External file with seed values should "
            "be on Excel or csv format "
            "and end with .xlsx .csv or .txt"
        )

    try:
        seeds = reader(filename, has_header=False, **kwargs).to_series(0)
    except NoDataError:
        seeds = pl.Series(dtype=pl.String)

    seeds = seeds.str.strip_chars().replace("", None).drop_nulls()
    if seeds.is_empty():
        raise FmudesignError(
            f"rms_seeds file '{filename}' contains no data. "
            f"rms_seeds file must contain at least one seed."
        )

    try:
        return seeds.cast(pl.Int64).to_list()
    except pl.exceptions.InvalidOperationError as err:
        raise FmudesignError(
            f"Seed values in {str(filename)!r} must be integers: {err}"
        ) from err


def parse_decimals(df: pd.DataFrame) -> dict[str, int]:
    """Return the number of decimals per 'param_name' from the 'decimals'
    column, skipping rows without a parameter name or a whole number of decimals.

    >>> parse_decimals(pd.DataFrame({'param_name': ['a', 'b', 'c', 'd', None],
    ...                              'decimals': [2, '1', 0.5, None, 3]}))
    {'a': 2, 'b': 1}
    """
    decimals = pd.to_numeric(df["decimals"], errors="coerce")
    is_valid = df["param_name"].notna() & decimals.notna() & (decimals % 1 == 0)
    return {
        name: int(value)
        for name, value in zip(
            df.loc[is_valid, "param_name"], decimals[is_valid], strict=True
        )
    }


def to_numeric_safe(
    val: float | str | pd.Timedelta | pd.Timestamp,
) -> int | float | str | pd.Timedelta | pd.Timestamp:
    """Convert all values (apart from pandas datetime objects) that CAN be converted
    to numeric. Retain the rest.
    This used to be pd.to_numeric(..., errors='ignore'), but was deprecated.

    Examples
    --------
    >>> df = pd.DataFrame({'a': ['cat', '3.5', '-1', 0, 'dog']})
    >>> df.map(to_numeric_safe).a.values
    array(['cat', np.float64(3.5), np.int64(-1), 0, 'dog'], dtype=object)

    >>> [to_numeric_safe(e) for e in [5, '3', 'dog']]
    [5, np.int64(3), 'dog']

    """
    if isinstance(val, pd.Timestamp | pd.Timedelta):
        return val
    try:
        return pd.to_numeric(val)
    except (ValueError, TypeError):
        return val


def _raise_if_duplicates(container: Iterable[Hashable]) -> None:
    """Raises a descriptive error if there are duplicates in the container."""
    duplicates = {k: v for (k, v) in Counter(container).items() if v > 1}
    if duplicates:
        raise ValueError(f"Duplicates with counts: {duplicates}")


def map_dependencies(
    df: pd.DataFrame, *, dependencies: dict[str, Any], verbose: bool = False
) -> pd.DataFrame:
    """Return a new copy of `df` with dependencies mapped.

    Examples
    --------
    >>> df = pd.DataFrame({'a': [1, 2, 3, 4], 'b': ['A', 'B', 'C', 'D']})
    >>> dependencies = {'a': {'from_values': [1, 2, 3, 4],
    ...                       'to_params':{'c': [1, 4, 9, 16]}}}
    >>> map_dependencies(df, dependencies=dependencies)
       a  b   c
    0  1  A   1
    1  2  B   4
    2  3  C   9
    3  4  D  16

    A messy mix of numbers and strings:

    >>> df = pd.DataFrame({'a': ['1', '2', 3, 4], 'b': ['A', 'B', 'C', 'D']})
    >>> dependencies = {'a': {'from_values': ['1', 2, '3', 4],
    ...                       'to_params':{'c': [1, 4, 9, '16']}}}
    >>> map_dependencies(df, dependencies=dependencies)
       a  b   c
    0  1  A   1
    1  2  B   4
    2  3  C   9
    3  4  D  16

    If no `to_params` are given, then the `from` column is copied:

    >>> dependencies = {'a': {'from_values': ['1', 2, '3', 4],
    ...                       'to_params':{'c': [1, 4, 9, '16'],
    ...                                    'd': []}}}
    >>> map_dependencies(df, dependencies=dependencies)
       a  b   c  d
    0  1  A   1  1
    1  2  B   4  2
    2  3  C   9  3
    3  4  D  16  4
    """

    df = df.copy()
    for from_param, from_dict in dependencies.items():
        # No column to map from
        if from_param not in df.columns:
            continue

        from_values = [to_numeric_safe(value) for value in from_dict["from_values"]]
        try:
            _raise_if_duplicates(from_values)
        except ValueError as err:
            raise FmudesignError(
                f"Duplicate dependency keys for {from_param!r}\n{err}"
            ) from err

        for to_param, to_values_ in from_dict["to_params"].items():
            # Read per target, as a target may overwrite the source column
            source_values = df[from_param].map(to_numeric_safe)
            to_values = [to_numeric_safe(value) for value in to_values_]

            # No values to map to => to_param = copy(from_param)
            if not to_values:
                df[to_param] = source_values
                if verbose:
                    print(f"Copied {from_param!r} to {to_param!r}")
                continue

            if len(from_values) != len(to_values):
                msg = (
                    f"Mapping dependencies {from_param!r} to {to_param!r} failed.\n"
                    f"Length mismatch.\nMapping from values: {from_values!r}"
                    f"\nMapping to values: {to_values!r}"
                )
                raise FmudesignError(msg)

            # At this point we have a mapping 'from_param' - > 'to_param'
            # defined elementwise by values of 'from_values' -> 'to_values'
            mapping = dict(zip(from_values, to_values, strict=True))

            # Check that every value will be mapped
            not_mapped = set(source_values) - set(from_values)
            if not_mapped:
                msg = (
                    f"Mapping dependencies {from_param!r} to {to_param!r} using "
                    f"mapping:\n{mapping!r}\n failed. The following values could "
                    f"not be mapped:\n{not_mapped!r}"
                )
                raise FmudesignError(msg)

            df[to_param] = source_values.map(mapping)
            if verbose:
                print(
                    f"Mapping dependency. From {from_param!r} "
                    f"to {to_param!r} using map:"
                )
                for from_, to_ in mapping.items():
                    print(f" {from_} => {to_}")

    return df


def find_sheet(name: str, names: list[str]) -> str:
    """Search for Excel sheets with a soft matching. Raises FmudesignError if zero
    or more than one match is found.

    Examples:
    >>> find_sheet('general_input', ['generalinput', 'designinput', 'defaultinput'])
    'generalinput'
    >>> find_sheet('variable_input', ['generalinput', 'designinput', 'defaultinput'])
    Traceback (most recent call last):
      ...
    fmudesign.exceptions.FmudesignError: Sheet 'variable_input' was not found. Sheets in workbook: ['generalinput', 'designinput', 'defaultinput']
    >>> find_sheet('design_input', ['designinput', 'Design_Input'])
    Traceback (most recent call last):
      ...
    fmudesign.exceptions.FmudesignError: Sheet 'design_input' matches several sheets: ['designinput', 'Design_Input']
    """  # ruff: ignore[line-too-long]

    def sanitize(inputstring: str) -> str:
        return inputstring.lower().strip().replace("_", "")

    found = [name_i for name_i in names if sanitize(name) == sanitize(name_i)]
    if not found:
        raise FmudesignError(
            f"Sheet {name!r} was not found. Sheets in workbook: {names}"
        )
    if len(found) > 1:
        raise FmudesignError(f"Sheet {name!r} matches several sheets: {found}")
    return found[0]


def _has_value(value: Any) -> bool:
    """Returns False only if the argument is np.nan"""
    try:
        return not np.isnan(value)
    except TypeError:
        return True


def resolve_path(target: str, *, base_file: str | None = None) -> str:
    """Try to resolve the path of potential file 'target' either as relative to
    'base_file' or cwd.
    If not, return target.
    """
    if (
        base_file is not None
        and (relative_path := Path(base_file).parent / target).is_file()
    ):
        return str(relative_path.resolve())

    if (path := Path(target)).is_file():
        return str(path.resolve())

    return target
