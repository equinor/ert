import stat
from datetime import datetime

import polars as pl

from ert.storage.migration.to47 import migrate


def test_that_migrating_to47_sorts_summary_files_by_key_then_time(tmp_path):
    summary_file = (
        tmp_path / "ensembles" / "ens-1" / "realization-0" / "summary.parquet"
    )
    summary_file.parent.mkdir(parents=True)
    times = [datetime(2000, 1, d) for d in (1, 2, 3)]  # ruff: ignore[call-datetime-without-tzinfo]
    time_major = pl.DataFrame(
        {
            "response_key": ["B", "A"] * 3,
            "time": [t for t in times for _ in range(2)],
            "values": [float(i) for i in range(6)],
        }
    )
    time_major.write_parquet(summary_file)

    migrate(tmp_path)

    migrated = pl.read_parquet(summary_file)
    assert migrated["response_key"].to_list() == ["A"] * 3 + ["B"] * 3
    assert migrated["time"].to_list() == times + times
    assert migrated["values"].to_list() == [1.0, 3.0, 5.0, 0.0, 2.0, 4.0]
    assert not list(summary_file.parent.glob("*.tmp"))


def test_that_migrating_to47_ignores_storage_without_ensembles(tmp_path):
    migrate(tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_that_migrating_to47_keeps_the_storage_file_permissions(tmp_path):
    summary_file = (
        tmp_path / "ensembles" / "ens-1" / "realization-0" / "summary.parquet"
    )
    summary_file.parent.mkdir(parents=True)
    pl.DataFrame(
        {"response_key": ["B", "A"], "time": [1, 1], "values": [0.0, 1.0]}
    ).write_parquet(summary_file)

    migrate(tmp_path)

    assert stat.S_IMODE(summary_file.stat().st_mode) == 0o660
