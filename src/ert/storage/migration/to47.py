from __future__ import annotations

import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

info = "Sort summary responses by key then time"

logger = logging.getLogger(__name__)


def migrate(path: Path) -> None:
    swap_path = path / "swp"
    for summary_file in path.glob("ensembles/*/realization-*/summary.parquet"):
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            data = pl.read_parquet(summary_file).sort(
                ["response_key", "time"], maintain_order=True
            )
            swap_path.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=swap_path, delete=False) as f:
                data.write_parquet(f.name)
                Path(f.name).chmod(0o660)
                Path(f.name).rename(summary_file)
        except Exception as err:
            logger.exception(err)
