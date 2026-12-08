import sqlite3
from contextlib import closing
from pathlib import Path
from typing import TypedDict


class ScalarResponse(TypedDict):
    realization: int
    name: str
    value: float


class ScalarResponseStore:
    def __init__(self, ensemble_path: Path) -> None:
        self._path = ensemble_path / "scalar_responses.sqlite"

    def save(self, realization: int, name: str, value: float) -> None:
        with closing(sqlite3.connect(self._path, timeout=30)) as connection:
            with connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS scalar_responses "
                    "(realization INTEGER NOT NULL, name TEXT NOT NULL, "
                    "value REAL NOT NULL, PRIMARY KEY (realization, name))"
                )
                connection.execute(
                    "INSERT INTO scalar_responses (realization, name, value) "
                    "VALUES (?, ?, ?) ON CONFLICT (realization, name) "
                    "DO UPDATE SET value = excluded.value",
                    (realization, name, value),
                )

    def load(self) -> list[ScalarResponse]:
        if not self._path.exists():
            return []
        with closing(sqlite3.connect(self._path, timeout=30)) as connection:
            table = connection.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'table' AND name = 'scalar_responses'"
            ).fetchone()
            if table is None:
                return []
            rows = connection.execute(
                "SELECT realization, name, value FROM scalar_responses "
                "ORDER BY realization, name"
            ).fetchall()
        return [
            {"realization": realization, "name": name, "value": value}
            for realization, name, value in rows
        ]