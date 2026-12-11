from __future__ import annotations

import json
from pathlib import Path

info = "Remove the unused list of ensemble ids from experiments"


def migrate(path: Path) -> None:
    for index_file in path.glob("experiments/*/index.json"):
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        if "ensembles" in index_data:
            del index_data["ensembles"]
            index_file.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
