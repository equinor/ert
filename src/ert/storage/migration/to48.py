import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

info = "Preserve clamping for existing truncated normal parameters"


def _legacy_float(value: float | str | None) -> float:
    # Migration to13 kept numeric strings. Later writers could store nulls.
    return math.nan if value is None else float(value)


def _write_index(index_file: Path, index: dict[str, object]) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=index_file.parent, delete_on_close=False
    ) as tmp:
        json.dump(index, tmp, indent=2)
        tmp.close()
        shutil.copymode(index_file, tmp.name)
        Path(tmp.name).replace(index_file)


def migrate(path: Path) -> None:
    for index_file in path.glob("experiments/*/index.json"):
        index = json.loads(index_file.read_text(encoding="utf-8"))
        changed = False
        for parameter in index.get("experiment", {}).get("parameter_configuration", []):
            if parameter["type"] != "gen_kw":
                continue
            distribution = parameter["distribution"]
            if distribution["name"] != "truncated_normal":
                continue

            changed = True
            lower = _legacy_float(distribution.get("min", 0.0))
            upper = _legacy_float(distribution.get("max", 1.0))
            mean = _legacy_float(distribution.get("mean", 0.0))
            if math.isinf(mean):
                limit = upper if mean > 0 else lower
                std = _legacy_float(distribution.get("std", 1.0))
                if math.isfinite(limit) and math.isfinite(std):
                    parameter["distribution"] = {"name": "const", "value": limit}
                    continue

            distribution["name"] = "clamped_normal"
            # Finite extrema preserve clamping without writing infinities as null.
            if lower == -math.inf:
                distribution["min"] = -sys.float_info.max
            if upper == math.inf:
                distribution["max"] = sys.float_info.max

        if changed:
            _write_index(index_file, index)
