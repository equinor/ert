import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

info = "Preserve clamping for existing truncated normal parameters"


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
            if distribution["name"] == "truncated_normal":
                distribution["name"] = "clamped_normal"
                changed = True

        if changed:
            _write_index(index_file, index)
