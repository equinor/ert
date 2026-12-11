import json
import stat
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from ert.config import GenKwConfig
from ert.storage.migration.to48 import migrate
from tests.ert.unit_tests.storage._storage_test_helpers import (
    RaisingWriteNamedTemporaryFile,
)


def _write_index(root: Path, **settings: float | str | None) -> Path:
    index = root / "experiments" / "exp-1" / "index.json"
    index.parent.mkdir(parents=True)
    parameter = {
        "type": "gen_kw",
        "name": "P",
        "distribution": {"name": "truncated_normal", **settings},
    }
    index.write_text(
        json.dumps({"experiment": {"parameter_configuration": [parameter]}}),
        encoding="utf-8",
    )
    return index


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"min": -np.inf, "max": 1}, [-2, 0.5, 1]),
        ({"min": -1, "max": np.inf}, [-1, 0.5, 2]),
        ({"min": -np.inf, "max": np.inf}, [-2, 0.5, 2]),
        ({"min": "-inf", "max": "inf"}, [-2, 0.5, 2]),
        ({"mean": "inf", "std": "1", "min": "-1", "max": "2"}, [2, 2, 2]),
        ({"mean": -np.inf, "min": -1, "max": 2}, [-1, -1, -1]),
    ],
)
def test_that_legacy_normals_with_infinities_keep_their_values_after_resaving(
    tmp_path, settings, expected
):
    index = _write_index(tmp_path, **settings)

    migrate(tmp_path)

    experiment = json.loads(index.read_text(encoding="utf-8"))["experiment"]
    [parameter] = experiment["parameter_configuration"]
    config = GenKwConfig.model_validate_json(json.dumps(parameter, allow_nan=False))
    np.testing.assert_array_equal(
        config.transform_numpy(np.array([-2, 0.5, 2])), expected
    )


def test_that_an_infinite_limit_stored_as_null_does_not_stop_the_migration(tmp_path):
    index = _write_index(tmp_path, min=0, max=None)

    migrate(tmp_path)

    experiment = json.loads(index.read_text(encoding="utf-8"))["experiment"]
    [parameter] = experiment["parameter_configuration"]
    assert parameter["distribution"] == {
        "name": "clamped_normal",
        "min": 0,
        "max": None,
    }


def test_that_an_interrupted_write_preserves_the_index_for_retry(tmp_path):
    index = _write_index(tmp_path, min=-1, max=1)
    index.chmod(0o660)
    original = index.read_bytes()

    with (
        patch(
            "ert.storage.migration.to48.NamedTemporaryFile",
            RaisingWriteNamedTemporaryFile,
        ),
        pytest.raises(RuntimeError),
    ):
        migrate(tmp_path)

    assert index.read_bytes() == original
    migrate(tmp_path)
    assert stat.S_IMODE(index.stat().st_mode) == 0o660
    experiment = json.loads(index.read_text(encoding="utf-8"))["experiment"]
    [parameter] = experiment["parameter_configuration"]
    assert parameter["distribution"]["name"] == "clamped_normal"
