import json
import stat
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from ert.config import GenKwConfig
from ert.storage.migration.to50 import migrate
from tests.ert.unit_tests.storage._storage_test_helpers import (
    RaisingWriteNamedTemporaryFile,
)


def _write_index(root: Path, **settings: float) -> Path:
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


def test_that_a_legacy_infinite_limit_still_clamps_only_the_other_side(tmp_path):
    index = _write_index(tmp_path, min=-np.inf, max=1)

    migrate(tmp_path)

    experiment = json.loads(index.read_text(encoding="utf-8"))["experiment"]
    [parameter] = experiment["parameter_configuration"]
    config = GenKwConfig.model_validate(parameter)
    np.testing.assert_array_equal(
        config.transform_numpy(np.array([-2, 0.5, 2])), [-2, 0.5, 1]
    )


def test_that_an_interrupted_write_preserves_the_index_for_retry(tmp_path):
    index = _write_index(tmp_path, min=-1, max=1)
    index.chmod(0o660)
    original = index.read_bytes()

    with (
        patch(
            "ert.storage.migration.to50.NamedTemporaryFile",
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
