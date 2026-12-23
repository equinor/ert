import errno
import json
import logging
import os
import shutil
import stat
from datetime import datetime, timedelta
from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock, PropertyMock, patch
from uuid import UUID, uuid4

import hypothesis.strategies as st
import numpy as np
import polars as pl
import pytest
from filelock import FileLock
from hypothesis import given

from ert.config import (
    BreakthroughConfig,
    GenKwConfig,
    SummaryConfig,
)
from ert.config._observations import (
    BreakthroughObservation,
)
from ert.config._shapes import PolygonShapeConfig, ShapeRegistry
from ert.config.seismic_config import SeismicConfig
from ert.server.common import ErtStoragePermissionError
from ert.storage import (
    ErtStorageException,
    LocalEnsemble,
    RealizationStorageState,
    open_storage,
)
from ert.storage.blob_data import BlobType
from ert.storage.local_experiment import ExperimentState, ExperimentStatus
from ert.storage.local_storage import _LOCAL_STORAGE_VERSION, LocalStorage
from ert.storage.mode import ModeError
from tests.ert.defaults_generator import (
    create_seismic_observation,
    create_seismic_response,
    create_summary_observation,
)
from tests.ert.unit_tests.storage._storage_test_helpers import (
    RaisingWriteNamedTemporaryFile,
)


def _ensembles(storage):
    return sorted(x.name for x in storage.ensembles)


@pytest.mark.parametrize(
    ("directory", "filename"),
    [
        pytest.param(".", "12345678.blob", id="flat-blob"),
        pytest.param(".", "12345678.blob.json", id="flat-sidecar"),
        pytest.param(BlobType.SCALARS, "12345678.blob", id="typed-blob"),
        pytest.param(BlobType.SCALARS, "12345678.blob.json", id="typed-sidecar"),
    ],
)
def test_that_new_blob_uri_retries_existing_blob_and_sidecar_names(
    tmp_path, monkeypatch, directory, filename
):
    blob_dir = tmp_path / directory if directory != "." else tmp_path
    blob_dir.mkdir(parents=True, exist_ok=True)
    (blob_dir / filename).write_bytes(b"existing")
    generated_uuids = iter(
        [
            UUID("12345678-0000-0000-0000-000000000000"),
            UUID("87654321-0000-0000-0000-000000000000"),
        ]
    )
    monkeypatch.setattr(
        "ert.storage.local_storage.uuid4", lambda: next(generated_uuids)
    )

    assert LocalStorage._new_blob_uri(tmp_path) == "87654321.blob"


def test_create_experiment(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(name="test-experiment")

        experiment_path = storage.path / "experiments" / str(experiment.id)
        assert experiment_path.exists()

        with (experiment_path / "index.json").open(encoding="utf-8") as f:
            index = json.load(f)
            assert index["id"] == str(experiment.id)
            assert index["name"] == "test-experiment"


def test_that_the_everest_config_is_saved_in_a_separate_file(tmp_path):
    config = {"environment": {"random_seed": 1234}}
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(name="test-experiment")
        experiment.save_everest_config(config)

        assert experiment.load_everest_config() == config
        assert (experiment.mount_point / "everest_config.json").is_file()
        index = (experiment.mount_point / "index.json").read_text(encoding="utf-8")
        assert "random_seed" not in index


def test_that_loading_non_existing_experiment_throws(tmp_path):
    with (
        open_storage(tmp_path, mode="r") as storage,
        pytest.raises(
            KeyError, match="Experiment with name 'non-existing-experiment' not found"
        ),
    ):
        storage.get_experiment_by_name("non-existing-experiment")


def test_that_loading_non_existing_ensemble_throws(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(name="test-experiment")
        with pytest.raises(
            KeyError, match="Ensemble with name 'non-existing-ensemble' not found"
        ):
            experiment.get_ensemble_by_name("non-existing-ensemble")


def test_open_empty_read(tmp_path):
    with open_storage(tmp_path / "empty", mode="r") as storage:
        assert _ensembles(storage) == []

    # Storage doesn't create an empty directory
    assert not (tmp_path / "empty").is_dir()


def test_open_empty_write(tmp_path):
    with open_storage(tmp_path / "empty", mode="w") as storage:
        assert _ensembles(storage) == []

    # Storage creates the directory
    assert (tmp_path / "empty").is_dir()


def test_that_writable_open_removes_swap_leftovers(tmp_path):
    storage_path = tmp_path / "storage"
    with open_storage(storage_path, mode="w"):
        pass

    swap_path = storage_path / "swp"
    leftover_directory = swap_path / "staging"
    leftover_directory.mkdir(parents=True)
    (leftover_directory / "data").write_text("staged", encoding="utf-8")
    leftover_file = swap_path / "transaction"
    leftover_file.write_text("temporary", encoding="utf-8")

    with open_storage(storage_path, mode="w"):
        pass

    assert not leftover_directory.exists()
    assert not leftover_file.exists()


def test_that_read_only_open_leaves_swap_leftovers(tmp_path):
    storage_path = tmp_path / "storage"
    with open_storage(storage_path, mode="w"):
        pass

    swap_path = storage_path / "swp"
    leftover_directory = swap_path / "staging"
    leftover_directory.mkdir(parents=True)
    (leftover_directory / "data").write_text("staged", encoding="utf-8")
    leftover_file = swap_path / "transaction"
    leftover_file.write_text("temporary", encoding="utf-8")

    with open_storage(storage_path, mode="r"):
        pass

    assert (leftover_directory / "data").read_text(encoding="utf-8") == "staged"
    assert leftover_file.read_text(encoding="utf-8") == "temporary"


def test_that_writable_open_logs_swap_cleanup_failure(tmp_path, caplog):
    storage_path = tmp_path / "storage"
    with open_storage(storage_path, mode="w"):
        pass

    swap_path = storage_path / "swp"
    leftover_directory = swap_path / "staging"
    leftover_directory.mkdir(parents=True)
    (leftover_directory / "data").write_text("staged", encoding="utf-8")
    leftover_directory.chmod(0o555)

    original_rmtree = shutil.rmtree

    def fail_for_leftover(path, *args, **kwargs):
        if Path(path) == leftover_directory:
            raise PermissionError("cannot remove staged directory")
        original_rmtree(path, *args, **kwargs)

    with (
        patch("ert.storage.local_storage.shutil.rmtree", side_effect=fail_for_leftover),
        caplog.at_level(logging.WARNING),
        open_storage(storage_path, mode="w"),
    ):
        pass

    assert leftover_directory.exists()
    assert stat.S_IMODE(leftover_directory.stat().st_mode) == 0o555
    assert "Failed to remove storage swap entry" in caplog.text
    leftover_directory.chmod(0o755)
    original_rmtree(leftover_directory)


def test_open_with_no_permissions(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(experiment, name="foo", ensemble_size=1)
    path = Path(ensemble._path)
    mode = path.stat().st_mode
    Path(path).chmod(0o000)  # no permissions
    try:
        with (
            pytest.raises(
                ErtStoragePermissionError,
                match="Permission error when accessing storage at:",
            ),
            open_storage(tmp_path, mode="r") as storage,
        ):
            storage._load_experiments()
    finally:
        Path(path).chmod(mode)  # restore permissions


def test_reload(tmp_path):
    with open_storage(tmp_path, mode="w") as accessor:
        experiment_id = accessor.create_experiment()
        with open_storage(tmp_path, mode="r") as reader:
            assert _ensembles(accessor) == _ensembles(reader)

            accessor.create_ensemble(experiment_id, name="foo", ensemble_size=42)
            # Reader does not know about the newly created ensemble
            assert _ensembles(accessor) != _ensembles(reader)

            reader.reload()
            # Reader knows about it after the reload
            assert _ensembles(accessor) == _ensembles(reader)


def test_that_reader_storage_reads_most_recent_response_configs(tmp_path):
    reader = open_storage(tmp_path, mode="r")
    writer = open_storage(tmp_path, mode="w")

    exp = writer.create_experiment(
        experiment_config={
            "response_configuration": [
                SummaryConfig(
                    keys=["*", "FOPR"], input_files=["not_relevant"]
                ).model_dump(mode="json")
            ]
        },
        name="uniq",
    )
    ens: LocalEnsemble = exp.create_ensemble(ensemble_size=10, name="uniq_ens")

    reader.reload()
    read_exp = reader.get_experiment_by_name("uniq")
    assert read_exp.id == exp.id

    read_smry_config = read_exp.simulation_response_configuration["summary"]
    assert read_smry_config.keys == ["*", "FOPR"]
    assert not read_smry_config.has_finalized_keys

    smry_data = pl.DataFrame(
        {
            "response_key": ["FOPR", "FOPR", "WOPR", "WOPR", "FOPT", "FOPT"],
            "time": pl.Series(
                [datetime.now() + timedelta(days=i) for i in range(6)]  # ruff: ignore[call-datetime-now-without-tzinfo]
            ).dt.cast_time_unit("ms"),
            "values": pl.Series([0.2, 0.2, 1.0, 1.1, 3.3, 3.3], dtype=pl.Float32),
        }
    )

    ens.save_response("summary", smry_data, 0)
    assert read_smry_config.keys == ["*", "FOPR"]
    assert not read_smry_config.has_finalized_keys

    reader.reload()
    read_exp = reader.get_experiment_by_name("uniq")
    read_smry_config = read_exp.simulation_response_configuration["summary"]
    assert read_smry_config.keys == ["FOPR", "FOPT", "WOPR"]
    assert read_smry_config.has_finalized_keys


def test_writing_to_read_only_storage_raises(tmp_path):
    with open_storage(tmp_path, mode="r") as storage, pytest.raises(ModeError):
        storage.create_experiment()


@pytest.mark.timeout(10)
def test_open_storage_write_with_empty_directory(tmp_path, caplog):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        _ = storage.create_experiment()
        assert len(list(storage.experiments)) == 1

    with open_storage(tmp_path / "storage", mode="w") as storage:
        _ = storage.create_experiment()
        assert len(list(storage.experiments)) == 1

    storage.reload()
    assert len(list(storage.experiments)) == 0

    assert len(caplog.messages) == 0


def test_open_storage_read_with_empty_directory(tmp_path):
    with open_storage(tmp_path / "storage", mode="r") as storage:
        assert list(storage.ensembles) == []
        assert list(storage.experiments) == []


def test_open_storage_nested_dirs(tmp_path):
    with open_storage(tmp_path / "extra_level" / "storage", mode="w") as storage:
        assert storage.path.exists()


@pytest.mark.parametrize(
    "failing_method",
    ["_load_index", "_load_ensembles", "_load_experiments", "_save_index"],
)
@pytest.mark.parametrize(
    "failure_type", [ValueError, PermissionError, KeyboardInterrupt]
)
def test_that_storage_initialization_error_releases_lock_and_preserves_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_method: str,
    failure_type: type[BaseException],
):
    monkeypatch.setattr(LocalStorage, "LOCK_TIMEOUT", 0)
    with open_storage(tmp_path, mode="w") as storage:
        storage.create_experiment(name="existing").create_ensemble(
            name="prior", ensemble_size=1
        )
    original_index = (tmp_path / "index.json").read_bytes()
    failure = failure_type("Storage initialization failed")
    expected_error = (
        ErtStoragePermissionError
        if failure_type is PermissionError
        else ErtStorageException
        if failure_type is ValueError
        else KeyboardInterrupt
    )

    with (
        patch.object(LocalStorage, failing_method, side_effect=failure),
        pytest.raises(expected_error, match="Storage initialization failed") as error,
    ):
        open_storage(tmp_path, mode="w")

    assert error.value is failure or error.value.__cause__ is failure
    assert (tmp_path / "index.json").read_bytes() == original_index
    with open_storage(tmp_path, mode="w") as storage:
        assert storage.get_experiment_by_name("existing").name == "existing"


@pytest.mark.parametrize("read_only", [True, False])
def test_that_failed_storage_open_preserves_an_existing_writers_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool
):
    monkeypatch.setattr(LocalStorage, "LOCK_TIMEOUT", 0)
    with open_storage(tmp_path, mode="w") as writer:
        with (
            patch.object(LocalStorage, "reload", side_effect=ValueError("Unreadable")),
            pytest.raises(
                ErtStorageException,
                match="Unreadable" if read_only else "Not able to acquire lock",
            ) as error,
        ):
            open_storage(tmp_path, mode="r" if read_only else "w")

        assert error.value.__cause__ is not None
        assert writer._lock.is_locked
        assert (tmp_path / "storage.lock").exists()
        with pytest.raises(ErtStorageException, match="Not able to acquire lock"):
            open_storage(tmp_path, mode="w")


def test_that_corrupted_storage_releases_lock_without_rewriting_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(LocalStorage, "LOCK_TIMEOUT", 0)
    with open_storage(tmp_path / "storage", mode="w") as storage:
        storage.create_experiment().create_ensemble(name="prior", ensemble_size=1)
    index_path = tmp_path / "storage" / "index.json"
    original_index = index_path.read_bytes()
    index_path.unlink()
    with pytest.raises(ErtStorageException, match="No index\\.json") as error:
        open_storage(tmp_path / "storage", mode="w")

    assert error.value.__cause__ is not None
    assert not index_path.exists()
    index_path.write_bytes(original_index)
    with open_storage(tmp_path / "storage", mode="w") as storage:
        assert len(list(storage.ensembles)) == 1


@pytest.mark.parametrize(
    "index_content",
    [
        pytest.param("{not json", id="corrupt_json"),
        pytest.param('{"migrations": []}', id="missing_version"),
        pytest.param('{"version": null}', id="null_version"),
    ],
)
def test_that_corrupt_storage_index_raises_ert_storage_exception(
    tmp_path: Path, index_content: str
):
    (tmp_path / "index.json").write_text(index_content, encoding="utf-8")

    with pytest.raises(
        ErtStorageException, match=r"index\.json is corrupt or incompatible"
    ) as error:
        open_storage(tmp_path, mode="w")

    assert error.value.__cause__ is not None


def test_that_unreadable_storage_index_raises_ert_storage_permission_error(
    tmp_path: Path,
):
    open_storage(tmp_path, mode="w").close()
    index_path = tmp_path / "index.json"
    index_path.chmod(0)
    try:
        with pytest.raises(
            ErtStoragePermissionError, match="Cannot read storage index"
        ):
            open_storage(tmp_path, mode="w")
    finally:
        index_path.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_that_open_storage_in_read_mode_with_newer_version_throws_exception(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        storage._index.version = _LOCAL_STORAGE_VERSION + 1
        storage._save_index()

    with pytest.raises(
        ErtStorageException,
        match=(
            f"Cannot open storage '{tmp_path}': "
            f"Storage version {_LOCAL_STORAGE_VERSION + 1} is newer than "
            f"the current version {_LOCAL_STORAGE_VERSION}, upgrade ert "
            "to continue, or run with a different ENSPATH"
        ),
    ):
        open_storage(tmp_path, mode="r")


@pytest.mark.parametrize(("mode", "mode_name"), [("r", "read-only"), ("w", "write")])
def test_that_open_storage_rejects_older_versions_until_migration(
    tmp_path, mode, mode_name
):
    with open_storage(tmp_path, mode="w") as storage:
        storage._index.version = _LOCAL_STORAGE_VERSION - 1
        storage._save_index()

    with pytest.raises(
        ErtStorageException,
        match=(
            f"Cannot open storage '{tmp_path}' in {mode_name} mode: "
            f"Storage version {_LOCAL_STORAGE_VERSION - 1} is too old"
        ),
    ):
        open_storage(tmp_path, mode=mode)


def test_that_open_storage_in_write_mode_with_newer_version_throws_exception(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        storage._index.version = _LOCAL_STORAGE_VERSION + 1
        storage._save_index()

    with pytest.raises(
        ErtStorageException,
        match=(
            f"Cannot open storage '{tmp_path}': "
            f"Storage version {_LOCAL_STORAGE_VERSION + 1} "
            f"is newer than the current version {_LOCAL_STORAGE_VERSION}, "
            "upgrade ert to continue, or run with a different ENSPATH"
        ),
    ):
        open_storage(tmp_path, mode="w")


def test_that_storage_migration_detected_and_completed(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        storage._index.version = _LOCAL_STORAGE_VERSION - 1
        storage._save_index()

    assert LocalStorage.check_migration_needed(tmp_path)
    LocalStorage.perform_migration(tmp_path)
    assert not LocalStorage.check_migration_needed(tmp_path)

    with open_storage(tmp_path / "storage", mode="w") as storage:
        assert storage.version == _LOCAL_STORAGE_VERSION


def test_that_migrating_locked_storage_raises_ert_storage_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with open_storage(tmp_path, mode="w") as storage:
        storage._index.version = _LOCAL_STORAGE_VERSION - 1
        storage._save_index()

    monkeypatch.setattr(LocalStorage, "LOCK_TIMEOUT", 0)
    with (
        FileLock(tmp_path / "storage.lock"),
        pytest.raises(
            ErtStorageException,
            match=r"Failed to migrate storage: .* Not able to acquire lock",
        ),
    ):
        LocalStorage.perform_migration(tmp_path)

    assert LocalStorage.check_migration_needed(tmp_path)


def test_that_migrating_read_only_storage_raises_ert_storage_permission_error(
    tmp_path: Path,
):
    with open_storage(tmp_path, mode="w") as storage:
        storage._index.version = _LOCAL_STORAGE_VERSION - 1
        storage._save_index()

    tmp_path.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        with pytest.raises(
            ErtStoragePermissionError,
            match=r"Permission error when migrating storage at: .* Permission denied",
        ):
            LocalStorage.perform_migration(tmp_path)
    finally:
        tmp_path.chmod(stat.S_IRWXU)

    assert LocalStorage.check_migration_needed(tmp_path)


def test_ensemble_no_parameters(storage):
    ensemble = storage.create_experiment(name="my-experiment").create_ensemble(
        ensemble_size=2,
        name="prior",
    )
    assert all(
        RealizationStorageState.RESPONSES_LOADED in s
        for s in ensemble.get_ensemble_state()
    )


def test_that_get_unique_experiment_name_increments_the_highest_numeric_suffix(
    storage,
):
    with patch(
        "ert.storage.local_storage.LocalStorage.experiments", new_callable=PropertyMock
    ) as experiments:
        # Its not possible to do MagicMock(name="experiment_name") therefore
        # the workaround below
        names = [
            "experiment",
            "experiment_1",
            "experiment_8",
            "_d_e_",
            "___name__0___",
            "__name__1",
            "default",
        ]
        experiment_list = [MagicMock() for _ in range(len(names))]
        for k, v in zip(experiment_list, names, strict=False):
            k.name = v
        experiments.return_value = experiment_list

        assert storage.get_unique_experiment_name("_d_e_") == "_d_e__0"
        assert storage.get_unique_experiment_name("experiment") == "experiment_9"
        assert storage.get_unique_experiment_name("___name__0___") == "___name__0____0"
        assert storage.get_unique_experiment_name("name") == "name"
        assert storage.get_unique_experiment_name("__name__") == "__name__"
        assert storage.get_unique_experiment_name("") == "default_0"


def test_get_unique_experiment_name_ignores_non_numeric_suffixes(tmp_path):
    """
    Regression test for bug where non-numeric suffixes caused ValueError.

    When an experiment like 'es_mda_adaptive' existed, attempting to generate
    a unique name for 'es_mda' would incorrectly try to parse 'adaptive' as
    an integer, causing: ValueError: invalid literal for int() with base 10: 'adaptive'

    The fix ensures only numeric suffixes (e.g., 'es_mda_0', 'es_mda_1') are
    considered when generating new unique names.
    """
    with open_storage(tmp_path, mode="w") as storage:
        storage.create_experiment(name="es_mda")
        storage.create_experiment(name="es_mda_adaptive")

        # Should return es_mda_0, not crash on "adaptive"
        assert storage.get_unique_experiment_name("es_mda") == "es_mda_0"


@pytest.mark.usefixtures("use_tmpdir")
@given(st.binary())
def test_write_transaction(data):
    with open_storage(".", "w") as storage:
        filepath = Path("./file.txt")
        storage._write_transaction(filepath, data)

        assert stat.S_IMODE(filepath.stat().st_mode) == 0o660
        assert filepath.read_bytes() == data


def test_write_transaction_failure(tmp_path):
    with open_storage(tmp_path, "w") as storage:
        path = tmp_path / "file.txt"
        with (
            patch(
                "ert.storage.local_storage.NamedTemporaryFile",
                RaisingWriteNamedTemporaryFile,
            ) as f,
            pytest.raises(RuntimeError),
        ):
            storage._write_transaction(path, b"deadbeaf")

        assert f.entered

        assert not path.exists()


def test_write_transaction_overwrites(tmp_path):
    with open_storage(tmp_path, "w") as storage:
        path = tmp_path / "file.txt"
        path.write_text("abc")
        storage._write_transaction(path, b"deadbeaf")
        assert path.read_bytes() == b"deadbeaf"


@pytest.mark.parametrize(
    ("perturb_observations", "perturb_responses"),
    [
        pytest.param(
            False,
            True,
            id="Perturbed responses",
        ),
        pytest.param(
            True,
            False,
            id="Perturbed observations",
        ),
        pytest.param(
            True,
            False,
            id="Perturbed observations & responses",
        ),
    ],
)
def test_asof_joining_summary(tmp_path, perturb_observations, perturb_responses):
    with open_storage(tmp_path, mode="w") as storage:
        response_keys = ["FOPR", "FOPT_OP1", "FOPR:OP3", "FLAP", "F*"]
        obs_keys = [f"o_{k}" for k in response_keys]
        times = [datetime(2000, 1, 1, 1, 0)] * len(response_keys)  # ruff: ignore[call-datetime-without-tzinfo]
        summary_observations = [
            {
                "type": "summary_observation",
                "name": obs_keys[i],
                "key": response_keys[i],
                "date": times[i].isoformat(),
                "value": 1.0,
                "error": 0.1,
            }
            for i in range(len(response_keys))
        ]

        experiment = storage.create_experiment(
            experiment_config={
                "response_configuration": [
                    SummaryConfig(keys=["*"], input_files=["not_relevant"]).model_dump(
                        mode="json"
                    )
                ],
                "observations": summary_observations,
            }
        )

        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )

        summary_df = pl.DataFrame(
            {
                "response_key": response_keys,
                "time": pl.Series(times, dtype=pl.Datetime("ms")),
                "values": pl.Series([0.0, 1.0, 2.0, 3.0, 4.0], dtype=pl.Float32),
            }
        )

        ensemble.save_response("summary", summary_df, 0)
        iens_active_index = np.array([0])

        obs_and_responses_exact = ensemble.get_observations_and_responses(
            obs_keys, iens_active_index
        )

        rng = np.random.default_rng(12345678)

        if perturb_responses:
            perturbed_summary = summary_df.with_columns(
                pl.when(pl.arange(0, summary_df.height) % 2 != 0)
                .then(pl.col("time") + pl.duration(milliseconds=rng.random() * 500))
                .otherwise(
                    pl.col("time") - pl.duration(milliseconds=rng.random() * 500)
                )
                .alias("time")
            )
            perturbed_summary = perturbed_summary.sort(by="time")
            ensemble.save_response("summary", perturbed_summary, 0)

        if perturb_observations:
            summary_obs_df = experiment.observations["summary"]
            perturbed_observations = summary_obs_df.with_columns(
                pl.when(pl.arange(0, summary_obs_df.height) % 2 != 0)
                .then(pl.col("time") + pl.duration(milliseconds=rng.random() * 500))
                .otherwise(
                    pl.col("time") - pl.duration(milliseconds=rng.random() * 500)
                )
                .alias("time")
            )
            perturbed_observations = perturbed_observations.sort(by="time")
            experiment.observations["summary"] = perturbed_observations

        obs_and_responses_perturbed = ensemble.get_observations_and_responses(
            obs_keys, iens_active_index
        )

        assert obs_and_responses_exact["0"].null_count() == 0
        assert obs_and_responses_perturbed["0"].null_count() == 0

        assert (
            obs_and_responses_exact.sort("response_key")
            .drop("index")
            .equals(obs_and_responses_perturbed.sort("response_key").drop("index"))
        )


def test_saving_everest_metadata_to_ensemble(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()

        ensemble = storage.create_ensemble(
            experiment, ensemble_size=10, iteration=0, name="prior"
        )

        assert ensemble.everest_realization_info is None

        realization_info_dict = {
            ert_realization: {"model_realization": 0, "perturbation": -1}
            for ert_realization in range(10)
        }

        ensemble.save_everest_realization_info(realization_info_dict)
        assert ensemble.everest_realization_info == realization_info_dict


def test_that_everest_batch_success_defaults_to_false_and_is_persisted(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="batch_0"
        )

        assert ensemble.everest_batch_success is False
        ensemble.save_everest_batch_success(True)

    with open_storage(tmp_path, mode="r") as storage:
        ensemble = next(storage.ensembles)
        assert ensemble.everest_batch_success is True


def test_that_missing_everest_batch_success_defaults_to_false(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="batch_0"
        )
        index_path = ensemble.mount_point / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index.pop("everest_batch_success")
        index_path.write_text(json.dumps(index), encoding="utf-8")

    with open_storage(tmp_path, mode="r") as storage:
        ensemble = next(storage.ensembles)
        assert ensemble.everest_batch_success is False


def test_that_saving_partial_everest_realization_info_raises_error(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()

        ensemble = storage.create_ensemble(
            experiment, ensemble_size=10, iteration=0, name="prior"
        )

        with pytest.raises(
            ValueError,
            match=r"EVEREST realization info must describe all realizations.*[0, 2].*",
        ):
            ensemble.save_everest_realization_info({0: {}, 2: {}})


@pytest.mark.parametrize(
    "bad_realization_info",
    [
        {
            ert_realization: {"model_realization": None, "perturbation": -1}
            for ert_realization in range(10)
        },
        {
            ert_realization: {"model_realization": 0, "perturbation": None}
            for ert_realization in range(10)
        },
        {
            ert_realization: {"model_realization": 0, "perturbation": -2}
            for ert_realization in range(10)
        },
    ],
)
def test_that_saving_invalid_everest_realization_info_raises_error(
    tmp_path, bad_realization_info
):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()

        ensemble = storage.create_ensemble(
            experiment, ensemble_size=10, iteration=0, name="prior"
        )

        with pytest.raises(ValueError, match="Bad everest realization info"):
            ensemble.save_everest_realization_info(bad_realization_info)


def _summary_experiment_config():
    return {
        "response_configuration": [
            SummaryConfig(keys=["*"], input_files=["not_relevant"]).model_dump(
                mode="json"
            )
        ]
    }


def _create_source_batch(path):
    with open_storage(path, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="source"
        )
        ensemble = experiment.create_ensemble(ensemble_size=2, name="batch_0")
        ensemble.save_response("summary", summary_response(), 0)
        ensemble.set_failure(1, RealizationStorageState.FAILURE_IN_CURRENT, "fail")
        ensemble.save_everest_realization_info(
            {
                0: {"model_realization": 0, "perturbation": -1},
                1: {"model_realization": 1, "perturbation": -1},
            }
        )
        ensemble.save_everest_batch_success(True)


def test_that_copy_ensemble_copies_data_with_new_ids(tmp_path):
    _create_source_batch(tmp_path / "source")
    source_index = (
        next((tmp_path / "source" / "ensembles").iterdir()) / "index.json"
    ).read_text(encoding="utf-8")

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="w") as target_storage,
    ):
        source = source_storage.get_experiment_by_name("source").get_ensemble_by_name(
            "batch_0"
        )
        experiment = target_storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="target"
        )
        copy = experiment.copy_ensemble(source)
        assert copy.id != source.id
        assert copy.experiment_id == experiment.id

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="r") as target_storage,
    ):
        source = source_storage.get_experiment_by_name("source").get_ensemble_by_name(
            "batch_0"
        )
        copy = target_storage.get_experiment_by_name("target").get_ensemble_by_name(
            "batch_0"
        )
        assert copy.load_responses("FOPR", (0,)).equals(
            source.load_responses("FOPR", (0,))
        )
        assert copy.get_ensemble_state() == source.get_ensemble_state()
        assert copy.get_failure(1) == source.get_failure(1)
        assert copy.everest_realization_info == source.everest_realization_info
        assert copy.everest_batch_success is True

    assert (
        next((tmp_path / "source" / "ensembles").iterdir()) / "index.json"
    ).read_text(encoding="utf-8") == source_index


def test_that_interrupted_copy_ensemble_leaves_no_ensemble_behind(tmp_path):
    _create_source_batch(tmp_path / "source")

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="w") as target_storage,
    ):
        source = source_storage.get_experiment_by_name("source").get_ensemble_by_name(
            "batch_0"
        )
        experiment = target_storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="target"
        )
        with (
            patch(
                "ert.storage.local_storage.NamedTemporaryFile",
                RaisingWriteNamedTemporaryFile,
            ),
            pytest.raises(RuntimeError),
        ):
            experiment.copy_ensemble(source)

    with open_storage(tmp_path / "target", mode="r") as target_storage:
        assert not list(target_storage.ensembles)
    assert not any(path.is_dir() for path in (tmp_path / "target" / "swp").iterdir())


def test_that_copy_ensemble_rejects_different_finalized_response_keys(tmp_path):
    _create_source_batch(tmp_path / "source")

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="w") as target_storage,
    ):
        source = source_storage.get_experiment_by_name("source").get_ensemble_by_name(
            "batch_0"
        )
        experiment = target_storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="target"
        )
        target_batch = experiment.create_ensemble(
            ensemble_size=1, iteration=0, name="batch_0"
        )
        target_batch.save_response("summary", summary_response(key="FOPT"), 0)

        with pytest.raises(ValueError, match="finalized response keys differ"):
            experiment.copy_ensemble(source)

        assert [ensemble.name for ensemble in experiment.ensembles] == ["batch_0"]


def test_that_copy_ensemble_rejects_different_parameter_configuration(tmp_path):
    source_parameter = GenKwConfig(
        name="PARAM",
        distribution={"name": "normal", "mean": 0, "std": 1},
    ).model_dump(mode="json")
    target_parameter = GenKwConfig(
        name="PARAM",
        distribution={"name": "normal", "mean": 1, "std": 1},
    ).model_dump(mode="json")

    with open_storage(tmp_path / "source", mode="w") as storage:
        source_experiment = storage.create_experiment(
            experiment_config={"parameter_configuration": [source_parameter]},
            name="source",
        )
        source_experiment.create_ensemble(ensemble_size=1, name="batch_0")

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="w") as target_storage,
    ):
        source = source_storage.get_experiment_by_name("source").get_ensemble_by_name(
            "batch_0"
        )
        experiment = target_storage.create_experiment(
            experiment_config={"parameter_configuration": [target_parameter]},
            name="target",
        )

        with pytest.raises(ValueError, match="parameter configurations differ"):
            experiment.copy_ensemble(source)

        assert not list(experiment.ensembles)


def test_that_storage_copy_rejects_experiment_from_another_storage(tmp_path):
    with open_storage(tmp_path / "source", mode="w") as storage:
        source_experiment = storage.create_experiment(name="source")
        source_experiment.create_ensemble(ensemble_size=1, name="batch_0")

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="w") as target_storage,
    ):
        source_experiment = source_storage.get_experiment_by_name("source")
        source = source_experiment.get_ensemble_by_name("batch_0")
        target_storage.create_experiment(name="target")

        with pytest.raises(ValueError, match="does not belong to this storage"):
            target_storage._copy_ensemble_transaction(source_experiment, source)

        assert not list(target_storage.ensembles)


def test_that_copy_ensemble_makes_read_only_source_directories_writable(tmp_path):
    _create_source_batch(tmp_path / "source")
    source_path = next((tmp_path / "source" / "ensembles").iterdir())
    source_directories = [
        path for path in [source_path, *source_path.rglob("*")] if path.is_dir()
    ]
    original_modes = {path: path.stat().st_mode for path in source_directories}
    for path in source_directories:
        path.chmod(path.stat().st_mode & ~stat.S_IWUSR)

    try:
        with (
            open_storage(tmp_path / "source", mode="r") as source_storage,
            open_storage(tmp_path / "target", mode="w") as target_storage,
        ):
            source = source_storage.get_experiment_by_name(
                "source"
            ).get_ensemble_by_name("batch_0")
            experiment = target_storage.create_experiment(
                experiment_config=_summary_experiment_config(), name="target"
            )
            copy = experiment.copy_ensemble(source)

            for directory in (copy.mount_point, *copy.mount_point.rglob("*")):
                if directory.is_dir():
                    assert directory.stat().st_mode & stat.S_IWUSR
            copy.save_response("summary", summary_response(), 1)
    finally:
        for path, mode in original_modes.items():
            path.chmod(mode)


def test_that_a_failed_copy_of_a_read_only_source_leaves_no_swap_entries(tmp_path):
    _create_source_batch(tmp_path / "source")
    source_path = next((tmp_path / "source" / "ensembles").iterdir())
    source_directories = [
        path for path in [source_path, *source_path.rglob("*")] if path.is_dir()
    ]
    original_modes = {path: path.stat().st_mode for path in source_directories}
    for path in source_directories:
        path.chmod(path.stat().st_mode & ~stat.S_IWUSR)

    copytree = shutil.copytree

    def copy_file_or_fail(src, dst, **kwargs):
        if Path(src).name != "index.json":
            raise OSError(errno.ENOSPC, "No space left on device", src)
        return shutil.copy2(src, dst, **kwargs)

    def copytree_with_full_disk(src, dst, *args, **kwargs):
        if args:
            return copytree(src, dst, *args, **kwargs)
        return copytree(src, dst, copy_function=copy_file_or_fail, **kwargs)

    try:
        with (
            open_storage(tmp_path / "source", mode="r") as source_storage,
            open_storage(tmp_path / "target", mode="w") as target_storage,
        ):
            source = source_storage.get_experiment_by_name(
                "source"
            ).get_ensemble_by_name("batch_0")
            experiment = target_storage.create_experiment(
                experiment_config=_summary_experiment_config(), name="target"
            )
            with (
                patch(
                    "ert.storage.local_ensemble.shutil.copytree",
                    side_effect=copytree_with_full_disk,
                ),
                pytest.raises(shutil.Error, match="No space left on device"),
            ):
                experiment.copy_ensemble(source)

            assert not list(target_storage.ensembles)
            assert not list(target_storage._swap_path.iterdir())
    finally:
        for path, mode in original_modes.items():
            path.chmod(mode)


def test_that_copy_ensemble_refuses_to_reuse_an_existing_staging_directory(tmp_path):
    _create_source_batch(tmp_path / "source")

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="w") as target_storage,
    ):
        source = source_storage.get_experiment_by_name("source").get_ensemble_by_name(
            "batch_0"
        )
        experiment = target_storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="target"
        )
        copy_id = uuid4()
        staging_path = target_storage._swap_path / str(copy_id)
        staging_path.mkdir()
        marker = staging_path / "marker"
        marker.write_text("existing", encoding="utf-8")
        staging_path.chmod(0o555)

        try:
            with (
                patch("ert.storage.local_storage.uuid4", return_value=copy_id),
                pytest.raises(FileExistsError),
            ):
                experiment.copy_ensemble(source)

            assert not list(target_storage.ensembles)
            assert list(target_storage._swap_path.iterdir()) == [staging_path]
            assert marker.read_text(encoding="utf-8") == "existing"
            assert stat.S_IMODE(staging_path.stat().st_mode) == 0o555
        finally:
            if staging_path.exists():
                staging_path.chmod(0o755)


def test_that_copy_ensemble_failing_after_storing_response_keys_finalizes_no_keys(
    tmp_path,
):
    _create_source_batch(tmp_path / "source")
    save_finalized_response_keys = LocalEnsemble._save_finalized_response_keys

    def save_finalized_response_keys_then_fail(ensemble, response_type, keys):
        save_finalized_response_keys(ensemble, response_type, keys)
        raise OSError("disk full")

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="w") as target_storage,
    ):
        source = source_storage.get_experiment_by_name("source").get_ensemble_by_name(
            "batch_0"
        )
        experiment = target_storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="target"
        )
        with (
            patch.object(
                LocalEnsemble,
                "_save_finalized_response_keys",
                save_finalized_response_keys_then_fail,
            ),
            pytest.raises(OSError, match="disk full"),
        ):
            experiment.copy_ensemble(source)

        assert not list(target_storage.ensembles)
        assert not experiment._has_finalized_response_keys("summary")
    assert not (tmp_path / "target" / "ensembles").exists()
    assert not any(path.is_dir() for path in (tmp_path / "target" / "swp").iterdir())


def test_that_copy_ensemble_gives_response_keys_of_source_after_copied_batches(
    tmp_path,
):
    source_summary_configs = []
    with open_storage(tmp_path / "source", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="source"
        )
        for batch, key in enumerate([None, "FOPR", "FOPT"]):
            ensemble = experiment.create_ensemble(
                ensemble_size=1, iteration=batch, name=f"batch_{batch}"
            )
            if key is not None:
                ensemble.save_response("summary", summary_response(key=key), 0)
            source_summary_configs.append(experiment.response_configuration["summary"])

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="w") as target_storage,
    ):
        source_batches = sorted(
            source_storage.get_experiment_by_name("source").ensembles,
            key=lambda ensemble: ensemble.iteration,
        )
        for num_batches, source_summary_config in enumerate(
            source_summary_configs, start=1
        ):
            experiment = target_storage.create_experiment(
                experiment_config=_summary_experiment_config()
            )
            for source in source_batches[:num_batches]:
                experiment.copy_ensemble(source)
            assert experiment.response_configuration["summary"] == source_summary_config


def test_that_copy_ensemble_refuses_ensemble_with_prior(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        prior = experiment.create_ensemble(ensemble_size=1, name="prior")
        posterior = experiment.create_ensemble(
            ensemble_size=1, name="posterior", prior_ensemble=prior
        )
        target = storage.create_experiment()

        with pytest.raises(ValueError, match="'posterior' because it has a prior"):
            target.copy_ensemble(posterior)
        assert not list(target.ensembles)


def test_that_copy_ensemble_raises_for_response_type_missing_in_target(tmp_path):
    _create_source_batch(tmp_path / "source")

    with (
        open_storage(tmp_path / "source", mode="r") as source_storage,
        open_storage(tmp_path / "target", mode="w") as target_storage,
    ):
        source = source_storage.get_experiment_by_name("source").get_ensemble_by_name(
            "batch_0"
        )
        experiment = target_storage.create_experiment(name="target")

        with pytest.raises(KeyError, match="Response type summary does not exist"):
            experiment.copy_ensemble(source)
        assert not list(experiment.ensembles)


def _experiment_with_parameter(storage):
    parameter = GenKwConfig(
        name="PARAM", distribution={"name": "normal", "mean": 0, "std": 1}
    ).model_dump(mode="json")
    return storage.create_experiment(
        experiment_config={"parameter_configuration": [parameter]},
        name="experiment",
    )


def test_that_an_ensemble_transaction_left_by_an_error_leaves_storage_unchanged(
    tmp_path,
):
    def sample_and_fail(experiment):
        with experiment.create_ensemble_transaction(
            ensemble_size=2, name="ensemble"
        ) as transaction:
            transaction.ensemble.save_parameters(
                pl.DataFrame({"realization": [0, 1], "PARAM": [0.1, 0.2]})
            )
            raise ValueError("sampling failed")

    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = _experiment_with_parameter(storage)
        with pytest.raises(ValueError, match="sampling failed"):
            sample_and_fail(experiment)

        assert not list(storage.ensembles)

    assert not any((tmp_path / "storage" / "swp").iterdir())
    with open_storage(tmp_path / "storage", mode="r") as storage:
        assert not list(storage.ensembles)


def test_that_a_failing_ensemble_transaction_commit_leaves_storage_unchanged(
    tmp_path, monkeypatch
):
    def fail_to_open(*_):
        raise OSError("could not read the ensemble index")

    def commit_and_fail_to_open(experiment):
        with experiment.create_ensemble_transaction(
            ensemble_size=2, name="ensemble"
        ) as transaction:
            monkeypatch.setattr(LocalEnsemble, "__init__", fail_to_open)
            transaction.commit()

    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = _experiment_with_parameter(storage)
        with pytest.raises(OSError, match="could not read the ensemble index"):
            commit_and_fail_to_open(experiment)
        monkeypatch.undo()

        assert not list(storage.ensembles)

    assert not any((tmp_path / "storage" / "swp").iterdir())
    assert not list((tmp_path / "storage" / LocalStorage.ENSEMBLES_PATH).glob("*"))
    with open_storage(tmp_path / "storage", mode="r") as storage:
        assert not list(storage.ensembles)


def test_that_a_discarded_ensemble_transaction_keeps_a_status_set_meanwhile(tmp_path):
    status = ExperimentStatus(
        message="Experiment started", state=ExperimentState.running
    )
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = _experiment_with_parameter(storage)
        experiment.create_ensemble(ensemble_size=2, name="committed")
        with experiment.create_ensemble_transaction(ensemble_size=2, name="discarded"):
            experiment.status = status

        assert experiment.status == status

    with open_storage(tmp_path / "storage", mode="r") as storage:
        assert storage.get_experiment_by_name("experiment").status == status


def test_that_a_discarded_ensemble_transaction_keeps_keys_finalized_meanwhile(
    tmp_path,
):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="experiment"
        )
        with (
            experiment.create_ensemble_transaction(ensemble_size=1, name="discarded"),
            experiment.create_ensemble_transaction(
                ensemble_size=1, name="committed"
            ) as transaction,
        ):
            transaction.ensemble.save_response("summary", summary_response(), 0)
            transaction.commit()

        assert experiment.response_type_to_response_keys == {"summary": ["FOPR"]}

    with open_storage(tmp_path / "storage", mode="r") as storage:
        experiment = storage.get_experiment_by_name("experiment")
        assert [ensemble.name for ensemble in experiment.ensembles] == ["committed"]
        assert experiment.response_type_to_response_keys == {"summary": ["FOPR"]}


def test_that_a_discarded_ensemble_transaction_finalizes_no_response_keys(tmp_path):
    def save_response_and_fail(experiment):
        with experiment.create_ensemble_transaction(
            ensemble_size=1, name="ensemble"
        ) as transaction:
            transaction.ensemble.save_response("summary", summary_response(), 0)
            assert not experiment._has_finalized_response_keys("summary")
            raise ValueError("loading failed")

    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="experiment"
        )
        with pytest.raises(ValueError, match="loading failed"):
            save_response_and_fail(experiment)

        assert not experiment._has_finalized_response_keys("summary")


def test_that_saving_a_response_keeps_the_declared_keys_in_the_experiment_index(
    tmp_path,
):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="experiment"
        )
        index = (experiment.mount_point / "index.json").read_text(encoding="utf-8")
        ensemble = experiment.create_ensemble(ensemble_size=1, name="ensemble")
        ensemble.save_response("summary", summary_response(), 0)

        assert experiment.response_configuration["summary"].keys == ["FOPR"]
        assert (experiment.mount_point / "index.json").read_text(
            encoding="utf-8"
        ) == index


def test_that_later_ensembles_keep_the_response_keys_finalized_by_the_first(tmp_path):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="experiment"
        )
        first = experiment.create_ensemble(ensemble_size=1, name="first")
        first.save_response("summary", summary_response(key="FOPR"), 0)
        second = experiment.create_ensemble(ensemble_size=1, name="second")
        second.save_response("summary", summary_response(key="FOPT"), 0)
        experiment.delete_ensemble(first)

        assert experiment.response_type_to_response_keys == {"summary": ["FOPR"]}


def test_that_deleting_the_last_ensemble_with_responses_unfinalizes_response_keys(
    tmp_path,
):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="experiment"
        )
        experiment.create_ensemble(ensemble_size=1, name="without_responses")
        ensemble = experiment.create_ensemble(ensemble_size=1, name="with_responses")
        ensemble.save_response("summary", summary_response(), 0)
        assert experiment._has_finalized_response_keys("summary")

        experiment.delete_ensemble(ensemble)

        assert not experiment._has_finalized_response_keys("summary")
        assert experiment.response_configuration["summary"].keys == ["*"]


def test_that_response_keys_of_the_oldest_ensemble_apply_when_ensembles_differ(
    tmp_path,
):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config=_summary_experiment_config(), name="experiment"
        )
        oldest = experiment.create_ensemble(ensemble_size=1, name="oldest")
        newest = experiment.create_ensemble(ensemble_size=1, name="newest")
        newest._save_finalized_response_keys("summary", ["FOPT"])
        oldest._save_finalized_response_keys("summary", ["FOPR"])

        assert experiment.response_configuration["summary"].keys == ["FOPR"]


def test_that_a_failure_while_staging_a_new_ensemble_leaves_no_staged_files(
    tmp_path, monkeypatch
):
    create = LocalEnsemble.create

    def create_and_fail(*args, **kwargs):
        create(*args, **kwargs)
        raise OSError("disk full")

    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = _experiment_with_parameter(storage)
        monkeypatch.setattr(LocalEnsemble, "create", create_and_fail)
        with pytest.raises(OSError, match="disk full"):
            experiment.create_ensemble_transaction(ensemble_size=2, name="ensemble")
        monkeypatch.undo()

        assert not list(storage.ensembles)

    assert not any((tmp_path / "storage" / "swp").iterdir())


def test_that_committing_an_ensemble_transaction_twice_raises(tmp_path):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = _experiment_with_parameter(storage)
        with experiment.create_ensemble_transaction(
            ensemble_size=2, name="ensemble"
        ) as transaction:
            ensemble = transaction.commit()
            with pytest.raises(RuntimeError, match="already committed"):
                transaction.commit()

        assert [e.id for e in storage.ensembles] == [ensemble.id]


def test_that_an_ensemble_transaction_is_only_visible_after_commit(tmp_path):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = _experiment_with_parameter(storage)
        with experiment.create_ensemble_transaction(
            ensemble_size=2, name="ensemble"
        ) as transaction:
            transaction.ensemble.save_parameters(
                pl.DataFrame({"realization": [0, 1], "PARAM": [0.1, 0.2]})
            )
            with open_storage(tmp_path / "storage", mode="r") as reader:
                assert not list(reader.ensembles)
            assert not list(storage.ensembles)

            ensemble = transaction.commit()

        assert [e.id for e in storage.ensembles] == [ensemble.id]

    assert not any((tmp_path / "storage" / "swp").iterdir())
    with open_storage(tmp_path / "storage", mode="r") as storage:
        ensemble = storage.get_experiment_by_name("experiment").get_ensemble_by_name(
            "ensemble"
        )
        assert ensemble.load_scalar_keys(["PARAM"], transformed=False)[
            "PARAM"
        ].to_list() == [0.1, 0.2]


def test_that_a_committed_ensemble_directory_gets_the_permissions_of_the_umask(
    tmp_path,
):
    old_umask = os.umask(0o002)
    try:
        with open_storage(tmp_path / "storage", mode="w") as storage:
            ensemble = _experiment_with_parameter(storage).create_ensemble(
                ensemble_size=1, name="ensemble"
            )
            assert stat.S_IMODE(ensemble.mount_point.stat().st_mode) == 0o775
    finally:
        os.umask(old_umask)


def test_that_delete_ensemble_removes_the_ensemble_from_storage(tmp_path):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(name="experiment")
        kept = experiment.create_ensemble(ensemble_size=1, name="kept")
        deleted = experiment.create_ensemble(ensemble_size=1, name="deleted")
        deleted_path = deleted.mount_point

        experiment.delete_ensemble(deleted)

        assert [ensemble.name for ensemble in experiment.ensembles] == ["kept"]
        assert not deleted_path.exists()
        assert not any((tmp_path / "storage" / "swp").iterdir())

    with open_storage(tmp_path / "storage", mode="r") as storage:
        experiment = storage.get_experiment_by_name("experiment")
        assert [ensemble.id for ensemble in experiment.ensembles] == [kept.id]


def test_that_delete_ensemble_logs_cleanup_failure(tmp_path, caplog):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(name="experiment")
        ensemble = experiment.create_ensemble(ensemble_size=1, name="deleted")
        staging_path = storage._swap_path / str(ensemble.id)
        original_rmtree = shutil.rmtree

        def fail_for_staging(path, *args, **kwargs):
            if Path(path) == staging_path:
                if kwargs.get("ignore_errors"):
                    return
                raise PermissionError("cannot remove staged directory")
            original_rmtree(path, *args, **kwargs)

        with (
            patch(
                "ert.storage.local_storage.shutil.rmtree",
                side_effect=fail_for_staging,
            ),
            caplog.at_level(logging.WARNING),
        ):
            experiment.delete_ensemble(ensemble)

        assert not list(experiment.ensembles)
        assert staging_path.exists()
        assert "Failed to remove storage swap entry" in caplog.text
        original_rmtree(staging_path)


def test_that_delete_ensemble_refuses_ensemble_of_another_experiment(tmp_path):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(name="experiment")
        other = storage.create_experiment(name="other")
        ensemble = other.create_ensemble(ensemble_size=1, name="ensemble")

        with pytest.raises(ValueError, match="does not belong to experiment"):
            experiment.delete_ensemble(ensemble)
        assert [e.id for e in other.ensembles] == [ensemble.id]


def test_that_delete_ensemble_refuses_an_id_from_another_storage(tmp_path):
    with open_storage(tmp_path / "source", mode="w") as source:
        experiment = source.create_experiment()
        ensemble_id = experiment.create_ensemble(ensemble_size=1, name="batch").id

    with (
        open_storage(tmp_path / "source", mode="r") as source,
        open_storage(tmp_path / "target", mode="w") as target,
    ):
        ensemble = source.get_ensemble(ensemble_id)
        with pytest.raises(KeyError, match=str(ensemble_id)):
            target.delete_ensemble(ensemble.id)
        assert ensemble.mount_point.is_dir()


def test_that_delete_ensemble_refuses_ensemble_that_is_a_prior(tmp_path):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(name="experiment")
        prior = experiment.create_ensemble(ensemble_size=1, name="prior")
        posterior = experiment.create_ensemble(
            ensemble_size=1, name="posterior", prior_ensemble=prior
        )

        with pytest.raises(ValueError, match="prior of another ensemble"):
            experiment.delete_ensemble(prior)
        assert prior.mount_point.exists()

        experiment.delete_ensemble(posterior)
        experiment.delete_ensemble(prior)
        assert not list(experiment.ensembles)


def test_set_failure_will_create_realization_directory(storage):
    # Setup
    dummy_ensemble = storage.create_experiment().create_ensemble(
        name="dummy", ensemble_size=1
    )
    assert dummy_ensemble._path.exists(), "Assumptions for test has changed"
    assert not (dummy_ensemble._path / "realization-0").exists()

    # Function test:
    dummy_ensemble.set_failure(0, RealizationStorageState.FAILURE_IN_CURRENT)

    # Then
    assert dummy_ensemble._path.glob(f"realization-0/{dummy_ensemble._error_log_name}")


def test_set_failure_will_not_recreate_ensemble_directory(storage):
    dummy_ensemble = storage.create_experiment().create_ensemble(
        name="dummy", ensemble_size=1
    )
    # Emulate a user deleting storage:
    shutil.rmtree(dummy_ensemble._path)

    # Then when a realization fails internalizing,
    dummy_ensemble.set_failure(0, RealizationStorageState.FAILURE_IN_CURRENT)

    # the ensemble path will not be created
    assert not dummy_ensemble._path.exists()


def test_that_permission_error_is_logged_in_load_ensembles(
    storage, new_ensemble, caplog
):
    ensemble = new_ensemble
    Path(ensemble._path).chmod(0o000)  # no permissions
    storage._ensembles.clear()
    try:
        with caplog.at_level(logging.ERROR), pytest.raises(PermissionError):
            storage._load_ensembles()
        assert (
            f"Permission error when loading ensemble from path: {ensemble._path}."
            in caplog.records[0].message
        )
        assert len(storage._ensembles) == 0
    finally:
        Path(ensemble._path).chmod(0o755)  # restore permissions


def test_that_permission_error_is_logged_in_load_index(storage, caplog):
    index_path = storage.path / "index.json"
    index_path.chmod(0o000)  # no permissions
    try:
        with caplog.at_level(logging.ERROR), pytest.raises(PermissionError):
            storage._load_index()
        assert (
            f"Permission error when loading index from path: {index_path}."
            in caplog.records[0].message
        )
    finally:
        index_path.chmod(0o744)  # restore permissions


def test_that_breakthrough_observations_and_responses_are_joined_in_endpoint(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        response_key = "WWCT:OP1"
        # This observed time will be 1 day and 12 hours after derived breakthrough time
        time = datetime(2000, 3, 2, 13, 0)  # ruff: ignore[call-datetime-without-tzinfo]

        breakthrough_config = BreakthroughConfig(
            keys=[f"BREAKTHROUGH:{response_key}"],
            summary_keys=[response_key],
            thresholds=[0.2],
            observed_dates=[time],
        )

        experiment = storage.create_experiment(
            experiment_config={
                "response_configuration": [
                    SummaryConfig(keys=["*"], input_files=["not_relevant"]).model_dump(
                        mode="json"
                    ),
                    breakthrough_config.model_dump(mode="json"),
                ],
                "observations": [
                    BreakthroughObservation(
                        name="BRT_OP1",
                        key=response_key,
                        date=time,
                        error=10,
                        threshold=0.2,
                    ).model_dump(mode="json")
                ],
            }
        )

        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )

        response_dataframe = pl.DataFrame(
            {
                "realization": [0] * 10,
                "response_key": ["WWCT:OP1"] * 10,
                "time": [datetime(2000, month, 1, 1, 0) for month in range(1, 11)],  # ruff: ignore[call-datetime-without-tzinfo]
                "values": [n / 10 for n in range(10)],
            }
        )
        ensemble.save_response("summary", response_dataframe, 0)

        breakthrough_derived_response = (
            ensemble.experiment.derived_response_configuration.get(
                "breakthrough"
            ).derive_from_storage(0, 0, ensemble)
        )

        ensemble.save_response("breakthrough", breakthrough_derived_response, 0)

        iens_active_index = np.array([0])

        obs_and_responses = ensemble.get_observations_and_responses(
            ["BRT_OP1"], iens_active_index
        )

        assert obs_and_responses["response_key"].to_list() == ["BREAKTHROUGH:WWCT:OP1"]
        assert obs_and_responses["observation_key"].to_list() == ["BRT_OP1"]
        assert obs_and_responses["index"].to_list() == ["0.2"]
        assert obs_and_responses["0"].to_list() == [-1.5]


def summary_response(*, key="FOPR", time="2000-01-01", values=100.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "response_key": [key],
            "time": pl.Series([datetime.fromisoformat(time)], dtype=pl.Datetime("ms")),
            "values": [values],
        },
    )


@pytest.mark.parametrize(
    ("summary_kwargs"),
    [
        pytest.param(
            {"key": "Fluffy"},
            id="on response key",
        ),
        pytest.param(
            {"time": "2024-01-01"},
            id="on match key",
        ),
    ],
)
def test_that_get_observations_and_responses_adds_qc_error_on_summary_mismatch(
    tmp_path, summary_kwargs
):
    with open_storage(tmp_path, mode="w") as storage:
        obs_date = datetime(2000, 1, 1)  # ruff: ignore[call-datetime-without-tzinfo]

        summary_config = SummaryConfig(input_files=["not_relevant"], keys=["*"])

        summary_observation = create_summary_observation(
            name="Summary_OBS",
            key="FOPR",
            date=obs_date.isoformat(),
        )

        experiment = storage.create_experiment(
            experiment_config={
                "response_configuration": [summary_config.model_dump(mode="json")],
                "observations": [
                    summary_observation.model_dump(mode="json"),
                ],
            }
        )

        ensemble = storage.create_ensemble(
            experiment, ensemble_size=2, iteration=0, name="prior"
        )

        ensemble.save_response("summary", summary_response(**summary_kwargs), 0)
        ensemble.save_response("summary", summary_response(**summary_kwargs), 1)

        iens_active_index = np.array([0, 1])
        active_observations = [
            "Summary_OBS",
        ]

        obs_and_responses = ensemble.get_observations_and_responses(
            active_observations, iens_active_index
        )

        assert obs_and_responses["observation_key"].to_list() == active_observations

        msg = (
            "no response matched observation data: "
            "response_key=FOPR, time=2000-01-01 00:00:00.000"
        )
        np.testing.assert_equal(obs_and_responses["0"].to_list(), [None])
        np.testing.assert_equal(obs_and_responses["1"].to_list(), [None])
        assert obs_and_responses["qc_error_0"].to_list() == [msg]
        assert obs_and_responses["qc_error_1"].to_list() == [msg]


def test_that_get_observations_and_responses_bounds_seismic_observations(
    tmp_path, mocked_files
):
    with open_storage(tmp_path, mode="w") as storage:
        seismic_config = SeismicConfig()

        mocked_files["polygon.pol"] = dedent(
            """
            0.000000 0.000000 0.000000
            0.000000 1.000000 0.000000
            1.000000 1.000000 0.000000
            1.000000 0.000000 0.000000
            999.000000 999.000000 999.000000
            """
        )
        boundary = PolygonShapeConfig.from_file("polygon.pol")
        shape_registry = ShapeRegistry()
        boundary_id = shape_registry.register(boundary)

        seismic_observation1 = create_seismic_observation(
            name="seismic_observation_inside",
            filepath=Path("obs.csv"),
            east=0.5,
            north=0.5,
            boundary_id=boundary_id,
        )

        seismic_observation2 = create_seismic_observation(
            name="seismic_observation_outside",
            filepath=Path("obs.csv"),
            east=1.5,
            north=1.5,
            boundary_id=boundary_id,
        )

        experiment = storage.create_experiment(
            experiment_config={
                "response_configuration": [seismic_config.model_dump(mode="json")],
                "observations": [
                    seismic_observation1.model_dump(mode="json"),
                    seismic_observation2.model_dump(mode="json"),
                ],
                "shape_registry": shape_registry.model_dump(mode="json"),
            }
        )

        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )

        response_dataframe = pl.DataFrame(
            {
                "response_key": ["obs", "obs"],
                "east": [np.float32(0.5), np.float32(1.5)],
                "north": [np.float32(0.5), np.float32(1.5)],
                "values": [np.float32(1), np.float32(2)],
            }
        )
        seismic_config._assert_schema(
            response_dataframe, seismic_config.response_schema()
        )
        ensemble.save_response("seismic", response_dataframe, 0)

        iens_active_index = np.array([0])
        active_observations = [
            "seismic_observation_inside",
            "seismic_observation_outside",
        ]

        obs_and_responses = ensemble.get_observations_and_responses(
            active_observations, iens_active_index
        )

        assert obs_and_responses["observation_key"].to_list() == [
            "seismic_observation_inside",
        ]


def test_that_get_observations_and_responses_compares_seismic_with_tolerance(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        seismic_config = SeismicConfig()

        seismic_observation1 = create_seismic_observation(
            name="1_observation_no_matching_response",
            east=0.5,
            north=0.5,
        )

        seismic_observation2 = create_seismic_observation(
            name="2_observation_with_different_response_key",
            filepath=Path("wrong_response_key_obs.csv"),
            east=0.6,
            north=0.6,
            value=100.0,
        )

        seismic_observation3 = create_seismic_observation(
            name="3_observation_one_matching_response",
            east=1.5,
            north=1.5,
        )

        # Note that two matching responses / two observations sharing a matching
        # response should be impossible if all validations are completed. Values for
        # each response key are assured to be outside of the 2 * tolerance distance from
        # each other, both for responses and observations. Thus within 1 * tolerance
        # radius there should be a maximum of one match between observation and
        # response. Below unexpected setups are present to assure function returns a
        # reasonable result regardless of performed validations.
        seismic_observation4 = create_seismic_observation(
            name="4_observation_two_matching_responses",
            east=2.5,
            north=2.5,
        )

        seismic_observation5 = create_seismic_observation(
            name="5_observation_share_matching_response1",
            east=3.45,
            north=3.45,
        )

        seismic_observation6 = create_seismic_observation(
            name="6_observation_share_matching_response2",
            east=3.55,
            north=3.55,
        )

        observations = [
            seismic_observation1,
            seismic_observation2,
            seismic_observation3,
            seismic_observation4,
            seismic_observation5,
            seismic_observation6,
        ]

        experiment = storage.create_experiment(
            experiment_config={
                "response_configuration": [seismic_config.model_dump(mode="json")],
                "observations": [obs.model_dump(mode="json") for obs in observations],
            }
        )

        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )

        wrong_response_key_response = create_seismic_response(
            response_key="wrong_response_key_response", east=0.5, north=0.5, values=10.0
        )
        response_setup_data = [0.58, 1.57, 2.45, 2.55, 3.5]
        seismic_response = pl.concat(
            [
                create_seismic_response(east=val, north=val, values=val)
                for val in response_setup_data
            ]
        )
        ensemble.save_response(
            "seismic", pl.concat([wrong_response_key_response, seismic_response]), 0
        )

        iens_active_index = np.array([0])
        active_observations = [obs.name for obs in observations]

        obs_and_responses = ensemble.get_observations_and_responses(
            active_observations, iens_active_index
        )

        expected_easts = [0.5, 0.6, 1.5, 2.5, 3.45, 3.55]
        expected_values = [None, None, 1.57, 2.5, 3.5, 3.5]

        assert obs_and_responses["observation_key"].to_list() == active_observations
        assert pytest.approx(obs_and_responses["east"].to_list()) == expected_easts
        assert pytest.approx(obs_and_responses["0"].to_list()) == expected_values
