from __future__ import annotations

import json
import logging
import os
import re
import shutil
import types
from collections.abc import Generator, MutableSequence
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import dedent
from typing import Self
from uuid import UUID, uuid4

import polars as pl
import xarray as xr
from filelock import FileLock, Timeout
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

import ert.storage
from ert.config import ErtConfig
from ert.shared import __version__

from .blob_data import BlobInfo, BlobStorageData, BlobType
from .ensemble_transaction import EnsembleTransaction
from .local_ensemble import LocalEnsemble
from .local_experiment import ExperimentConfig, LocalExperiment
from .mode import BaseMode, Mode, ModeLiteral, require_write
from .realization_storage_state import RealizationStorageState

logger = logging.getLogger(__name__)


_BLOB_URI_PATTERN = re.compile(r"^[0-9a-f]{8}\.blob$")
_LOCAL_STORAGE_VERSION = 50


def open_storage(
    path: str | os.PathLike[str], mode: ModeLiteral | Mode = "r"
) -> ert.storage.Storage:
    """
    Opens the local storage at the given path.

    Parameters
    ----------
    path : {str, path-like}
        The file system path to the storage.
    mode : {ModeLiteral, Mode}
        The access mode for the storage ("r" for read, "w" for write).
        Defaults to read.

    Returns
    -------
    storage : Storage
        The opened storage.

    Raises
    ------
    ErtStoragePermissionError
        If the storage cannot be accessed due to insufficient permissions.
    ErtStorageException
        If the storage cannot be opened for any other reason.
    """
    _ = LocalStorage.check_migration_needed(Path(path))

    try:
        return LocalStorage(Path(path), Mode(mode))
    except PermissionError as err:
        raise ert.storage.ErtStoragePermissionError(
            "Permission error when accessing storage at: "
            f"{path} with mode: '{mode}'. Error: {err}"
        ) from err
    except Exception as err:
        raise ert.storage.ErtStorageException(
            f"Failed to open storage: {path} with error: {err}"
        ) from err


class _Migrations(BaseModel, extra="forbid"):
    ert_version: str = __version__
    timestamp: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    name: str
    version_range: tuple[int, int]


class _Index(BaseModel, extra="forbid"):
    version: int = _LOCAL_STORAGE_VERSION
    migrations: MutableSequence[_Migrations] = Field(default_factory=list)


class LocalStorage(BaseMode):
    """
    A class representing the local storage for ERT experiments and ensembles.

    This class manages the file-based storage system used by ERT to store
    experiments and ensembles.
    It includes functionality to handle versioning, migrations, and concurrency
    through file locks.
    """

    LOCK_TIMEOUT = 5
    EXPERIMENTS_PATH = "experiments"
    ENSEMBLES_PATH = "ensembles"
    SWAP_PATH = "swp"

    def __init__(
        self,
        path: str | os.PathLike[str],
        mode: Mode,
        *,
        stage_for_migration: bool = False,
    ) -> None:
        """
        Initializes the LocalStorage instance.

        Parameters
        ----------
        path : {str, path-like}
            The file system path to the storage.
        mode : Mode
            The access mode for the storage (read/write).
        stage_for_migration : bool
            Whether to avoid reloading storage to allow migration

        Raises
        ------
        TimeoutError
            If the storage lock cannot be acquired in write mode.
        ValueError
            If no index.json is found but other storage components exist.
        RuntimeError
            If the storage requires migration and is not opened for that purpose.
        """

        self.path = Path(path).absolute()
        super().__init__(mode)

        if mode.can_write:
            self._acquire_lock()

        try:  # ruff: ignore[too-many-statements-in-try-clause]
            self._experiments: dict[UUID, LocalExperiment] = {}
            self._ensembles: dict[UUID, LocalEnsemble] = {}
            self._index: _Index = _Index()

            try:
                self.version = _storage_version(self.path)
            except FileNotFoundError as err:
                # A missing index is only valid for empty storage.
                errors = []
                if (self.path / self.EXPERIMENTS_PATH).exists():
                    errors.append(
                        f"experiments path: {(self.path / self.EXPERIMENTS_PATH)}"
                    )
                if (self.path / self.ENSEMBLES_PATH).exists():
                    errors.append(f"ensemble path: {self.path / self.ENSEMBLES_PATH}")
                if errors:
                    raise ValueError(f"No index.json, but found: {errors}") from err
                self.version = _LOCAL_STORAGE_VERSION

            if self.check_migration_needed(self.path) and not (
                stage_for_migration and mode.can_write
            ):
                mode_name = "write" if mode.can_write else "read-only"
                raise RuntimeError(
                    f"Cannot open storage '{self.path}' in {mode_name} mode: "
                    f"Storage version {self.version} is too old. "
                    f"Run ert to initiate migration."
                )

            if mode.can_write:
                self._cleanup_swap_path()

            if not stage_for_migration:
                self.reload()

                if mode.can_write:
                    self._save_index()
        except BaseException:
            if mode.can_write:
                self._release_lock()
            raise

    @staticmethod
    def check_migration_needed(storage_dir: Path) -> bool:
        """
        Checks whether the storage at the given path needs to be migrated.

        Parameters
        ----------
        storage_dir : Path
            The file system path to the storage.

        Returns
        -------
        migration_needed : bool
            True if the storage version is older than the current version and
            must be migrated, False otherwise.

        Raises
        ------
        ErtStoragePermissionError
            If the storage index cannot be read due to insufficient permissions.
        ErtStorageException
            If the storage version is newer than the current version, or if
            the storage index is corrupt or incompatible.
        """
        path = storage_dir.absolute()
        try:
            version = _storage_version(path)
        except FileNotFoundError:
            version = _LOCAL_STORAGE_VERSION
        except PermissionError as err:
            raise ert.storage.ErtStoragePermissionError(
                f"Cannot read storage index in '{path}': {err}"
            ) from err
        except (ValueError, TypeError, OverflowError, NotImplementedError) as err:
            raise ert.storage.ErtStorageException(
                f"Cannot open storage '{path}': "
                f"index.json is corrupt or incompatible ({err})"
            ) from err

        if version > _LOCAL_STORAGE_VERSION:
            raise ert.storage.ErtStorageException(
                f"Cannot open storage '{path}': Storage version "
                f"{version} is newer than the current version {_LOCAL_STORAGE_VERSION}"
                f", upgrade ert to continue, or run with a different ENSPATH"
            )

        return version < _LOCAL_STORAGE_VERSION

    @staticmethod
    def perform_migration(path: Path) -> None:
        """
        Migrates the storage at the given path to the current version.

        Does nothing if the storage is already up-to-date.

        Parameters
        ----------
        path : Path
            The file system path to the storage.

        Raises
        ------
        ErtStoragePermissionError
            If the storage cannot be accessed due to insufficient permissions.
        ErtStorageException
            If the storage version is newer than the current version, or if
            the storage lock cannot be acquired.
        """
        if LocalStorage.check_migration_needed(path):
            try:
                storage = LocalStorage(path, Mode("w"), stage_for_migration=True)
            except PermissionError as err:
                raise ert.storage.ErtStoragePermissionError(
                    f"Permission error when migrating storage at: {path}. Error: {err}"
                ) from err
            except OSError as err:
                raise ert.storage.ErtStorageException(
                    f"Failed to migrate storage: {path} with error: {err}"
                ) from err
            with storage:
                storage._migrate(storage.version)
                storage.reload()

    def reload(self) -> None:
        """
        Reloads the index, experiments, and ensembles from the storage.

        This method is used to refresh the state of the storage to reflect any
        changes made to the underlying file system since the storage was last
        accessed. Experiments and ensembles fetched before the reload may hold
        outdated cached values, and should be fetched again.
        """

        self._index = self._load_index()
        self._ensembles = self._load_ensembles()
        self._experiments = self._load_experiments()

    def get_experiment(self, uuid: UUID) -> LocalExperiment:
        """
        Retrieves an experiment by UUID.

        Parameters
        ----------
        uuid : UUID
            The UUID of the experiment to retrieve.

        Returns
        -------
        local_experiment : LocalExperiment
            The experiment associated with the given UUID.

        Raises
        ------
        KeyError
            If no experiment with the given UUID is found.
        """

        return self._experiments[uuid]

    def get_experiment_by_name(self, name: str) -> LocalExperiment:
        """
        Retrieves an experiment by name.

        Parameters
        ----------
        name : str
            The name of the experiment to retrieve.

        Returns
        -------
        local_experiment : LocalExperiment
            The experiment associated with the given name.

        Raises
        ------
        KeyError
            If no experiment with the given name is found.
        """
        for exp in self._experiments.values():
            if exp.name == name:
                return exp
        raise KeyError(f"Experiment with name '{name}' not found")

    def get_ensemble(self, uuid: UUID | str) -> LocalEnsemble:
        """
        Retrieves an ensemble by UUID.

        Parameters
        ----------
        uuid : {UUID, str}
            The UUID of the ensemble to retrieve.

        Returns
        -------
        local_ensemble : LocalEnsemble
            The ensemble associated with the given UUID.

        Raises
        ------
        ValueError
            If uuid is a string that is not a valid UUID.
        KeyError
            If no ensemble with the given UUID is found.
        """
        if isinstance(uuid, str):
            uuid = UUID(uuid)
        return self._ensembles[uuid]

    @property
    def experiments(self) -> Generator[LocalExperiment]:
        yield from self._experiments.values()

    @property
    def ensembles(self) -> Generator[LocalEnsemble]:
        yield from self._ensembles.values()

    def _load_index(self) -> _Index:
        try:
            return _Index.model_validate_json(
                (self.path / "index.json").read_text(encoding="utf-8")
            )
        except PermissionError as e:
            logger.error(
                "Permission error when loading index from path: "
                f"{self.path / 'index.json'}. Error: {e}",
            )
            raise e
        except FileNotFoundError:
            return _Index()

    def _load_ensembles(self) -> dict[UUID, LocalEnsemble]:
        if not (self.path / "ensembles").exists():
            return {}
        ensembles: list[LocalEnsemble] = []
        for ensemble_path in (self.path / "ensembles").iterdir():
            try:
                ensemble = LocalEnsemble(self, ensemble_path, self.mode)
                ensembles.append(ensemble)
            except PermissionError as e:
                logger.error(
                    "Permission error when loading ensemble from path: "
                    f"{ensemble_path}. Error: {e}",
                )
                raise e
            except FileNotFoundError:
                logger.exception(
                    "Failed to load an ensemble from path: %s", ensemble_path
                )
                continue
        # Make sure that the ensembles are sorted by name in reverse. Given
        # multiple ensembles with a common name, iterating over the ensemble
        # dictionary will yield the newest ensemble first.
        return {
            x.id: x for x in sorted(ensembles, key=lambda x: x.started_at, reverse=True)
        }

    def _load_experiments(self) -> dict[UUID, LocalExperiment]:
        experiment_ids = {ens.experiment_id for ens in self._ensembles.values()}
        return {
            exp_id: LocalExperiment(self, self._experiment_path(exp_id), self.mode)
            for exp_id in experiment_ids
        }

    def _ensemble_path(self, ensemble_id: UUID) -> Path:
        return self.path / self.ENSEMBLES_PATH / str(ensemble_id)

    def _experiment_path(self, experiment_id: UUID) -> Path:
        return self.path / self.EXPERIMENTS_PATH / str(experiment_id)

    @cached_property
    def _swap_path(self) -> Path:
        return self.path / self.SWAP_PATH

    def _cleanup_swap_path(self) -> None:
        try:
            for entry in self._swap_path.iterdir():
                self._remove_swap_entry(entry)
        except FileNotFoundError:
            return
        except OSError:
            logger.warning(
                "Failed to inspect storage swap directory '%s'",
                self._swap_path,
                exc_info=True,
            )

    @staticmethod
    def _remove_swap_entry(path: Path) -> None:
        try:
            if path.is_symlink() or not path.is_dir():
                path.unlink()
            else:
                shutil.rmtree(path)
        except OSError:
            logger.warning(
                "Failed to remove storage swap entry '%s'", path, exc_info=True
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception: type[BaseException] | None,
        exception_type: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        self.close()

    @require_write
    def _acquire_lock(self) -> None:
        """
        Acquires the exclusive file lock for the storage.

        Raises
        ------
        TimeoutError
            If the lock cannot be acquired within ``LOCK_TIMEOUT`` seconds,
            typically because another ERT process is using the same ENSPATH.
        """
        self._lock = FileLock(self.path / "storage.lock")
        try:
            self._lock.acquire(timeout=self.LOCK_TIMEOUT)
        except Timeout as e:
            raise TimeoutError(
                f"Not able to acquire lock for: {self.path}."
                " You may already be running ERT,"
                " or another user is using the same ENSPATH."
            ) from e

    def close(self) -> None:
        """
        Closes the storage, releasing any acquired locks and saving the index.
        This method should be called to cleanly close the storage, especially
        when it was opened in write mode. Failing to call this method may leave
        a lock file behind, which would interfere with subsequent access to
        the storage.
        """
        self._ensembles.clear()
        self._experiments.clear()

        if self.can_write:
            self._save_index()
            self._release_lock()

    def _release_lock(self) -> None:
        self._lock.release()
        (self.path / "storage.lock").unlink(missing_ok=True)

    @require_write
    def create_experiment(
        self,
        experiment_config: ExperimentConfig | None = None,
        name: str | None = None,
    ) -> LocalExperiment:
        """
        Creates a new experiment in the storage.

        Parameters
        ----------
        experiment_config : ExperimentConfig, optional
            The configuration for the experiment, holding parameters,
            responses, observations and other experiment settings. An empty
            configuration is used if none is provided.
        name : str, optional
            The name of the experiment. If None, the current date in ISO
            format (YYYY-MM-DD) is used.

        Returns
        -------
        local_experiment : LocalExperiment
            The newly created experiment.

        Raises
        ------
        FileExistsError
            If an experiment directory with the generated id already exists.
        """
        if experiment_config is None:
            experiment_config = ExperimentConfig()

        exp_id = uuid4()
        path = self._experiment_path(exp_id)
        path.mkdir(parents=True, exist_ok=False)

        exp = LocalExperiment.create(
            self,
            exp_id,
            path,
            experiment_config=experiment_config,
            name=name,
        )

        self._experiments[exp.id] = exp
        return exp

    @require_write
    def create_ensemble(
        self,
        experiment: LocalExperiment | UUID,
        *,
        ensemble_size: int,
        iteration: int = 0,
        name: str | None = None,
        prior_ensemble: LocalEnsemble | UUID | None = None,
    ) -> LocalEnsemble:
        """
        Creates a new ensemble in the storage.

        Parameters
        ----------
        experiment : {LocalExperiment, UUID}
            The experiment for which the ensemble is created.
        ensemble_size : int
            The number of realizations in the ensemble.
        iteration : int, optional
            The iteration index for the ensemble.
        name : str, optional
            The name of the ensemble.
        prior_ensemble : {LocalEnsemble, UUID}, optional
            An optional ensemble to use as a prior.

        Returns
        -------
        local_ensemble : LocalEnsemble
            The newly created ensemble.

        Raises
        ------
        ValueError
            If the ensemble size is larger than the prior ensemble.
        FileExistsError
            If an ensemble directory with the generated id already exists.
        """

        experiment_id = experiment if isinstance(experiment, UUID) else experiment.id

        uuid = uuid4()
        path = self._ensemble_path(uuid)
        path.mkdir(parents=True, exist_ok=False)

        ens = self._write_new_ensemble(
            path,
            uuid,
            experiment_id=experiment_id,
            ensemble_size=ensemble_size,
            iteration=iteration,
            name=name,
            prior_ensemble=prior_ensemble,
        )
        self._ensembles[ens.id] = ens
        return ens

    def _write_new_ensemble(
        self,
        path: Path,
        uuid: UUID,
        *,
        experiment_id: UUID,
        ensemble_size: int,
        iteration: int,
        name: str | None,
        prior_ensemble: LocalEnsemble | UUID | None,
    ) -> LocalEnsemble:
        prior_ensemble_id: UUID | None = None
        if isinstance(prior_ensemble, UUID):
            prior_ensemble_id = prior_ensemble
        elif isinstance(prior_ensemble, LocalEnsemble):
            prior_ensemble_id = prior_ensemble.id
        prior_ensemble = (
            self.get_ensemble(prior_ensemble_id) if prior_ensemble_id else None
        )
        if prior_ensemble and ensemble_size > prior_ensemble.ensemble_size:
            raise ValueError(
                f"New ensemble ({ensemble_size}) must be of equal or "
                f"smaller size than parent ensemble ({prior_ensemble.ensemble_size})"
            )
        ens = LocalEnsemble.create(
            self,
            path,
            uuid,
            ensemble_size=ensemble_size,
            experiment_id=experiment_id,
            iteration=iteration,
            name=str(name),
            prior_ensemble_id=prior_ensemble_id,
        )
        if prior_ensemble:
            for realization, state in enumerate(prior_ensemble.get_ensemble_state()):
                if {
                    RealizationStorageState.FAILURE_IN_CURRENT,
                    RealizationStorageState.FAILURE_IN_PARENT,
                    RealizationStorageState.UNDEFINED,
                }.intersection(state):
                    ens.set_failure(
                        realization,
                        RealizationStorageState.FAILURE_IN_PARENT,
                        f"Failure from prior: {state}",
                    )
        return ens

    @require_write
    def _copy_ensemble_transaction(
        self,
        experiment: LocalExperiment,
        source: LocalEnsemble,
    ) -> EnsembleTransaction:
        """
        Copies an ensemble into a registered experiment in this storage.

        All files of the source ensemble are copied verbatim. The copy gets a
        new id and belongs to the given experiment once the returned
        transaction is committed.

        Parameters
        ----------
        experiment : LocalExperiment
            The experiment that the copy belongs to.
        source : LocalEnsemble
            The ensemble to copy.

        Returns
        -------
        transaction : EnsembleTransaction
            The transaction holding the staged copy.

        Raises
        ------
        ValueError
            If the target experiment does not belong to this storage, or if the
            source ensemble has a prior ensemble.
        """

        if self._experiments.get(experiment.id) is not experiment:
            raise ValueError("Target experiment does not belong to this storage")
        if source.parent is not None:
            raise ValueError(
                f"Cannot copy ensemble '{source.name}' because it has a prior ensemble"
            )

        ensemble_id = uuid4()
        staging_path = self._swap_path / str(ensemble_id)
        staging_path.mkdir(parents=True)
        try:
            ensemble = source._copy_to(
                self, staging_path, ensemble_id, experiment_id=experiment.id
            )
        except BaseException:
            self._remove_swap_entry(staging_path)
            raise
        return EnsembleTransaction(self, experiment, ensemble)

    @require_write
    def delete_ensemble(self, ensemble_id: UUID) -> None:
        """
        Deletes an ensemble, including all of its data, from the storage.

        Parameters
        ----------
        ensemble_id : UUID
            The ID of the ensemble to delete.

        Raises
        ------
        KeyError
            If the ensemble ID is not in this storage.
        ValueError
            If the ensemble is the prior of another ensemble.
        """

        ensemble = self.get_ensemble(ensemble_id)
        if any(other.parent == ensemble_id for other in self.ensembles):
            raise ValueError(
                f"Cannot delete ensemble '{ensemble.name}' because it is the "
                "prior of another ensemble"
            )

        staging_path = self._swap_path / str(ensemble_id)
        self._swap_path.mkdir(parents=True, exist_ok=True)
        ensemble.mount_point.rename(staging_path)
        del self._ensembles[ensemble_id]
        experiment = self._experiments.get(ensemble.experiment_id)
        if experiment is not None:
            experiment._forget_finalized_response_keys()
        self._remove_swap_entry(staging_path)

    @require_write
    def _add_migration_information(
        self, from_version: int, to_version: int, name: str
    ) -> None:
        self._index.migrations.append(
            _Migrations(
                version_range=(from_version, to_version),
                name=name,
            )
        )
        self._index.version = to_version
        self._save_index()

    @require_write
    def _save_index(self) -> None:
        self._write_transaction(
            self.path / "index.json",
            self._index.model_dump_json(indent=4).encode("utf-8"),
        )

    def _legacy_storage_migration_message(
        self, backup_path: Path, ert_version_to_use: str
    ) -> str:
        return dedent(
            f"""
            Detected outdated storage, which is no longer supported
            by ERT. Its contents are copied to:

            {backup_path}

            In order to migrate this storage, do the following:

            (1) with ert version <= {ert_version_to_use}, open up
            the same ert config with: ENSPATH={backup_path}

            (2) with current ert version, open up the same storage again.
            The contents of the storage should now be up-to-date, and you may
            copy the ensembles and experiments into the original folder @
             {self.path}.

            This is not guaranteed to work. Other than setting the custom
            ENSPATH, the ERT config should ideally be the same as it was
            when the old storage was created.
        """
        )

    @require_write
    def _migrate(self, version: int) -> None:
        from .migration import (  # ruff: ignore[import-outside-top-level]
            to6,
            to7,
            to8,
            to9,
            to10,
            to11,
            to12,
            to13,
            to14,
            to15,
            to16,
            to17,
            to18,
            to19,
            to20,
            to21,
            to22,
            to23,
            to24,
            to25,
            to26,
            to27,
            to28,
            to29,
            to30,
            to31,
            to32,
            to33,
            to34,
            to35,
            to36,
            to37,
            to38,
            to39,
            to40,
            to41,
            to42,
            to43,
            to44,
            to45,
            to46,
            to47,
            to48,
            to49,
            to50,
        )

        try:  # ruff: ignore[too-many-statements-in-try-clause]
            self._index = self._load_index()
            if version == 0:
                # Make a backup of current storage,
                # and initialize a new blank storage.
                # And print a lengthy message explaining to the user how to
                # migrate the blockfs storage
                bkup_path = self.path / "_blockfs_backup"
                dirs = {file.name for file in self.path.iterdir()} - {"storage.lock"}
                bkup_path.mkdir()
                for directory in dirs:
                    shutil.move(self.path / directory, bkup_path / directory)

                self._index = self._load_index()

                logger.info("Blockfs storage backed up")
                print(self._legacy_storage_migration_message(bkup_path, "10.3.*"))
                return
            if version < 5:
                bkup_path = self.path / "_storage_backup_lt_5"
                dirs = {file.name for file in self.path.iterdir()} - {"storage.lock"}
                bkup_path.mkdir()
                for directory in dirs:
                    shutil.move(self.path / directory, bkup_path / directory)

                self._index = self._load_index()

                logger.info("Storage backed up for version less than 5")
                print(self._legacy_storage_migration_message(bkup_path, "14.6.*"))
                return
            if version < _LOCAL_STORAGE_VERSION:
                migrations = {
                    5: to6,
                    6: to7,
                    7: to8,
                    8: to9,
                    9: to10,
                    10: to11,
                    11: to12,
                    12: to13,
                    13: to14,
                    14: to15,
                    15: to16,
                    16: to17,
                    17: to18,
                    18: to19,
                    19: to20,
                    20: to21,
                    21: to22,
                    22: to23,
                    23: to24,
                    24: to25,
                    25: to26,
                    26: to27,
                    27: to28,
                    28: to29,
                    29: to30,
                    30: to31,
                    31: to32,
                    32: to33,
                    33: to34,
                    34: to35,
                    35: to36,
                    36: to37,
                    37: to38,
                    38: to39,
                    39: to40,
                    40: to41,
                    41: to42,
                    42: to43,
                    43: to44,
                    44: to45,
                    45: to46,
                    46: to47,
                    47: to48,
                    48: to49,
                    49: to50,
                }
                for from_version in range(version, _LOCAL_STORAGE_VERSION):
                    migrations[from_version].migrate(self.path)
                    self._add_migration_information(
                        from_version, from_version + 1, migrations[from_version].info
                    )
        except Exception as e:
            logger.error(
                f"Migrating storage at {self.path} failed with: {e}", stack_info=True
            )
            raise e

    def get_unique_experiment_name(self, experiment_name: str) -> str:
        """
        Get a unique experiment name

        If an experiment with the given name exists an _0 is appended
        or _n+1 where n is the largest postfix found for the given experiment name
        """
        if not experiment_name:
            return self.get_unique_experiment_name("default")

        if experiment_name not in [e.name for e in self.experiments]:
            return experiment_name

        # Only match names that follow the pattern: experiment_name_<digits>
        pattern = re.escape(experiment_name) + r"_(\d+)$"

        numeric_suffixes = []
        for e in self.experiments:
            match = re.match(pattern, e.name)
            if match:
                numeric_suffixes.append(int(match.group(1)))

        if numeric_suffixes:
            return experiment_name + "_" + str(max(numeric_suffixes) + 1)
        return experiment_name + "_0"

    @require_write
    def save_blob(
        self,
        *,
        name: str,
        data: bytes,
        blob_info: BlobInfo,
        file_type: str,
        blob_dir: Path,
        uri: str | None = None,
    ) -> BlobStorageData:
        """Create a blob record and persist its data and JSON sidecar.

        If *uri* is given, an existing blob with that uri is overwritten.
        """
        if uri is None:
            uri = self._new_blob_uri(blob_dir)
        blob_dir /= blob_info.blob_type
        instance = BlobStorageData(
            uri=uri,
            file_size=len(data),
            file_type=file_type,
            name=name,
            blob_info=blob_info,
        )
        blob_dir.mkdir(parents=True, exist_ok=True)
        self._write_transaction(blob_dir / uri, data)
        self._write_transaction(
            blob_dir / f"{uri}.json",
            instance.model_dump_json(indent=2).encode("utf-8"),
        )
        return instance

    @require_write
    def save_dataframe_to_blob(
        self,
        *,
        name: str,
        dataframe: pl.DataFrame,
        blob_info: BlobInfo,
        blob_dir: Path,
        uri: str | None = None,
    ) -> BlobStorageData:
        if uri is None:
            uri = self._new_blob_uri(blob_dir)
        blob_dir /= blob_info.blob_type
        blob_dir.mkdir(parents=True, exist_ok=True)
        blob_filename = blob_dir / uri
        self._to_parquet_transaction(blob_filename, dataframe)
        instance = BlobStorageData(
            uri=uri,
            file_size=blob_filename.stat().st_size,
            file_type="application/parquet",
            name=name,
            blob_info=blob_info,
        )
        self._write_transaction(
            blob_dir / f"{uri}.json",
            instance.model_dump_json(indent=2).encode("utf-8"),
        )
        return instance

    def load_blob_metadata(
        self,
        blob_dir: Path,
        blob_type: BlobType | None = None,
    ) -> list[BlobStorageData]:
        """Return metadata for every blob in *blob_dir*, optionally filtered by type."""
        if not blob_dir.exists():
            return []
        adapter: TypeAdapter[BlobStorageData] = TypeAdapter(BlobStorageData)
        results = []
        blob_types = [blob_type] if blob_type is not None else list(BlobType)
        for directory in (blob_dir / kind for kind in blob_types):
            for json_path in directory.glob("*.json"):
                try:
                    meta = adapter.validate_json(json_path.read_bytes())
                except ValidationError as e:
                    logger.warning(
                        "Failed to validate blob metadata for blob_type %s from %s: %s",
                        blob_type,
                        json_path,
                        e,
                    )
                    continue
                if meta.blob_info.blob_type != directory.name:
                    logger.warning(
                        "Blob metadata type %s does not match directory %s",
                        meta.blob_info.blob_type,
                        directory,
                    )
                    continue
                results.append(meta)
        return results

    @staticmethod
    def _new_blob_uri(blob_dir: Path) -> str:
        # Retry collisions so the short URI cannot overwrite
        # an existing blob or sidecar.
        while True:
            uri = f"{uuid4().hex[:8]}.blob"
            if not any(
                (directory / uri).exists() or (directory / f"{uri}.json").exists()
                for directory in [blob_dir, *(blob_dir / kind for kind in BlobType)]
            ):
                return uri

    def blob_path(self, blob_dir: Path, uri: str) -> Path:
        uri_path = Path(uri)
        if uri_path.is_absolute() or uri_path.name != uri:
            msg = f"Invalid blob URI path: {uri}"
            logger.warning(msg)
            raise ValueError(msg)
        if not _BLOB_URI_PATTERN.fullmatch(uri):
            msg = (
                f"Invalid blob URI pattern: {uri}. "
                f"Must match pattern: {_BLOB_URI_PATTERN.pattern}"
            )
            logger.warning(msg)
            raise ValueError(msg)
        resolved_dir = blob_dir.resolve()
        paths = []
        for directory in [resolved_dir, *(resolved_dir / kind for kind in BlobType)]:
            blob_path = (directory / uri).resolve()
            try:
                blob_path.relative_to(resolved_dir)
            except ValueError:
                logger.warning("Blob URI %s resolves outside of blob directory", uri)
                raise FileNotFoundError(uri) from None
            if blob_path.exists():
                paths.append(blob_path)
        if not paths:
            logger.warning("Blob file %s not found", uri)
            raise FileNotFoundError(uri)
        if len(paths) != 1:
            raise ValueError(f"Blob URI {uri} exists in multiple directories")
        return paths[0]

    def load_blob(self, blob_dir: Path, uri: str) -> bytes:
        """Return raw bytes for the blob identified by *uri* inside *blob_dir*."""
        return self.blob_path(blob_dir, uri).read_bytes()

    def _write_transaction(self, filename: str | os.PathLike[str], data: bytes) -> None:
        """
        Writes the data to the filename as a transaction.

        Guarantees to not leave half-written or empty files on disk if the write
        fails or the process is killed.
        """
        self._swap_path.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self._swap_path, delete=False) as f:
            f.write(data)
            f.flush()
            Path(f.name).chmod(0o660)
            Path(f.name).rename(filename)

    def _to_netcdf_transaction(
        self, filename: str | os.PathLike[str], dataset: xr.Dataset
    ) -> None:
        """
        Writes the dataset to the filename as a transaction.

        Guarantees to not leave half-written or empty files on disk if the write
        fails or the process is killed.
        """
        self._swap_path.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self._swap_path, delete=False) as f:
            dataset.to_netcdf(f, engine="scipy")
            Path(f.name).chmod(0o660)
            Path(f.name).rename(filename)

    def _to_parquet_transaction(
        self, filename: str | os.PathLike[str], dataframe: pl.DataFrame
    ) -> None:
        """
        Writes the dataset to the filename as a transaction.

        Guarantees to not leave half-written or empty files on disk if the write
        fails or the process is killed.
        """
        self._swap_path.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self._swap_path, delete=False) as f:
            dataframe.write_parquet(f.name)
            Path(f.name).chmod(0o660)
            Path(f.name).rename(filename)


def _storage_version(path: Path) -> int:
    """
    Determines the storage version at the given path.

    Parameters
    ----------
    path : Path
        The file system path to the storage.

    Returns
    -------
    version : int
        The storage version. Returns the current version if the path does not
        exist, and 0 if the path holds legacy block storage.

    Raises
    ------
    FileNotFoundError
        If the path exists but contains neither an index.json nor block storage.
    NotImplementedError
        If the index.json does not contain a version key.
    """
    if not path.exists():
        return _LOCAL_STORAGE_VERSION
    if not (path / "index.json").exists():
        if _is_block_storage(path):
            return 0
        raise FileNotFoundError(path / "index.json")
    try:
        return int(
            json.loads((path / "index.json").read_text(encoding="utf-8"))["version"]
        )
    except KeyError as exc:
        raise NotImplementedError("Incompatible ERT Local Storage") from exc


_migration_ert_config: ErtConfig | None = None


def local_storage_set_ert_config(ert_config: ErtConfig | None) -> None:
    """
    Set the ErtConfig for migration hints.

    This function sets a global ErtConfig instance which may be used by
    migration scripts to access configuration details during the migration
    process.

    Parameters
    ----------
    ert_config : ErtConfig | None
        The ErtConfig instance to be used for migrations.
    """

    global _migration_ert_config  # ruff: ignore[global-statement]
    _migration_ert_config = ert_config


def local_storage_get_ert_config() -> ErtConfig:
    """
    Retrieves the ErtConfig instance previously set for migrations.

    This function should be called after `local_storage_set_ert_config` has
    been used to set the ErtConfig instance.

    Returns
    -------
    ert_config : ErtConfig
        The ErtConfig instance.

    Raises
    ------
    AssertionError
        If the ErtConfig has not been set before calling this function.
    """

    assert _migration_ert_config is not None, (
        "Use 'local_storage_set_ert_config' before retrieving the config"
    )
    return _migration_ert_config


def _is_block_storage(path: Path) -> bool:
    """Looks for ert_fstab in subdirectories"""
    for subpath in path.iterdir():
        if subpath.name.startswith("_"):
            continue

        if (subpath / "ert_fstab").exists():
            return True

    return False
