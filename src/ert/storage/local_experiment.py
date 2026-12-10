from __future__ import annotations

import contextlib
import io
import json
import logging
import shutil
from collections.abc import Generator, Iterable
from datetime import UTC, datetime
from enum import StrEnum, auto
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast
from uuid import UUID, uuid4

import numpy as np
import numpy.typing as npt
import polars as pl
import scipy as sp
from pydantic import BaseModel, Field, TypeAdapter
from typing_extensions import TypedDict

from ert.config import (
    DerivedResponseConfig,
    EverestConstraintsConfig,
    EverestControl,
    EverestObjectivesConfig,
    GenKwConfig,
    KnownResponseTypes,
    ParameterConfig,
    ResponseConfig,
    ShapeRegistry,
    SimulationResponseConfig,
    SurfaceConfig,
)
from ert.config import Field as FieldConfig
from ert.config._create_observation_dataframes import create_observation_dataframes
from ert.config._observations import Observation
from ert.config.parsing.hook_runtime import HookRuntime

from .blob_data import BlobStorageData, BlobType, RhoStorageData
from .ensemble_transaction import EnsembleTransaction
from .mode import BaseMode, Mode, require_write

BLOB_DATA_DIR = "blobs"

if TYPE_CHECKING:
    from ert.analysis.event import AnalysisRhoMatrixEvent

    from .local_ensemble import LocalEnsemble
    from .local_storage import LocalStorage

logger = logging.getLogger(__name__)


def _rho_matrix_columns(
    stored_ids: list[str], observation_ids: list[str] | None
) -> list[int] | None:
    """Columns of a cached rho matrix to use, or None if the cache cannot serve.

    A cached rho matrix has one column per observation, labelled by observation id
    (response key and index), which is the identity of an observation. The columns
    represent `observation_ids`, in the order provided by ert storage.

    None means the cache cannot serve and the rho matrix has to be recomputed.
    This might happen when an id is not present or when its ids are not
    unique.
    """
    if observation_ids is None or observation_ids == stored_ids:
        return list(range(len(stored_ids)))
    if len(set(stored_ids)) != len(stored_ids):
        return None
    column_of = {obs_id: column for column, obs_id in enumerate(stored_ids)}
    if not set(observation_ids).issubset(column_of):
        return None
    return [column_of[obs_id] for obs_id in observation_ids]


class ExperimentState(StrEnum):
    pending = auto()
    running = auto()
    completed = auto()
    stopped = auto()
    failed = auto()
    never_run = auto()


class ExperimentType(StrEnum):
    UNDEFINED = "Undefined"
    SINGLE_TEST_RUN = "Single Test Run"
    ENSEMBLE_EXPERIMENT = "Ensemble Experiment"
    EVALUATE_ENSEMBLE = "Evaluate Ensemble"
    ES_MDA = "Multiple Data Assimilation"
    ENSEMBLE_SMOOTHER = "Ensemble Smoother"
    ENSEMBLE_INFORMATION_FILTER = "Ensemble Information Filter"
    MANUAL_UPDATE = "Manual Update"
    MANUALLY_SAMPLED = "Manual"
    EVEREST = "Everest"


class ExperimentConfig(TypedDict, total=False):
    """Experiment configuration stored in local storage.

    Different experiment types persist different subsets of keys.
    """

    experiment_type: ExperimentType

    # Common fields
    minimum_required_realizations: int
    random_seed: int
    storage_path: str
    user_config_file: str
    runpath_file: str
    log_path: str
    start_iteration: int
    active_realizations: list[bool]
    hooked_workflows: dict[HookRuntime, list[dict[str, Any]]]
    substitutions: dict[str, str]
    queue_config: dict[str, Any]
    env_vars: dict[str, Any]
    env_pr_fm_step: dict[str, Any]
    runpath_config: dict[str, Any]
    forward_model_steps: list[dict[str, Any]]

    # Initial-ensemble fields
    ert_templates: list[tuple[str, str]]
    observations: list[dict[str, Any]]
    design_matrix: dict[str, Any] | None
    parameter_configuration: list[dict[str, Any]]
    response_configuration: list[dict[str, Any]]
    target_ensemble: str
    shape_registry: dict[str, Any]

    # Update-related fields
    analysis_settings: dict[str, Any]
    update_settings: dict[str, Any]

    # Evaluate/manual update fields
    ensemble_id: str

    # ESMDA
    prior_ensemble_id: str | None

    # Everest
    optimization_output_dir: str
    simulation_dir: str
    input_constraints: list[dict[str, Any]]
    optimization: dict[str, Any]
    model: dict[str, Any]
    keep_run_path: bool
    experiment_name: str


class ExperimentStatus(BaseModel, extra="forbid"):
    message: str = Field(default="")
    state: ExperimentState = Field(default=ExperimentState.pending)


class _Index(BaseModel, extra="forbid"):
    id: UUID
    name: str
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    status: ExperimentStatus | None = Field(default=None)


_responses_adapter = TypeAdapter(
    Annotated[
        KnownResponseTypes,
        Field(discriminator="type"),
    ]
)

_parameters_adapter = TypeAdapter(
    Annotated[
        (GenKwConfig | SurfaceConfig | FieldConfig | EverestControl),
        Field(discriminator="type"),
    ]
)


def _creation_order(ensemble: LocalEnsemble) -> tuple[datetime, UUID]:
    started_at = ensemble._index.started_at
    if started_at.tzinfo is None:
        started_at = started_at.astimezone()
    return started_at, ensemble.id


class LocalExperiment(BaseMode):
    """
    Represents an experiment within the local storage system of ERT.

    Manages the experiment's parameters, responses, observations, and simulation
    arguments. Provides methods to create and access associated ensembles.
    """

    _templates_file = Path("templates.json")
    _index_file = Path("index.json")

    def __init__(
        self,
        storage: LocalStorage,
        path: Path,
        mode: Mode,
    ) -> None:
        """
        Initialize a LocalExperiment instance.

        Parameters
        ----------
        storage : LocalStorage
            The local storage instance where the experiment is stored.
        path : Path
            The file system path to the experiment data.
        mode : Mode
            The access mode for the experiment (read/write).
        """

        super().__init__(mode)
        self._storage = storage
        self._path = path
        self._index = _Index.model_validate_json(
            (path / self._index_file).read_text(encoding="utf-8")
        )

    @classmethod
    def create(
        cls,
        storage: LocalStorage,
        uuid: UUID,
        path: Path,
        experiment_config: ExperimentConfig,
        name: str | None = None,
    ) -> LocalExperiment:
        if name is None:
            name = datetime.now(tz=UTC).date().isoformat()
        storage._write_transaction(
            path / cls._index_file,
            _Index(id=uuid, name=name, experiment=experiment_config)
            .model_dump_json(indent=2, exclude_none=True)
            .encode("utf-8"),
        )

        templates = experiment_config.get("ert_templates")
        if templates is not None:
            templates_path = path / "templates"
            templates_path.mkdir(parents=True, exist_ok=True)
            templates_abs: list[tuple[str, str]] = []
            for idx, (src, dst) in enumerate(templates):
                incoming_template = Path(src)
                template_file_path = (
                    templates_path
                    / f"{incoming_template.stem}_{idx}{incoming_template.suffix}"
                )
                shutil.copyfile(incoming_template, template_file_path)
                templates_abs.append((str(template_file_path.relative_to(path)), dst))
            storage._write_transaction(
                path / cls._templates_file,
                json.dumps(templates_abs).encode("utf-8"),
            )

        observation_declarations = experiment_config.get("observations")
        if observation_declarations:
            output_path = path / "observations"
            output_path.mkdir(parents=True, exist_ok=True)

            obs_adapter = TypeAdapter(Observation)
            obs_objs: list[Observation] = [
                obs_adapter.validate_python(od) for od in observation_declarations
            ]

            shape_registry_data = experiment_config.get("shape_registry")
            shape_registry = (
                ShapeRegistry.model_validate(shape_registry_data)
                if shape_registry_data
                else ShapeRegistry()
            )
            datasets = create_observation_dataframes(obs_objs, shape_registry)
            for response_type, df in datasets.items():
                storage._to_parquet_transaction(output_path / response_type, df)

        return cls(storage, path, Mode.WRITE)

    @require_write
    def create_ensemble(
        self,
        *,
        ensemble_size: int,
        name: str,
        iteration: int = 0,
        prior_ensemble: LocalEnsemble | None = None,
    ) -> LocalEnsemble:
        """
        Create a new ensemble associated with this experiment.
        Requires ERT to be in write mode.

        Parameters
        ----------
        ensemble_size : int
            The number of realizations in the ensemble.
        name : str
            The name of the ensemble.
        iteration : int
            The iteration index for the ensemble.
        prior_ensemble : LocalEnsemble, optional
            An optional ensemble to use as a prior.

        Returns
        -------
        local_ensemble : LocalEnsemble
            The newly created ensemble instance.
        """

        with self.create_ensemble_transaction(
            ensemble_size=ensemble_size,
            name=name,
            iteration=iteration,
            prior_ensemble=prior_ensemble,
        ) as transaction:
            return transaction.commit()

    @require_write
    def create_ensemble_transaction(
        self,
        *,
        ensemble_size: int,
        name: str,
        iteration: int = 0,
        prior_ensemble: LocalEnsemble | None = None,
    ) -> EnsembleTransaction:
        """
        Create a new ensemble associated with this experiment that only becomes
        part of the storage when the returned transaction is committed.
        Requires ERT to be in write mode.

        Use the transaction as a context manager. Leaving the context without
        committing, e.g. because filling the ensemble raised an error, leaves
        the storage unchanged.

        Example
        -------
        .. code-block:: python

            with experiment.create_ensemble_transaction(
                ensemble_size=10, name="prior"
            ) as transaction:
                sample_prior(transaction.ensemble, ...)
                ensemble = transaction.commit()

        Parameters
        ----------
        ensemble_size : int
            The number of realizations in the ensemble.
        name : str
            The name of the ensemble.
        iteration : int
            The iteration index for the ensemble.
        prior_ensemble : LocalEnsemble, optional
            An optional ensemble to use as a prior.

        Returns
        -------
        transaction : EnsembleTransaction
            The transaction holding the staged ensemble.
        """

        ensemble_id = uuid4()
        staging_path = self._storage._swap_path / str(ensemble_id)
        staging_path.mkdir(parents=True)
        try:
            ensemble = self._storage._write_new_ensemble(
                staging_path,
                ensemble_id,
                experiment_id=self.id,
                ensemble_size=ensemble_size,
                iteration=iteration,
                name=name,
                prior_ensemble=prior_ensemble,
            )
        except BaseException:
            self._storage._remove_swap_entry(staging_path)
            raise
        return EnsembleTransaction(self._storage, self, ensemble)

    @require_write
    def copy_ensemble(self, source: LocalEnsemble) -> LocalEnsemble:
        """
        Copy an ensemble, possibly from another storage, into this experiment.
        Requires ERT to be in write mode.

        All files of the source ensemble are copied verbatim. The copy gets a
        new id and belongs to this experiment. Parameter configurations must
        match. Finalized response keys must match for response types stored in
        the source ensemble; otherwise the copy is refused. If copying raises
        an error, the copy is removed and the experiment is left unchanged.

        Parameters
        ----------
        source : LocalEnsemble
            The ensemble to copy.

        Returns
        -------
        local_ensemble : LocalEnsemble
            The copied ensemble.

        Raises
        ------
        KeyError
            If a response type of the source experiment does not exist in this
            experiment.
        ValueError
            If the source ensemble has a prior ensemble, or its parameter
            configuration or finalized response keys differ from this
            experiment.
        """

        if source.parent is not None:
            raise ValueError(
                f"Cannot copy ensemble '{source.name}' because it has a prior ensemble"
            )

        source_experiment = source.experiment
        if self.parameter_configuration != source_experiment.parameter_configuration:
            raise ValueError(
                "Cannot copy ensemble because parameter configurations differ"
            )

        finalized_keys: dict[str, list[str]] = {}
        for (
            response_type,
            source_config,
        ) in source_experiment.response_configuration.items():
            if not source._has_response_data(response_type):
                continue

            target_is_finalized = self._has_finalized_response_keys(response_type)
            target_config = self.response_configuration[response_type]
            if target_is_finalized and (
                not source_config.are_keys_finalized()
                or target_config.keys != source_config.keys
            ):
                raise ValueError(
                    "Cannot copy ensemble because finalized response keys "
                    f"differ for response type '{response_type}'"
                )
            if (
                source_config.are_keys_finalized()
                and not self._declares_finalized_response_keys(response_type)
            ):
                finalized_keys[response_type] = source_config.keys

        with self._storage._copy_ensemble_transaction(self, source) as transaction:
            for response_type, keys in finalized_keys.items():
                transaction.ensemble._save_finalized_response_keys(response_type, keys)
            return transaction.commit()

    @require_write
    def delete_ensemble(self, ensemble: LocalEnsemble) -> None:
        """
        Delete an ensemble of this experiment, including all of its data.
        Requires ERT to be in write mode.

        Parameters
        ----------
        ensemble : LocalEnsemble
            The ensemble to delete.

        Raises
        ------
        ValueError
            If the ensemble does not belong to this experiment, or is the prior
            of another ensemble.
        """

        if ensemble.experiment_id != self.id:
            raise ValueError(
                f"Cannot delete ensemble '{ensemble.name}' because it does not "
                f"belong to experiment '{self.name}'"
            )
        self._storage.delete_ensemble(ensemble.id)

    @property
    def ensembles(self) -> Generator[LocalEnsemble]:
        yield from (
            ens for ens in self._storage.ensembles if ens.experiment_id == self.id
        )

    def get_ensemble_by_name(self, name: str) -> LocalEnsemble:
        """
        Retrieves an ensemble by name.

        Parameters
        ----------
        name : str
            The name of the ensemble to retrieve.
        Returns
        -------
        local_ensemble : LocalEnsemble
            The ensemble associated with the given name.
        """

        for ens in self.ensembles:
            if ens.name == name:
                return ens
        raise KeyError(f"Ensemble with name '{name}' not found")

    @property
    def relative_weights(self) -> str:
        assert self.experiment_config is not None
        return self.experiment_config.get("analysis_settings", {}).get("weights", "")

    @property
    def name(self) -> str:
        return self._index.name

    @property
    def id(self) -> UUID:
        return self._index.id

    @property
    def experiment_type(self) -> ExperimentType:
        assert self.experiment_config is not None
        return self.experiment_config.get("experiment_type", ExperimentType.UNDEFINED)

    @property
    def status(self) -> ExperimentStatus | None:
        return self._index.status

    @status.setter
    @require_write
    def status(self, status: ExperimentStatus) -> None:
        if status != self._index.status:
            self._index.status = status
            self._storage._write_transaction(
                self.mount_point / self._index_file,
                self._index.model_dump_json(indent=2).encode("utf-8"),
            )

    @property
    def mount_point(self) -> Path:
        return self._path

    @property
    def shape_registry(self) -> ShapeRegistry:
        shape_registry_data = self.experiment_config.get("shape_registry")
        return (
            ShapeRegistry.model_validate(shape_registry_data)
            if shape_registry_data
            else ShapeRegistry()
        )

    @property
    def parameter_info(self) -> dict[str, Any]:
        parameters_list = self.experiment_config.get("parameter_configuration", [])
        return {parameter["name"]: parameter for parameter in parameters_list}

    @property
    def templates_configuration(self) -> list[tuple[str, str]]:
        templates: list[tuple[str, str]] = []
        with contextlib.suppress(FileNotFoundError, json.JSONDecodeError):
            templates = json.loads(
                (self.mount_point / self._templates_file).read_text(encoding="utf-8")
            )
        templates_with_content: list[tuple[str, str]] = []
        for source_file, target_file in templates:
            try:
                file_content = (self.mount_point / source_file).read_text("utf-8")
                templates_with_content.append((file_content, target_file))
            except UnicodeDecodeError as e:
                raise ValueError(
                    f"Unsupported non UTF-8 character found in file: {source_file}"
                ) from e
        return templates_with_content

    @property
    def response_info(self) -> dict[str, Any]:
        responses_list = self.experiment_config.get("response_configuration", [])
        return {response["type"]: response for response in responses_list}

    @cached_property
    def parameter_configuration(self) -> dict[str, ParameterConfig]:
        return {
            name: _parameters_adapter.validate_python(cfg)
            for name, cfg in self.parameter_info.items()
        }

    @cached_property
    def parameter_keys(self) -> list[str]:
        keys = []
        for config in self.parameter_configuration.values():
            keys += config.parameter_keys

        return keys

    @cached_property
    def response_key_to_observation_key(self) -> dict[str, dict[str, list[str]]]:
        # response_type->response_key->[observation_keys]
        return {
            response_type: {
                d["response_key"]: d["observation_key"]
                for d in obs_df.group_by("response_key")
                .agg([pl.col("observation_key").drop_nulls().unique()])
                .to_dicts()
            }
            for response_type, obs_df in self.observations.items()
        }

    @property
    def response_configuration(
        self,
    ) -> dict[str, ResponseConfig]:
        responses: dict[str, ResponseConfig] = {}

        for data in self.response_info.values():
            response_instance = _responses_adapter.validate_python(data)
            if not response_instance.are_keys_finalized():
                keys = self._finalized_response_keys(response_instance.type)
                if keys is not None:
                    response_instance.finalize_keys(list(keys))
            responses[response_instance.type] = response_instance

        return responses

    @property
    def simulation_response_configuration(self) -> dict[str, SimulationResponseConfig]:
        return {
            k: cast(SimulationResponseConfig, v)
            for k, v in self.response_configuration.items()
            if not v.is_derived()
        }

    @property
    def derived_response_configuration(self) -> dict[str, DerivedResponseConfig]:
        return {
            k: cast(DerivedResponseConfig, v)
            for k, v in self.response_configuration.items()
            if v.is_derived()
        }

    @cached_property
    def update_parameters(self) -> list[str]:
        return [
            p.name
            for p in self.parameter_configuration.values()
            if p.update_strategy is not None
        ]

    @cached_property
    def observations(self) -> dict[str, pl.DataFrame]:
        obs_dir = self.mount_point / "observations"

        if obs_dir.exists():
            datasets: dict[str, pl.DataFrame] = {}
            for p in obs_dir.iterdir():
                if not p.is_file():
                    continue
                try:
                    df = pl.read_parquet(p)
                except Exception:
                    continue
                datasets[p.stem] = df
            return datasets

        serialized_observations = self.experiment_config.get("observations", None)
        if not serialized_observations:
            return {}

        output_path = self.mount_point / "observations"
        output_path.mkdir(parents=True, exist_ok=True)

        obs_adapter = TypeAdapter(Observation)
        obs_objs: list[Observation] = [
            obs_adapter.validate_python(od) for od in serialized_observations
        ]

        datasets = create_observation_dataframes(obs_objs, self.shape_registry)
        for response_type, df in datasets.items():
            self._storage._to_parquet_transaction(output_path / response_type, df)

        return {
            p.stem: pl.read_parquet(p)
            for p in (self.mount_point / "observations").iterdir()
            if p.is_file()
        }

    @cached_property
    def observation_keys(self) -> list[str]:
        """
        Gets all \"name\" values for all observations. I.e.,
        the summary keyword, the gen_data observation name etc.
        """
        keys: list[str] = []
        for df in self.observations.values():
            keys.extend(df["observation_key"].unique())

        return sorted(keys)

    @cached_property
    def response_key_to_response_type(self) -> dict[str, str]:
        mapping = {}
        for config in self.response_configuration.values():
            for key in config.response_keys() if config.are_keys_finalized() else []:
                mapping[key] = config.type

        return mapping

    @cached_property
    def response_type_to_response_keys(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}

        for response_key, response_type in self.response_key_to_response_type.items():
            if response_type not in result:
                result[response_type] = []

            result[response_type].append(response_key)

        for keys in result.values():
            keys.sort()

        return result

    def _has_finalized_response_keys(self, response_type: str) -> bool:
        responses_configuration = self.response_configuration
        if response_type not in responses_configuration:
            raise KeyError(
                f"Response type {response_type} does not "
                "exist in current responses.json"
            )

        return responses_configuration[response_type].are_keys_finalized()

    def _declares_finalized_response_keys(self, response_type: str) -> bool:
        response_info = self.response_info
        if response_type not in response_info:
            raise KeyError(
                f"Response type {response_type} does not "
                "exist in current responses.json"
            )
        return _responses_adapter.validate_python(
            response_info[response_type]
        ).are_keys_finalized()

    @cached_property
    def _finalized_response_keys_by_type(self) -> dict[str, list[str] | None]:
        return {}

    def _finalized_response_keys(self, response_type: str) -> list[str] | None:
        """
        The keys of a response type whose config does not declare them as
        finalized are finalized by the ensembles of the experiment. All
        ensembles normally hold the same keys, and those of the oldest
        ensemble apply if they differ.
        """
        keys_by_type = self._finalized_response_keys_by_type
        if response_type not in keys_by_type:
            keys_by_type[response_type] = next(
                (
                    keys
                    for ensemble in sorted(self.ensembles, key=_creation_order)
                    if (keys := ensemble._load_finalized_response_keys(response_type))
                    is not None
                ),
                None,
            )
        return keys_by_type[response_type]

    def _forget_finalized_response_keys(self) -> None:
        for cached in (
            "_finalized_response_keys_by_type",
            "response_key_to_response_type",
            "response_type_to_response_keys",
        ):
            self.__dict__.pop(cached, None)

    @property
    def experiment_config(self) -> ExperimentConfig:
        return self._index.experiment

    @property
    def objective_functions(self) -> EverestObjectivesConfig:
        objectives_config = self.response_configuration.get("everest_objectives")

        assert objectives_config is not None
        return cast(EverestObjectivesConfig, objectives_config)

    @property
    def output_constraints(self) -> EverestConstraintsConfig | None:
        constraints_config = self.response_configuration.get("everest_constraints")
        if constraints_config is None:
            return None

        return cast(EverestConstraintsConfig, constraints_config)

    @property
    def ensembles_with_function_results(
        self,
    ) -> list[LocalEnsemble]:
        return [
            b
            for b in sorted(self.ensembles, key=lambda ens: ens.iteration)
            if b.has_function_results
        ]

    @property
    def ensembles_with_gradient_results(
        self,
    ) -> list[LocalEnsemble]:
        return [
            b
            for b in sorted(self.ensembles, key=lambda ens: ens.iteration)
            if b.has_gradient_results
        ]

    def _load_blob_metadata(
        self,
        blob_type: BlobType | None = None,
    ) -> list[BlobStorageData]:
        """List blob metadata stored at experiment level, filtered by type."""
        return self._storage.load_blob_metadata(self._path / BLOB_DATA_DIR, blob_type)

    def load_blob(self, uri: str) -> bytes:
        """Load blob bytes by URI from the experiment-level blob directory."""
        return self._storage.load_blob(self._path / BLOB_DATA_DIR, uri)

    def load_rho_matrix(
        self, param_name: str, observation_ids: list[str] | None = None
    ) -> npt.NDArray[np.floating] | None:
        """Load a cached rho matrix for the given parameter name.

        The returned matrix is filtered only to the given observation ids. Note
        that the observations may have been deactivated in later iterations of
        es-mda, so the blob matrix might contain extra observations columns.

        ``None`` is returned, meaning there is no cached matrix to be had and the
        rho matrix has to be recomputed, when it cannot be filtered safely: when it
        is missing ids that are active now, and when its ids are not unique.
        """
        for blob in self._load_blob_metadata(BlobType.RHO_MATRIX):
            if (
                isinstance(blob.blob_info, RhoStorageData)
                and blob.blob_info.param_name == param_name
            ):
                stored_ids = list(blob.blob_info.observation_ids)
                columns = _rho_matrix_columns(stored_ids, observation_ids)
                if columns is None:
                    logger.info(
                        "Cached rho matrix for %r cannot be reused for the active "
                        "observations (%d stored, %d active%s), so rho needs to be "
                        "recomputed",
                        param_name,
                        len(stored_ids),
                        len(observation_ids) if observation_ids else 0,
                        ", stored ids are not unique"
                        if len(set(stored_ids)) != len(stored_ids)
                        else "",
                    )
                    return None
                data = self.load_blob(blob.uri)
                matrix = sp.sparse.load_npz(io.BytesIO(data)).toarray()
                if columns == list(range(matrix.shape[1])):
                    return matrix
                return matrix[:, columns]
        return None

    @require_write
    def save_blob(self, event: AnalysisRhoMatrixEvent) -> None:
        """Save the rho-matrix blob emitted during a distance-localization update."""
        self._storage.save_blob(
            name=event.param_name,
            data=event.matrix_bytes,
            blob_info=RhoStorageData(
                update_algorithm="distance",
                sparse=True,
                shape=event.shape,
                data_type=event.data_type,
                param_name=event.param_name,
                observation_ids=event.observation_ids,
            ),
            file_type="application/x-npz",
            blob_dir=self._path / BLOB_DATA_DIR,
        )

    def export_dataframes(
        self,
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        if not self.ensembles:
            return (pl.DataFrame(), pl.DataFrame(), pl.DataFrame())

        batch_dfs_to_join = {}  # type: ignore
        realization_dfs_to_join = {}  # type: ignore
        perturbation_dfs_to_join = {}  # type: ignore

        batch_ids = [b.iteration for b in self.ensembles]
        all_controls = self.parameter_keys

        def _try_append_df(
            batch_id: int,
            df: pl.DataFrame | None,
            target: dict[str, list[pl.DataFrame]],
        ) -> None:
            if df is not None:
                if batch_id not in target:  # type: ignore
                    target[batch_id] = []  # type: ignore
                target[batch_id].append(df)  # type: ignore

        def try_append_batch_dfs(batch_id: int, *dfs: pl.DataFrame | None) -> None:
            for df_ in dfs:
                _try_append_df(batch_id, df_, batch_dfs_to_join)

        def try_append_realization_dfs(
            batch_id: int, *dfs: pl.DataFrame | None
        ) -> None:
            for df_ in dfs:
                _try_append_df(batch_id, df_, realization_dfs_to_join)

        def try_append_perturbation_dfs(
            batch_id: int, *dfs: pl.DataFrame | None
        ) -> None:
            for df_ in dfs:
                _try_append_df(
                    batch_id,
                    df_.drop("simulation_id") if df_ is not None else df_,
                    perturbation_dfs_to_join,
                )

        def pivot_gradient(df: pl.DataFrame) -> pl.DataFrame:
            pivoted_ = df.pivot(on="control_name", index="batch_id", separator=" wrt ")
            return pivoted_.rename(
                {
                    col: f"grad({col})"
                    for col in pivoted_.columns
                    if col != "batch_id" and col not in all_controls
                }
            )

        for ens in self.ensembles:
            if not ens.has_data():
                continue

            try_append_perturbation_dfs(
                ens.iteration,
                ens.perturbation_objectives,
                ens.perturbation_controls,
                ens.perturbation_constraints,
            )

            try_append_realization_dfs(
                ens.iteration,
                ens.realization_objectives,
                ens.realization_controls,
                ens.realization_constraints,
            )

            if ens.batch_objective_gradient is not None:
                try_append_batch_dfs(
                    ens.iteration, pivot_gradient(ens.batch_objective_gradient)
                )

            if ens.batch_constraint_gradient is not None:
                try_append_batch_dfs(
                    ens.iteration,
                    pivot_gradient(ens.batch_constraint_gradient),
                )

            try_append_batch_dfs(
                ens.iteration,
                ens.batch_objectives,
                ens.batch_constraints,
            )

        def _join_by_batch(
            dfs: dict[int, list[pl.DataFrame]], on: list[str]
        ) -> list[pl.DataFrame]:
            """
            Creates one dataframe per batch, with one column per input/output,
            including control, objective, constraint, gradient value.
            """
            dfs_to_concat_ = []
            for batch_id in batch_ids:
                if batch_id not in dfs:
                    continue

                batch_df_ = dfs[batch_id][0]
                for bdf_ in dfs[batch_id][1:]:
                    if set(all_controls).issubset(set(bdf_.columns)) and set(
                        all_controls
                    ).issubset(set(batch_df_.columns)):
                        batch_df_ = batch_df_.join(
                            bdf_.drop(all_controls),
                            on=on,
                        )
                    else:
                        batch_df_ = batch_df_.join(
                            bdf_,
                            on=on,
                        )

                dfs_to_concat_.append(batch_df_)

            return dfs_to_concat_

        batch_dfs_to_concat = _join_by_batch(batch_dfs_to_join, on=["batch_id"])
        batch_df = pl.concat(batch_dfs_to_concat, how="diagonal")

        realization_dfs_to_concat = _join_by_batch(
            realization_dfs_to_join, on=["batch_id", "realization", "simulation_id"]
        )
        realization_df = pl.concat(realization_dfs_to_concat, how="diagonal")

        perturbation_dfs_to_concat = _join_by_batch(
            perturbation_dfs_to_join, on=["batch_id", "realization", "perturbation"]
        )
        if perturbation_dfs_to_concat:
            # Perturbations exists, proceed as normal
            perturbation_df = pl.concat(perturbation_dfs_to_concat, how="diagonal")
            pert_real_df = pl.concat([realization_df, perturbation_df], how="diagonal")
        else:
            # Discrete methods never have perturbations,
            # append an empty (i.e., null) column
            pert_real_df = realization_df.with_columns(
                pl.lit(None).alias("perturbation")
            )

        pert_real_df = pert_real_df.select(
            "batch_id",
            "realization",
            "perturbation",
            *list(
                set(pert_real_df.columns) - {"batch_id", "realization", "perturbation"}
            ),
        )

        # Avoid name collisions when joining with simulations
        batch_df_renamed = batch_df.rename(
            {
                col: f"batch_{col}"
                for col in batch_df.columns
                if col != "batch_id" and not col.startswith("grad")
            }
        )
        combined_df = pert_real_df.join(
            batch_df_renamed, on="batch_id", how="full", coalesce=True
        )

        def _sort_df(df: pl.DataFrame, index: list[str]) -> pl.DataFrame:
            sorted_cols = index + sorted(set(df.columns) - set(index))
            return df.select(sorted_cols).sort(by=index)

        return (
            _sort_df(
                combined_df,
                ["batch_id", "realization", "simulation_id", "perturbation"],
            ),
            _sort_df(
                pert_real_df,
                [
                    "batch_id",
                    "realization",
                    "perturbation",
                    "simulation_id",
                ],
            ),
            _sort_df(batch_df, ["batch_id", "total_objective_value"]),
        )

    def export_everest_opt_results_to_csv(self) -> Path:
        full_path = self._path / "experiment_results.csv"
        combined_df, _, _ = self.export_dataframes()
        combined_df.write_csv(full_path)
        return full_path

    def status_snapshot_path(self, iteration: int) -> Path:
        return self._path / "status" / f"iteration-{iteration}.json"

    @property
    def workflow_events_path(self) -> Path:
        """The events describing the workflows run for this experiment.

        One JSON-serialized workflow log event per line, used to repopulate
        the workflow view when an experiment is opened again later.
        """
        return self._path / "workflow_events.jsonl"

    @require_write
    def save_everest_config(self, config: dict[str, Any]) -> None:
        """Save the Everest configuration used for this experiment."""
        self._storage._write_transaction(
            self._path / "everest_config.json",
            json.dumps(config, indent=2).encode("utf-8"),
        )

    def load_everest_config(self) -> dict[str, Any]:
        """Load the Everest configuration saved for this experiment."""
        with (self._path / "everest_config.json").open(encoding="utf-8") as file:
            config = json.load(file)
        if not isinstance(config, dict):
            raise ValueError("The saved Everest configuration must be a JSON object")
        return config

    @require_write
    def append_workflow_events(self, lines: Iterable[str]) -> None:
        """Append already JSON-serialized workflow log events, one per line."""
        events_path = self.workflow_events_path
        events_path.parent.mkdir(parents=True, exist_ok=True)
        with events_path.open("a", encoding="utf-8") as fout:
            fout.writelines(f"{line}\n" for line in lines)

    def write_status_snapshot(self, iteration: int, data: bytes) -> None:
        snapshot_path = self.status_snapshot_path(iteration)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        self._storage._write_transaction(snapshot_path, data)
