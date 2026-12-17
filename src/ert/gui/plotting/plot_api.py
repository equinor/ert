from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import chain
from itertools import combinations as combi
from typing import TYPE_CHECKING, Any, NamedTuple

import httpx
import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.api.types import is_numeric_dtype
from pandas.errors import ParserError
from resfo_utilities import history_key

from ert.config import ParameterConfig
from ert.config.known_response_types import KnownResponseTypes
from ert.config.response_config import ResponseConfig
from ert.gui.utils import first_experiment_and_number_of_others, is_everest_application
from ert.services.ert_client import ErtClient
from ert.storage.local_experiment import _parameters_adapter as parameter_config_adapter
from ert.storage.local_experiment import _responses_adapter as response_config_adapter
from ert.storage.realization_storage_state import RealizationStorageState
from ert.utils import process_arg

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, eq=True)
class EnsembleObject:
    name: str
    id: str
    hidden: bool
    experiment_name: str
    started_at: str
    has_func_eval: bool = False
    has_gradient: bool = False
    size: int | None = None
    experiment_id: str = ""


class PlotApiKeyDefinition(NamedTuple):
    key: str
    observations: bool
    dimensionality: int
    metadata: dict[Any, Any]
    filter_on: dict[Any, Any] | None = None
    parameter: ParameterConfig | None = None
    response: ResponseConfig | None = None
    ensemble_ids: frozenset[str] | None = None
    experiment_names: str | None = None

    @property
    def display_name(self) -> str:
        """The key, followed by the experiments it belongs to when another
        definition in the key list has the same key.
        """
        if self.experiment_names is None:
            return self.key
        return f"{self.key} ({self.experiment_names})"

    def is_defined_for(self, ensemble_id: str) -> bool:
        return self.ensemble_ids is None or ensemble_id in self.ensemble_ids


class PlotApi:
    def __init__(self, ens_path: Path, ert_client: ErtClient | None = None) -> None:
        self.ens_path: Path = ens_path
        self._client = ert_client or ErtClient.get_client(ens_path)
        self._all_ensembles: list[EnsembleObject] | None = None

        # Caches are bound per instance so they are dropped along with the
        # PlotApi, and so that key normalization happens before the lookup.
        self._cached_gradient = process_arg(
            key="key", process=lambda s: s.split("@", maxsplit=1)[0]
        )(lru_cache(maxsize=256)(self._fetch_gradient))
        self._cached_parameter = lru_cache(maxsize=256)(self._fetch_parameter)
        self._cached_controls = lru_cache(maxsize=128)(self._fetch_controls)

    @property
    def api_version(self) -> str:
        try:
            return self._client.version()
        except Exception as exc:
            logger.exception(exc)
            raise

    def _get_ensemble_by_id(self, id_: str) -> EnsembleObject | None:
        for ensemble in self.get_all_ensembles():
            if ensemble.id == id_:
                return ensemble
        return None

    def get_all_ensembles(self) -> list[EnsembleObject]:
        if self._all_ensembles is not None:
            return self._all_ensembles

        self._all_ensembles = []
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            for experiment in self._client.experiments():
                for ensemble_id in experiment["ensemble_ids"]:
                    response_json = self._client.ensemble(ensemble_id)
                    ensemble_name: str = response_json["userdata"]["name"]
                    experiment_name: str = response_json["userdata"]["experiment_name"]
                    ensemble_started_at = response_json["userdata"]["started_at"]
                    ensemble_undefined = False
                    if realization_storage_states := response_json.get(
                        "realization_storage_states"
                    ):
                        ensemble_undefined = (
                            RealizationStorageState.PARAMETERS_LOADED
                            not in set(realization_storage_states)
                        )
                    self._all_ensembles.append(
                        EnsembleObject(
                            name=ensemble_name,
                            id=ensemble_id,
                            experiment_name=experiment_name,
                            hidden=ensemble_name.startswith(".") or ensemble_undefined,
                            started_at=ensemble_started_at,
                            has_func_eval=bool(
                                response_json["userdata"].get("has_func_eval", False)
                            ),
                            has_gradient=bool(
                                response_json["userdata"].get("has_gradient", False)
                            ),
                            size=int(response_json["size"]),
                            experiment_id=str(experiment["id"]),
                        )
                    )
        except IndexError as exc:
            logger.exception(exc)
            raise
        else:
            return self._all_ensembles

    @cached_property
    def parameters_api_key_defs(self) -> list[PlotApiKeyDefinition]:
        all_keys: dict[str, PlotApiKeyDefinition] = {}

        for experiment in self._client.experiments():
            for metadata in experiment["parameters"].values():
                param_cfg = parameter_config_adapter.validate_python(metadata)
                if group := metadata.get("group"):
                    param_key = f"{group}:{metadata['name']}"
                else:
                    param_key = metadata["name"]
                all_keys[param_key] = PlotApiKeyDefinition(
                    key=param_key,
                    observations=False,
                    dimensionality=metadata["dimensionality"],
                    metadata={"data_origin": metadata["type"]},
                    parameter=param_cfg,
                )

        return list(all_keys.values())

    @cached_property
    def responses_api_key_defs(self) -> list[PlotApiKeyDefinition]:
        """The response keys of all experiments.

        Experiments that define a key in the same way share one definition,
        which lists the ensembles of those experiments. Experiments that define
        a key differently, e.g. as different response types, get one definition
        each, named after the experiments. In Everest they are not named, as its
        key list has a section per response type that tells them apart.
        """
        key_defs: dict[tuple[Any, ...], PlotApiKeyDefinition] = {}
        experiment_names: dict[tuple[Any, ...], list[str]] = {}

        def is_finalized(key_def: PlotApiKeyDefinition) -> bool:
            return key_def.response is None or key_def.response.are_keys_finalized()

        def update_keydef(key_def: PlotApiKeyDefinition) -> None:
            definition = (
                key_def.key,
                key_def.metadata["data_origin"],
                key_def.dimensionality,
                tuple(sorted((key_def.filter_on or {}).items())),
            )
            existing = key_defs.get(definition)
            if existing is None:
                key_defs[definition] = key_def._replace(ensemble_ids=ensemble_ids)
            else:
                key_defs[definition] = existing._replace(
                    observations=existing.observations or key_def.observations,
                    response=(
                        existing.response
                        if is_finalized(existing)
                        else key_def.response
                    ),
                    ensemble_ids=(existing.ensemble_ids or frozenset()) | ensemble_ids,
                )
            experiment_names.setdefault(definition, []).append(experiment["name"])

        for experiment in self._client.experiments():
            ensemble_ids = frozenset(experiment["ensemble_ids"])
            for response_type, metadata in experiment["responses"].items():
                response_config: KnownResponseTypes = (
                    response_config_adapter.validate_python(metadata)
                )
                keys = response_config.response_keys()
                config_filter_on = response_config.filter_on
                for key in keys:
                    has_obs = (
                        response_type in experiment["observations"]
                        and key in experiment["observations"][response_type]
                    )
                    if config_filter_on is not None:
                        # Only assume one filter_on, this code is to be
                        # considered a bit "temp".
                        # In general, we could create a dropdown per
                        # filter_on on the frontend side

                        filter_for_key = config_filter_on.get(key, {})
                        for filter_key, values in filter_for_key.items():
                            for v in values:
                                filter_on = {filter_key: v}
                                subkey = f"{key}@{v}"
                                update_keydef(
                                    PlotApiKeyDefinition(
                                        key=subkey,
                                        observations=has_obs,
                                        dimensionality=2,
                                        metadata={
                                            "data_origin": response_type,
                                        },
                                        filter_on=filter_on,
                                        response=response_config,
                                    )
                                )
                    else:
                        update_keydef(
                            PlotApiKeyDefinition(
                                key=key,
                                observations=has_obs,
                                dimensionality=2,
                                metadata={"data_origin": response_type},
                                response=response_config,
                            )
                        )

            if "everest_objectives" in experiment["responses"]:
                update_keydef(
                    PlotApiKeyDefinition(
                        key="total objective value",
                        observations=False,
                        dimensionality=2,
                        metadata={"data_origin": "everest_batch_objectives"},
                    )
                )

        definitions_per_key = Counter(
            key_def.key for key_def in key_defs.values() if is_finalized(key_def)
        )
        return [
            key_def._replace(
                experiment_names=first_experiment_and_number_of_others(
                    experiment_names[definition]
                )
            )
            if definitions_per_key[key_def.key] > 1 and not is_everest_application()
            else key_def
            for definition, key_def in key_defs.items()
        ]

    def data_for_response(
        self,
        ensemble_id: str,
        response_key: str,
        filter_on: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        key_def = next(
            (k for k in self.responses_api_key_defs if k.key == response_key), None
        )
        is_everest = key_def is not None and key_def.metadata.get("data_origin") in {
            "everest_objectives",
            "everest_constraints",
        }

        if "@" in response_key:
            response_key = response_key.split("@", maxsplit=1)[0]

        df = self._client.ert_response(ensemble_id, response_key, filter_on)

        if df.empty:
            return df

        if is_everest:
            if not {"batch_id", "realization"}.issubset(df.columns):
                raise httpx.RequestError(
                    "Everest response data must contain "
                    "'batch_id' and 'realization' columns"
                )

            float_columns = [
                col for col in df.columns if col not in {"batch_id", "realization"}
            ]

            return df.astype(
                dict.fromkeys(float_columns, float)
                | {
                    "batch_id": int,
                    "realization": int,
                }
            )

        if (
            key_def is not None
            and key_def.metadata.get("data_origin") == "everest_batch_objectives"
        ):
            if not {"batch_id", "accepted"}.issubset(df.columns):
                raise httpx.RequestError(
                    "Everest response data must contain "
                    "'batch_id' and 'accepted' columns"
                )

            float_columns_names = (
                {"batch_id", "accepted", "constraint_violation_type"}
                if "constraint_violation_type" in df.columns
                else {"batch_id", "accepted"}
            )
            float_columns = [
                col for col in df.columns if col not in float_columns_names
            ]

            return df.astype(
                dict.fromkeys(float_columns, float)
                | {
                    "batch_id": int,
                    "accepted": bool,
                    "improvement_value": float,
                    "constraint_violation_type": str,
                }
                if "constraint_violation_type" in df.columns
                else {
                    "batch_id": int,
                    "accepted": bool,
                    "improvement_value": float,
                }
            )

        try:
            df.columns = pd.to_datetime(df.columns, format="%Y-%m-%d %H:%M:%S")
        except (ParserError, ValueError):
            try:
                df.columns = [int(s) for s in df.columns]
            except ValueError:
                try:
                    df.columns = [float(s) for s in df.columns]
                except ValueError:
                    df.columns = [str(s) for s in df.columns]

        try:
            return df.astype(float)
        except ValueError:
            return df

    def data_for_gradient(self, ensemble_id: str, key: str) -> pd.DataFrame:
        return self._cached_gradient(ensemble_id, key)

    def _fetch_gradient(self, ensemble_id: str, key: str) -> pd.DataFrame:
        df = self._client.gradient(ensemble_id, key)

        if df.empty:
            return df

        return df.astype(
            {
                "batch_id": int,
                "control_name": str,
                key: float,
            }
        )

    def data_for_controls(
        self, ensemble_id: str, parameter_keys: tuple[str, ...]
    ) -> pd.DataFrame:
        return self._cached_controls(ensemble_id, parameter_keys)

    def _fetch_controls(
        self, ensemble_id: str, parameter_keys: tuple[str, ...]
    ) -> pd.DataFrame:
        frames = []

        for parameter_key in parameter_keys:
            df = self.data_for_parameter(ensemble_id, parameter_key)
            if not df.empty and {"batch_id", "realization"}.issubset(df.columns):
                value_cols = [
                    c for c in df.columns if c not in {"batch_id", "realization"}
                ]
                melted = df.melt(
                    id_vars=["batch_id", "realization"],
                    value_vars=value_cols,
                    var_name="control_name",
                    value_name="control_value",
                )
                frames.append(melted)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def data_for_parameter(self, ensemble_id: str, parameter_key: str) -> pd.DataFrame:
        return self._cached_parameter(ensemble_id, parameter_key)

    def _fetch_parameter(self, ensemble_id: str, parameter_key: str) -> pd.DataFrame:
        df = self._client.parameter(ensemble_id, parameter_key)

        if {"batch_id", "realization"}.issubset(df.columns):
            return df

        try:
            df.columns = pd.to_datetime(df.columns, format="%Y-%m-%d %H:%M:%S")
        except (ParserError, ValueError):
            df.columns = [int(s) for s in df.columns]

        for col in df.columns:
            if is_numeric_dtype(df[col]):
                df[col] = df[col].astype(float)
        return df

    def observation_locations(self) -> pd.DataFrame:
        all_observations_list = []
        for experiment in self._client.experiments():
            experiment_id = str(experiment["id"])
            observations = self._client.experiment_observations(experiment_id)

            try:
                if not observations:
                    continue
                coordinates = {
                    column: np.array(
                        list(chain.from_iterable(obs[column] for obs in observations)),
                        dtype=np.float64,
                    )
                    for column in ("east", "north", "radius")
                }
            except KeyError as e:
                raise httpx.RequestError(
                    f"Observation payload missing coordinate key {e} for"
                    f" experiment {experiment_id}"
                ) from e
            new_obs = pd.DataFrame(coordinates).dropna()
            if not new_obs.empty:
                all_observations_list.append(new_obs)

        if not all_observations_list:
            return pd.DataFrame()
        return pd.concat(all_observations_list, ignore_index=True)

    def observations_by_experiment(
        self, ensemble_ids: list[str], key: str
    ) -> dict[str, pd.DataFrame]:
        """The observations of a key for each experiment of the given ensembles,
        by experiment id, in the format of observations_for_key.
        """
        ensemble_of_experiment: dict[str, str] = {}
        for ensemble_id in ensemble_ids:
            ensemble = self._get_ensemble_by_id(ensemble_id)
            if ensemble is not None:
                ensemble_of_experiment.setdefault(ensemble.experiment_id, ensemble_id)
        return {
            experiment_id: self.observations_for_key([ensemble_id], key)
            for experiment_id, ensemble_id in ensemble_of_experiment.items()
        }

    def observations_for_key(self, ensemble_ids: list[str], key: str) -> pd.DataFrame:
        """Returns a pandas DataFrame with the datapoints for a given observation key
        for a given ensembles. The row index is the realization number, and the column
        index is a multi-index with (obs_key, index/date, obs_index), where index/date
        is used to relate the observation to the data point it relates to, and obs_index
        is the index for the observation itself
        """
        all_observations = pd.DataFrame()
        for ensemble_id in ensemble_ids:
            ensemble = self._get_ensemble_by_id(ensemble_id)
            if not ensemble:
                continue

            key_def = next(
                (k for k in self.responses_api_key_defs if k.key == key), None
            )
            if not key_def:
                raise httpx.RequestError(f"Response key {key_def} not found")
            if key_def.response is None:
                raise httpx.RequestError(f"No response found for key {key_def.key}")
            actual_response_key = key
            if "@" in actual_response_key:
                actual_response_key = key.split("@", maxsplit=1)[0]
            filter_on = key_def.filter_on
            observations = self._client.response_observations(
                ensemble.id, actual_response_key, filter_on
            )
            try:
                observations_dfs = []
                if not observations:
                    continue

                observations[0]  # Just preserving the old logic/behavior
                # but this should really be revised
            except (KeyError, IndexError) as e:
                raise httpx.RequestError(
                    f"Observation schema might have changed key={key}, "
                    f"ensemble_name={ensemble.name}, e={e}"
                ) from e

            key_index: Sequence[int | float | pd.Timestamp | str]
            for obs in observations:
                try:
                    int(obs["x_axis"][0])
                    key_index = [int(v) for v in obs["x_axis"]]
                except ValueError:
                    try:
                        float(obs["x_axis"][0])
                        key_index = [float(v) for v in obs["x_axis"]]
                    except ValueError:
                        try:
                            key_index = [pd.Timestamp(v) for v in obs["x_axis"]]
                        except ValueError:
                            key_index = [str(v) for v in obs["x_axis"]]
                observations_dfs.append(
                    pd.DataFrame(
                        {
                            "STD": obs["errors"],
                            "OBS": obs["values"],
                            "key_index": key_index,
                            "EAST": obs["east"],
                            "NORTH": obs["north"],
                        }
                    )
                )

            all_observations = pd.concat([all_observations, *observations_dfs])

        return all_observations.T

    def observation_boundaries(
        self, ensemble_id: str, key: str
    ) -> list[list[tuple[float, float]]]:
        key_def = next((k for k in self.responses_api_key_defs if k.key == key), None)
        if key_def is None:
            return []
        observations = self._client.response_observations(
            ensemble_id, key.split("@", maxsplit=1)[0], key_def.filter_on
        )
        boundaries: list[list[tuple[float, float]]] = []
        for obs in observations:
            for polygon in obs.get("boundary") or []:
                vertices = [(east, north) for east, north in polygon]
                if vertices not in boundaries:
                    boundaries.append(vertices)
        return boundaries

    def has_history_data(self, key: str) -> bool:
        history = history_key(key)
        return any(x for x in self.responses_api_key_defs if x.key == history)

    def history_data(
        self,
        key: str,
        ensemble_ids: list[str] | None,
        filter_on: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Returns a pandas DataFrame with the data points for the history for a
        given data key, if any.  The row index is the index/date and the column
        index is the key.
        """
        if not ensemble_ids:
            return pd.DataFrame()

        for ensemble_id in ensemble_ids:
            history = history_key(key)

            df = self.data_for_response(ensemble_id, history, filter_on)

            if not df.empty:
                df = df.T
                # Drop columns with equal data
                duplicate_cols = [
                    cc[0]
                    for cc in combi(df.columns, r=2)
                    if (df[cc[0]] == df[cc[1]]).all()
                ]
                return df.drop(columns=duplicate_cols)
        return pd.DataFrame()

    def std_dev_for_parameter(
        self, key: str, ensemble_id: str, z: int
    ) -> npt.NDArray[np.float32]:
        ensemble = self._get_ensemble_by_id(ensemble_id)
        if not ensemble:
            return np.array([])

        return self._client.parameter_std_dev(ensemble.id, key, z)

    def mean_for_parameter(
        self, key: str, ensemble_id: str, z: int
    ) -> npt.NDArray[np.float32]:
        ensemble = self._get_ensemble_by_id(ensemble_id)
        if not ensemble:
            return np.array([])

        return self._client.parameter_mean(ensemble.id, key, z)

    def has_kalman_gain(self, ensemble_id: str) -> bool:
        blobs = self._client.ensemble_blobs(ensemble_id)
        return any(
            blob.get("name") == "K"
            and blob.get("blob_info", {}).get("blob_type") == "matrix"
            for blob in blobs
        )

    def data_for_waterfall(
        self, ensemble_id: str, parameter_key: str, nobservations: int = 10
    ) -> pd.DataFrame:
        return self._client.waterfall_data(ensemble_id, parameter_key, nobservations)
