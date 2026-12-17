import unittest
from datetime import date, datetime
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import numpy as np
import pandas as pd
import polars as pl
import pytest
import shapely
from pandas.testing import assert_frame_equal
from resfo_utilities import history_key

from ert.config import (
    EverestConstraintsConfig,
    EverestObjectivesConfig,
    GenKwConfig,
    SummaryConfig,
)
from ert.config._shapes import PolygonShapeConfig, ShapeRegistry
from ert.config.seismic_config import SeismicConfig
from ert.gui.plotting.plot_api import PlotApi, PlotApiKeyDefinition
from ert.server import common
from ert.storage import open_storage
from tests.ert.defaults_generator import (
    create_seismic_observation,
    create_seismic_response,
)
from tests.ert.unit_tests.gui.tools.plot.conftest import MockResponse


@pytest.fixture(autouse=True)
def _autouse_patch_ertclient_to_testclient(patch_ertclient_to_testclient):
    pass


@pytest.mark.slow
@pytest.mark.parametrize(
    ("status_code", "blobs", "expected"),
    [
        (200, [{"name": "K", "blob_info": {"blob_type": "matrix"}}], True),
        (200, [{"name": "K", "blob_info": {"blob_type": "rho_matrix"}}], False),
        (404, [], False),
    ],
)
def test_that_has_kalman_gain_requires_a_matrix_k_blob(
    api: PlotApi, monkeypatch, status_code, blobs, expected
):
    monkeypatch.setattr(
        api._client,
        "ensemble_blobs",
        lambda _ensemble_id: blobs if status_code == 200 else [],
    )

    assert api.has_kalman_gain("ensemble-id") is expected


@pytest.mark.slow
def test_key_def_structure(api: PlotApi):
    key_defs = api.parameters_api_key_defs + api.responses_api_key_defs
    ensemble_ids = frozenset(
        {
            "ens_id_1",
            "ens_id_2",
            "ens_id_3",
            "ens_id_4",
            "ens_id_5",
            "ens_id_uninitialized",
        }
    )
    fopr = next(x for x in key_defs if x.key == "FOPR")
    fopr_expected = {
        "dimensionality": 2,
        "key": "FOPR",
        "metadata": {"data_origin": "summary"},
        "observations": True,
        "parameter": None,
        "response": SummaryConfig(
            keys=["FOPR", "BPR:1,3,8", "WOPPER"],
            has_finalized_keys=True,
        ),
        "ensemble_ids": ensemble_ids,
    }
    assert fopr == PlotApiKeyDefinition(**fopr_expected)

    bpr = next(x for x in key_defs if x.key == "BPR:1,3,8")
    bpr_expected = {
        "dimensionality": 2,
        "key": "BPR:1,3,8",
        "metadata": {"data_origin": "summary"},
        "observations": False,
        "parameter": None,
        "response": SummaryConfig(
            keys=["BPR:1,3,8", "FOPR", "WOPPER"],
            has_finalized_keys=True,
        ),
        "ensemble_ids": ensemble_ids,
    }
    assert bpr == PlotApiKeyDefinition(**bpr_expected)

    bpr_parameter = next(
        x for x in key_defs if x.key == "SNAKE_OIL_PARAM:BPR_138_PERSISTENCE"
    )

    bpr_parameter_expected = {
        "dimensionality": 1,
        "key": "SNAKE_OIL_PARAM:BPR_138_PERSISTENCE",
        "metadata": {"data_origin": "gen_kw"},
        "observations": False,
        "parameter": GenKwConfig.model_validate(
            {
                "name": "BPR_138_PERSISTENCE",
                "forward_init": False,
                "dimensionality": 1,
                "distribution": {"name": "uniform", "min": 0.2, "max": 0.7},
                "group": "SNAKE_OIL_PARAM",
                "input_source": "sampled",
            }
        ),
        "response": None,
    }
    assert bpr_parameter == PlotApiKeyDefinition(**bpr_parameter_expected)


@pytest.mark.slow
def test_case_structure(api):
    ensembles = api.get_all_ensembles()
    ensembles_names = [ensemble.name for ensemble in ensembles]
    sizes = [ensemble.size for ensemble in ensembles]
    hidden_case = [ensemble.name for ensemble in ensembles if ensemble.hidden]
    expected = [
        "ensemble_1",
        ".ensemble_2",
        "default_0",
        "default_1",
        "default_manyobs",
        "uninitialized_ensemble",
    ]

    assert sizes == [4, 4, 4, 4, 4, 4]
    assert ensembles_names == expected
    assert hidden_case == [".ensemble_2", "uninitialized_ensemble"]


@pytest.mark.slow
def test_can_load_data_and_observations(api):
    responses = [("BPR:1,3,8", False), ("FOPR", True)]
    ensemble = next(x for x in api.get_all_ensembles() if x.name == "default_0")
    data = api.data_for_parameter(ensemble.id, "SNAKE_OIL_PARAM:BPR_138_PERSISTENCE")
    assert not data.empty

    for key, has_observations in responses:
        if has_observations:
            obs_data = api.observations_for_key([ensemble.id], key)
            assert not obs_data.empty
        data = api.data_for_response(ensemble.id, key)
        assert not data.empty


def test_that_seismic_observations_include_east_and_north_coordinates(api_and_storage):
    api, storage, _ = api_and_storage
    key = "horizon--amplitude_full_min_depth--20250101_20240101"

    points = [(15.0, 25.0), (18.0, 29.0)]
    values = [0.5, 0.75]
    errors = [0.25, 0.125]

    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SeismicConfig(
                    input_files=[f"{key}.csv"],
                    keys=[key],
                    has_finalized_keys=True,
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [
                create_seismic_observation(
                    name="SEISMIC_OBSERVATION",
                    filepath=Path(f"{key}.csv"),
                    east=east,
                    north=north,
                    value=value,
                    error=error,
                ).model_dump(mode="json")
                for (east, north), value, error in zip(
                    points, values, errors, strict=True
                )
            ],
        }
    )
    ensemble = experiment.create_ensemble(ensemble_size=1, name="ensemble")

    obs_data = api.observations_for_key([str(ensemble.id)], key)

    assert list(obs_data.index) == ["STD", "OBS", "key_index", "EAST", "NORTH"]
    assert obs_data.loc["key_index"].tolist() == ["15.0,25.0", "18.0,29.0"]
    assert obs_data.loc["EAST"].tolist() == [15.0, 18.0]
    assert obs_data.loc["NORTH"].tolist() == [25.0, 29.0]
    assert obs_data.loc["OBS"].tolist() == [0.5, 0.75]
    assert obs_data.loc["STD"].tolist() == [0.25, 0.125]


SEISMIC_KEY = "horizon--amplitude_full_min_depth--20250101_20240101"
SQUARE_BOUNDARY = [(0.0, 0.0), (0.0, 50.0), (50.0, 50.0), (50.0, 0.0), (0.0, 0.0)]


def create_seismic_ensemble_with_boundary(
    storage, key, boundary, number_of_observations
):
    shape_registry = ShapeRegistry()
    boundary_id = None

    if boundary is not None:
        boundary_id = shape_registry.register(
            PolygonShapeConfig(
                wkt=shapely.MultiPolygon([shapely.Polygon(boundary)]).wkt
            )
        )

    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SeismicConfig(
                    input_files=[f"{key}.csv"],
                    keys=[key],
                    has_finalized_keys=True,
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [
                create_seismic_observation(
                    name=f"SEISMIC_OBSERVATION_{index}",
                    filepath=Path(f"{key}.csv"),
                    east=15.0 + index,
                    north=25.0,
                    boundary_id=boundary_id,
                ).model_dump(mode="json")
                for index in range(number_of_observations)
            ],
            "shape_registry": shape_registry.model_dump(mode="json"),
        }
    )
    return experiment.create_ensemble(ensemble_size=1, name="ensemble")


def test_that_observation_boundaries_contain_a_shared_boundary_once(api_and_storage):
    api, storage, _ = api_and_storage
    ensemble = create_seismic_ensemble_with_boundary(
        storage=storage,
        key=SEISMIC_KEY,
        boundary=SQUARE_BOUNDARY,
        number_of_observations=2,
    )
    boundaries = api.observation_boundaries(str(ensemble.id), SEISMIC_KEY)
    assert len(boundaries) == 1
    assert set(boundaries[0]) == set(SQUARE_BOUNDARY)


def test_that_observation_boundaries_are_empty_without_boundary(api_and_storage):
    api, storage, _ = api_and_storage
    ensemble = create_seismic_ensemble_with_boundary(
        storage=storage,
        key=SEISMIC_KEY,
        boundary=None,
        number_of_observations=1,
    )
    assert api.observation_boundaries(str(ensemble.id), SEISMIC_KEY) == []


@pytest.mark.slow
def test_all_data_type_keys(api):
    keys = [e.key for e in (api.parameters_api_key_defs + api.responses_api_key_defs)]
    assert sorted(keys) == sorted(
        [
            "BPR:1,3,8",
            "FOPR",
            "SNAKE_OIL_WPR_DIFF@199",
            "SNAKE_OIL_PARAM:BPR_138_PERSISTENCE",
            "SNAKE_OIL_PARAM:I_AM_A_PARAM",
            "SNAKE_OIL_PARAM:OP1_DIVERGENCE_SCALE",
            "WOPPER",
        ]
    )


@pytest.mark.slow
def test_load_history_data(api):
    ens_id = next(ens.id for ens in api.get_all_ensembles() if ens.name == "default_0")
    df = api.history_data(ensemble_ids=[ens_id], key="FOPR")
    assert_frame_equal(
        df, pd.DataFrame({1: [0.2, 0.2, 1.2], 3: [1.0, 1.1, 1.2], 4: [1.0, 1.1, 1.3]})
    )


@pytest.mark.slow
def test_load_history_data_searches_until_history_found(api):
    ensemble_ids = [
        ens.id
        for ens in api.get_all_ensembles()
        if ens.name in {"no-history", "default_0"}
    ]
    df = api.history_data(ensemble_ids=ensemble_ids, key="FOPR")
    assert_frame_equal(
        df, pd.DataFrame({1: [0.2, 0.2, 1.2], 3: [1.0, 1.1, 1.2], 4: [1.0, 1.1, 1.3]})
    )


@pytest.mark.slow
def test_load_history_data_returns_empty_frame_if_no_history(api):
    ensemble_ids = [
        ens.id
        for ens in api.get_all_ensembles()
        if ens.name in {"no-history", "still-no-history"}
    ]
    df = api.history_data(ensemble_ids=ensemble_ids, key="FOPR")
    assert_frame_equal(df, pd.DataFrame())


@pytest.mark.slow
def test_plot_api_request_errors_all_data_type_keys(api, mocker):
    # Mock the experiment name to be something unexpected
    mocker.patch(
        "tests.ert.unit_tests.gui.tools.plot.conftest.mocked_requests_get",
        return_value=MockResponse(None, 404, text="error"),
    )

    with pytest.raises(httpx.RequestError):
        api.parameters_api_key_defs + api.responses_api_key_defs


@pytest.mark.slow
def test_plot_api_request_errors(api):
    ensemble = next(x for x in api.get_all_ensembles() if x.name == "default_0")

    with pytest.raises(httpx.RequestError):
        api.observations_for_key([ensemble.id], "should_not_be_there")

    with pytest.raises(httpx.RequestError):
        api.data_for_response(ensemble.id, "should_not_be_there")


@pytest.fixture
def api_and_storage(monkeypatch, tmp_path):
    ens_path = tmp_path / "storage"
    with open_storage(ens_path, mode="w") as storage:
        monkeypatch.setenv("ERT_STORAGE_NO_TOKEN", "yup")
        monkeypatch.setenv("ERT_STORAGE_ENS_PATH", str(storage.path))
        api = PlotApi(ens_path)
        yield api, storage, ens_path
    if common._storage is not None:
        common._storage.close()
    common._storage = None


@pytest.mark.slow
def test_plot_api_handles_urlescape(api_and_storage):
    api, storage, _ = api_and_storage
    key = "WBHP:46/3-7S"
    date = datetime(year=2024, month=10, day=4)  # ruff: ignore[call-datetime-without-tzinfo]

    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SummaryConfig(
                    input_files=["CASE.UNSMRY", "CASE.SMSPEC"],
                    keys=[key],
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [
                {
                    "type": "summary_observation",
                    "name": "sumobs",
                    "key": key,
                    "date": date.isoformat(),
                    "value": 1.0,
                    "error": 1.0,
                    "shape_id": None,
                }
            ],
        }
    )
    ensemble = experiment.create_ensemble(ensemble_size=1, name="ensemble")
    assert api.data_for_response(str(ensemble.id), key).empty
    df = pl.DataFrame(
        {
            "response_key": [key],
            "time": [pl.Series([date]).dt.cast_time_unit("ms")],
            "values": [pl.Series([1.0], dtype=pl.Float32)],
        }
    )
    df = df.explode("values", "time", empty_as_null=False)
    ensemble.save_response(
        "summary",
        df,
        0,
    )
    assert api.data_for_response(str(ensemble.id), key).to_csv() == dedent(
        """\
        Realization,2024-10-04
        0,1.0
        """
    )
    assert api.observations_for_key([str(ensemble.id)], key).to_csv() == dedent(
        """\
        ,0
        STD,1.0
        OBS,1.0
        key_index,2024-10-04 00:00:00
        EAST,
        NORTH,
        """
    )


@pytest.mark.slow
def test_plot_api_handles_empty_gen_kw(api_and_storage):
    api, storage, _ = api_and_storage
    key = "gen_kw"
    name = "<poro>"
    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [
                GenKwConfig(
                    name=name,
                    group=key,
                    update_strategy=None,
                    distribution={"name": "normal", "mean": 0, "std": 0.1},
                ).model_dump(mode="json"),
            ],
            "response_configuration": [],
            "ert_templates": [],
            "observations": [],
        }
    )
    ensemble = storage.create_ensemble(experiment.id, ensemble_size=10)
    assert api.data_for_parameter(str(ensemble.id), key).empty
    ensemble.save_parameters(
        dataset=pl.DataFrame(
            {
                name: [1.0],
                "realization": 1,
            }
        ),
    )
    assert api.data_for_parameter(str(ensemble.id), name).to_csv() == (
        dedent(
            """\
        Realization,0
        1,0.1
        """
        )
    )


@pytest.mark.slow
def test_plot_api_handles_non_existant_gen_kw(api_and_storage):
    api, storage, _ = api_and_storage
    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [
                GenKwConfig(
                    name="KEY_1",
                    group="gen_kw",
                    distribution={"name": "normal", "mean": 0, "std": 1},
                ).model_dump(mode="json"),
            ],
            "response_configuration": [],
            "ert_templates": [],
            "observations": [],
        }
    )
    ensemble = storage.create_ensemble(experiment.id, ensemble_size=10)
    assert api.data_for_parameter(str(ensemble.id), "gen_kw").empty
    assert api.data_for_parameter(str(ensemble.id), "gen_kw:does_not_exist").empty


@pytest.mark.slow
def test_plot_api_handles_colons_in_parameter_keys(api_and_storage):
    api, storage, _ = api_and_storage
    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [
                GenKwConfig(
                    name="subgroup:1:2:2",
                    group="group",
                    update_strategy=None,
                    distribution={"name": "raw"},
                ).model_dump(mode="json"),
            ],
            "response_configuration": [],
            "ert_templates": [],
            "observations": [],
        }
    )
    ensemble = storage.create_ensemble(experiment.id, ensemble_size=10)
    ensemble.save_parameters(
        pl.DataFrame(
            {
                "subgroup:1:2:2": pl.Series([10], dtype=pl.Float32),
                "realization": pl.Series([0], dtype=pl.Int32),
            }
        ),
    )
    test = api.data_for_parameter(str(ensemble.id), "subgroup:1:2:2")
    assert test.to_numpy() == np.array([[10]])


@pytest.mark.slow
def test_that_multiple_observations_are_parsed_correctly(api_and_storage):
    api, storage, _ = api_and_storage

    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SummaryConfig(
                    input_files=[""],
                    keys=["WOPR:OP1"],
                    has_finalized_keys=True,
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [
                {
                    "type": "summary_observation",
                    "name": f"WOPR:OP1_o{i}",
                    "key": "WOPR:OP1",
                    "date": d.isoformat(),
                    "value": float(v),
                    "error": float(s),
                    "shape_id": None,
                }
                for i, (d, v, s) in enumerate(
                    zip(
                        list(
                            pl.date_range(
                                date(2000, 1, 1),
                                date(2000, 6, 1),
                                interval="1mo",
                                eager=True,
                            )
                        ),
                        [0.2, 0.1, 0.15, 0.21, 0.11, 0.151],
                        [0.1] * 6,
                        strict=True,
                    )
                )
            ],
        }
    )
    ens = experiment.create_ensemble(ensemble_size=1, name="ensemble")

    ensemble = next(x for x in api.get_all_ensembles() if x.id == str(ens.id))
    obs_data = api.observations_for_key([ensemble.id], "WOPR:OP1")
    assert obs_data.shape == (5, 6)


@pytest.mark.slow
def test_that_observations_for_empty_ensemble_returns_empty_data(api_and_storage):
    api, storage, _ = api_and_storage
    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SummaryConfig(input_files=[""], keys=["NAIMFRAC"]).model_dump(
                    mode="json"
                )
            ],
            "ert_templates": [],
            "observations": [],
        },
        name=None,
    )
    ensemble = storage.create_ensemble(experiment.id, ensemble_size=1)
    assert api.observations_for_key([str(ensemble.id)], "NAIMFRAC").empty


@pytest.mark.slow
def test_that_data_for_response_is_empty_for_ensembles_without_responses(
    api_and_storage,
):
    api, storage, _ = api_and_storage

    experiment = storage.create_experiment(
        name=None,
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SummaryConfig(
                    input_files=[],
                    keys=["FOPT"],
                    has_finalized_keys=True,
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [],
        },
    )

    ensemble = experiment.create_ensemble(
        ensemble_size=1, name="ensemble_without_responses"
    )

    result_df = api.data_for_response(str(ensemble.id), "FOPT")

    assert result_df.empty


def test_that_seismic_response_columns_are_east_north_coordinate_labels(
    api_and_storage,
):
    api, storage, _ = api_and_storage
    key = "horizon--amplitude_full_min_depth--20250101_20240101"

    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SeismicConfig(
                    input_files=[f"{key}.csv"],
                    keys=[key],
                    has_finalized_keys=True,
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [],
        }
    )
    ensemble = experiment.create_ensemble(ensemble_size=2, name="ensemble")

    points = [(15.0, 25.0), (18.0, 29.0)]
    values_per_realization = [[1.5, 2.5], [3.5, 4.5]]

    for realization, values in enumerate(values_per_realization):
        ensemble.save_response(
            "seismic",
            pl.concat(
                [
                    create_seismic_response(
                        response_key=key, east=east, north=north, values=value
                    )
                    for (east, north), value in zip(points, values, strict=True)
                ]
            ),
            realization,
        )

    result = api.data_for_response(str(ensemble.id), key)

    assert list(result.columns) == ["15.0,25.0", "18.0,29.0"]
    assert list(result.index) == [0, 1]
    assert result.to_numpy().tolist() == [[1.5, 2.5], [3.5, 4.5]]


@pytest.mark.slow
def test_that_response_key_has_observation_when_only_one_experiment_has_observations(
    api_and_storage,
):
    api, storage, _ = api_and_storage

    date = datetime(year=2024, month=10, day=4)  # ruff: ignore[call-datetime-without-tzinfo]
    experiment_with_observation = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SummaryConfig(
                    input_files=["CASE.UNSMRY", "CASE.SMSPEC"],
                    keys=["FOPR"],
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [
                {
                    "type": "summary_observation",
                    "name": "sumobs",
                    "key": "FOPR",
                    "date": date.isoformat(),
                    "value": 1.0,
                    "error": 1.0,
                    "shape_id": None,
                }
            ],
        }
    )

    experiment_without_observation = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SummaryConfig(
                    input_files=["CASE.UNSMRY", "CASE.SMSPEC"],
                    keys=["FOPR"],
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [],
        }
    )

    ensemble_with_observation = experiment_with_observation.create_ensemble(
        ensemble_size=1, name="ensemble_with_obs"
    )
    ensemble_without_observation = experiment_without_observation.create_ensemble(
        ensemble_size=1, name="ensemble_without_obs"
    )

    df_summary = pl.DataFrame(
        {
            "response_key": ["FOPR"],
            "time": [pl.Series([date]).dt.cast_time_unit("ms")],
            "values": [pl.Series([1.0], dtype=pl.Float32)],
        }
    )

    ensemble_with_observation.save_response(
        "summary",
        df_summary,
        0,
    )

    ensemble_without_observation.save_response(
        "summary",
        df_summary,
        0,
    )

    with unittest.mock.patch(
        "ert.storage.Storage.experiments", new_callable=unittest.mock.PropertyMock
    ) as mock_experiments:
        mock_experiments.return_value = [
            experiment_with_observation,
            experiment_without_observation,
        ]
        responses_from_api = api.responses_api_key_defs

        assert responses_from_api[0].observations, (
            "Expected FOPR to have observations, also when only one experiment has it"
        )


@pytest.mark.slow
@pytest.mark.parametrize("well_name", ["46/3-7s", "FOPR"])
def test_that_response_keys_do_not_match_keys_that_are_substrings(
    api_and_storage, well_name
):
    api, storage, _ = api_and_storage
    key = f"WBHP:{well_name}"
    date = datetime(year=2024, month=10, day=4)  # ruff: ignore[call-datetime-without-tzinfo]

    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                SummaryConfig(
                    input_files=["CASE.UNSMRY", "CASE.SMSPEC"],
                    keys=[key, history_key(key), "FOPR"],
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [
                {
                    "type": "summary_observation",
                    "name": name,
                    "key": name,
                    "date": date.isoformat(),
                    "value": value,
                    "error": error,
                    "shape_id": None,
                }
                for name, value, error in [
                    (key, 0.2, 0.1),
                    (history_key(key), 0.1, 0.1),
                    ("FOPR", 0.01, 0.2),
                ]
            ],
        }
    )
    ensemble = experiment.create_ensemble(ensemble_size=1, name="ensemble")
    assert api.data_for_response(str(ensemble.id), key).empty
    ensemble.save_response(
        "summary",
        pl.DataFrame(
            {
                "response_key": ["FOPR"],
                "time": [pl.Series([date]).dt.cast_time_unit("ms")],
                "values": [pl.Series([1.0], dtype=pl.Float32)],
            }
        ).explode("values", "time", empty_as_null=False),
        0,
    )
    assert api.data_for_response(str(ensemble.id), "FOPR").to_csv() == dedent(
        """\
        Realization,2024-10-04
        0,1.0
        """
    )
    assert api.data_for_response(str(ensemble.id), key).empty


def _create_gradient_only_ensemble(storage):
    """Create an Everest experiment+ensemble where all realizations
    are gradient perturbations (perturbation >= 0) with no function evaluations
    (perturbation == -1).
    """
    objective_key = "npv"
    ensemble_size = 3

    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [],
            "response_configuration": [
                EverestObjectivesConfig(
                    input_files=[f"{objective_key}.json"],
                    keys=[objective_key],
                    scales=[1.0],
                    offsets=[0.0],
                    weights=[1.0],
                    objective_types=["mean"],
                ).model_dump(mode="json")
            ],
            "ert_templates": [],
            "observations": [],
        }
    )
    ensemble = experiment.create_ensemble(
        ensemble_size=ensemble_size, name="gradient_batch"
    )

    # All realizations are gradient perturbations (perturbation=0),
    # none are function evaluations (perturbation=-1).
    realization_info = {
        i: {"model_realization": 0, "perturbation": i} for i in range(ensemble_size)
    }
    ensemble.save_everest_realization_info(realization_info)

    # Save actual response data for these realizations
    for i in range(ensemble_size):
        ensemble.save_response(
            "everest_objectives",
            pl.DataFrame(
                {
                    "response_key": [objective_key],
                    "values": pl.Series([float(i + 1)], dtype=pl.Float32),
                }
            ),
            i,
        )

    return ensemble, objective_key


@pytest.mark.slow
def test_that_data_for_response_returns_empty_for_gradient_only_ensemble(
    api_and_storage,
):
    api, storage, _ = api_and_storage
    ensemble, objective_key = _create_gradient_only_ensemble(storage)

    # Gradient-only ensembles have no function evaluation results
    # (no perturbation == -1), so realization_objectives is None and
    # the endpoint returns an empty DataFrame. PlotApi must not crash.
    result = api.data_for_response(str(ensemble.id), objective_key)
    assert isinstance(result, pd.DataFrame)
    assert result.empty


@pytest.mark.slow
def test_that_data_for_gradient_returns_empty_when_no_gradient_parquet_saved(
    api_and_storage,
):
    api, storage, _ = api_and_storage
    ensemble, objective_key = _create_gradient_only_ensemble(storage)

    # No batch_objective_gradient.parquet was saved, so the gradient
    # endpoint returns an empty DataFrame. PlotApi must not crash.
    result = api.data_for_gradient(str(ensemble.id), objective_key)
    assert isinstance(result, pd.DataFrame)
    assert result.empty


@pytest.mark.slow
def test_that_data_for_gradient_is_fetched_once_for_repeated_calls(api_and_storage):
    api, storage, _ = api_and_storage
    ensemble, objective_key = _create_gradient_only_ensemble(storage)

    for i in range(5):
        # The addition of @<some string> should result in the same cache key
        # if the prefix is the same.
        key = objective_key + "@filler" if i % 2 == 0 else objective_key
        _ = api.data_for_gradient(str(ensemble.id), key)

    # hits, misses, maxsize, currsize
    expected_cache_info = (4, 1, 256, 1)

    assert api._cached_gradient.cache_info() == expected_cache_info


@pytest.mark.slow
def test_that_data_for_controls_and_parameters_is_fetched_once_for_repeated_calls(api):
    ensemble = next(x for x in api.get_all_ensembles() if x.name == "default_0")

    for _ in range(5):
        _ = api.data_for_controls(ensemble.id, ("SNAKE_OIL_PARAM:BPR_138_PERSISTENCE",))

    # hits, misses, maxsize, currsize
    expected_cache_info_controls = (4, 1, 128, 1)
    expected_cache_info_parameters = (0, 1, 256, 1)

    assert api._cached_controls.cache_info() == expected_cache_info_controls
    assert api._cached_parameter.cache_info() == expected_cache_info_parameters


def _plot_api_for_experiments(*experiments) -> PlotApi:
    return PlotApi(
        Path(), ert_client=SimpleNamespace(experiments=lambda: list(experiments))
    )


def _experiment(name, ensemble_ids, *response_configs, observations=None):
    return {
        "name": name,
        "ensemble_ids": ensemble_ids,
        "responses": {
            config.type: config.model_dump(mode="json") for config in response_configs
        },
        "observations": observations or {},
    }


def _summary(*keys, has_finalized_keys=True):
    return SummaryConfig(
        keys=list(keys), input_files=["CASE"], has_finalized_keys=has_finalized_keys
    )


@pytest.mark.parametrize("evaluated_experiment_is_first", [True, False])
def test_that_a_finalized_key_stays_finalized_when_another_experiment_declares_it(
    evaluated_experiment_is_first,
):
    experiments = [
        _experiment("evaluated", ["ens_1"], _summary("FOPR", "WOPR:OP1")),
        _experiment(
            "not_evaluated",
            ["ens_2"],
            _summary("FOPR", "WOPR:*", has_finalized_keys=False),
        ),
    ]
    if not evaluated_experiment_is_first:
        experiments.reverse()

    (fopr,) = (
        key_def
        for key_def in _plot_api_for_experiments(*experiments).responses_api_key_defs
        if key_def.key == "FOPR"
    )

    assert fopr.response.are_keys_finalized()
    assert fopr.display_name == "FOPR"
    assert fopr.ensemble_ids == {"ens_1", "ens_2"}


def test_that_a_key_defined_alike_by_experiments_is_listed_once_without_their_names():
    api = _plot_api_for_experiments(
        _experiment("first", ["ens_1"], _summary("FOPR", "FOPT")),
        _experiment("second", ["ens_2"], _summary("FOPR", "FGPR")),
    )

    assert {
        key_def.display_name: key_def.ensemble_ids
        for key_def in api.responses_api_key_defs
    } == {
        "FOPR": {"ens_1", "ens_2"},
        "FOPT": {"ens_1"},
        "FGPR": {"ens_2"},
    }


def test_that_a_key_defined_as_different_response_types_names_its_first_experiment():
    seismic = SeismicConfig(
        keys=["AMPLITUDE"], input_files=["AMPLITUDE.csv"], has_finalized_keys=True
    )
    api = _plot_api_for_experiments(
        _experiment("second", ["ens_2"], _summary("AMPLITUDE")),
        _experiment("first", ["ens_1"], _summary("AMPLITUDE")),
        _experiment("third", ["ens_3"], seismic),
    )

    assert {
        key_def.display_name: (key_def.metadata["data_origin"], key_def.ensemble_ids)
        for key_def in api.responses_api_key_defs
    } == {
        "AMPLITUDE (first +1)": ("summary", {"ens_1", "ens_2"}),
        "AMPLITUDE (third)": ("seismic", {"ens_3"}),
    }


def test_that_everest_keys_defined_as_different_response_types_are_not_named(
    monkeypatch,
):
    monkeypatch.setattr(
        "ert.gui.plotting.plot_api.is_everest_application", lambda: True
    )
    objectives = EverestObjectivesConfig(
        keys=["distance"],
        input_files=["distance"],
        scales=[1.0],
        weights=[1.0],
        offsets=[0.0],
        objective_types=["mean"],
    )
    constraints = EverestConstraintsConfig(
        keys=["distance"],
        input_files=["distance"],
        scales=[1.0],
        targets=[None],
        upper_bounds=[0.0],
        lower_bounds=[None],
    )
    api = _plot_api_for_experiments(
        _experiment("first", ["ens_1"], objectives),
        _experiment("second", ["ens_2"], constraints),
    )

    assert [
        (key_def.display_name, key_def.metadata["data_origin"], key_def.ensemble_ids)
        for key_def in api.responses_api_key_defs
    ] == [
        ("distance", "everest_objectives", {"ens_1"}),
        ("total objective value", "everest_batch_objectives", {"ens_1"}),
        ("distance", "everest_constraints", {"ens_2"}),
    ]


def test_that_observations_are_fetched_once_for_each_experiment():
    client = MagicMock()
    client.experiments.return_value = [
        _experiment("first", ["ens_1", "ens_2"], _summary("FOPR")) | {"id": "exp_1"},
        _experiment("second", ["ens_3"], _summary("FOPR")) | {"id": "exp_2"},
    ]
    client.ensemble.side_effect = lambda ensemble_id: {
        "userdata": {
            "name": ensemble_id,
            "experiment_name": "experiment",
            "started_at": "2026-01-01T00:00:00",
        },
        "size": 1,
    }
    client.response_observations.side_effect = lambda ensemble_id, *_: [
        {
            "x_axis": ["2020-01-01"],
            "errors": [0.1],
            "values": [1.0 if ensemble_id == "ens_1" else 5.0],
            "east": [None],
            "north": [None],
        }
    ]
    api = PlotApi(Path(), ert_client=client)

    observations = api.observations_by_experiment(["ens_1", "ens_2", "ens_3"], "FOPR")

    assert {
        experiment_id: frame.loc["OBS"].tolist()
        for experiment_id, frame in observations.items()
    } == {"exp_1": [1.0], "exp_2": [5.0]}
    assert [call.args[0] for call in client.response_observations.call_args_list] == [
        "ens_1",
        "ens_3",
    ]
