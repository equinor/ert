from __future__ import annotations

import io
import logging
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import polars as pl
import polars.testing
import pytest

from ert.analysis._enif_update import enif_update
from ert.analysis.event import AnalysisEvent, AnalysisMatrixEvent
from ert.analysis.waterfall_data import compute_waterfall_data
from ert.config import GenDataConfig, GenKwConfig, SummaryConfig
from ert.config.distribution import NormalSettings
from ert.storage import open_storage
from ert.storage.blob_data import BlobStorageData, MatrixStorageData


# create dummy kalman gain blob
def _make_k_blob(
    parameter_group_sizes: dict[str, int] | None = None,
    name: str = "K",
) -> BlobStorageData:
    if parameter_group_sizes is None:
        parameter_group_sizes = {"PARAM": 1}
    return BlobStorageData(
        uri="k_matrix.npy",
        file_size=100,
        file_type="npy",
        name=name,
        blob_info=MatrixStorageData(
            update_algorithm="EnIF",
            sparse=False,
            shape=(1, 3),
            data_type="float64",
            parameter_group_sizes=parameter_group_sizes,
        ),
    )


def _dense_k_bytes(k_array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, k_array)
    return buf.getvalue()


@pytest.fixture
def k_blob_ensemble() -> MagicMock:
    """Ensemble that produces a valid waterfall data."""
    rng = np.random.default_rng(0)
    n_obs = 4
    n_real = 5

    k_row = rng.standard_normal(n_obs)
    k_array = k_row[np.newaxis, :]

    obs_vals = rng.standard_normal(n_obs) + 5.0
    simulated = rng.standard_normal((n_obs, n_real)) + 5.0
    real_cols = {str(i): simulated[:, i].tolist() for i in range(n_real)}

    prior = MagicMock()
    prior.get_realization_mask_with_responses.return_value = np.ones(n_real, dtype=bool)
    prior.get_observations_and_responses.return_value = pl.DataFrame(
        {
            "response_key": ["FOPR"] * n_obs,
            "index": [f"2020-01-0{i + 1} 00:00:00" for i in range(n_obs)],
            "observation_key": [f"OBS_{i}" for i in range(n_obs)],
            "observations": obs_vals.tolist(),
            "status": ["Active"] * n_obs,
            **real_cols,
        }
    )
    prior_vals = rng.standard_normal(n_real) + 1.0
    posterior_vals = prior_vals + rng.standard_normal(n_real) * 0.1
    prior.load_parameters_numpy.return_value = prior_vals[:, np.newaxis]

    ensemble = MagicMock()
    ensemble.id = uuid.uuid4()
    ensemble.parent = uuid.uuid4()
    ensemble.load_blob_metadata.return_value = [_make_k_blob({"PARAM": 1})]
    ensemble.load_blob.return_value = _dense_k_bytes(k_array)
    ensemble.experiment.observation_keys = [f"OBS_{i}" for i in range(n_obs)]
    ensemble.load_parameters_numpy.return_value = posterior_vals[:, np.newaxis]
    ensemble._storage.get_ensemble.return_value = prior
    return ensemble


@pytest.mark.parametrize(
    "k_blobs",
    [
        pytest.param([], id="missing_k_blob"),
        pytest.param(
            [_make_k_blob(parameter_group_sizes={})],
            id="empty_parameter_group_sizes",
        ),
        pytest.param([_make_k_blob({"OTHER": 1})], id="unknown_parameter_key"),
    ],
)
def test_that_invalid_k_blob_metadata_returns_empty_dataframe(k_blobs):
    ensemble = MagicMock()
    ensemble.id = uuid.uuid4()
    ensemble.load_blob_metadata.return_value = k_blobs

    assert compute_waterfall_data(ensemble, "PARAM").is_empty()


def test_that_no_observation_keys_returns_empty_dataframe():
    prior = MagicMock()
    prior.get_realization_mask_with_responses.return_value = np.array([True, True])

    ensemble = MagicMock()
    ensemble.id = uuid.uuid4()
    ensemble.parent = uuid.uuid4()
    ensemble.load_blob_metadata.return_value = [_make_k_blob({"PARAM": 1})]
    ensemble.load_blob.return_value = _dense_k_bytes(np.array([[1.0, 2.0]]))
    ensemble.experiment.observation_keys = []
    ensemble._storage.get_ensemble.return_value = prior

    assert compute_waterfall_data(ensemble, "PARAM").is_empty()


def test_that_k_row_width_and_observation_count_mismatch_returns_empty_dataframe(
    caplog,
):
    """K row has 3 columns but only 2 observations in the response DataFrame."""

    prior = MagicMock()
    prior.get_realization_mask_with_responses.return_value = np.array([True, True])
    prior.get_observations_and_responses.return_value = pl.DataFrame(
        {
            "response_key": ["FOPR", "FOPR"],
            "index": ["2020-01-01 00:00:00", "2020-01-02 00:00:00"],
            "observation_key": ["OBS_A", "OBS_B"],
            "observations": [1.0, 2.0],
            "status": ["Active", "Active"],
            "0": [0.9, 1.9],
            "1": [1.1, 2.1],
        }
    )

    ensemble = MagicMock()
    ensemble.id = uuid.uuid4()
    ensemble.parent = uuid.uuid4()
    # K has 3 columns, but DataFrame only has 2 observations
    ensemble.load_blob_metadata.return_value = [_make_k_blob({"PARAM": 1})]
    ensemble.load_blob.return_value = _dense_k_bytes(np.array([[1.0, 2.0, 3.0]]))
    ensemble.experiment.observation_keys = ["OBS_A", "OBS_B"]
    ensemble._storage.get_ensemble.return_value = prior

    with caplog.at_level(logging.WARNING, logger="ert.analysis.waterfall_data"):
        result = compute_waterfall_data(ensemble, "PARAM")

    assert result.is_empty()
    assert (
        "Dimension mismatch: K row has 3 columns but only 2 observations" in caplog.text
    )


def test_that_result_has_prior_contributions_posterior_row_order(k_blob_ensemble):
    result = compute_waterfall_data(k_blob_ensemble, "PARAM")
    assert result["type"][0] == "prior"
    assert result["type"][-1] == "posterior"
    assert (result["type"][1:-1] == "contribution").all()


def test_that_prior_value_is_zero(k_blob_ensemble):
    result = compute_waterfall_data(k_blob_ensemble, "PARAM")
    assert result.filter(pl.col("type") == "prior")["value"][0] == pytest.approx(0.0)


def test_that_contributions_sum_to_posterior_value(k_blob_ensemble):
    result = compute_waterfall_data(k_blob_ensemble, "PARAM")
    prior_val = result.filter(pl.col("type") == "prior")["value"][0]
    posterior_val = result.filter(pl.col("type") == "posterior")["value"][0]
    contributions_sum = result.filter(pl.col("type") == "contribution")["value"].sum()
    assert prior_val + contributions_sum == pytest.approx(posterior_val, rel=1e-6)


@pytest.mark.parametrize(
    ("prior_values", "expected_scale"),
    [
        pytest.param(np.array([0.0, 2.0, 4.0]), np.sqrt(8.0 / 3.0), id="varying"),
        pytest.param(np.tile([1e15 - 2.0, 1e15 + 2.0], 25), 1.0, id="near_constant"),
    ],
)
def test_that_observation_contributions_use_the_enif_parameter_scale(
    prior_values, expected_scale
):
    n_real = prior_values.size
    k_row = np.array([2.0, -1.0, 0.5])
    observation_values = np.array([10.0, 20.0, 30.0])
    simulated = np.tile([9.0, 22.0, 29.0], (n_real, 1)).T
    real_cols = {str(i): simulated[:, i].tolist() for i in range(n_real)}

    prior = MagicMock()
    prior.get_realization_mask_with_responses.return_value = np.ones(n_real, dtype=bool)
    prior.get_observations_and_responses.return_value = pl.DataFrame(
        {
            "response_key": ["FOPR", "FOPR", "FOPR"],
            "index": ["0", "1", "2"],
            "observation_key": ["OBS_A", "OBS_B", "OBS_C"],
            "observations": observation_values.tolist(),
            "status": ["Active"] * len(observation_values),
            **real_cols,
        }
    )
    prior.load_parameters_numpy.return_value = prior_values[:, np.newaxis]

    ensemble = MagicMock()
    ensemble.id = uuid.uuid4()
    ensemble.parent = uuid.uuid4()
    ensemble.load_blob_metadata.return_value = [_make_k_blob({"PARAM": 1})]
    ensemble.load_blob.return_value = _dense_k_bytes(k_row[np.newaxis, :])
    ensemble.experiment.observation_keys = ["OBS_A", "OBS_B", "OBS_C"]
    ensemble.load_parameters_numpy.return_value = (prior_values + 8.0)[:, np.newaxis]
    ensemble._storage.get_ensemble.return_value = prior

    result = compute_waterfall_data(ensemble, "PARAM")
    contributions = result.filter(pl.col("type") == "contribution")

    assert contributions.filter(pl.col("name") == "FOPR:0")["value"][
        0
    ] == pytest.approx(2.0 * expected_scale)
    assert contributions.filter(pl.col("name") == "FOPR:1")["value"][
        0
    ] == pytest.approx(2.0 * expected_scale)
    assert contributions.filter(pl.col("name") == "FOPR:2")["value"][
        0
    ] == pytest.approx(0.5 * expected_scale)
    residual_value = contributions.filter(pl.col("name") == "Residual")["value"][0]
    assert residual_value == pytest.approx(8.0 - 4.5 * expected_scale)


def _ensemble_with_observations(observations: pl.DataFrame) -> MagicMock:
    n_obs = observations.height
    n_real = 3
    real_cols = {str(i): pl.col("observations") - 1.0 for i in range(n_real)}

    prior = MagicMock()
    prior.get_realization_mask_with_responses.return_value = np.ones(n_real, dtype=bool)
    prior.get_observations_and_responses.return_value = observations.with_columns(
        status=pl.lit("Active"), **real_cols
    )
    prior.load_parameters_numpy.return_value = np.zeros((n_real, 1))

    ensemble = MagicMock()
    ensemble.id = uuid.uuid4()
    ensemble.parent = uuid.uuid4()
    ensemble.load_blob_metadata.return_value = [_make_k_blob({"PARAM": 1})]
    ensemble.load_blob.return_value = _dense_k_bytes(np.ones((1, n_obs)))
    ensemble.experiment.observation_keys = (
        observations["observation_key"].unique().to_list()
    )
    ensemble.load_parameters_numpy.return_value = np.full((n_real, 1), float(n_obs))
    ensemble._storage.get_ensemble.return_value = prior
    return ensemble


def test_that_every_observation_is_labelled_by_response_key_and_index():
    ensemble = _ensemble_with_observations(
        pl.DataFrame(
            {
                "response_key": ["POLY_RES", "POLY_RES", "FOPR"],
                "index": ["0, 0", "0, 2", "2020-01-01 00:00:00"],
                "observation_key": ["POLY_OBS", "POLY_OBS", "FOPR_OBS"],
                "observations": [10.0, 20.0, 30.0],
            }
        )
    )

    result = compute_waterfall_data(ensemble, "PARAM")
    observation_names = result.filter(pl.col("type") == "contribution")["name"]

    assert sorted(observation_names) == [
        "FOPR:2020-01-01 00:00:00",
        "POLY_RES:0, 0",
        "POLY_RES:0, 2",
    ]


def test_that_seismic_observation_rows_sharing_name_get_distinct_labels():
    ensemble = _ensemble_with_observations(
        pl.DataFrame(
            {
                "response_key": ["SEISMIC", "SEISMIC", "SEISMIC"],
                "index": ["123.5, 456.7", "123.5, 460.0", "130.0, 456.7"],
                "observation_key": ["SEISMIC_OBS", "SEISMIC_OBS", "SEISMIC_OBS"],
                "observations": [10.0, 20.0, 30.0],
            }
        )
    )

    result = compute_waterfall_data(ensemble, "PARAM")
    observation_names = result.filter(pl.col("type") == "contribution")["name"]

    assert sorted(observation_names) == [
        "SEISMIC:123.5, 456.7",
        "SEISMIC:123.5, 460.0",
        "SEISMIC:130.0, 456.7",
    ]


def test_that_observations_exceeding_nobservations_limit_are_bundled(
    k_blob_ensemble,
):
    result = compute_waterfall_data(k_blob_ensemble, "PARAM", nobservations=2)
    observation_contributions = result.filter(
        (pl.col("type") == "contribution") & (pl.col("name") != "Residual")
    )
    assert "Other observations" in observation_contributions["name"].to_list()
    # 2 named rows + 1 bundle row
    assert len(observation_contributions) == 3


def test_that_flat_prior_uses_raw_mean_shift_as_posterior_value():
    """When prior std is below the threshold the raw mean shift is reported."""
    n_obs = 3
    k_row = np.array([0.5, -0.3, 0.2])
    obs_vals = np.array([10.0, 20.0, 30.0])
    # Simulated responses identical across realizations → S.mean == S
    simulated = np.tile([9.5, 19.5, 29.5], (5, 1)).T
    real_cols = {str(i): simulated[:, i].tolist() for i in range(5)}

    prior = MagicMock()
    prior.get_realization_mask_with_responses.return_value = np.ones(5, dtype=bool)
    prior.get_observations_and_responses.return_value = pl.DataFrame(
        {
            "response_key": ["FOPR"] * n_obs,
            "index": [str(i) for i in range(n_obs)],
            "observation_key": [f"OBS_{i}" for i in range(n_obs)],
            "observations": obs_vals.tolist(),
            "status": ["Active"] * n_obs,
            **real_cols,
        }
    )
    flat_prior_val = 5.0
    prior.load_parameters_numpy.return_value = np.full((5, 1), flat_prior_val)

    ensemble = MagicMock()
    ensemble.id = uuid.uuid4()
    ensemble.parent = uuid.uuid4()
    ensemble.load_blob_metadata.return_value = [_make_k_blob({"PARAM": 1})]
    ensemble.load_blob.return_value = _dense_k_bytes(k_row[np.newaxis, :])
    ensemble.experiment.observation_keys = [f"OBS_{i}" for i in range(n_obs)]
    ensemble.load_parameters_numpy.return_value = np.full((5, 1), flat_prior_val + 1.5)
    ensemble._storage.get_ensemble.return_value = prior

    result = compute_waterfall_data(ensemble, "PARAM")
    posterior_val = result.filter(pl.col("type") == "posterior")["value"][0]
    assert posterior_val == pytest.approx(1.5)


def test_that_k_row_offset_selects_the_correct_parameter_row():
    """With two parameters, the K row for the second parameter is used."""
    # Row 0 drives OBS_0, row 1 drives OBS_2 exclusively
    k_array = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    n_obs = 3
    n_real = 4

    obs_vals = np.array([1.0, 2.0, 3.0])
    # Simulated slightly below observed → positive innovation
    simulated = np.tile([1.5, 2.5, 3.5], (n_real, 1)).T
    real_cols = {str(i): simulated[:, i].tolist() for i in range(n_real)}

    prior = MagicMock()
    prior.get_realization_mask_with_responses.return_value = np.ones(n_real, dtype=bool)
    prior.get_observations_and_responses.return_value = pl.DataFrame(
        {
            "response_key": ["FOPR"] * n_obs,
            "index": [str(i) for i in range(n_obs)],
            "observation_key": [f"OBS_{i}" for i in range(n_obs)],
            "observations": obs_vals.tolist(),
            "status": ["Active"] * n_obs,
            **real_cols,
        }
    )
    prior.load_parameters_numpy.return_value = np.ones((n_real, 1))

    ensemble = MagicMock()
    ensemble.id = uuid.uuid4()
    ensemble.parent = uuid.uuid4()
    ensemble.load_blob_metadata.return_value = [_make_k_blob({"FIRST": 1, "SECOND": 1})]
    ensemble.load_blob.return_value = _dense_k_bytes(k_array)
    ensemble.experiment.observation_keys = [f"OBS_{i}" for i in range(n_obs)]
    ensemble.load_parameters_numpy.return_value = np.full((n_real, 1), 1.5)
    ensemble._storage.get_ensemble.return_value = prior

    result = compute_waterfall_data(ensemble, "SECOND")
    first_contribution_name = result.filter(pl.col("type") == "contribution")["name"][0]
    # SECOND's K row is [0, 0, 1] so only FOPR:2 has a non-zero contribution
    assert first_contribution_name == "FOPR:2"


def test_that_inactive_observations_are_excluded_by_status_filter():
    """Rows with status != 'Active' are filtered out before contribution computation.

    OBS_1 has a missing response in realization 0, so it gets MISSING_RESPONSE.
    """
    # The K matrix is built from active observations only, so it has 1 column
    # matching the single active observation (OBS_0) that survives the filter.
    n_real = 4
    k_array = np.array([[1.0]])  # 1 column: active observation OBS_0

    prior = MagicMock()
    prior.get_realization_mask_with_responses.return_value = np.ones(n_real, dtype=bool)
    prior.get_observations_and_responses.return_value = pl.DataFrame(
        {
            "response_key": ["FOPR", "FOPR"],
            "index": ["0", "1"],
            "observation_key": ["OBS_0", "OBS_1"],
            "observations": [10.0, 20.0],
            "0": [9.0, float("nan")],
            "1": [9.0, 19.0],
            "2": [9.0, 19.0],
            "3": [9.0, 19.0],
        }
    )
    prior.load_parameters_numpy.return_value = np.ones((n_real, 1))

    ensemble = MagicMock()
    ensemble.id = uuid.uuid4()
    ensemble.parent = uuid.uuid4()
    ensemble.load_blob_metadata.return_value = [_make_k_blob({"PARAM": 1})]
    ensemble.load_blob.return_value = _dense_k_bytes(k_array)
    ensemble.experiment.observation_keys = ["OBS_0", "OBS_1"]
    ensemble.load_parameters_numpy.return_value = np.full((n_real, 1), 1.5)
    ensemble._storage.get_ensemble.return_value = prior

    result = compute_waterfall_data(ensemble, "PARAM")
    observation_names = result.filter(pl.col("type") == "contribution")[
        "name"
    ].to_list()
    assert "FOPR:1" not in observation_names
    assert "FOPR:0" in observation_names


def test_that_enif_waterfall_scales_contributions_to_raw_parameter_units(
    tmp_path: Path,
):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        param_a = GenKwConfig(
            name="PARAM_A",
            group="G",
            distribution=NormalSettings(mean=100.0, std=50.0),
            update_strategy="global",
        )
        param_b = GenKwConfig(
            name="PARAM_B",
            group="G",
            distribution=NormalSettings(mean=0.0, std=0.01),
            update_strategy="global",
        )
        gen_data = GenDataConfig(
            keys=["RESP_Z", "RESP_A"],
            input_files=["z.txt", "a.txt"],
            has_finalized_keys=True,
            report_steps_list=[None, None],
        )
        exp = storage.create_experiment(
            name="enif_scale",
            experiment_config={
                "parameter_configuration": [
                    param_a.model_dump(mode="json"),
                    param_b.model_dump(mode="json"),
                ],
                "response_configuration": [gen_data.model_dump(mode="json")],
                "observations": [
                    {
                        "type": "general_observation",
                        "name": "OBS_Z",
                        "data": "RESP_Z",
                        "restart": 0,
                        "index": 0,
                        "value": 500.0,
                        "error": 5.0,
                    },
                    {
                        "type": "general_observation",
                        "name": "OBS_A",
                        "data": "RESP_A",
                        "restart": 0,
                        "index": 0,
                        "value": 2.0,
                        "error": 0.005,
                    },
                ],
            },
        )
        n_real = 50
        prior = storage.create_ensemble(exp.id, ensemble_size=n_real, name="prior")
        rng = np.random.default_rng(123)
        a_vals = rng.normal(100.0, 50.0, size=n_real)
        b_vals = rng.normal(0.0, 0.01, size=n_real)
        prior.save_parameters(
            pl.DataFrame(
                {
                    "realization": list(range(n_real)),
                    "PARAM_A": a_vals.tolist(),
                    "PARAM_B": b_vals.tolist(),
                }
            )
        )
        for i in range(n_real):
            prior.save_response(
                "gen_data",
                pl.DataFrame(
                    {
                        "response_key": ["RESP_Z", "RESP_A"],
                        "report_step": pl.Series([0, 0], dtype=pl.UInt16),
                        "index": pl.Series([0, 0], dtype=pl.UInt16),
                        "values": pl.Series(
                            [
                                3.0 * a_vals[i] + rng.normal(0, 1.0),
                                100.0 * b_vals[i] + rng.normal(0, 0.001),
                            ],
                            dtype=pl.Float32,
                        ),
                    }
                ),
                i,
            )
        posterior = storage.create_ensemble(
            exp.id,
            ensemble_size=n_real,
            name="posterior",
            iteration=1,
            prior_ensemble=prior,
        )

        def save_matrix_blob(event: AnalysisEvent) -> None:
            if isinstance(event, AnalysisMatrixEvent):
                posterior.save_blob(event)

        enif_update(
            prior_storage=prior,
            posterior_storage=posterior,
            observations=["OBS_Z", "OBS_A"],
            parameters=["PARAM_A", "PARAM_B"],
            random_seed=42,
            progress_callback=save_matrix_blob,
        )

        wf_a = compute_waterfall_data(posterior, "PARAM_A")
        post_a = wf_a.filter(pl.col("type") == "posterior")["value"][0]
        contrib_a = wf_a.filter(pl.col("name") == "RESP_Z:0, 0")["value"][0]
        assert contrib_a == pytest.approx(post_a, rel=0.05)

        wf_b = compute_waterfall_data(posterior, "PARAM_B")
        post_b = wf_b.filter(pl.col("type") == "posterior")["value"][0]
        contrib_b = wf_b.filter(pl.col("name") == "RESP_A:0, 0")["value"][0]
        assert contrib_b == pytest.approx(post_b, rel=0.05)


def test_that_enif_waterfall_sorts_observations_to_match_kalman_gain_columns(
    tmp_path: Path,
):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        param_a = GenKwConfig(
            name="PARAM_A",
            group="G",
            distribution=NormalSettings(mean=10.0, std=1.0),
            update_strategy="global",
        )
        gen_data = GenDataConfig(
            keys=["G_RESP"],
            input_files=["g.txt"],
            has_finalized_keys=True,
            report_steps_list=[None],
        )
        summary = SummaryConfig(
            input_files=["CASE.UNSMRY"],
            keys=["FOPR"],
            has_finalized_keys=True,
        )
        exp = storage.create_experiment(
            name="enif_order",
            experiment_config={
                "parameter_configuration": [param_a.model_dump(mode="json")],
                "response_configuration": [
                    summary.model_dump(mode="json"),
                    gen_data.model_dump(mode="json"),
                ],
                "observations": [
                    {
                        "type": "summary_observation",
                        "name": "Z_SUM",
                        "key": "FOPR",
                        "date": "2020-01-02",
                        "value": 100.0,
                        "error": 1.0,
                    },
                    {
                        "type": "general_observation",
                        "name": "A_GEN",
                        "data": "G_RESP",
                        "restart": 0,
                        "index": 0,
                        "value": 10.0,
                        "error": 1.0,
                    },
                ],
            },
        )
        n_real = 40
        prior = storage.create_ensemble(exp.id, ensemble_size=n_real, name="prior")
        rng = np.random.default_rng(7)
        a_vals = rng.normal(10.0, 1.0, size=n_real)
        prior.save_parameters(
            pl.DataFrame(
                {"realization": list(range(n_real)), "PARAM_A": a_vals.tolist()}
            )
        )
        for i in range(n_real):
            prior.save_response(
                "summary",
                pl.DataFrame(
                    {
                        "response_key": ["FOPR"],
                        "time": pl.Series(["2020-01-02"]).str.to_datetime(
                            time_unit="ms"
                        ),
                        "values": pl.Series(
                            [5.0 * a_vals[i] + rng.normal(0, 0.1)],
                            dtype=pl.Float32,
                        ),
                    }
                ),
                i,
            )
            prior.save_response(
                "gen_data",
                pl.DataFrame(
                    {
                        "response_key": ["G_RESP"],
                        "report_step": pl.Series([0], dtype=pl.UInt16),
                        "index": pl.Series([0], dtype=pl.UInt16),
                        "values": pl.Series([rng.normal(0, 1.0)], dtype=pl.Float32),
                    }
                ),
                i,
            )
        posterior = storage.create_ensemble(
            exp.id,
            ensemble_size=n_real,
            name="posterior",
            iteration=1,
            prior_ensemble=prior,
        )

        def save_matrix_blob(event: AnalysisEvent) -> None:
            if isinstance(event, AnalysisMatrixEvent):
                posterior.save_blob(event)

        enif_update(
            prior_storage=prior,
            posterior_storage=posterior,
            observations=["Z_SUM", "A_GEN"],
            parameters=["PARAM_A"],
            random_seed=42,
            progress_callback=save_matrix_blob,
        )

        wf = compute_waterfall_data(posterior, "PARAM_A")
        post_val = wf.filter(pl.col("type") == "posterior")["value"][0]
        fopr_val = wf.filter(pl.col("name").str.starts_with("FOPR:"))["value"][0]
        noise_val = wf.filter(pl.col("name") == "G_RESP:0, 0")["value"][0]
        assert fopr_val == pytest.approx(post_val, rel=0.05)
        assert abs(noise_val) < 0.05 * abs(post_val)


def test_that_enif_waterfall_excludes_observations_with_missing_responses(
    tmp_path: Path,
):
    with open_storage(tmp_path / "storage", mode="w") as storage:
        param_a = GenKwConfig(
            name="PARAM_A",
            group="G",
            distribution=NormalSettings(mean=100.0, std=50.0),
            update_strategy="global",
        )
        gen_data = GenDataConfig(
            keys=["RESP_1", "RESP_2"],
            input_files=["r1.txt", "r2.txt"],
            has_finalized_keys=True,
            report_steps_list=[None, None],
        )
        exp = storage.create_experiment(
            name="enif_missing",
            experiment_config={
                "parameter_configuration": [param_a.model_dump(mode="json")],
                "response_configuration": [gen_data.model_dump(mode="json")],
                "observations": [
                    {
                        "type": "general_observation",
                        "name": "OBS_1",
                        "data": "RESP_1",
                        "restart": 0,
                        "index": 0,
                        "value": 500.0,
                        "error": 5.0,
                    },
                    {
                        "type": "general_observation",
                        "name": "OBS_2",
                        "data": "RESP_2",
                        "restart": 0,
                        "index": 0,
                        "value": 200.0,
                        "error": 5.0,
                    },
                ],
            },
        )
        n_real = 30
        prior = storage.create_ensemble(exp.id, ensemble_size=n_real, name="prior")
        rng = np.random.default_rng(123)
        a_vals = rng.normal(100.0, 50.0, size=n_real)
        prior.save_parameters(
            pl.DataFrame(
                {"realization": list(range(n_real)), "PARAM_A": a_vals.tolist()}
            )
        )
        for i in range(n_real):
            v2 = float("nan") if i == 0 else float(2.0 * a_vals[i] + rng.normal(0, 1.0))
            prior.save_response(
                "gen_data",
                pl.DataFrame(
                    {
                        "response_key": ["RESP_1", "RESP_2"],
                        "report_step": pl.Series([0, 0], dtype=pl.UInt16),
                        "index": pl.Series([0, 0], dtype=pl.UInt16),
                        "values": pl.Series(
                            [3.0 * a_vals[i] + rng.normal(0, 1.0), v2],
                            dtype=pl.Float32,
                        ),
                    }
                ),
                i,
            )
        posterior = storage.create_ensemble(
            exp.id,
            ensemble_size=n_real,
            name="posterior",
            iteration=1,
            prior_ensemble=prior,
        )

        def save_matrix_blob(event: AnalysisEvent) -> None:
            if isinstance(event, AnalysisMatrixEvent):
                posterior.save_blob(event)

        enif_update(
            prior_storage=prior,
            posterior_storage=posterior,
            observations=["OBS_1", "OBS_2"],
            parameters=["PARAM_A"],
            random_seed=42,
            progress_callback=save_matrix_blob,
        )

        wf = compute_waterfall_data(posterior, "PARAM_A")
        assert not wf.is_empty()
        contrib_names = wf.filter(pl.col("type") == "contribution")["name"].to_list()
        assert "RESP_1:0, 0" in contrib_names
        assert "RESP_2:0, 0" not in contrib_names
