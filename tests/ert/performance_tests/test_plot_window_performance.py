from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import polars as pl

from ert.config import GenDataConfig, SummaryConfig
from ert.gui.plotting.plot_api import PlotApi
from ert.storage import open_storage


def test_that_building_observation_locations_for_many_observations_is_fast(
    benchmark,
):
    num_experiments = 2
    num_observations = 7000
    rng = np.random.default_rng(0)
    observations = [
        {
            "east": rng.uniform(0, 1000, 2).tolist(),
            "north": rng.uniform(0, 1000, 2).tolist(),
            "radius": [None, 10.0],
        }
        for _ in range(num_observations)
    ]
    client = MagicMock()
    client.experiments.return_value = [{"id": str(i)} for i in range(num_experiments)]
    client.experiment_observations.return_value = observations
    api = PlotApi(Path(), ert_client=client)

    locations = benchmark(api.observation_locations)

    assert len(locations) == num_experiments * num_observations


def test_that_building_response_key_definitions_for_many_gen_data_keys_is_fast(
    benchmark,
):
    num_keys = 2000
    gen_data_config = GenDataConfig(
        keys=[f"GEN_{i}" for i in range(num_keys)],
        report_steps_list=[[0, 1]] * num_keys,
    )
    client = MagicMock()
    client.experiments.return_value = [
        {
            "name": "experiment",
            "ensemble_ids": ["ensemble"],
            "responses": {"gen_data": gen_data_config.model_dump(mode="json")},
            "observations": {},
        }
    ]

    def fresh_api() -> tuple[tuple[PlotApi], dict[str, object]]:
        return (PlotApi(Path(), ert_client=client),), {}

    key_defs = benchmark.pedantic(
        lambda api: api.responses_api_key_defs, setup=fresh_api, rounds=10
    )

    assert len(key_defs) == num_keys * 2


def test_that_loading_one_summary_key_from_many_keys_is_fast(benchmark, tmp_path):
    num_keys, num_steps, realizations = 2000, 200, tuple(range(5))
    times = pl.Series(
        [datetime(2000, 1, 1) + timedelta(days=i) for i in range(num_steps)]  # ruff: ignore[call-datetime-without-tzinfo]
    ).dt.cast_time_unit("ms")
    summary = pl.DataFrame(
        {
            "response_key": np.repeat(
                [f"KEY_{i}" for i in range(num_keys)], num_steps
            ).tolist(),
            "time": pl.concat([times] * num_keys),
            "values": pl.Series(
                np.random.default_rng(0).random(num_keys * num_steps),
                dtype=pl.Float32,
            ),
        }
    ).sort("time")
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "response_configuration": [
                    SummaryConfig(keys=["*"], input_files=["not_relevant"]).model_dump(
                        mode="json"
                    )
                ]
            }
        )
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=len(realizations), iteration=0, name="prior"
        )
        for realization in realizations:
            ensemble.save_response("summary", summary.clone(), realization)

        loaded = benchmark(ensemble.load_responses, "KEY_1000", realizations)

    assert len(loaded) == num_steps * len(realizations)
