from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from ert.config import GenDataConfig
from ert.gui.plotting.plot_api import PlotApi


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
