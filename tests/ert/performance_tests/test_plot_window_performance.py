from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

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
