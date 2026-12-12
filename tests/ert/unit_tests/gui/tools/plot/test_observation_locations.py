from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from ert.field_utils import AxisOrientation, ErtboxParameters
from ert.gui.plotting.plot_api import PlotApi
from ert.gui.plotting.utils.observation_locations import transform_observation_locations


@pytest.mark.parametrize(
    (
        "east",
        "north",
        "ertbox_params",
        "result_loc",
    ),
    [
        pytest.param(
            [1, 2],
            [0, 0],
            ErtboxParameters(
                origin=(1000.0, 1000.0),
                rotation_angle=0.0,
                nx=10,
                ny=10,
                nz=10,
                axis_orientation=AxisOrientation.LEFT_HANDED,
            ),
            None,
            id="Observations outside the field (left-handed)",
        ),
        pytest.param(
            [1, 2],
            [2, 2],
            ErtboxParameters(
                origin=(1.0, 1.0),
                rotation_angle=0.0,
                nx=10,
                ny=10,
                nz=10,
                axis_orientation=AxisOrientation.LEFT_HANDED,
            ),
            (np.array([0.0, 1.0], dtype=np.float32), np.array([1.0, 1.0])),
            id="Observations inside the field (left-handed)",
        ),
        pytest.param(
            [1, 2],
            [2, 2],
            ErtboxParameters(
                origin=(1.0, 1.0),
                rotation_angle=0.0,
                nx=10,
                ny=10,
                nz=10,
                axis_orientation=AxisOrientation.RIGHT_HANDED,
            ),
            (np.array([0.0, 1.0], dtype=np.float32), np.array([9.0, 9.0])),
            id="Observations inside the field (right-handed)",
        ),
    ],
)
def test_that_transform_observation_locations_handles_different_cases(
    east, north, ertbox_params, result_loc
):
    df = pd.DataFrame({"east": east, "north": north})
    result = transform_observation_locations(df, ertbox_params)
    if result is None:
        assert result_loc is None
    else:
        assert result_loc is not None
        expected_x, expected_y = result_loc
        assert np.array_equal(result.x, expected_x)
        assert np.array_equal(result.y, expected_y)


def test_that_observation_locations_are_merged_across_experiments():
    client = MagicMock()
    client.experiments.return_value = [{"id": "a"}, {"id": "b"}]
    client.experiment_observations.side_effect = lambda experiment_id: (
        [
            {"east": [1.0, 2.0], "north": [3.0, 4.0], "radius": [None, 5.0]},
            {"east": [6.0], "north": [7.0], "radius": [8.0]},
        ]
        if experiment_id == "a"
        else []
    )
    api = PlotApi.__new__(PlotApi)
    api._client = client

    first = api.observation_locations()

    assert first["east"].tolist() == [2.0, 6.0]
    assert first["north"].tolist() == [4.0, 7.0]
    assert first["radius"].tolist() == [5.0, 8.0]
