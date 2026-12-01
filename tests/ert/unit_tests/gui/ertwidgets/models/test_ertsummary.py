from unittest.mock import MagicMock

import pytest

from ert.gui.ertwidgets import ErtSummary


def test_getForwardModels():
    ert_mock = MagicMock()
    ert_mock.forward_model_step_name_list.return_value = [
        "forward_model_1",
        "forward_model_2",
    ]
    assert ErtSummary(ert_mock).getForwardModels() == [
        "forward_model_1",
        "forward_model_2",
    ]


@pytest.mark.filterwarnings("ignore:Config contains a SUMMARY key")
def test_snake_oil(snake_oil_case):
    summary = ErtSummary(snake_oil_case)

    assert summary.getForwardModels() == [
        "SNAKE_OIL_SIMULATOR",
        "SNAKE_OIL_NPV",
        "SNAKE_OIL_DIFF",
    ]

    assert summary.getObservations() == [
        {"observation_key": "WOPR_OP1_108", "count": 1},
        {"observation_key": "WOPR_OP1_144", "count": 1},
        {"observation_key": "WOPR_OP1_190", "count": 1},
        {"observation_key": "WOPR_OP1_36", "count": 1},
        {"observation_key": "WOPR_OP1_72", "count": 1},
        {"observation_key": "WOPR_OP1_9", "count": 1},
        {"observation_key": "WPR_DIFF_1", "count": 4},
    ]
