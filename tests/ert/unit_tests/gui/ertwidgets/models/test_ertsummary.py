from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock

import pytest

from ert.config import ErtConfig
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


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.filterwarnings("ignore:Config contains a SUMMARY key")
def test_that_ert_summary_lists_forward_models_and_observation_counts():
    Path("STEP_A").write_text("EXECUTABLE /bin/echo\n", encoding="utf-8")
    Path("STEP_B").write_text("EXECUTABLE /bin/echo\n", encoding="utf-8")
    Path("obs_data.txt").write_text("0.0 0.1\n0.1 0.2\n0.2 0.15\n", encoding="utf-8")
    Path("observations.txt").write_text(
        dedent(
            """
            SUMMARY_OBSERVATION WOPR_OP1_9
            {
                VALUE = 0.1; ERROR = 0.05; DATE = 2010-03-31; KEY = WOPR:OP1;
            };
            SUMMARY_OBSERVATION WOPR_OP1_36
            {
                VALUE = 0.7; ERROR = 0.07; DATE = 2010-12-26; KEY = WOPR:OP1;
            };
            GENERAL_OBSERVATION WPR_DIFF_1
            {
                DATA = WPR_DIFF; INDEX_LIST = 400,800,1200;
                RESTART = 199; OBS_FILE = obs_data.txt;
            };
            """
        ),
        encoding="utf-8",
    )
    Path("config.ert").write_text(
        dedent(
            """
            NUM_REALIZATIONS 1
            ECLBASE CASE
            SUMMARY *
            INSTALL_JOB STEP_A STEP_A
            INSTALL_JOB STEP_B STEP_B
            FORWARD_MODEL STEP_A
            FORWARD_MODEL STEP_B
            GEN_DATA WPR_DIFF RESULT_FILE:wpr_diff_%d.txt REPORT_STEPS:199
            OBS_CONFIG observations.txt
            """
        ),
        encoding="utf-8",
    )

    summary = ErtSummary(ErtConfig.from_file("config.ert"))

    assert summary.getForwardModels() == ["STEP_A", "STEP_B"]
    assert summary.getObservations() == [
        {"observation_key": "WOPR_OP1_36", "count": 1},
        {"observation_key": "WOPR_OP1_9", "count": 1},
        {"observation_key": "WPR_DIFF_1", "count": 3},
    ]
