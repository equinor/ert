import logging
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from resdata.summary import Summary

from ert.config import ErtConfig
from ert.run_models._create_runpath import create_runpath
from ert.runpaths import Runpaths
from ert.storage.local_ensemble import (
    RealizationStorageState,
    load_parameters_and_responses_from_runpath,
)


@pytest.fixture
async def setup_case(storage, use_tmpdir, run_args):
    async def func(config_text):
        ert_config = ErtConfig.from_file_contents(config_text)
        prior_ensemble = storage.create_ensemble(
            storage.create_experiment(
                experiment_config={
                    "response_configuration": [
                        rc.model_dump(mode="json")
                        for rc in ert_config.ensemble_config.response_configuration
                    ],
                }
            ),
            name="prior",
            ensemble_size=ert_config.runpath_config.num_realizations,
        )
        await create_runpath(
            run_args=run_args(ert_config, prior_ensemble),
            ensemble=prior_ensemble,
            user_config_file=ert_config.user_config_file,
            env_vars=ert_config.env_vars,
            env_pr_fm_step=ert_config.env_pr_fm_step,
            forward_model_steps=ert_config.forward_model_steps,
            substitutions=ert_config.substitutions,
            parameters_file="parameters",
            end_event=threading.Event(),
            runpaths=Runpaths.from_config(ert_config),
        )
        return prior_ensemble

    return func


def run_simulator(time_step_count, start_date) -> Summary:
    summary = Summary.writer("SNAKE_OIL_FIELD", start_date, 10, 10, 10)

    summary.add_variable("FOPR", unit="SM3/DAY")
    summary.add_variable("FOPRH", unit="SM3/DAY")

    summary.add_variable("WOPR", wgname="OP1", unit="SM3/DAY")
    summary.add_variable("WOPRH", wgname="OP1", unit="SM3/DAY")

    mini_step_count = 10
    for report_step in range(time_step_count):
        for mini_step in range(mini_step_count):
            t_step = summary.add_t_step(
                report_step + 1, sim_days=report_step * mini_step_count + mini_step
            )
            t_step["FOPR"] = 1
            t_step["WOPR:OP1"] = 2
            t_step["FOPRH"] = 3
            t_step["WOPRH:OP1"] = 4

    return summary


async def test_that_loading_from_runpath_marks_realization_as_having_responses(
    setup_case,
):
    prior_ensemble = await setup_case(
        """\
        NUM_REALIZATIONS 2
        GEN_DATA RESPONSE RESULT_FILE:response_%d.out REPORT_STEPS:0
        """
    )
    runpath = Path("simulations/realization-0/iter-0/")
    (runpath / "response_0.out").write_text("1\n2\n3", encoding="utf-8")

    loaded = load_parameters_and_responses_from_runpath(
        str(runpath), prior_ensemble, [0]
    )

    assert loaded == 1
    assert prior_ensemble.get_realization_mask_with_responses().tolist() == [
        True,
        False,
    ]


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.parametrize(
    ("summary_configuration", "expected"),
    [
        pytest.param(
            "",
            (1, None),
            id=(
                "Checking that we are able to successfully load "
                "from forward model with eclipse case even though "
                "there is no eclipse file in the run path. This is "
                "because no SUMMARY is added to the config"
            ),
        ),
        pytest.param(
            "SUMMARY *",
            (0, "Could not find any summary file"),
            id=(
                "Check that loading fails if we have configured"
                "SUMMARY but no summary is available in the run path"
            ),
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:Config contains a SUMMARY key")
async def test_load_forward_model_summary(
    summary_configuration, storage, expected, caplog, run_args
):
    # Create refcase
    ecl_sum = run_simulator(1, datetime(2014, 9, 10))  # ruff: ignore[call-datetime-without-tzinfo]
    ecl_sum.fwrite()

    ert_config = ErtConfig.from_file_contents(
        f"""
        NUM_REALIZATIONS 1
        ECLBASE SNAKE_OIL_FIELD
        REFCASE SNAKE_OIL_FIELD
        {summary_configuration}
        """
    )
    experiment_id = storage.create_experiment(
        experiment_config={
            "response_configuration": [
                rc.model_dump(mode="json")
                for rc in ert_config.ensemble_config.response_configuration
            ]
        }
    )
    prior_ensemble = storage.create_ensemble(
        experiment_id, name="prior", ensemble_size=100
    )

    await create_runpath(
        run_args=run_args(ert_config, prior_ensemble),
        ensemble=prior_ensemble,
        user_config_file=ert_config.user_config_file,
        env_vars=ert_config.env_vars,
        env_pr_fm_step=ert_config.env_pr_fm_step,
        forward_model_steps=ert_config.forward_model_steps,
        substitutions=ert_config.substitutions,
        parameters_file="parameters",
        end_event=threading.Event(),
        runpaths=Runpaths.from_config(ert_config),
    )
    with caplog.at_level(logging.ERROR):
        loaded = load_parameters_and_responses_from_runpath(
            ert_config.runpath_config.runpath_format_string, prior_ensemble, [0]
        )
    expected_loaded, expected_log_message = expected
    assert loaded == expected_loaded
    if expected_log_message:
        assert expected_log_message in "".join(caplog.messages)


async def test_load_forward_model_gen_data(setup_case):
    prior_ensemble = await setup_case(
        """\
        NUM_REALIZATIONS 1
        GEN_DATA RESPONSE RESULT_FILE:response_%d.out REPORT_STEPS:0,1
        """
    )
    runpath = Path("simulations/realization-0/iter-0/")
    (runpath / "response_0.out").write_text("1\n2\n3", encoding="utf-8")
    (runpath / "response_1.out").write_text("4\n5\n5", encoding="utf-8")
    (runpath / "response_0.out_active").write_text("1\n0\n1", encoding="utf-8")

    load_parameters_and_responses_from_runpath(str(runpath), prior_ensemble, [0])
    df = prior_ensemble.load_responses("gen_data", (0,))
    filter_cond = pl.col("report_step").eq(0), pl.col("values").is_not_nan()
    assert df.filter(filter_cond)["values"].to_list() == [1.0, 3.0]


async def test_single_valued_gen_data_with_active_info_is_loaded(setup_case):
    prior_ensemble = await setup_case(
        """\
        NUM_REALIZATIONS 1
        GEN_DATA RESPONSE RESULT_FILE:response_%d.out REPORT_STEPS:0
        """
    )

    runpath = Path("simulations/realization-0/iter-0/")
    (runpath / "response_0.out").write_text("1", encoding="utf-8")
    (runpath / "response_0.out_active").write_text("1", encoding="utf-8")

    load_parameters_and_responses_from_runpath(str(runpath), prior_ensemble, [0])
    df = prior_ensemble.load_responses("RESPONSE", (0,))
    assert df["values"].to_list() == [1.0]


async def test_that_all_deactivated_values_are_loaded(setup_case):
    prior_ensemble = await setup_case(
        """\
        NUM_REALIZATIONS 1
        GEN_DATA RESPONSE RESULT_FILE:response_%d.out REPORT_STEPS:0
        """
    )

    runpath = Path("simulations/realization-0/iter-0/")
    (runpath / "response_0.out").write_text("-1", encoding="utf-8")
    (runpath / "response_0.out_active").write_text("0", encoding="utf-8")

    load_parameters_and_responses_from_runpath(str(runpath), prior_ensemble, [0])
    response = prior_ensemble.load_responses("RESPONSE", (0,))
    assert np.isnan(response[0]["values"].to_list())
    assert len(response) == 1


@pytest.mark.usefixtures("use_tmpdir")
async def test_loading_gen_data_without_restart(storage, run_args):
    ert_config = ErtConfig.from_file_contents(
        """\
        NUM_REALIZATIONS 1
        GEN_DATA RESPONSE RESULT_FILE:response.out
        """
    )
    prior_ensemble = storage.create_ensemble(
        storage.create_experiment(
            experiment_config={
                "response_configuration": [
                    rc.model_dump(mode="json")
                    for rc in ert_config.ensemble_config.response_configuration
                ],
            }
        ),
        name="prior",
        ensemble_size=ert_config.runpath_config.num_realizations,
    )

    await create_runpath(
        run_args=run_args(ert_config, prior_ensemble),
        ensemble=prior_ensemble,
        user_config_file=ert_config.user_config_file,
        env_vars=ert_config.env_vars,
        env_pr_fm_step=ert_config.env_pr_fm_step,
        forward_model_steps=ert_config.forward_model_steps,
        substitutions=ert_config.substitutions,
        parameters_file="parameters",
        end_event=threading.Event(),
        runpaths=Runpaths.from_config(ert_config),
    )
    runpath = Path("simulations/realization-0/iter-0/")
    (runpath / "response.out").write_text("1\n2\n3", encoding="utf-8")
    (runpath / "response.out_active").write_text("1\n0\n1", encoding="utf-8")

    load_parameters_and_responses_from_runpath(str(runpath), prior_ensemble, [0])
    df = prior_ensemble.load_responses("RESPONSE", (0,))
    df_no_nans = df.filter(pl.col("values").is_not_nan())
    assert df_no_nans["values"].to_list() == [1.0, 3.0]


@pytest.mark.usefixtures("use_tmpdir")
async def test_that_the_states_are_set_correctly(storage):
    """
    When creating a new ensemble and loading results manually (load_from_forward_model)
    we expect only summary and gen_data to be copied and not parameters.
    """
    Path("template.txt").write_text("MY_KEYWORD <MY_KEYWORD>", encoding="utf-8")
    Path("prior.txt").write_text("MY_KEYWORD NORMAL 0 1", encoding="utf-8")
    ert_config = ErtConfig.from_file_contents(
        """\
        NUM_REALIZATIONS 1
        GEN_KW KW_NAME template.txt kw.txt prior.txt
        GEN_DATA RESPONSE RESULT_FILE:response_%d.out REPORT_STEPS:0
        """
    )
    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [
                pc.model_dump(mode="json")
                for pc in ert_config.ensemble_config.parameter_configuration
            ],
            "response_configuration": [
                rc.model_dump(mode="json")
                for rc in ert_config.ensemble_config.response_configuration
            ],
        }
    )
    runpath = Path("simulations/realization-0/iter-0/")
    runpath.mkdir(parents=True)
    (runpath / "response_0.out").write_text("1\n2\n3", encoding="utf-8")
    new_ensemble = storage.create_ensemble(experiment, ensemble_size=1)

    load_parameters_and_responses_from_runpath(str(runpath), new_ensemble, [0])

    assert all(
        RealizationStorageState.PARAMETERS_LOADED not in state
        for state in new_ensemble.get_ensemble_state()
    )

    assert new_ensemble.has_data()


@pytest.mark.parametrize("itr", [None, 0, 1, 2, 3])
@pytest.mark.usefixtures("use_tmpdir")
async def test_loading_from_any_available_iter(storage, run_args, itr):
    ert_config = ErtConfig.from_file_contents(
        """\
        NUM_REALIZATIONS 1
        GEN_DATA RESPONSE RESULT_FILE:response.out
        """
    )
    prior_ensemble = storage.create_ensemble(
        storage.create_experiment(
            experiment_config={
                "response_configuration": [
                    rc.model_dump(mode="json")
                    for rc in ert_config.ensemble_config.response_configuration
                ],
            }
        ),
        name="prior",
        ensemble_size=ert_config.runpath_config.num_realizations,
        iteration=itr if itr is not None else 0,
    )

    await create_runpath(
        run_args=run_args(ert_config, prior_ensemble),
        ensemble=prior_ensemble,
        user_config_file=ert_config.user_config_file,
        env_vars=ert_config.env_vars,
        env_pr_fm_step=ert_config.env_pr_fm_step,
        forward_model_steps=ert_config.forward_model_steps,
        substitutions=ert_config.substitutions,
        parameters_file="parameters",
        end_event=threading.Event(),
        runpaths=Runpaths.from_config(ert_config),
    )
    runpath = Path(f"simulations/realization-0/iter-{itr if itr is not None else 0}/")
    (runpath / "response.out").write_text("1\n2\n3", encoding="utf-8")
    (runpath / "response.out_active").write_text("1\n0\n1", encoding="utf-8")

    runpath_format = str(
        Path(
            f"simulations/realization-<IENS>/iter-{itr if itr is not None else 0}"
        ).resolve()
    )
    load_parameters_and_responses_from_runpath(runpath_format, prior_ensemble, [0])
    df = prior_ensemble.load_responses("RESPONSE", (0,))
    df_no_nans = df.filter(pl.col("values").is_not_nan())
    assert df_no_nans["values"].to_list() == [1.0, 3.0]
