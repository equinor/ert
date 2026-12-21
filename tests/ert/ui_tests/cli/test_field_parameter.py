import logging
import stat
import warnings
from pathlib import Path
from textwrap import dedent

import numpy as np
import polars as pl
import pytest
import resfo
import xtgeo
from polars.testing import assert_frame_equal

from ert.analysis import build_strategy_map, smoother_update
from ert.config import ErtConfig, ObservationSettings
from ert.mode_definitions import ES_MDA_MODE
from ert.storage import open_storage
from ert.storage.blob_data import BlobType, MatrixStorageData
from tests.ert.utils import local_max_running

from .run_cli import run_cli

ENIF_HEAT_SNAPSHOT_ABS_TOL = 0.011


@pytest.mark.xdist_group(name="uses_heat_equation_storage")
def test_field_param_update_using_heat_equation_enif(
    symlinked_heat_equation_storage_enif,
):
    config = symlinked_heat_equation_storage_enif
    with open_storage(config.ens_path, mode="r") as storage:
        experiment = storage.get_experiment_by_name("enif")
        prior = experiment.get_ensemble_by_name("iter-0")
        posterior = experiment.get_ensemble_by_name("iter-1")

        prior_result = prior.load_parameters("COND")["values"]

        param_config = config.ensemble_config.parameter_configs["COND"]
        assert len(prior_result.x) == param_config.nx
        assert len(prior_result.y) == param_config.ny
        assert len(prior_result.z) == param_config.nz

        posterior_result = posterior.load_parameters("COND")["values"]
        assert posterior_result.dtype == np.float32

        # Verify that EnIF matrix blobs are stored on the posterior ensemble
        n_cond = param_config.nx * param_config.ny * param_config.nz
        n_params = n_cond + 2  # + INIT_TEMP_SCALE + CORR_LENGTH
        n_obs = len(experiment.observations["summary"])

        matrix_blobs = posterior.load_blob_metadata(BlobType.MATRIX)
        blob_by_name = {m.name: m for m in matrix_blobs}
        assert set(blob_by_name) == {"H", "Prec_u", "Prec_eps", "K"}

        h = blob_by_name["H"]
        assert isinstance(h.blob_info, MatrixStorageData)
        assert h.blob_info.sparse
        assert h.blob_info.shape == (n_obs, n_params)
        assert h.file_type == "application/x-npz"
        assert h.blob_info.update_algorithm == "enif"
        assert len(posterior.load_blob(h.uri)) == h.file_size

        prec_u = blob_by_name["Prec_u"]
        assert isinstance(prec_u.blob_info, MatrixStorageData)
        assert prec_u.blob_info.sparse
        assert prec_u.blob_info.shape == (n_params, n_params)
        assert prec_u.file_type == "application/x-npz"
        assert prec_u.blob_info.update_algorithm == "enif"
        assert len(posterior.load_blob(prec_u.uri)) == prec_u.file_size

        prec_eps = blob_by_name["Prec_eps"]
        assert isinstance(prec_eps.blob_info, MatrixStorageData)
        assert prec_eps.blob_info.sparse
        assert prec_eps.blob_info.shape == (n_obs, n_obs)
        assert prec_eps.file_type == "application/x-npz"
        assert prec_eps.blob_info.update_algorithm == "enif"
        assert len(posterior.load_blob(prec_eps.uri)) == prec_eps.file_size

        k = blob_by_name["K"]
        assert isinstance(k.blob_info, MatrixStorageData)
        assert not k.blob_info.sparse
        assert k.blob_info.shape == (n_params, n_obs)
        assert k.file_type == "application/x-npy"
        assert k.blob_info.update_algorithm == "enif"
        assert len(posterior.load_blob(k.uri)) == k.file_size

        obs_blobs = posterior.load_blob_metadata(BlobType.OBSERVATION_REPORT)
        assert len(obs_blobs) == 1
        assert obs_blobs[0].file_type == "application/parquet"
        assert obs_blobs[0].file_size > 0

    # Check that fields in the runpath are different between iterations
    cond_iter0 = resfo.read("simulations/realization-0/iter-0/cond.bgrdecl")[0][1]
    cond_iter1 = resfo.read("simulations/realization-0/iter-1/cond.bgrdecl")[0][1]
    assert (cond_iter0 != cond_iter1).all()


@pytest.mark.xdist_group(name="uses_heat_equation_storage")
@pytest.mark.snapshot_test
def test_field_param_update_using_heat_equation_enif_snapshot(
    symlinked_heat_equation_storage_enif, snapshot, request
):
    config = symlinked_heat_equation_storage_enif
    with open_storage(config.ens_path, mode="r") as storage:
        experiment = storage.get_experiment_by_name("enif")
        prior = experiment.get_ensemble_by_name("iter-0")
        posterior = experiment.get_ensemble_by_name("iter-1")

        prior_result = prior.load_parameters("COND")["values"]

        param_config = config.ensemble_config.parameter_configs["COND"]
        assert len(prior_result.x) == param_config.nx
        assert len(prior_result.y) == param_config.ny
        assert len(prior_result.z) == param_config.nz

        data = []
        for i, ens in enumerate([prior, posterior]):
            field_data = ens.load_parameters("COND")
            field_df = pl.from_pandas(
                field_data.to_dataframe().reset_index()
            ).with_columns(pl.lit(i).alias("iteration"))
            field_df = field_df.with_columns(pl.col(pl.Float64).cast(pl.Float32))
            data.append(
                field_df.select("iteration", "realizations", "x", "y", "z", "values")
            )

        result = pl.concat(data)
        result = result.sort(["iteration", "realizations", "x", "y", "z"])
        result = result.pivot(on=["realizations"], values="values")
        index_columns = ["iteration", "x", "y", "z"]
        realization_columns = sorted(
            (column for column in result.columns if column not in index_columns),
            key=int,
        )

        snapshot_name = "enif_heat_snapshot.csv"
        actual = result.select(index_columns + realization_columns)
        if bool(request.config.getoption("--snapshot-update")):
            snapshot.assert_match(
                actual.write_csv(float_precision=2),
                snapshot_name,
            )

        expected = pl.read_csv(Path(snapshot.snapshot_dir, snapshot_name))
        assert actual.columns == expected.columns
        assert_frame_equal(
            actual.select(index_columns),
            expected.select(index_columns),
            check_dtypes=False,
            check_exact=True,
        )

        actual_values = actual.select(realization_columns).to_numpy()
        expected_values = expected.select(realization_columns).to_numpy()
        max_abs_diff = np.max(np.abs(actual_values - expected_values))
        np.testing.assert_allclose(
            actual_values,
            expected_values,
            rtol=0,
            atol=ENIF_HEAT_SNAPSHOT_ABS_TOL,
            err_msg=f"Maximum absolute snapshot drift: {max_abs_diff}",
        )


@pytest.mark.xdist_group(name="uses_heat_equation_storage")
def test_field_param_update_using_heat_equation(symlinked_heat_equation_storage_es):
    config = symlinked_heat_equation_storage_es
    with open_storage(config.ens_path, mode="r") as storage:
        experiment = storage.get_experiment_by_name("es-mda")
        prior = experiment.get_ensemble_by_name("iter-0")
        posterior = experiment.get_ensemble_by_name("iter-1")

        prior_result = prior.load_parameters("COND")["values"]

        param_config = config.ensemble_config.parameter_configs["COND"]
        assert len(prior_result.x) == param_config.nx
        assert len(prior_result.y) == param_config.ny
        assert len(prior_result.z) == param_config.nz

        posterior_result = posterior.load_parameters("COND")["values"]
        assert posterior_result.dtype == np.float32
        prior_covariance = np.cov(
            prior_result.values.reshape(
                prior.ensemble_size, param_config.nx * param_config.ny * param_config.nz
            ),
            rowvar=False,
        )
        posterior_covariance = np.cov(
            posterior_result.values.reshape(
                posterior.ensemble_size,
                param_config.nx * param_config.ny * param_config.nz,
            ),
            rowvar=False,
        )
        # Check that generalized variance is reduced by update step.
        assert np.trace(prior_covariance) > np.trace(posterior_covariance)

    # Check that fields in the runpath are different between iterations
    cond_iter0 = resfo.read("simulations/realization-0/iter-0/cond.bgrdecl")[0][1]
    cond_iter1 = resfo.read("simulations/realization-0/iter-1/cond.bgrdecl")[0][1]
    assert (cond_iter0 != cond_iter1).all()


@pytest.mark.usefixtures("use_site_configurations_with_no_queue_options")
def test_field_parameter_persistence_to_grdecl(tmpdir):
    """Test that FIELD parameters in GRDECL format are correctly persisted
    and updated by the ensemble smoother.

    Uses a polynomial forward model with three field-cell coefficients.
    Verifies that the posterior has reduced uncertainty (smaller covariance
    determinant), that field files differ between iterations, and that
    the written GRDECL files have correct shape with no NaN values.
    """
    with tmpdir.as_cwd():
        config = dedent(
            f"""
            NUM_REALIZATIONS 5
            QUEUE_OPTION LOCAL MAX_RUNNING {local_max_running()}
            RANDOM_SEED 1234
            OBS_CONFIG observations
            FIELD MY_PARAM PARAMETER my_param.grdecl \
                INIT_FILES:my_param.grdecl FORWARD_INIT:True
            GRID MY_EGRID.EGRID
            GEN_DATA MY_RESPONSE RESULT_FILE:gen_data_%d.out \
                REPORT_STEPS:0
            INSTALL_JOB poly_eval POLY_EVAL
            FORWARD_MODEL poly_eval
        """
        )
        with Path("config.ert").open("w", encoding="utf-8") as fh:
            fh.writelines(config)

        realizations = 5
        NCOL = 123
        NROW = 111
        NLAY = 6
        grid = xtgeo.create_box_grid(dimension=(NCOL, NROW, NLAY))

        grid.to_file("MY_EGRID.EGRID", "egrid")

        forward_model = Path("forward_model")
        forward_model.write_text(
            dedent(
                f"""#!/usr/bin/env python
import xtgeo
import numpy as np
import os
if __name__ == "__main__":
    if not os.path.exists("my_param.grdecl"):
        seed = int(os.environ.get("_ERT_REALIZATION_NUMBER", 0))
        rng = np.random.default_rng(seed)
        values = rng.standard_normal({NCOL}*{NROW}*{NLAY})
        with open("my_param.grdecl", "w") as fout:
            fout.write("MY_PARAM\\n")
            fout.write(" ".join([str(val) for val in values]) + " /\\n")
    with open("my_param.grdecl", "r") as fin:
        for line_nr, line in enumerate(fin):
            if line_nr == 1:
                a, b, c, *_ = line.split()
    output = [float(a) * x**2 + float(b) * x + float(c) for x in range(10)]
    with open("gen_data_0.out", "w", encoding="utf-8") as f:
        f.write("\\n".join(map(str, output)))
        """
            ),
            encoding="utf-8",
        )

        forward_model.chmod(
            forward_model.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        Path("POLY_EVAL").write_text("EXECUTABLE forward_model", encoding="utf-8")
        Path("observations").write_text(
            dedent(
                """
            GENERAL_OBSERVATION MY_OBS {
                DATA       = MY_RESPONSE;
                INDEX_LIST = 0,2,4,6,8;
                RESTART    = 0;
                OBS_FILE   = obs.txt;
            };"""
            ),
            encoding="utf-8",
        )

        Path("obs.txt").write_text(
            dedent(
                """
            2.1457049781272213 0.6
            8.769219841380755 1.4
            12.388014786122742 3.0
            25.600464531354252 5.4
            42.35204755970952 8.6"""
            ),
            encoding="utf-8",
        )

        run_cli(
            ES_MDA_MODE,
            "--single-update",
            "--disable-monitoring",
            "config.ert",
        )
        config = ErtConfig.from_file("config.ert")
        with open_storage(config.ens_path) as storage:
            experiment = storage.get_experiment_by_name("es-mda")
            prior = experiment.get_ensemble_by_name("iter-0")
            posterior = experiment.get_ensemble_by_name("iter-1")

            prior_result = prior.load_parameters("MY_PARAM", list(range(realizations)))[
                "values"
            ]
            posterior_result = posterior.load_parameters(
                "MY_PARAM", list(range(realizations))
            )["values"]

            # check the shape of internal data used in the update
            assert prior_result.shape == (5, NCOL, NROW, NLAY)
            assert posterior_result.shape == (5, NCOL, NROW, NLAY)
            assert posterior_result.dtype == np.float32

            # Only assert on the first three rows, as there are only three parameters,
            # a, b and c, the rest have no correlation to the results.
            assert np.linalg.det(
                np.cov(
                    prior_result.values.reshape(realizations, NCOL * NROW * NLAY).T[:2]
                )
            ) > np.linalg.det(
                np.cov(
                    posterior_result.values.reshape(realizations, NCOL * NROW * NLAY).T[
                        :2
                    ]
                )
            )

            # This checks that the fields in the runpath
            # are different between iterations
            assert Path("simulations/realization-0/iter-0/my_param.grdecl").read_text(
                encoding="utf-8"
            ) != Path("simulations/realization-0/iter-1/my_param.grdecl").read_text(
                encoding="utf-8"
            )

            # check shape of written data
            prop0 = xtgeo.gridproperty_from_file(
                "simulations/realization-0/iter-0/my_param.grdecl",
                fformat="grdecl",
                grid=grid,
                name="MY_PARAM",
            )
            assert len(prop0.get_npvalues1d()) == NCOL * NROW * NLAY
            assert "nan" not in Path(
                "simulations/realization-0/iter-1/my_param.grdecl"
            ).read_text(encoding="utf-8")


@pytest.mark.timeout(600)
@pytest.mark.xdist_group(name="uses_heat_equation_storage")
def test_field_param_update_using_heat_equation_zero_var_params_and_adaptive_loc(
    symlinked_heat_equation_storage_es, caplog
):
    """Test field parameter updates with zero-variance regions and adaptive
    localization.

    This test verifies the behavior of the ensemble smoother update when dealing with
    field parameters that contain regions of zero variance (constant values across all
    realizations). Such scenarios have been reported to cause performance issues and
    numerical instabilities.

    Specifically, this test:
    1. Creates a field where the first 5 layers are set to constant values (1.0)
    2. Performs a smoother update with adaptive localization
    3. Verifies expected numerical warnings are raised due to zero variance
    4. Confirms the update still reduces overall parameter uncertainty

    The test documents known limitations with adaptive localization when handling
    zero-variance regions, particularly:
    - Runtime degradation
    - Numerical warnings from division by zero
    - Cross-correlation matrix instabilities
    """
    config = symlinked_heat_equation_storage_es
    with open_storage(config.ens_path, mode="w") as storage:
        experiment = storage.get_experiment_by_name("es-mda")
        prior = experiment.get_ensemble_by_name("iter-0")
        cond = prior.load_parameters("COND")
        init_temp_scale = prior.load_parameters("INIT_TEMP_SCALE")
        corr_length = prior.load_parameters("CORR_LENGTH")

        new_experiment = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    pc.model_dump(mode="json")
                    for pc in config.ensemble_config.parameter_configuration
                ],
                "response_configuration": [
                    rc.model_dump(mode="json")
                    for rc in config.ensemble_config.response_configuration
                ],
                "observations": [
                    od.model_dump(mode="json") for od in config.observation_declarations
                ],
            },
            name="exp-zero-var",
        )
        new_prior = storage.create_ensemble(
            new_experiment,
            ensemble_size=prior.ensemble_size,
            iteration=0,
            name="prior-zero-var",
        )
        cond["values"][:, :, :5, 0] = 1.0
        for real in range(prior.ensemble_size):
            new_prior.save_parameters(cond, "COND", real)
            new_prior.save_parameters(init_temp_scale, "INIT_TEMP_SCALE", real)
            new_prior.save_parameters(corr_length, "CORR_LENGTH", real)

        # Copy responses from existing prior to new prior.
        # Note that we ideally should generate new responses by running the
        # heat equation with the modified prior where parts of the field
        # are given a constant value.
        responses = prior.load_responses("summary", tuple(range(prior.ensemble_size)))
        for realization in range(prior.ensemble_size):
            df = responses.filter(pl.col("realization") == realization)
            new_prior.save_response("summary", df, realization)

        new_posterior = storage.create_ensemble(
            new_experiment,
            ensemble_size=config.runpath_config.num_realizations,
            iteration=1,
            name="new_ensemble",
            prior_ensemble=new_prior,
        )

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")  # Ensure all warnings are always recorded
            with caplog.at_level(logging.INFO):
                es_settings = config.analysis_config.es_settings
                strategy_map = build_strategy_map(
                    parameters=config.ensemble_config.parameters,
                    param_configs=new_prior.experiment.parameter_configuration,
                    enkf_truncation=es_settings.enkf_truncation,
                    correlation_threshold=es_settings.correlation_threshold,
                )
                smoother_update(
                    new_prior,
                    new_posterior,
                    experiment.observation_keys,
                    ObservationSettings(),
                    rng=np.random.default_rng(42),
                    strategy_map=strategy_map,
                )

                # Note that this used to fail since run time and user warnings were
                # thrown because we tried updating parameters with zero variance.
                assert not record

                assert (
                    "There are 250 parameters with 0 variance that will not be updated."
                    in caplog.text
                )

        param_config = config.ensemble_config.parameter_configs["COND"]
        prior_result = new_prior.load_parameters("COND")["values"]
        posterior_result = new_posterior.load_parameters("COND")["values"]
        assert posterior_result.dtype == np.float32

        # Make sure parameters with zero variance are not updated.
        assert (
            prior_result.values[:, :, :5, 0] == posterior_result.values[:, :, :5, 0]
        ).all()

        prior_covariance = np.cov(
            prior_result.values.reshape(
                new_prior.ensemble_size,
                param_config.nx * param_config.ny * param_config.nz,
            ).T
        )
        posterior_covariance = np.cov(
            posterior_result.values.reshape(
                new_posterior.ensemble_size,
                param_config.nx * param_config.ny * param_config.nz,
            ).T
        )
        # Check that generalized variance is reduced by update step.
        assert np.trace(prior_covariance) > np.trace(posterior_covariance)


@pytest.mark.usefixtures("copy_heat_equation")
def test_forward_init_false():
    config = ErtConfig.from_file("config_forward_init_false.ert")
    run_cli(
        ES_MDA_MODE,
        "--single-update",
        "--disable-monitoring",
        "config_forward_init_false.ert",
        "--experiment-name",
        "es-test",
    )

    with open_storage(config.ens_path) as storage:
        experiment = storage.get_experiment_by_name("es-test")
        prior = experiment.get_ensemble_by_name("iter-0")
        posterior = experiment.get_ensemble_by_name("iter-1")

        param_config = config.ensemble_config.parameter_configs["COND"]

        prior_result = prior.load_parameters("COND")["values"]
        prior_covariance = np.cov(
            prior_result.values.reshape(
                prior.ensemble_size, param_config.nx * param_config.ny * param_config.nz
            ),
            rowvar=False,
        )

        posterior_result = posterior.load_parameters("COND")["values"]
        posterior_covariance = np.cov(
            posterior_result.values.reshape(
                posterior.ensemble_size,
                param_config.nx * param_config.ny * param_config.nz,
            ),
            rowvar=False,
        )

        # Check that generalized variance is reduced by update step.
        assert np.trace(prior_covariance) > np.trace(posterior_covariance)
