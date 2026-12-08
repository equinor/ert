import io
import json
import logging
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp
from pydantic import ValidationError

from ert.analysis.event import (
    AnalysisCompleteEvent,
    AnalysisDataEvent,
    AnalysisErrorEvent,
    AnalysisMatrixEvent,
    DataSection,
)
from ert.config import GenKwConfig, SummaryConfig
from ert.storage import LocalExperiment, open_storage
from ert.storage.blob_data import (
    BlobStorageData,
    BlobType,
    MatrixStorageData,
    ObservationReportData,
    ScalarsData,
    UpdateStatus,
)
from ert.storage.local_ensemble import (
    _write_responses_to_storage,
)
from ert.storage.mode import ModeError


def test_that_load_scalar_keys_loads_all_parameters(tmp_path):
    """Test that load_scalar_keys loads all scalar parameters when keys=None."""
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    GenKwConfig(
                        name="param1",
                        group="group1",
                        distribution={"name": "uniform", "min": 0, "max": 1},
                    ).model_dump(mode="json"),
                    GenKwConfig(
                        name="param2",
                        group="group1",
                        distribution={"name": "uniform", "min": 0, "max": 1},
                    ).model_dump(mode="json"),
                    GenKwConfig(
                        name="param3",
                        group="group2",
                        distribution={"name": "normal", "mean": 0, "std": 1},
                    ).model_dump(mode="json"),
                ]
            }
        )
        ensemble = storage.create_ensemble(experiment.id, ensemble_size=5, name="test")

        # Save parameters
        ensemble.save_parameters(
            pl.DataFrame(
                {
                    "realization": [0, 1, 2],
                    "param1": [1.0, 2.0, 3.0],
                    "param2": [4.0, 5.0, 6.0],
                    "param3": [7.0, 8.0, 9.0],
                }
            )
        )

        # Load all parameters
        df = ensemble.load_scalar_keys()
        assert df.shape == (3, 4)
        assert "realization" in df.columns
        assert "param1" in df.columns
        assert "param2" in df.columns
        assert "param3" in df.columns
        assert df["param1"].to_list() == [1.0, 2.0, 3.0]


def test_that_load_scalar_keys_loads_specific_parameters(tmp_path):
    """Test that load_scalar_keys loads only specified parameters."""
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    GenKwConfig(
                        name="param1",
                        group="group1",
                        distribution={"name": "uniform", "min": 0, "max": 1},
                    ).model_dump(mode="json"),
                    GenKwConfig(
                        name="param2",
                        group="group1",
                        distribution={"name": "uniform", "min": 0, "max": 1},
                    ).model_dump(mode="json"),
                    GenKwConfig(
                        name="param3",
                        group="group2",
                        distribution={"name": "normal", "mean": 0, "std": 1},
                    ).model_dump(mode="json"),
                ]
            }
        )
        ensemble = storage.create_ensemble(experiment.id, ensemble_size=5, name="test")

        ensemble.save_parameters(
            pl.DataFrame(
                {
                    "realization": [0, 1, 2],
                    "param1": [1.0, 2.0, 3.0],
                    "param2": [4.0, 5.0, 6.0],
                    "param3": [7.0, 8.0, 9.0],
                }
            )
        )

        # Load only param1 and param3
        df = ensemble.load_scalar_keys(keys=["param1", "param3"])
        assert df.shape == (3, 3)
        assert "realization" in df.columns
        assert "param1" in df.columns
        assert "param3" in df.columns
        assert "param2" not in df.columns


def test_that_load_scalar_keys_filters_by_realizations(tmp_path):
    """Test that load_scalar_keys filters by specified realizations."""
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    GenKwConfig(
                        name="param1",
                        group="group1",
                        distribution={"name": "uniform", "min": 0, "max": 1},
                    ).model_dump(mode="json"),
                ]
            }
        )
        ensemble = storage.create_ensemble(experiment.id, ensemble_size=5, name="test")

        ensemble.save_parameters(
            pl.DataFrame(
                {
                    "realization": [0, 1, 2, 3, 4],
                    "param1": [1.0, 2.0, 3.0, 4.0, 5.0],
                }
            )
        )

        # Load only realizations 1 and 3
        df = ensemble.load_scalar_keys(keys=["param1"], realizations=np.array([1, 3]))
        assert df.shape == (2, 2)
        assert df["realization"].to_list() == [1, 3]
        assert df["param1"].to_list() == [2.0, 4.0]


def test_that_load_scalar_keys_raises_key_error_for_missing_parameters(tmp_path):
    """Test that load_scalar_keys raises KeyError for non-existent parameters."""
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    GenKwConfig(
                        name="param1",
                        group="group1",
                        distribution={"name": "uniform", "min": 0, "max": 1},
                    ).model_dump(mode="json"),
                ]
            }
        )
        ensemble = storage.create_ensemble(experiment.id, ensemble_size=5, name="test")

        with pytest.raises(KeyError, match="No scalar dataset in storage"):
            ensemble.load_scalar_keys(keys=["param1"])


def test_that_load_scalar_keys_raises_key_error_for_unregistered_parameters(tmp_path):
    """Test that load_scalar_keys raises KeyError for parameters not in experiment."""
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    GenKwConfig(
                        name="param1",
                        group="group1",
                        distribution={"name": "uniform", "min": 0, "max": 1},
                    ).model_dump(mode="json"),
                ]
            }
        )
        ensemble = storage.create_ensemble(experiment.id, ensemble_size=5, name="test")

        ensemble.save_parameters(
            pl.DataFrame(
                {
                    "realization": [0, 1, 2],
                    "param1": [1.0, 2.0, 3.0],
                }
            )
        )

        with pytest.raises(
            KeyError,
            match="Parameters not registered to the experiment: \\{'param2'\\}",
        ):
            ensemble.load_scalar_keys(keys=["param1", "param2"])


def test_that_load_scalar_keys_raises_index_error_for_missing_realizations(tmp_path):
    """Test that load_scalar_keys raises IndexError when no matching realizations."""
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    GenKwConfig(
                        name="param1",
                        group="group1",
                        distribution={"name": "uniform", "min": 0, "max": 1},
                    ).model_dump(mode="json"),
                ]
            }
        )
        ensemble = storage.create_ensemble(experiment.id, ensemble_size=5, name="test")

        ensemble.save_parameters(
            pl.DataFrame(
                {
                    "realization": [0, 1, 2],
                    "param1": [1.0, 2.0, 3.0],
                }
            )
        )

        with pytest.raises(
            IndexError,
            match="No matching realizations \\[5 6\\] found for \\['param1'\\]",
        ):
            ensemble.load_scalar_keys(keys=["param1"], realizations=np.array([5, 6]))


def test_that_save_blob_raises_in_read_mode(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        storage.create_ensemble(experiment, ensemble_size=1, iteration=0, name="prior")

    with open_storage(tmp_path, mode="r") as storage:
        ensemble = next(iter(storage.ensembles))
        event = AnalysisCompleteEvent(
            data=DataSection(
                header=["x"],
                data=[(1,)],
            ),
            update_algorithm="ensemble_smoother",
        )
        with pytest.raises(ModeError):
            ensemble.save_blob(event)


def test_that_observation_report_blob_writes_parquet_metadata_and_can_be_loaded(
    tmp_path,
):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )

        event = AnalysisCompleteEvent(
            data=DataSection(
                header=["observation_key", "status", "value"],
                data=[
                    ("OBS_1", "Active", 1.5),
                    ("OBS_2", "Deactivated, outlier", 2.0),
                ],
            ),
            update_algorithm="ensemble_smoother",
        )
        ensemble.save_blob(event)

        blob_dir = ensemble._path / "blobs"

        assert blob_dir.is_dir(), "Expected blob directory to be created"

        blob_files = list(blob_dir.glob("*.blob"))
        json_files = list(blob_dir.glob("*.blob.json"))
        assert len(blob_files) == 1
        assert len(json_files) == 1

        loaded_df = pl.read_parquet(blob_files[0])
        assert loaded_df.columns == ["observation_key", "status", "value"]
        assert len(loaded_df) == 2
        assert loaded_df["observation_key"][0] == "OBS_1"

        metadata = json.loads(json_files[0].read_text(encoding="utf-8"))
        assert metadata["blob_info"]["blob_type"] == "observation_report"
        assert metadata["blob_info"]["update_algorithm"] == "ensemble_smoother"
        assert metadata["name"] == "observation_report"
        assert metadata["file_size"] > 0

        loaded_blobs = ensemble.load_blob_metadata(BlobType.OBSERVATION_REPORT)
        assert len(loaded_blobs) == 1
        assert isinstance(loaded_blobs[0], BlobStorageData)
        assert isinstance(loaded_blobs[0].blob_info, ObservationReportData)
        assert loaded_blobs[0].blob_info.update_algorithm == "ensemble_smoother"
        assert loaded_blobs[0].name == "observation_report"
        assert loaded_blobs[0].file_type == "application/parquet"


def test_that_failed_update_without_data_stores_failed_report_with_empty_table(
    tmp_path,
):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=1, name="posterior"
        )

        ensemble.save_blob(
            AnalysisErrorEvent(
                error_msg="No active observations left",
                data=None,
                update_algorithm="ensemble_smoother",
            )
        )

        (report,) = ensemble.load_blob_metadata(BlobType.OBSERVATION_REPORT)

        assert report.blob_info.status == UpdateStatus.FAILED
        assert report.blob_info.error_message == "No active observations left"
        assert pl.read_parquet(io.BytesIO(ensemble.load_blob(report.uri))).is_empty()


def test_that_update_data_table_round_trips_header_summary_and_numpy_rows(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=1, name="posterior"
        )

        ensemble.save_blob(
            AnalysisDataEvent(
                name="Auto scale: OBS_GROUP",
                data=DataSection(
                    header=["Observation", "Cluster", "Scaling factor"],
                    data=np.array(
                        (
                            np.array(["OBS_1"], dtype=object),
                            np.array([1], dtype=np.int32),
                            np.array([1.5], dtype=np.float32),
                        )
                    ).T,
                    extra={"Clusters": "2"},
                ),
            )
        )
        (data_table,) = ensemble.load_blob_metadata(BlobType.UPDATE_DATA_TABLE)
        table = pl.read_parquet(io.BytesIO(ensemble.load_blob(data_table.uri)))

        assert data_table.blob_info.table_name == "Auto scale: OBS_GROUP"
        assert data_table.blob_info.summary == {"Clusters": "2"}
        assert table.columns == ["Observation", "Cluster", "Scaling factor"]
        assert table.rows() == [("OBS_1", 1, 1.5)]
        assert [type(cell) for cell in table.rows()[0]] == [str, int, float]


def test_that_observation_report_saved_without_status_fields_loads_as_completed(
    tmp_path,
):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=1, name="posterior"
        )

        ensemble.save_blob(
            AnalysisCompleteEvent(
                data=DataSection(
                    header=["observation_key"],
                    data=[("OBS_1",)],
                    extra={"Parent ensemble": "prior"},
                ),
                update_algorithm="ensemble_smoother",
            )
        )

        (sidecar,) = (ensemble._path / "blobs").glob("*.json")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        # Older ert versions stored observation reports with only update_algorithm
        for field in ("summary", "status", "error_message"):
            del metadata["blob_info"][field]
        sidecar.write_text(json.dumps(metadata), encoding="utf-8")

        (report,) = ensemble.load_blob_metadata(BlobType.OBSERVATION_REPORT)

        assert report.blob_info == ObservationReportData(
            update_algorithm="ensemble_smoother",
            summary={},
            status=UpdateStatus.COMPLETED,
            error_message=None,
        )


@pytest.mark.parametrize(
    ("blob_event", "expected_exception"),
    [
        pytest.param(
            AnalysisMatrixEvent.model_construct(
                event_type="AnalysisMatrixEvent",
                name="bad_shape",
                sparse=False,
                shape=(2,),
                data_type="float64",
                update_algorithm="enif",
                matrix_bytes=b"matrix-bytes",
            ),
            ValidationError,
            id="matrix-shape-has-one-dimension",
        ),
        pytest.param(
            AnalysisMatrixEvent.model_construct(
                event_type="AnalysisMatrixEvent",
                name="bad_bytes",
                sparse=False,
                shape=(1, 1),
                data_type="float64",
                update_algorithm="enif",
                matrix_bytes="matrix-bytes",
            ),
            TypeError,
            id="matrix-bytes-are-text",
        ),
        pytest.param(
            AnalysisCompleteEvent.model_construct(
                event_type="AnalysisCompleteEvent",
                data={"header": ["x"], "data": [(1,)]},
                update_algorithm="ensemble_smoother",
            ),
            AttributeError,
            id="observation-data-is-a-dict",
        ),
    ],
)
def test_that_save_blob_rejects_malformed_blob_events(
    tmp_path,
    blob_event,
    expected_exception,
):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )

        with pytest.raises(expected_exception):
            ensemble.save_blob(blob_event)

        blob_dir = ensemble._path / "blobs"
        assert not list(blob_dir.glob("*.blob"))
        assert not list(blob_dir.glob("*.json"))


@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param(b"{", id="invalid-json"),
        pytest.param(
            json.dumps(
                {
                    "uri": "metadata.blob",
                    "file_size": 1,
                    "file_type": "application/parquet",
                    "name": "observation_report",
                }
            ).encode("utf-8"),
            id="missing-blob-info",
        ),
        pytest.param(
            json.dumps(
                {
                    "uri": "metadata.blob",
                    "file_size": 1,
                    "file_type": "application/parquet",
                    "name": "observation_report",
                    "blob_info": {
                        "blob_type": "unknown",
                        "update_algorithm": "ensemble_smoother",
                    },
                }
            ).encode("utf-8"),
            id="unknown-blob-type",
        ),
    ],
)
def test_that_load_blob_metadata_skips_malformed_metadata_and_logs_a_warning(
    tmp_path,
    metadata,
    caplog,
    monkeypatch,
):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )
        ensemble.save_blob(
            AnalysisCompleteEvent(
                data=DataSection(header=["observation_key"], data=[("OBS_1",)]),
                update_algorithm="ensemble_smoother",
            )
        )
        metadata_path = ensemble._path / "blobs" / "malformed.blob.json"
        metadata_path.write_bytes(metadata)

        real_glob = Path.glob

        def malformed_first(self, pattern):
            return iter(
                sorted(
                    real_glob(self, pattern),
                    key=lambda path: path.name != metadata_path.name,
                )
            )

        with (
            monkeypatch.context() as patch,
            caplog.at_level(logging.WARNING, logger="ert.storage.local_storage"),
        ):
            # patch the glob results so that the malformed metadata comes first
            patch.setattr(Path, "glob", malformed_first)
            blobs = ensemble.load_blob_metadata()

        assert [blob.name for blob in blobs] == ["observation_report"]
        assert (
            f"Failed to validate blob metadata for blob_type None from {metadata_path}"
            in caplog.text
        )


def test_that_load_blob_metadata_ignores_json_without_blob_suffix(tmp_path, caplog):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )
        ensemble.save_blob(
            AnalysisCompleteEvent(
                data=DataSection(header=["observation_key"], data=[("OBS_1",)]),
                update_algorithm="ensemble_smoother",
            )
        )
        (ensemble._path / "blobs" / "1234abcd.json").write_text(
            json.dumps({"blob_type": "observation_report", "uri": "1234abcd.parquet"}),
            encoding="utf-8",
        )

        with caplog.at_level(logging.WARNING, logger="ert.storage.local_storage"):
            blobs = ensemble.load_blob_metadata()

        assert [blob.name for blob in blobs] == ["observation_report"]
        assert not caplog.text


@pytest.mark.parametrize(
    ("uri_template", "expected_exception"),
    [
        pytest.param("abcdef12.blob", FileNotFoundError, id="missing-file"),
        pytest.param("../index.json", ValueError, id="parent-directory"),
        pytest.param("{ensemble_path}/index.json", ValueError, id="absolute-path"),
    ],
)
def test_that_load_blob_distinguishes_missing_blobs_from_invalid_uris(
    tmp_path,
    uri_template,
    expected_exception,
):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )
        uri = uri_template.format(ensemble_path=ensemble._path)

        with pytest.raises(expected_exception):
            ensemble.load_blob(uri)


@pytest.mark.parametrize(
    "uri_template",
    [
        pytest.param("../index.json", id="parent-directory"),
        pytest.param("{ensemble_path}/index.json", id="absolute-path"),
    ],
)
def test_that_load_blob_rejects_invalid_paths(
    tmp_path,
    uri_template,
):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )
        uri = uri_template.format(ensemble_path=ensemble._path)
        with pytest.raises(ValueError, match="Invalid blob URI path"):
            ensemble.load_blob(uri)


@pytest.mark.parametrize(
    "uri",
    [
        pytest.param("ABCDEF12.blob", id="uppercase-hex"),
        pytest.param("Abcdef12.blob", id="mixed-hex"),
        pytest.param("abcef1.blob", id="short-hex"),
        pytest.param("abcdef12.blob.json", id="metadata-sidecar"),
    ],
)
def test_that_load_blob_rejects_existing_files_with_invalid_uri_before_resolving_path(
    tmp_path,
    monkeypatch,
    uri,
):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )
        blob_dir = ensemble._path / "blobs"
        blob_dir.mkdir()
        (blob_dir / uri).write_bytes(b"existing blob")

        resolve = Mock()
        with monkeypatch.context() as patch:
            patch.setattr(Path, "resolve", resolve)

            with pytest.raises(ValueError, match="Invalid blob URI pattern"):
                ensemble.load_blob(uri)

        resolve.assert_not_called()


def test_that_sparse_and_dense_matrix_blobs_can_be_saved_and_loaded(tmp_path):

    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )

        # Create a sparse matrix and serialize it
        sparse_matrix = sp.csc_array(np.array([[1.0, 0.0], [0.0, 2.0]]))
        sparse_buf = io.BytesIO()
        sp.save_npz(sparse_buf, sparse_matrix)
        sparse_bytes = sparse_buf.getvalue()

        sparse_event = AnalysisMatrixEvent(
            name="H",
            sparse=True,
            shape=(2, 2),
            data_type="float64",
            update_algorithm="enif",
            matrix_bytes=sparse_bytes,
        )
        ensemble.save_blob(sparse_event)

        # Create a dense matrix and serialize it
        dense_matrix = np.array([[3.0, 4.0], [5.0, 6.0]])
        dense_buf = io.BytesIO()
        np.save(dense_buf, dense_matrix)
        dense_bytes = dense_buf.getvalue()

        dense_event = AnalysisMatrixEvent(
            name="Prec_u",
            sparse=False,
            shape=(2, 2),
            data_type="float64",
            update_algorithm="enif",
            matrix_bytes=dense_bytes,
        )
        ensemble.save_blob(dense_event)

        # load_blobs returns all matrix metadata
        all_blobs = ensemble.load_blob_metadata(BlobType.MATRIX)
        assert len(all_blobs) == 2
        assert all(isinstance(m, BlobStorageData) for m in all_blobs)
        assert all(isinstance(m.blob_info, MatrixStorageData) for m in all_blobs)

        by_name = {m.name: m for m in all_blobs}
        assert "H" in by_name
        assert "Prec_u" in by_name

        h_meta = by_name["H"]
        assert isinstance(h_meta.blob_info, MatrixStorageData)
        assert h_meta.blob_info.sparse is True
        assert h_meta.blob_info.shape == (2, 2)
        assert h_meta.file_type == "application/x-npz"

        prec_meta = by_name["Prec_u"]
        assert isinstance(prec_meta.blob_info, MatrixStorageData)
        assert prec_meta.blob_info.sparse is False
        assert prec_meta.blob_info.shape == (2, 2)
        assert prec_meta.file_type == "application/x-npy"

        h_bytes = ensemble.load_blob(h_meta.uri)
        loaded_sparse = sp.load_npz(io.BytesIO(h_bytes))
        np.testing.assert_array_equal(loaded_sparse.toarray(), sparse_matrix.toarray())

        prec_bytes = ensemble.load_blob(prec_meta.uri)
        loaded_dense = np.load(io.BytesIO(prec_bytes))
        np.testing.assert_array_equal(loaded_dense, dense_matrix)

        assert h_meta.blob_info.parameter_group_sizes == {}
        assert prec_meta.blob_info.parameter_group_sizes == {}


def test_that_parameter_group_sizes_is_stored_in_matrix_blob_metadata(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=1, iteration=0, name="prior"
        )

        dense_matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
        dense_buf = io.BytesIO()
        np.save(dense_buf, dense_matrix)

        event = AnalysisMatrixEvent(
            name="K",
            sparse=False,
            shape=(2, 2),
            data_type="float64",
            update_algorithm="enif",
            parameter_group_sizes={"PORO": 8, "PERM": 3},
            matrix_bytes=dense_buf.getvalue(),
        )
        ensemble.save_blob(event)

        blobs = ensemble.load_blob_metadata(BlobType.MATRIX)
        assert len(blobs) == 1
        assert isinstance(blobs[0].blob_info, MatrixStorageData)
        assert blobs[0].blob_info.parameter_group_sizes == {"PORO": 8, "PERM": 3}


async def test_that_writing_and_reading_empty_response_in_storage_results_in_empty_df_with_schema_columns(  # ruff: ignore[line-too-long]
    tmp_path, monkeypatch
):
    """This test writes an empty set of responses to storage and asserts that the
    parquet file contains the correct columns.
    Then the test also checks that loading said file through ensemble results in an
    empty dataframe.
    """
    response_column_scheme = ["realization", "response_key", "time", "values"]
    empty_response = pl.DataFrame({"response_key": [], "time": [], "values": []})
    monkeypatch.setattr(SummaryConfig, "read_from_file", lambda *args: empty_response)
    monkeypatch.setattr(
        LocalExperiment,
        "simulation_response_configuration",
        {"summary": SummaryConfig()},
    )

    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(experiment.id, ensemble_size=1, name="test")
        await _write_responses_to_storage(str(tmp_path), 0, ensemble)

        summary_response_path = ensemble._realization_dir(0) / "summary.parquet"
        assert Path(summary_response_path).is_file()
        responses = pl.read_parquet(summary_response_path)
        assert responses.is_empty()
        assert responses.columns == response_column_scheme

        # Mock response config to contain a response key, else the parquet file
        # will never be read as the code exits earlier.
        monkeypatch.setattr(
            LocalExperiment,
            "simulation_response_configuration",
            {"summary": SummaryConfig(keys=["FOPR"])},
        )
        monkeypatch.setattr(
            LocalExperiment, "response_key_to_response_type", {"FOPR": "summary"}
        )

        responses = ensemble.load_responses("FOPR", (0,))
        assert responses.is_empty()
        assert responses.columns == response_column_scheme


def test_that_batch_dataframes_are_saved_as_everest_blobs(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=3, iteration=0, name="batch_0"
        )

        objectives = pl.DataFrame(
            {"batch_id": [0], "total_objective_value": [1.5], "distance": [0.5]}
        )
        gradient = pl.DataFrame(
            {"batch_id": [0], "control_name": ["x"], "distance": [2.0]}
        )

        ensemble.save_batch_dataframes(
            {
                "batch_objectives": objectives,
                "batch_objective_gradient": gradient,
            }
        )

        blobs = ensemble.load_blob_metadata(BlobType.EVEREST_BATCH_DATA)
        assert {blob.blob_info.dataframe_name for blob in blobs} == {
            "batch_objectives",
            "batch_objective_gradient",
        }

        assert ensemble.batch_objectives.equals(objectives)
        assert ensemble.batch_objective_gradient.equals(gradient)
        assert ensemble.has_function_results


def test_that_reading_absent_batch_dataframe_returns_none(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        experiment = storage.create_experiment()
        ensemble = storage.create_ensemble(
            experiment, ensemble_size=3, iteration=0, name="batch_0"
        )

        assert ensemble.batch_objectives is None
        assert ensemble.batch_constraint_gradient is None
        assert not ensemble.has_function_results


def _create_scalar_ensemble(storage):
    experiment = storage.create_experiment(
        experiment_config={
            "parameter_configuration": [
                GenKwConfig(
                    name=name,
                    group="group",
                    distribution={"name": "uniform", "min": 0, "max": 1},
                ).model_dump(mode="json")
                for name in ("param1", "param2")
            ]
        }
    )
    return storage.create_ensemble(experiment.id, ensemble_size=3, name="test")


def test_that_scalars_are_stored_as_a_single_scalars_blob(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        ensemble = _create_scalar_ensemble(storage)

        ensemble.save_parameters(
            pl.DataFrame({"realization": [0, 1], "param1": [1.0, 2.0]})
        )

        [blob] = ensemble.load_blob_metadata(BlobType.SCALARS)
        assert isinstance(blob.blob_info, ScalarsData)
        assert blob.file_type == "application/parquet"
        assert blob.file_size == len(ensemble.load_blob(blob.uri))


def test_that_save_parameters_appends_to_the_scalars_blob(tmp_path):
    with open_storage(tmp_path, mode="w") as storage:
        ensemble = _create_scalar_ensemble(storage)

        ensemble.save_parameters(
            pl.DataFrame({"realization": [0, 1], "param1": [1.0, 2.0]})
        )
        ensemble.save_parameters(
            pl.DataFrame({"realization": [0, 1], "param2": [3.0, 4.0]})
        )

        assert len(ensemble.load_blob_metadata(BlobType.SCALARS)) == 1
        df = ensemble.load_scalar_keys()
        assert df["param1"].to_list() == [1.0, 2.0]
        assert df["param2"].to_list() == [3.0, 4.0]
