from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import uuid4

from ert.config.parameter_config import LocalizationType, ParameterConfig
from ert.run_models.event import WorkflowEvent
from ert.storage.local_ensemble import LocalEnsemble
from ert.storage.local_ensemble import _Index as _EnsembleIndex
from ert.storage.local_experiment import ExperimentType, LocalExperiment
from ert.storage.local_experiment import _Index as _ExperimentIndex
from ert.storage.local_storage import LocalStorage
from ert.storage.realization_storage_state import RealizationStorageState
from ert.workflow_runner import WorkflowJobStatus

REALIZATION_FINISHED_SUCCESSFULLY = {
    RealizationStorageState.PARAMETERS_LOADED,
    RealizationStorageState.RESPONSES_LOADED,
}
REALIZATION_UNDEFINED = {RealizationStorageState.UNDEFINED}
REALIZATION_ONLY_PARAMETERS = {RealizationStorageState.PARAMETERS_LOADED}
REALIZATION_ONLY_RESPONSES = {RealizationStorageState.RESPONSES_LOADED}
REALIZATION_FAILED_DURING_EVALUATION = {
    RealizationStorageState.PARAMETERS_LOADED,
    RealizationStorageState.FAILURE_IN_CURRENT,
}


def _default_parameter_configuration() -> dict[str, ParameterConfig]:
    return {
        "PARAMETER": Mock(
            spec=ParameterConfig, type="gen_kw", update_strategy=LocalizationType.GLOBAL
        )
    }


class MockEnsemble(LocalEnsemble):
    def __init__(
        self, ensemble_name, experiment_id, storage_states, storage, iteration=0
    ) -> None:
        self._index = _EnsembleIndex(
            id=uuid4(),
            experiment_id=experiment_id,
            ensemble_size=len(storage_states),
            iteration=iteration,
            name=ensemble_name,
            prior_ensemble_id=None,
            started_at=datetime.now(tz=UTC),
        )
        self._storage_state = storage_states
        self._storage = storage

    def get_ensemble_state(self):
        return self._storage_state


class MockExperiment(LocalExperiment):
    def __init__(
        self,
        experiment_name,
        experiment_type,
        parameter_configuration=None,
        observation_keys=None,
    ) -> None:
        self._index = _ExperimentIndex(id=uuid4(), name=experiment_name)
        self._type = experiment_type
        self._mocked_parameter_configuration = (
            _default_parameter_configuration()
            if parameter_configuration is None
            else parameter_configuration
        )
        self._mocked_observation_keys = (
            ["OBSERVATION"] if observation_keys is None else observation_keys
        )

    @property
    def relative_weights(self) -> str:
        if self._type in {ExperimentType.ES_MDA, ExperimentType.UNDEFINED}:
            return "4, 2, 1"
        return ""

    @property
    def experiment_type(self) -> ExperimentType:
        return self._type

    @property
    def parameter_configuration(self):
        return self._mocked_parameter_configuration

    @property
    def observation_keys(self):
        return self._mocked_observation_keys


class MockStorage(LocalStorage):
    def __init__(self) -> None:
        self._ensembles = {}
        self._experiments = {}

    def _setup_mocked_run(
        self,
        ensemble_name,
        experiment_name,
        ensemble_states,
        *,
        iteration=0,
        experiment_type=ExperimentType.UNDEFINED,
        parameter_configuration=None,
        observation_keys=None,
    ) -> None:
        mock_experiment = MockExperiment(
            experiment_name,
            experiment_type,
            parameter_configuration,
            observation_keys,
        )
        mock_ensemble2 = MockEnsemble(
            ensemble_name,
            experiment_id=mock_experiment.id,
            storage_states=ensemble_states,
            storage=self,
            iteration=iteration,
        )
        self._ensembles[mock_ensemble2.id] = mock_ensemble2
        self._experiments[mock_experiment.id] = mock_experiment


def make_workflow_event(
    *,
    hook: str = "POST_SIMULATION",
    workflow_name: str = "my_workflow",
    job_name: str = "my_job",
    job_index: int = 0,
    arguments: list[str] | None = None,
    stdout: str = "hello",
    stderr: str = "",
    status: WorkflowJobStatus = WorkflowJobStatus.SUCCESS,
    iteration: int | None = 0,
) -> WorkflowEvent:
    return WorkflowEvent(
        run_id=uuid4(),
        hook=hook,
        workflow_name=workflow_name,
        job_name=job_name,
        job_index=job_index,
        arguments=arguments or [],
        stdout=stdout,
        stderr=stderr,
        status=status,
        timestamp=datetime(2024, 1, 1, 12, 30, 45, tzinfo=UTC),
        iteration=iteration,
    )
