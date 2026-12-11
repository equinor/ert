from __future__ import annotations

import logging
from uuid import UUID

from pydantic import PrivateAttr

from ert.config import (
    PostExperimentFixtures,
    PreExperimentFixtures,
)
from ert.ensemble_evaluator import EvaluatorServerConfig
from ert.run_models.constants import FORWARD_MODEL_EVALUATION
from ert.run_models.initial_ensemble_run_model import (
    InitialEnsembleRunModel,
)
from ert.run_models.run_model_configs import EnsembleExperimentConfig
from ert.storage import Ensemble
from ert.storage.local_experiment import LocalExperiment
from ert.trace import tracer

logger = logging.getLogger(__name__)


class EnsembleExperiment(InitialEnsembleRunModel, EnsembleExperimentConfig):
    """
    This workflow will create a new experiment and a new ensemble from
    the user configuration.<br>It will never overwrite existing ensembles, and
    will always sample parameters.<br>
    """

    _ensemble_id: UUID | None = PrivateAttr(None)

    @property
    def _ensemble(self) -> Ensemble:
        assert self._ensemble_id is not None
        return self._storage.get_ensemble(self._ensemble_id)

    def _create_experiment_storage(self) -> LocalExperiment:
        return self._storage.create_experiment(
            experiment_config=self.to_experiment_config(),
            name=self.experiment_name,
        )

    @tracer.start_as_current_span(f"{__name__}.run_experiment")
    def run_experiment(
        self,
        evaluator_server_config: EvaluatorServerConfig,
        *,
        rerun_failed_realizations: bool = False,
    ) -> None:
        self.log_at_startup()

        if rerun_failed_realizations and self._ensemble_id is not None:
            ensemble_storage = self._ensemble
        else:
            self.run_workflows(
                fixtures=PreExperimentFixtures(random_seed=self.random_seed)
            )
            experiment_storage = self._create_experiment_storage()
            ensemble_storage = self._storage.create_ensemble(
                experiment_storage,
                ensemble_size=self.ensemble_size,
                name=self.target_ensemble,
            )
            self._sample_prior(ensemble_storage)
            self._ensemble_id = ensemble_storage.id

        self.set_env_key("_ERT_EXPERIMENT_ID", str(ensemble_storage.experiment.id))
        self.set_env_key("_ERT_ENSEMBLE_ID", str(ensemble_storage.id))

        self._evaluate_ensemble(evaluator_server_config, ensemble_storage)

        self.run_workflows(
            fixtures=PostExperimentFixtures(
                random_seed=self.random_seed,
                storage=self._storage,
                ensemble=self._ensemble,
            ),
        )

    @classmethod
    def name(cls) -> str:
        return "Ensemble experiment"

    @classmethod
    def description(cls) -> str:
        return "Sample parameters → evaluate all realizations"

    @classmethod
    def group(cls) -> str | None:
        return FORWARD_MODEL_EVALUATION
