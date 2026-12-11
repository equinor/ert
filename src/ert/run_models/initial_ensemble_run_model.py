import numpy as np

from ert.ensemble_evaluator.config import EvaluatorServerConfig
from ert.run_arg import create_run_arguments
from ert.run_models.run_model import RunModel
from ert.run_models.run_model_configs import InitialEnsembleRunModelConfig
from ert.sample_prior import sample_prior
from ert.storage.local_ensemble import LocalEnsemble
from ert.storage.local_experiment import LocalExperiment


class InitialEnsembleRunModel(RunModel, InitialEnsembleRunModelConfig):
    def _create_sampled_ensemble(
        self, experiment: LocalExperiment, name: str
    ) -> LocalEnsemble:
        with experiment.create_ensemble_transaction(
            ensemble_size=self.ensemble_size, name=name
        ) as transaction:
            sample_prior(
                transaction.ensemble,
                np.where(self.active_realizations)[0],
                parameters=[param.name for param in self.parameter_configuration],
                random_seed=self.random_seed,
                num_realizations=self.runpath_config.num_realizations,
                design_matrix_df=self.design_matrix.to_polars()
                if self.design_matrix is not None
                else None,
            )
            return transaction.commit()

    def _evaluate_initial_ensemble(
        self,
        evaluator_server_config: EvaluatorServerConfig,
        ensemble_storage: LocalEnsemble,
    ) -> LocalEnsemble:
        prior_args = create_run_arguments(
            self._runpaths,
            np.array(self.active_realizations, dtype=bool),
            ensemble=ensemble_storage,
        )
        self._evaluate_and_postprocess(
            prior_args,
            ensemble_storage,
            evaluator_server_config,
        )
        return ensemble_storage
