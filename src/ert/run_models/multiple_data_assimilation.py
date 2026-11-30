from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from pydantic import PrivateAttr

from _ert.rangestring import mask_to_rangestring
from ert.config import (
    ConfigValidationError,
    PostExperimentFixtures,
    PreExperimentFixtures,
)
from ert.config.analysis_config import parse_es_mda_weights
from ert.ensemble_evaluator import EvaluatorServerConfig
from ert.run_arg import create_run_arguments
from ert.run_models.constants import PARAMETER_UPDATE
from ert.run_models.initial_ensemble_run_model import (
    InitialEnsembleRunModel,
)
from ert.run_models.run_model_configs import (
    MultipleDataAssimilationConfig,
)
from ert.run_models.update_run_model import UpdateRunModel
from ert.storage import Ensemble
from ert.storage.local_experiment import (
    ExperimentConfig,
    LocalExperiment,
)
from ert.trace import tracer

from .run_model import ErtRunError

logger = logging.getLogger(__name__)


class MultipleDataAssimilation(
    UpdateRunModel, InitialEnsembleRunModel, MultipleDataAssimilationConfig
):
    """Run multiple data assimilation (MDA) ensemble smoother with custom weights."""

    _parsed_weights: list[float] = PrivateAttr()
    _total_iterations: int = PrivateAttr(default=2)
    _start_iteration: int = PrivateAttr(default=0)

    def model_post_init(self, ctx: Any) -> None:
        super().model_post_init(ctx)
        self._parsed_weights = self.parse_weights(self.analysis_settings.weights)
        start_iteration = 0
        total_iterations = len(self._parsed_weights) + 1
        if self.prior_ensemble_id:
            prior_ensemble = self._storage.get_ensemble(self.prior_ensemble_id)
            prior_active_mask = prior_ensemble.get_realization_mask_with_responses()
            missing_mask = [
                active
                and (i >= prior_ensemble.ensemble_size or not prior_active_mask[i])
                for i, active in enumerate(self.active_realizations)
            ]
            if any(missing_mask):
                raise ConfigValidationError(
                    f"Prior ensemble '{prior_ensemble.name}' "
                    f"(ID: {self.prior_ensemble_id}) does not have "
                    f"realization(s) {mask_to_rangestring(missing_mask)}. Only "
                    f"realizations {mask_to_rangestring(prior_active_mask)} are "
                    "present in the prior ensemble. Either select "
                    "realizations that are present in the prior ensemble, "
                    "or restart from a prior ensemble with the requested "
                    "realizations."
                )
            start_iteration = prior_ensemble.iteration + 1
            total_iterations -= start_iteration
        elif not self.experiment_name:
            raise ValueError(
                "For a run without a prior ensemble, experiment name must be set"
            )

        self._start_iteration = start_iteration
        self._total_iterations = total_iterations

    @staticmethod
    def experiment_name_for_prior(prior_ensemble_name: str) -> str:
        """The name of the experiment created when running from a prior ensemble."""
        return f"Run from {prior_ensemble_name}"

    def _create_experiment_storage(self) -> LocalExperiment:
        return self._storage.create_experiment(
            experiment_config=self.to_experiment_config(),
            name=self.experiment_name,
        )

    def _create_experiment_from_prior(
        self, original_experiment: ExperimentConfig
    ) -> ExperimentConfig:
        new_experiment = self.to_experiment_config()
        new_experiment["parameter_configuration"] = original_experiment.get(
            "parameter_configuration", []
        )
        new_experiment["observations"] = original_experiment.get("observations", [])
        new_experiment["shape_registry"] = original_experiment.get(
            "shape_registry", {"shapes": {}}
        )
        return new_experiment

    @tracer.start_as_current_span(f"{__name__}.run_experiment")
    def run_experiment(
        self,
        evaluator_server_config: EvaluatorServerConfig,
        *,
        rerun_failed_realizations: bool = False,
    ) -> None:
        self.log_at_startup()
        logger.info(
            "Running ES-MDA with relative weights: %s", self.analysis_settings.weights
        )
        if rerun_failed_realizations:
            raise ErtRunError("ESMDA does not support rerunning failed realizations")

        target_experiment = None

        if self.prior_ensemble_id:
            try:
                ensemble_id = UUID(self.prior_ensemble_id)
                prior = self._storage.get_ensemble(ensemble_id)
            except (KeyError, ValueError) as err:
                logger.error(
                    "Could not load prior ensemble '{self.prior_ensemble_id}': {err}"
                )
                raise ErtRunError(
                    f"Prior ensemble with ID: {self.prior_ensemble_id} "
                    "does not exist or is broken"
                ) from err

            experiment = prior.experiment
            self.set_env_key("_ERT_EXPERIMENT_ID", str(experiment.id))
            self.set_env_key("_ERT_ENSEMBLE_ID", str(prior.id))
            assert isinstance(prior, Ensemble)
            if self._start_iteration != prior.iteration + 1:
                raise ErtRunError(
                    "Experiment misconfigured, got starting "
                    f"iteration: {self._start_iteration}, "
                    f"expected iteration from prior ensemble: {prior.iteration + 1}"
                )

            self._validate_has_updatable_parameter(prior)

            try:
                target_experiment = self._storage.create_experiment(
                    experiment_config=self._create_experiment_from_prior(
                        experiment.experiment_config
                    ),
                    name=self.experiment_name_for_prior(prior.name),
                )
            except Exception as err:
                logger.exception(
                    f"Failed to create experiment from prior ensemble "
                    f"'{prior.name}' (ID: {self.prior_ensemble_id})"
                )
                raise ErtRunError(
                    f"Could not run from prior ensemble '{prior.name}' "
                    f"(ID: {self.prior_ensemble_id}): {err}"
                ) from err
        else:
            self.run_workflows(
                fixtures=PreExperimentFixtures(random_seed=self.random_seed),
            )
            experiment_storage = self._create_experiment_storage()

            prior = self._storage.create_ensemble(
                experiment_storage,
                ensemble_size=self.ensemble_size,
                name=self.target_ensemble % 0,
            )

            self.set_env_key("_ERT_EXPERIMENT_ID", str(prior.experiment.id))
            self.set_env_key("_ERT_ENSEMBLE_ID", str(prior.id))

            self._sample_and_evaluate_ensemble(evaluator_server_config, prior)

        enumerated_weights: list[tuple[int, float]] = list(
            enumerate(self._parsed_weights)
        )
        weights_to_run = enumerated_weights[prior.iteration :]

        for iteration, weight in weights_to_run:
            posterior = self.update(
                prior,
                self.target_ensemble % (iteration + 1),
                weight=weight,
                target_experiment=target_experiment,
            )
            posterior_args = create_run_arguments(
                self._runpaths,
                self.active_realizations,
                ensemble=posterior,
            )
            self._evaluate_and_postprocess(
                posterior_args,
                posterior,
                evaluator_server_config,
            )
            prior = posterior

        self.run_workflows(
            fixtures=PostExperimentFixtures(
                random_seed=self.random_seed,
                storage=self._storage,
                ensemble=prior,
            ),
        )

    @staticmethod
    def parse_weights(weights: str) -> list[float]:
        """Parse weights string and scale weights such that their reciprocals sum
        to 1.0, i.e., sum(1.0 / x for x in weights) == 1.0. See for example Equation
        38 of evensen2018 - Analysis of iterative ensemble
        smoothers for solving inverse problems.
        """
        return parse_es_mda_weights(weights)

    @classmethod
    def name(cls) -> str:
        return "Multiple data assimilation"

    @classmethod
    def display_name(cls) -> str:
        return cls.name() + " - Recommended algorithm"

    @classmethod
    def description(cls) -> str:
        return (
            "[Sample → evaluate] | select prior → [update → evaluate] for each weight."
        )

    @classmethod
    def group(cls) -> str | None:
        return PARAMETER_UPDATE
