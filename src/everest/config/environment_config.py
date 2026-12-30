from textwrap import dedent
from typing import Any, Literal, Self

from numpy.random import SeedSequence
from pydantic import BaseModel, Field, PositiveInt, field_validator, model_validator

from ert.config import ConfigWarning
from everest.config.validation_utils import check_path_valid


class EnvironmentConfig(BaseModel, extra="forbid"):
    simulation_folder: str = Field(
        default="simulation_folder",
        description=dedent(
            """
            Folder where the forward model outputs are stored.

            It the provided path is not absolute, it is assumed to be relative
            with respect to the path given by `output_folder`.
            """
        ),
    )
    output_folder: str = Field(
        default="everest_output",
        description=dedent(
            """
            Folder for EVEREST output.
            """
        ),
    )
    continue_from: str | None = Field(
        default=None,
        description=dedent(
            """
            Output folder of an earlier run to continue from. Its storage must
            contain exactly one EVEREST experiment.

            If the provided path is not absolute, it is assumed to be relative
            to the directory of the configuration file. The `output_folder` and
            `simulation_folder` of the new run must not overlap the output and
            simulation folders of the earlier run.

            The configuration must be the same as the configuration of the
            earlier run, except for:

            - The location of the configuration file.
            - In the `environment` section: `output_folder`,
              `simulation_folder`, `continue_from` and `log_level`.
            - In the `optimization` section: `max_batch_num`,
              `max_function_evaluations` and `max_iterations`.
            - The `server` and `simulator` sections.

            If `random_seed` is not set, the random seed of the earlier run is
            used.

            The forward model output of reused batches is not copied to the new
            run. It remains in the simulation folder of the run that evaluated
            them.
            """
        ),
    )
    log_level: Literal["debug", "info", "warning", "error", "critical"] | None = Field(
        default=None,
        deprecated=True,
        description=dedent(
            """
            Deprecated and ignored. The log level is no longer configurable;
            logs are written to disk at the `debug` level.
            """
        ),
    )
    random_seed: PositiveInt = Field(
        default=None,
        description=dedent(
            """
            Random seed.

            A positive integer used to seed the random number generator that is
            used to generate perturbed controls for gradient estimation.

            If not set, a new seed is generated, unless `continue_from` is set,
            in which case the seed of the earlier run is used. The copy of the
            configuration file in the output folder contains the seed that was
            used.
            """
        ),
    )  # type: ignore

    @field_validator("output_folder", mode="before")
    @classmethod
    def validate_output_folder(cls, output_folder: str | None) -> str:
        if output_folder is None:
            raise ValueError("output_folder can not be None")
        check_path_valid(output_folder)
        return output_folder

    @model_validator(mode="before")
    def warn_about_deprecated_log_level_before(cls, values: Any) -> Any:
        if isinstance(values, dict) and values.get("log_level") is not None:
            ConfigWarning.deprecation_warn(
                "`environment: log_level` is deprecated and ignored. "
                "The log level is no longer configurable."
            )
        return values

    @model_validator(mode="after")
    def validate_random_seed(self) -> Self:
        if self.random_seed is None:
            self.random_seed = SeedSequence().entropy
        return self
