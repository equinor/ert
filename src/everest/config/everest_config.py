import os
from argparse import ArgumentParser
from copy import copy
from enum import StrEnum
from itertools import chain
from pathlib import Path
from sys import float_info
from textwrap import dedent
from typing import (
    Annotated,
    Any,
    Optional,
    Self,
    TextIO,
    TypeVar,
    no_type_check,
)

from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import ErrorDetails
from pydantic_core.core_schema import ValidationInfo
from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.nodes import ScalarNode
from ruamel.yaml.representer import Representer

from ert.base_model_context import (
    BaseModelWithContextSupport,
    get_runtime_plugins,
    use_runtime_plugins,
)
from ert.config import (
    ConfigWarning,
    EverestConstraintsConfig,
    EverestObjectivesConfig,
    QueueSystem,
)
from ert.config.queue_config import SlurmQueueOptions
from ert.plugins import get_site_plugins
from ert.storage import ErtStorageException, open_storage
from everest.config.install_template_config import InstallTemplateConfig
from everest.config.server_config import ServerConfig
from everest.config.validation_utils import (
    InstallDataContext,
    check_for_duplicate_names,
    check_path_exists,
    unique_items,
    validate_forward_model_configs,
)
from everest.config_file_loader import yaml_file_to_substituted_config_dict
from everest.strings import (
    DEFAULT_OUTPUT_DIR,
    OPTIMIZATION_LOG_DIR,
    OPTIMIZATION_OUTPUT_DIR,
    STORAGE_DIR,
)
from everest.util._utils import find_continue_from_experiment
from everest.util.forward_models import (
    validate_forward_model_step_arguments,
)

from .control_config import ControlConfig
from .environment_config import EnvironmentConfig
from .export_config import ExportConfig
from .forward_model_config import (
    ForwardModelStepConfig,
)
from .input_constraint_config import InputConstraintConfig
from .install_data_config import InstallDataConfig
from .install_job_config import (
    InstallForwardModelStepConfig,
    InstallJobConfig,
    InstallWorkflowJobConfig,
)
from .model_config import ModelConfig
from .objective_function_config import ObjectiveFunctionConfig
from .optimization_config import OptimizationConfig
from .output_constraint_config import OutputConstraintConfig
from .simulator_config import SimulatorConfig, simulator_example
from .well_config import WellConfig
from .workflow_config import WorkflowConfig

_CONTINUE_CONFIG_ALLOWED_DIFFERENCES = {
    "config_path",
    "environment.continue_from",
    "environment.log_level",
    "environment.output_folder",
    "environment.simulation_folder",
    "optimization.max_batch_num",
    "optimization.max_function_evaluations",
    "optimization.max_iterations",
}
_CONTINUE_CONFIG_ALLOWED_ROOTS = {"definitions", "server", "simulator"}


def _continue_config_differences(
    source: dict[str, object], requested: dict[str, object]
) -> list[str]:
    differences: list[str] = []
    missing = object()

    def compare(
        path: tuple[str, ...], source_value: object, requested_value: object
    ) -> None:
        dotted_path = ".".join(path)
        if dotted_path in _CONTINUE_CONFIG_ALLOWED_DIFFERENCES or (
            path and path[0] in _CONTINUE_CONFIG_ALLOWED_ROOTS
        ):
            return

        if isinstance(source_value, dict) and isinstance(requested_value, dict):
            for key in sorted(source_value.keys() | requested_value.keys()):
                compare(
                    (*path, key),
                    source_value.get(key, missing),
                    requested_value.get(key, missing),
                )
        elif source_value != requested_value:
            differences.append(dotted_path)

    compare((), source, requested)
    return differences


def _recorded_random_seed(storage_dir: Path) -> int | None:
    try:
        with open_storage(storage_dir, mode="r") as storage:
            experiment = find_continue_from_experiment(storage)
            random_seed = (
                None
                if experiment is None
                else experiment.experiment_config.get("random_seed")
            )
    except (ErtStorageException, OSError, NotImplementedError):
        return None
    return random_seed if isinstance(random_seed, int) else None


class EverestValidationError(ValueError):
    def __init__(self) -> None:
        super().__init__()
        self._errors: list[ErrorDetails] = []

    @property
    def errors(self) -> list[ErrorDetails]:
        return self._errors

    def __str__(self) -> str:
        return f"{self._errors!s}"


def _error_loc(error: ErrorDetails) -> str:
    return " -> ".join(
        str(e) for e in error["loc"] if e is not None and e != "__root__"
    )


def _format_errors(validation_error: EverestValidationError) -> str:
    msg = (
        f"Found {len(validation_error.errors)} validation "
        f"error{'s' if len(validation_error.errors) > 1 else ''}:\n\n"
    )
    error_map = {}
    for error in validation_error.errors:
        if "ctx" in error and error["ctx"] is not None:
            line = error["ctx"].get("line_number")
            column = error["ctx"].get("column_number")

            key = (
                (f"line: {line}, " if line else "")
                + (f"column: {column}. " if column else "")
                + (f"{_error_loc(error)}")
            )
        else:
            key = f"{_error_loc(error)}"

        if key not in error_map:
            error_map[key] = [key]
        error_map[key].append(f"    * {error['msg']} (type={error['type']})")

    return msg + "\n".join(list(chain.from_iterable(error_map.values())))


def _convert_to_everest_validation_error(
    validation_error: ValidationError, config_path: str
) -> EverestValidationError:
    """
    Convert a pydantic ValidationError to EverestValidationError.
    This is used to convert the errors from the pydantic validation
    to a format that is more suitable for Everest.
    """
    everest_validation_error = EverestValidationError()

    file_content = Path(config_path).read_text(encoding="utf-8").splitlines()

    for error in validation_error.errors(
        include_context=True, include_input=True, include_url=False
    ):
        if input_pos := _find_input(error.get("input"), file_content):
            error["ctx"] = {"line_number": input_pos[0], "column_number": input_pos[1]}
        elif loc_pos := _find_loc(error.get("loc"), file_content):
            error["ctx"] = {"line_number": loc_pos}

        everest_validation_error.errors.append(error)

    return everest_validation_error


def _find_input(input_: Any, file_content: list[str]) -> tuple[int, int] | None:
    if not isinstance(input_, str):
        return None

    for index, line in enumerate(file_content):
        if (pos := line.find(input_)) != -1:
            return index + 1, pos + 1
    return None


def _find_loc(loc: tuple[int | str, ...] | None, file_content: list[str]) -> int | None:
    if not loc:
        return None
    if not isinstance(loc[0], str):
        return None

    for index, line in enumerate(file_content):
        if str(loc[0]) in line:
            return index + 1
    return None


InstallJobConfigSubclass = TypeVar("InstallJobConfigSubclass", bound=InstallJobConfig)


class EverestConfig(BaseModelWithContextSupport):
    controls: Annotated[list[ControlConfig], AfterValidator(unique_items)] = Field(
        description=dedent(
            """
            Defines a list of controls.

            Each control defines a group of control variables. Each group of
            control variables is defined by a list of variable definitions, for
            example like this:

            ```yaml
            controls:
              - name: point
                min: -1.0
                max: 1.0
                initial_guess: 0.1
                perturbation_magnitude: 0.001
                variables:
                - name: x
                  initial_guess: 0.5
                - name: y
                  min: 0.0
                  max: 1.0
                - name: z
            ```

            This defines a group of controls names `point`, with variables `x`,
            `y` and `z`. The names of variables passed to the optimizer will be
            composed of of the control name and the variable names: `point.x`,
            `point.y`, and `point.z`.

            Note that many variable properties may be defined both at the level
            of the control group and at the variable level. Definitions at the
            level of the control group set the properties for all variables in
            the group, except when they are overridden by the same field at the
            level of the variable. For instance, in the example above, all
            variables have an initial guess of 0.1, except for the `point.x`
            variable which has an initial value of 0.5.

            Control names must be unique. Variables names must be unique within
            a control group, except when they are modified with an index, like this:

            ```yaml
            controls:
              - name: point
                max: 1.0
                min: -1.0
                initial_guess: 0.25
                perturbation_magnitude: 0.001
                variables:
                  - name: x
                    index: 1
                  - name: x
                    index: 2
                  - name: x
                    index: 3
            ```

            This defines three variables `point.x.1`, `point.x.2` and
            `point.x.3`. When a variable has an `index` field, all variables in
            the control group must have an index, which must be a unique
            non-negative integer.

            There is a shortcut for the case that the `index` fields form a
            sequence starting at 1. In this case, the indexed variables can be
            defined by providing a list of initial guesses. This is equivalent
            to the example above:

            ```yaml
            controls:
              - name: point
                max: 1.0
                min: -1.0
                perturbation_magnitude: 0.001
                variables:
                  - name: x
                    initial_guess: [0.25, 0.25, 0.25]
            ```
        """
        ),
        min_length=1,
    )
    objective_functions: list[ObjectiveFunctionConfig] = Field(
        description=dedent(
            """
            List of objective function specifications.
            """
        ),
        min_length=1,
    )
    optimization: OptimizationConfig = Field(
        default_factory=OptimizationConfig,
        description=dedent(
            """
            Backend optimizer options.

            Ensemble-based optimization in EVEREST is handled internally by the
            `ropt` library for robust optimization, which in turn uses a plugin
            mechanism to provide multiple low-level optimization backends. By
            default EVEREST includes backends based on the Dakota optimization
            package and on the SciPy package.

            Many of the optimization options in this section are handled by
            `ropt` in an uniform way, i.e. they will be handled identically by
            the backend optimization algorithm. However, some options may be
            handled differently, or not be supported, depending on the
            optimization backend used. If this is the case, this will be
            indicated in the description of the option.
            """
        ),
    )
    model: ModelConfig = Field(
        description=dedent(
            """
            Configuration of the ensemble model that is optimized.
            """
        ),
    )
    environment: EnvironmentConfig = Field(
        default_factory=EnvironmentConfig,
        description=dedent(
            """
            The environment of the optimization run.

            This specifies which folders are used for simulation and output, as
            well as the level of detail in the logs""",
        ),
    )
    wells: list[WellConfig] | None = Field(
        default=None,
        description=dedent(
            """
            [Deprecated]

            An optional list of well configurations.

            Each well configuration consists of a `name` field, and an optional
            `drill_time` field. All variables in control groups with
            `control.type == "well_control"` must also be listed in this
            section.

            If not present, a minimal well configuration containing only the
            names of wells will be derived from controls that have
            `control.type == "well_control"`.
            """
        ),
    )
    definitions: dict[str, Any] = Field(
        default_factory=dict[str, Any],
        description=dedent(
            """
            Section for specifying variables.

            Used to specify variables that will be replaced in the file when
            encountered as `r{{ NAME }}`.
            """
        ),
    )
    input_constraints: list[InputConstraintConfig] = Field(
        default_factory=list,
        description=dedent(
            """
            A list of input constraint definitions.

            Input constraints (linear constraints) are defined by a set of
            linear equations that must be equal to (or less- or greater-than) a
            given right-hand-side value. The optimizer will be directed to limit
            the control variables, during optimization, to the set of of values
            that obey all of these equations (i.e. find feasible control values).

            The values of the linear constraints are calculated directly from
            the control vector values and do not require the results of the
            forward model that is being optimized.

            How linear constraints are handled depends on the backend
            optimization algorithm: some may keep the control variables feasible
            during the entire optimization, some may allow constraint violations
            at intermediate trial points.
            """
        ),
    )
    output_constraints: list[OutputConstraintConfig] = Field(
        default_factory=list,
        description=dedent(
            """
            A list of output constraint definitions.

            Output constraints (non-linear constraints) are defined by a set of
            arbitrary functions that must be equal to (or less- or greater-than)
            a given right-hand-side value. The optimizer will attempt to find a
            solution that maximizes the objective function and does not violate
            these constraints.

            The values of the non-linear constraints must be provided by the
            forward model that is being optimized.

            How non-linear constraints are handled depends on the backend
            optimization algorithm: in most cases some intermediate trial points
            will violate the constraint.
            """
        ),
    )
    install_jobs: list[InstallForwardModelStepConfig] = Field(
        default_factory=list,
        description=dedent(
            """
            A list of jobs to install.

            This defines the set of executables that can be referenced in the
            `forward_model` section.
            """
        ),
        validate_default=True,
    )
    install_workflow_jobs: list[InstallWorkflowJobConfig] = Field(
        default_factory=list,
        description=dedent(
            """
            A list of workflow jobs to install.

            This defines the set of executables that can be referenced in the
            `workflows` section.
            """
        ),
    )
    install_data: list[InstallDataConfig] = Field(
        default_factory=list,
        description=dedent(
            """
            A list of directories and/or files to copy or link to the directory
            where the evaluation jobs will run.
            """
        ),
    )
    install_templates: list[InstallTemplateConfig] = Field(
        default_factory=list,
        description=dedent(
            """
            Generate files using a jinja2 template.

            A list of template files to be rendered to an output file. Extra
            JSON or YAML files can be provided with data that will be exposed as
            variables to the jinja2 renderer.

            Example:

            Given two files `my_input.json` and `tmpl.jinja`, stored in a
            `files` directory:

            `files/my_input.json`:

            ```json
            {
                "my_variable": "my_value"
            }
            ```

            and `files/tmpl.jinja`:

            ```text
            This is written in my file: {{my_input.my_variable}}
            ```

            Add this to the config file:

            ```yaml
            install_data:
              - source: files
                target: files

            install_templates:
              - template: files/tmpl.jinja
                output_file: my_output.txt
                extra_data: files/my_input.json
            ```

            This will produce an output file with the content:

            ```text
            This is written in my file: my_value
            ```
            """
        ),
    )
    server: ServerConfig = Field(
        default_factory=ServerConfig,
        description=dedent(
            """
            Defines EVEREST server settings, i.e., which queue system, queue
            name and queue options are used for the everest server. This makes
            it possible to reduce the resource requirements for the server that
            tend to be low compared with the forward models. This may prevent
            situations where everest times out because it can not add the server
            to the queue.

            Queue system and queue name defaults to the same as simulator, and
            the server should not need to be configured by most users. This is
            also true for the `--include-host` and `--exclude-host` options that are
            used by the SLURM driver.

            Note that changing values in this section has no impact on the
            resource requirements of the forward models.
            """
        ),
    )
    simulator: SimulatorConfig = Field(
        default_factory=SimulatorConfig,
        description=dedent(
            """
            Defines simulator settings, i.e., which queue system, queue
            name and queue options are used for running the forward models.
            """
        ),
        examples=[simulator_example],
    )
    forward_model: list[ForwardModelStepConfig] = Field(
        default_factory=list,
        description=dedent(
            """
            The list of jobs to run.
            """
        ),
    )
    workflows: WorkflowConfig = Field(
        default_factory=WorkflowConfig,
        description=dedent(
            """
            Optional workflow jobs to run during optimization.
            """
        ),
    )
    export: ExportConfig = Field(
        default_factory=ExportConfig,
        description=dedent(
            """
            Settings to control the exports of an optimization run by everest.
            """
        ),
    )
    config_path: SkipJsonSchema[Path] = Field()
    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def validate_scales(self) -> Self:
        errors: list[str] = []
        if self.optimization.auto_scale:
            errors.extend(
                "The auto_scale option in the optimization section and the "
                f"scale options in the {key} section are mutually exclusive."
                for key in (
                    "objective_functions",
                    "input_constraints",
                    "output_constraints",
                )
                if any(item.scale is not None for item in getattr(self, key))
            )
            if any(o.offset is not None for o in self.objective_functions):
                errors.append(
                    "The auto_scale option in the optimization section and the "
                    "offset options in the objective_functions section are "
                    "mutually exclusive."
                )
            if len(errors) > 0:  # Revisit when pydantic supports ExceptionGroup.
                raise ValueError(errors)
        return self

    @model_validator(mode="after")
    def validate_queue_system(self) -> Self:
        if self.server.queue_system is None:
            self.server.queue_system = copy(self.simulator.queue_system)
            # Avoid inheriting max_runtime from the simulator's queue system.
            if isinstance(self.server.queue_system, SlurmQueueOptions):
                self.server.queue_system.max_runtime = None

        if (
            isinstance(self.server.queue_system, SlurmQueueOptions)
            and self.server.max_runtime is not None
        ):
            if self.server.queue_system.max_runtime is not None:
                ConfigWarning.warn(
                    f"Everest configuration server.max_runtime "
                    f"{self.server.max_runtime} overrides "
                    "max_runtime set in server.queue_system "
                    f"{self.server.queue_system.max_runtime}"
                )
            self.server.queue_system.max_runtime = None

        if (
            str(self.simulator.queue_system.name).lower() == "local"  # type: ignore
            and str(self.server.queue_system.name).lower()  # type: ignore
            != str(self.simulator.queue_system.name).lower()  # type: ignore
        ):
            raise ValueError(
                f"The simulator is using local as queue system "
                f"while the everest server is using {self.server.queue_system.name}. "  # type: ignore
                f"If the simulator is using local, so must the everest server."
            )
        self.server.queue_system.max_running = 1  # type: ignore
        return self

    @field_validator("forward_model", mode="before")
    @classmethod
    def consolidate_forward_model_formats(
        cls, forward_model_steps: list[dict[str, Any] | str]
    ) -> list[dict[str, Any]]:
        def format_fm(fm: str | dict[str, Any]) -> dict[str, Any]:
            if isinstance(fm, dict):
                return fm

            return {"job": fm, "results": None}

        return [format_fm(fm) for fm in forward_model_steps]

    @model_validator(mode="after")
    def validate_forward_model_job_name_installed(self, info: ValidationInfo) -> Self:
        install_jobs = self.install_jobs
        forward_model_jobs = self.forward_model
        if not forward_model_jobs:
            return self
        installed_jobs_name = [job.name for job in install_jobs]
        runtime_plugins = get_runtime_plugins(info)
        if runtime_plugins:  # Add plugin jobs
            installed_jobs_name += runtime_plugins.installed_forward_model_steps.keys()

        errors = []
        for fm_job in forward_model_jobs:
            job_name = fm_job.job.split()[0]
            if job_name not in installed_jobs_name:
                errors.append(f"unknown job {job_name}")

        if len(errors) > 0:  # Revisit when pydantic supports ExceptionGroup.
            raise ValueError(errors)
        return self

    @model_validator(mode="after")
    def validate_at_most_one_summary_forward_model(self, _: ValidationInfo) -> Self:
        summary_fms = [
            fm
            for fm in self.forward_model
            if isinstance(fm, ForwardModelStepConfig)
            and fm.results is not None
            and fm.results.type == "summary"
        ]
        if len(summary_fms) > 1:
            raise ValueError(
                f"Found ({len(summary_fms)}) "
                f"forward model steps producing summary data. "
                f"Only one summary-producing forward model step is supported."
            )

        return self

    @model_validator(mode="after")
    def validate_install_jobs(self) -> Self:
        if self.install_jobs is None:
            return self
        for job in self.install_jobs:
            if job.executable is None:
                ConfigWarning.deprecation_warn(
                    "`install_jobs: source` is deprecated, instead you should use:\n"
                    "install_jobs:\n"
                    "  - name: job-name\n"
                    "    executable: path-to-executable\n"
                )
            break
        return self

    @model_validator(mode="after")
    def validate_install_workflow_jobs(self) -> Self:  # pylint: disable=E0213
        if self.install_workflow_jobs is None:
            return self
        for job in self.install_workflow_jobs:
            if job.executable is None:
                ConfigWarning.deprecation_warn(
                    "`install_workflow_jobs: source` is deprecated, "
                    "instead you should use:\n"
                    "install_workflow_jobs:\n"
                    "  - name: job-name\n"
                    "    executable: path-to-executable\n"
                )
            break
        return self

    @model_validator(mode="after")
    def validate_job_executables(self) -> Self:  # pylint: disable=E0213
        def _check_jobs(jobs: list[InstallJobConfigSubclass]) -> list[str]:
            errors = []
            for job in jobs:
                if job.executable is None:
                    continue
                executable = Path(job.executable)
                if not executable.is_absolute():
                    executable = self.config_directory / executable
                if executable.exists():
                    if executable.is_dir():
                        errors.append(
                            "Expected executable file, "
                            f"but {job.executable!r} is a directory"
                        )
                    elif not os.access(executable, os.X_OK):
                        errors.append(f"File not executable: {job.executable!r}")
                else:
                    errors.append(f"Could not find executable: {job.executable!r}")
            return errors

        errors = []
        if self.install_jobs is not None:
            errors.extend(_check_jobs(self.install_jobs))
        if self.install_workflow_jobs is not None:
            errors.extend(_check_jobs(self.install_workflow_jobs))
        if len(errors) > 0:  # Revisit when pydantic supports ExceptionGroup.
            raise ValueError(errors)
        return self

    @model_validator(mode="after")
    def validate_workflow_name_installed(self) -> Self:  # pylint: disable=E0213
        workflows = self.workflows

        installed_jobs_name = [job.name for job in self.install_workflow_jobs]

        errors = []
        workflows_dict = workflows.model_dump()
        for trigger in ("pre_simulation", "post_simulation"):
            trigger_jobs = workflows_dict.get(trigger) or []
            for workflow_job in trigger_jobs:
                job_name = workflow_job.split()[0]
                if job_name not in installed_jobs_name:
                    errors.append(f"unknown workflow job {job_name}")

        if len(errors) > 0:  # Revisit when pydantic supports ExceptionGroup.
            raise ValueError(errors)
        return self

    @field_validator("install_templates")
    @classmethod
    def validate_install_templates_unique_output_files(
        cls, install_templates: list[InstallTemplateConfig] | None
    ) -> list[InstallTemplateConfig] | None:
        if install_templates is None:
            return None
        check_for_duplicate_names(
            [t.output_file for t in install_templates],
            "install_templates",
            "output_file",
        )
        return install_templates

    @model_validator(mode="before")
    @classmethod
    def validate_no_data_file(cls, values: dict[str, Any]) -> dict[str, Any]:
        data_file = values.get("model", {}).get("data_file", None)
        eclbase = values.get("definitions", {}).get("eclbase", "<name_of_smspec>")

        if data_file is not None:
            message = f"""
model.data_file is deprecated and will have no effect
to read summary data from forward model, do:
(replace flow with your chosen simulator forward model)
  forward_model:
    - job: flow
      results:
        file_name: {eclbase}
        type: summary
        keys: ['FOPR', 'WOPR']"""
            raise ValueError(dedent(message.strip()))
        return values

    @model_validator(mode="before")
    @classmethod
    def use_recorded_random_seed_when_continuing(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        environment = values.get("environment")
        if not isinstance(environment, dict):
            return values
        continue_from = environment.get("continue_from")
        config_path = values.get("config_path")
        if (
            not isinstance(continue_from, str)
            or not isinstance(config_path, str | Path)
            or environment.get("random_seed") is not None
        ):
            return values
        source_dir = (Path(config_path).parent / continue_from).resolve()
        random_seed = _recorded_random_seed(source_dir / STORAGE_DIR)
        if random_seed is None:
            return values
        return values | {"environment": environment | {"random_seed": random_seed}}

    @model_validator(mode="after")
    def validate_install_templates_are_existing_files(self) -> Self:
        install_templates = self.install_templates

        if not install_templates:
            return self

        config_path = self.config_path
        model = self.model

        if not config_path or not model:
            return self

        template_paths = [t.template for t in install_templates]
        errors = []
        for template_path in template_paths:
            try:
                check_path_exists(
                    path_source=template_path,
                    config_path=config_path,
                    realizations=model.realizations,
                )
            except ValueError as e:
                errors.append(str(e))

        if len(errors) > 0:  # Revisit when pydantic supports ExceptionGroup.
            raise ValueError(errors)

        return self

    @model_validator(mode="after")
    def validate_install_data_source_exists(self) -> Self:
        install_data = self.install_data or []
        if not install_data:
            return self
        config_path = self.config_path
        model = self.model
        if model and config_path:
            for install_data_cfg in install_data:
                if install_data_cfg.source is not None:
                    check_path_exists(
                        install_data_cfg.source, config_path, model.realizations
                    )

        return self

    @model_validator(mode="after")
    def validate_forward_models(self) -> Self:
        install_data = self.install_data

        with InstallDataContext(install_data, self.config_path) as context:
            for realization in self.model.realizations:
                context.add_links_for_realization(realization)
            validate_forward_model_configs(
                self.forward_model_step_commands, self.install_jobs
            )
        return self

    @model_validator(mode="after")
    def validate_forward_model_step_arguments(self) -> Self:
        if not self.forward_model:
            return self

        validate_forward_model_step_arguments(self.forward_model_step_commands)

        return self

    @model_validator(mode="after")
    def validate_input_constraints_weight_definition(self) -> Self:
        input_constraints = self.input_constraints
        if not input_constraints:
            return self

        controls = self.controls
        if controls is None:
            return self
        control_names = [
            name for config in self.controls for name in config.formatted_control_names
        ]
        control_names_deprecated = [
            name
            for config in self.controls
            for name in config.formatted_control_names_dotdash
        ]
        errors = []

        for input_const in input_constraints:
            for key in input_const.weights:
                if key in control_names_deprecated and key not in control_names:
                    ConfigWarning.deprecation_warn(
                        f"Deprecated input control name: {key} "
                        f"reference in input constraint. This format is deprecated, "
                        f"please use only '.' as delimiters: {key.replace('-', '.')}"
                    )
                elif key not in control_names and key not in control_names_deprecated:
                    errors.append(
                        f"Input control weight name {key} "
                        f"does not match any instance of "
                        f"control_name.variable_name.variable_index"
                    )

        if len(errors) > 0:  # Revisit when pydantic supports ExceptionGroup.
            raise ValueError(errors)

        return self

    @model_validator(mode="after")
    def validate_variable_name_match_well_name(self) -> Self:
        controls = self.controls
        wells = self.wells
        if controls is None or wells is None:
            return self
        well_names = [w.name for w in wells]
        if not well_names:
            return self
        for c in controls:
            if c.type != "well_control":
                continue
            for v in c.variables:
                if v.name not in well_names:
                    raise ValueError("Variable name does not match any well name")

        return self

    @model_validator(mode="after")
    def deprecate_wells(self) -> Self:
        if "wells" in self.model_fields_set:
            ConfigWarning.deprecation_warn(_WELLS_DEPRECATION)
        return self

    @field_validator("wells")
    @no_type_check
    @classmethod
    def validate_unique_well_names(cls, wells: list[WellConfig] | None):
        if wells is None:
            return None
        check_for_duplicate_names([w.name for w in wells], "well", "name")
        return wells

    @model_validator(mode="after")
    def validate_min_realizations_success(self) -> Self:
        realization_num = len(self.model.realizations)
        if (
            self.optimization.min_realizations_success is None
            or self.optimization.min_realizations_success > realization_num
        ):
            self.optimization.min_realizations_success = realization_num
        return self

    @field_validator("output_constraints")
    @no_type_check
    @classmethod
    def validate_unique_output_constraint_names(
        cls, output_constraints: list[OutputConstraintConfig]
    ):
        check_for_duplicate_names(
            [c.name for c in output_constraints], "output constraint", "name"
        )
        return output_constraints

    @model_validator(mode="after")
    def validate_output_constraint_names_do_not_clash(self) -> Self:
        objective_names = {objective.name for objective in self.objective_functions}
        control_names = {control.name for control in self.controls} | {
            name
            for control in self.controls
            for name in control.formatted_control_names
        }
        errors = [
            f"Output constraint name '{constraint.name}' is already used as {kind} name"
            for constraint in self.output_constraints
            for kind, names in (
                ("an objective function", objective_names),
                ("a control", control_names),
            )
            if constraint.name in names
        ]
        if errors:
            raise ValueError("\n".join(errors))
        return self

    @field_validator("objective_functions")
    @no_type_check
    @classmethod
    def validate_objective_function_weights_for_all_or_none(cls, functions):  # ruff: ignore[missing-type-function-argument]
        objective_names = [function.name for function in functions]
        weights = [
            function.weight for function in functions if function.weight is not None
        ]
        if weights and len(weights) != len(objective_names):
            raise ValueError(
                "Weight should be given either for all of the objectives"
                " or for none of them"
            )
        if weights and sum(weights) < float_info.epsilon:
            msg = (
                "The sum of the objective weights should be greater than 0"
                if len(weights) > 1
                else "The objective weight should be greater than 0"
            )
            raise ValueError(msg)

        return functions

    @field_validator("config_path")
    @no_type_check
    @classmethod
    def validate_config_path_exists_and_is_writeable(cls, config_path):  # ruff: ignore[missing-type-function-argument]
        """
        `os.path.exists()` swallows all OSErrors instead returning false.
        `Path.exists()` only shares this behavior for `>py-3.12`.
        Replace with `Path.exists()` when we drop support for python 3.12.
        """
        path = Path(config_path).resolve()
        # Will also return False if path is unreachable.
        if not os.path.exists(path):  # ruff: ignore[os-path-exists]
            raise ValueError(f"No such file or directory {path!s}")
        if not os.access(path.parent, os.W_OK | os.X_OK):
            raise ValueError(f"'{path.parent!s}' is not writeable or executable")
        return config_path

    @model_validator(mode="after")
    def validate_simulation_dir_has_no_whitespace(self) -> Self:
        if any(char.isspace() for char in self.simulation_dir):
            msg = (
                f"Simulation folder path '{self.simulation_dir}' cannot contain "
                "whitespace"
            )
            if self.definitions:
                msg += (
                    ". Check that all definitions have 'r' in front, "
                    "e.g. path/to/r{{ case }}"
                )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_simulation_folder_is_writeable(self) -> Self:
        simulation_folder = Path(self.simulation_dir)
        try:
            nearest_existing = next(
                path
                for path in (simulation_folder, *simulation_folder.parents)
                if Path(path).exists(follow_symlinks=False)
            )
        except PermissionError as err:
            raise ValueError(
                f"Cannot create simulation folder '{simulation_folder}': "
                "a parent directory is not accessible"
            ) from err

        if not Path(nearest_existing).is_dir():
            raise ValueError(
                f"Cannot create simulation folder '{simulation_folder}': "
                f"'{nearest_existing}' is not a directory"
            )
        if not os.access(nearest_existing, os.W_OK | os.X_OK):
            raise ValueError(
                f"Cannot create simulation folder '{simulation_folder}': "
                f"'{nearest_existing}' is not writeable or executable"
            )
        return self

    def validate_continuation(self, source_config: dict[str, object]) -> None:
        """Check that this configuration can continue from a recorded run.

        Args:
            source_config: The recorded JSON-mode configuration of the source run.

        Raises:
            ValueError: If settings outside the allowed set differ.
        """
        differences = _continue_config_differences(
            source_config, self.model_dump(mode="json")
        )
        if differences:
            raise ValueError(
                "Cannot continue from this run because configuration "
                f"settings differ: {', '.join(differences)}"
            )

    def copy(self) -> "EverestConfig":  # type: ignore
        return EverestConfig.model_validate(self.model_dump(exclude_none=True))

    @property
    def config_directory(self) -> str:
        return str(self.config_path.parent)

    @property
    def config_file(self) -> str:
        return self.config_path.name

    @property
    def output_dir(self) -> str:
        path = self.environment.output_folder

        if path is None:
            path = DEFAULT_OUTPUT_DIR

        if Path(path).is_absolute():
            return path

        cfgdir = self.config_directory

        if cfgdir is None:
            return path

        return str(Path(cfgdir) / path)

    @property
    def simulation_dir(self) -> str:
        path = self.environment.simulation_folder

        if Path(path).is_absolute():
            return path

        return str(Path(self.output_dir) / path)

    @property
    def continue_from_dir(self) -> str | None:
        path = self.environment.continue_from
        if path is None:
            return None
        return str(Path(self.config_directory) / path)

    def _get_output_subdirectory(self, subdirname: str) -> str:
        return str(Path(self.output_dir).resolve() / subdirname)

    @property
    def optimization_output_dir(self) -> str:
        """Return the path to folder with the optimization output"""
        return self._get_output_subdirectory(OPTIMIZATION_OUTPUT_DIR)

    @property
    def storage_dir(self) -> Path:
        return Path(self._get_output_subdirectory(STORAGE_DIR))

    @property
    def log_dir(self) -> str:
        return self._get_output_subdirectory(OPTIMIZATION_LOG_DIR)

    @property
    def control_names(self) -> list[str]:
        controls = self.controls or []
        return [control.name for control in controls]

    @property
    def objective_names(self) -> list[str]:
        return [objective.name for objective in self.objective_functions]

    @property
    def constraint_names(self) -> list[str]:
        return [constraint.name for constraint in self.output_constraints]

    @property
    def forward_model_step_commands(self) -> list[str]:
        return [fm.job for fm in self.forward_model]

    def to_dict(self) -> dict[str, Any]:
        the_dict = self.model_dump(exclude_none=True, exclude_unset=True)
        the_dict.setdefault("environment", {})["random_seed"] = (
            self.environment.random_seed
        )

        if "config_path" in the_dict:
            the_dict["config_path"] = str(the_dict["config_path"])

        return the_dict

    @staticmethod
    def lint_config_dict(config: ConfigDict) -> list[ErrorDetails]:
        try:
            EverestConfig.with_plugins(config)
        except ValidationError as err:
            return err.errors()
        else:
            return []

    @classmethod
    def load_file(cls, config_file: str) -> Self:
        config_path = os.path.realpath(config_file)

        if not Path(config_path).is_file():
            raise FileNotFoundError(f"File not found: {config_path}")

        config_dict = yaml_file_to_substituted_config_dict(config_path)
        try:
            return cls.with_plugins(config_dict)
        except ValidationError as error:
            raise _convert_to_everest_validation_error(error, config_path) from error

    @classmethod
    def with_plugins(cls, config_dict: dict[str, Any] | ConfigDict) -> Self:
        with use_runtime_plugins(get_site_plugins()):
            return cls(**config_dict)

    @staticmethod
    def load_file_with_argparser(
        config_path: str, parser: ArgumentParser
    ) -> Optional["EverestConfig"]:
        try:
            return EverestConfig.load_file(config_path)
        except FileNotFoundError:
            parser.error(f"File not found: {config_path}")
        except YAMLError as e:
            parser.error(
                f"The config file: <{config_path}> contains invalid YAML syntax: {e!s}"
            )
        except EverestValidationError as e:
            parser.error(
                f"Loading config file <{config_path}> failed with:\n{_format_errors(e)}"
            )
        except ValueError as e:
            parser.error(f"Loading config file <{config_path}> failed with: {e}")

    def write_to_file(
        self, output_file: str | Path | TextIO, *, drop_config_path: bool = False
    ) -> None:
        dictconf = self.to_dict()
        if drop_config_path:
            del dictconf["config_path"]
        if isinstance(output_file, str):
            output_file = Path(output_file)
        self.write_dict_to_file(dictconf, output_file)

    @staticmethod
    def write_dict_to_file(
        config: dict[str, Any],
        output_file: Path | TextIO,
        *,
        safe_and_pure: bool = True,
    ) -> None:
        yaml = YAML(typ="safe", pure=True) if safe_and_pure else YAML()
        yaml.indent(mapping=2, sequence=4, offset=2)
        yaml.preserve_quotes = True

        def strenum_representer(dumper: Representer, data: StrEnum) -> ScalarNode:
            return dumper.represent_str(data.value)

        yaml.representer.add_multi_representer(StrEnum, strenum_representer)

        yaml.default_flow_style = False
        yaml.dump(config, output_file)

    @property
    def server_queue_system(self) -> QueueSystem:
        assert self.server is not None
        assert self.server.queue_system is not None
        return self.server.queue_system.name

    def create_ert_objectives_config(self) -> EverestObjectivesConfig:
        objective_names = [o.name for o in self.objective_functions]
        return EverestObjectivesConfig(
            keys=objective_names,
            input_files=objective_names,
            weights=[
                o.weight if o.weight is not None else 1.0
                for o in self.objective_functions
            ],
            scales=[
                o.scale if o.scale is not None else 1.0
                for o in self.objective_functions
            ],
            offsets=[
                o.offset if o.offset is not None else 0.0
                for o in self.objective_functions
            ],
            objective_types=[o.type for o in self.objective_functions],
        )

    def create_ert_output_constraints_config(self) -> EverestConstraintsConfig | None:
        if len(self.output_constraints) == 0:
            return None

        constraint_names = [c.name for c in self.output_constraints]
        return EverestConstraintsConfig(
            keys=constraint_names,
            input_files=constraint_names,
            scales=[
                c.scale if c.scale is not None else 1.0 for c in self.output_constraints
            ],
            targets=[c.target for c in self.output_constraints],
            upper_bounds=[c.upper_bound for c in self.output_constraints],
            lower_bounds=[c.lower_bound for c in self.output_constraints],
        )


_WELLS_DEPRECATION = """
The `wells` section is deprecated and will be removed in a future version.

The contents of the `wells` section is currently saved as a `wells.json` file in
the working directory of each forward model run. It may be used as an input by
the forward model. After removal of the `wells` section this file will not be
generated anymore.

Please remove the `wells` section and replace its functionality using one of the
following options:

1. No action is needed if none of your forward models require `wells.json`.

2. If only the well names are needed, the forward model can read them from the
   generated control files. For each entry in the `controls` section of the
   configuration file, Everest generates a JSON file with the name of the
   `control` group. These can be used instead of `wells.json`.

3. Consult the documentation of the forward models. Some support entering the
   required information from the `wells` section directly into the configuration
   of the forward model itself.

4. As a last resort: Create a YAML or a JSON file with the same content as the
   `wells` section, and install it using an `install_data` entry in the Everest
   configuration file:

      install_data:
        - source: <path_to_file>/wells.yaml
            target: wells.yaml

   Or: copy the content of the `wells` into an `install_data` entry to generate
   a JSON file:

      install_data:
        - target: wells.json
            data:
            - name: INJ
            - name: PROD
"""
