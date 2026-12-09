from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

from .experiment_config_panel import ExperimentConfigPanel

UTILITIES = "Utilities"


class UtilityAction(ABC):
    """An entry in the experiment type dropdown that the GUI performs itself
    instead of running an experiment.
    """

    @classmethod
    @abstractmethod
    def name(cls) -> str: ...

    @classmethod
    def display_name(cls) -> str:
        return cls.name()

    @classmethod
    @abstractmethod
    def description(cls) -> str: ...

    @classmethod
    def group(cls) -> str | None:
        return UTILITIES


@dataclass(frozen=True)
class UtilityActionResult:
    """Outcome of a :class:`UtilityTask`.

    It is shown in a message box, or with a :class:`Suggestor` when there
    are errors or warnings.
    """

    title: str
    message: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class UtilityTask:
    """Work of a :class:`UtilityAction`, run in a background thread.

    Attributes:
        description: Text shown in the progress dialog.
        run: Performs the work without touching any widgets, and returns
            ``None`` when it was cancelled.
        cancel: Called on the GUI thread when the user confirms cancelling.
            The progress dialog has a cancel button only when this is set.
    """

    description: str
    run: Callable[[], UtilityActionResult | None]
    cancel: Callable[[], None] | None = None


class UtilityActionPanel(ExperimentConfigPanel):
    """Settings for a :class:`UtilityAction`, which is performed by the
    task from :meth:`create_task` when the start button is pressed.
    """

    @abstractmethod
    def create_task(self) -> UtilityTask:
        """Read the settings and create the task. Called on the GUI thread."""
