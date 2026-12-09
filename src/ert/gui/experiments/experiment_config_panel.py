from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, override

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtCore import pyqtSlot as Slot
from PyQt6.QtWidgets import (
    QFormLayout,
    QGridLayout,
    QVBoxLayout,
    QWidget,
)

from ert.gui.ertwidgets.accordion import Accordion
from ert.gui.ertwidgets.card import Card

if TYPE_CHECKING:
    from ert.config import ParameterConfig
    from ert.run_models import RunModel
    from ert.storage import Ensemble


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


def _create_form() -> QFormLayout:
    form = QFormLayout()
    form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    form.setContentsMargins(0, 0, 0, 0)
    return form


class ExperimentConfigPanel(QWidget):
    """Settings for one experiment type, laid out as a grid of cards.

    The first card holds the settings common to all experiment types (see
    :meth:`add_common_settings`), followed by cards for the "{mode} settings"
    and the "Update settings".

    Subclasses add rows to ``options_layout`` and ``update_settings_layout``
    and call :meth:`build_layout` when done. To keep the options in the same
    order across experiment types, add them in this order (skipping the ones
    that do not apply):

    ensemble name, update method, source ensemble, prior ensemble, ensemble
    format, weights, design matrix.
    """

    experiment_configuration_changed = Signal()

    def __init__(self, run_model: type[RunModel | UtilityAction]) -> None:
        super().__init__()
        self.setContentsMargins(0, 0, 0, 0)
        self.__run_model = run_model
        self._parameter_configuration_getter: (
            Callable[[], list[ParameterConfig]] | None
        ) = None

        self.options_layout = _create_form()
        self.update_settings_layout = _create_form()
        self.common_layout = _create_form()
        self.options_accordion: Accordion | None = None
        self.update_settings_accordion: Accordion | None = None
        self.update_settings_card: QWidget | None = None
        self.common_accordion: Accordion | None = None

    def add_common_settings(
        self,
        runpath: QWidget,
        number_of_realizations: QWidget,
        active_realizations: QWidget,
        experiment_name: QWidget,
    ) -> None:
        self.common_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        self.common_layout.addRow("Experiment name:", experiment_name)
        self.common_layout.addRow("Runpath:", runpath)
        self.common_layout.addRow("Number of realizations:", number_of_realizations)
        self.common_layout.addRow("Active realizations:", active_realizations)

    def build_layout(self, *, accordions: bool = True) -> None:
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(Card.SPACING)
        grid.setRowStretch(1, 1)
        for column in range(3):
            grid.setColumnStretch(column, 1)

        column = 0
        if self.common_layout.rowCount() > 0:
            self.common_accordion = Accordion(
                "Main settings", self._wrap(self.common_layout), expanded=True
            )
            self.common_accordion.setObjectName("common_accordion")
            self._accordion_card(self.common_accordion, grid, column)
            column += 1

        if accordions:
            self.options_accordion = Accordion(
                f"{self.__run_model.name()} settings",
                self._wrap(self.options_layout),
                expanded=True,
            )
            self.options_accordion.setObjectName("options_accordion")
            self._accordion_card(self.options_accordion, grid, column)
            column += 1
            self.update_settings_accordion = Accordion(
                "Update settings",
                self._wrap(self.update_settings_layout),
                expanded=False,
            )
            self.update_settings_accordion.setObjectName("update_settings_accordion")
            self.update_settings_card = self._accordion_card(
                self.update_settings_accordion, grid, column
            )
            self.update_settings_card.setVisible(
                self.update_settings_layout.rowCount() > 0
            )
        else:
            options_card = Card()
            options_layout = QVBoxLayout(options_card)
            options_layout.setContentsMargins(16, 12, 16, 12)
            options_layout.addWidget(self._wrap(self.options_layout))
            options_layout.addStretch(1)
            grid.addWidget(options_card, 0, column)

        # Empty cells otherwise lose their adjacent gap in Qt's grid layout.
        for column in range(3):
            if grid.itemAtPosition(0, column) is None:
                grid.addWidget(QWidget(), 0, column)

        self._update_card_row_height()

    @override
    def event(self, event: QEvent | None) -> bool:
        assert event is not None
        result = super().event(event)
        if event.type() in {QEvent.Type.LayoutRequest, QEvent.Type.Resize}:
            self._update_card_row_height()
        return result

    def _update_card_row_height(self) -> None:
        grid = self.layout()
        if not isinstance(grid, QGridLayout):
            return

        height = 0
        for accordion in (
            self.common_accordion,
            self.options_accordion,
            self.update_settings_accordion,
        ):
            if accordion is None:
                continue
            card = accordion.parentWidget()
            assert card is not None
            item_index = grid.indexOf(card)
            assert item_index >= 0
            _, column, _, _ = grid.getItemPosition(item_index)
            assert column is not None
            column_width = grid.cellRect(0, column).width()
            content_width = column_width if column_width > 0 else accordion.width()
            content = accordion.content
            content_height = (
                content.heightForWidth(content_width)
                if content.hasHeightForWidth()
                else content.sizeHint().height()
            )
            height = max(height, accordion.header.height() + content_height)
        if grid.rowMinimumHeight(0) != height:
            grid.setRowMinimumHeight(0, height)

    @staticmethod
    def _accordion_card(
        accordion: Accordion, grid: QGridLayout, column: int
    ) -> QWidget:
        card = Card()
        size_policy = card.sizePolicy()
        size_policy.setRetainSizeWhenHidden(True)
        card.setSizePolicy(size_policy)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)
        card_layout.addWidget(accordion)
        card_layout.addStretch(1)
        grid.addWidget(card, 0, column)

        def update_alignment(expanded: bool) -> None:
            grid.setAlignment(
                card,
                Qt.AlignmentFlag(0) if expanded else Qt.AlignmentFlag.AlignTop,
            )

        accordion.toggled.connect(update_alignment)
        update_alignment(accordion.header.isChecked())
        return card

    @staticmethod
    def _wrap(layout: QFormLayout) -> QWidget:
        widget = QWidget()
        widget.setLayout(layout)
        return widget

    def get_experiment_type(self) -> type[RunModel | UtilityAction]:
        return self.__run_model

    def set_parameter_configuration_getter(
        self, getter: Callable[[], list[ParameterConfig]]
    ) -> None:
        self._parameter_configuration_getter = getter

    def get_parameter_configuration(self) -> list[ParameterConfig] | None:
        """The parameters this experiment will use, or None if the panel
        does not show them.
        """
        if self._parameter_configuration_getter is None:
            return None
        return self._parameter_configuration_getter()

    def get_selected_ensemble(self) -> Ensemble | None:
        """The ensemble whose stored parameters and observations the
        experiment uses instead of those in the config file, if any.
        """
        return None

    def isConfigurationValid(self) -> bool:
        return True

    def get_experiment_arguments(self) -> Any:
        return {}

    @Slot(QWidget)
    def experimentTypeChanged(self, w: QWidget) -> Any:
        pass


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
