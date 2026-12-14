from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from ert.gui.plotting.utils.qt_creator import (
    create_checkbox_with_tooltip,
    create_group_layout,
)
from ert.gui.plotting.widgets.collapsible_section import CollapsibleSection

if TYPE_CHECKING:
    from ert.gui.plotting.utils import PlotContext

logger = logging.getLogger(__name__)


class MapOverlayOptions:
    def __init__(self, connection_point: Callable[..., object]) -> None:
        self._polygon_outline = create_checkbox_with_tooltip(
            "Polygon outline",
            "Show or hide the outline of the observation polygon on top of the maps.",
            connection_point,
            initial_checked=False,
            logger=logger,
        )

        self._map_overlay_options = CollapsibleSection(
            "Map overlay options",
            create_group_layout([self._polygon_outline]),
            expanded=True,
        )

    @property
    def polygon_outline_checkbox_state(self) -> bool:
        return self._polygon_outline.isChecked()

    def update_plot_context(self, plot_context: PlotContext) -> None:
        plot_context.polygon_outline = self.polygon_outline_checkbox_state

    def get_widget(self) -> CollapsibleSection:
        return self._map_overlay_options
