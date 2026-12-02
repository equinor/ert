from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import matplotlib.ticker as mticker
import pandas as pd
from matplotlib.backend_bases import Event, MouseEvent
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D

from ert.gui.plotting.utils.plot_context import PlotType
from ert.gui.plotting.utils.tooltip_manager import (
    ValidatedMouseEvent,
    create_tooltip_manager,
)

logger = logging.getLogger(__name__)
if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ert.gui.plotting.utils import PlotContext


class ConditionalAxisFormatter(mticker.Formatter):
    """
    Show scientific notation only when |x| < low or |x| >= high.
    Otherwise show plain numbers.

    Parameters
    ----------
    low : float
        Lower threshold for switching to scientific notation.
    high : float
        Upper threshold for switching to scientific notation.
    precision : int
        Digits after decimal in the mantissa for scientific labels.
    """

    def __init__(
        self,
        low: float = 1e-3,
        high: float = 1e4,
        precision: int = 0,
    ) -> None:
        self.low = low
        self.high = high
        self.precision = precision

    def __call__(self, x: float, pos: int | None = None) -> str:
        if (
            x == 0
            or (self.low <= abs(x) < self.high)
            or x in {math.inf, -math.inf, math.nan}
        ):
            return f"{x:.6g}"

        s = f"{x:.{self.precision}e}"
        mant, exp = s.split("e")
        mant = mant.rstrip("0").rstrip(".")  # '-2.0' -> '-2'
        sign = "-" if exp.startswith("-") else ""
        exp_num = exp.lstrip("+-").lstrip("0") or "0"

        return f"{mant}e{sign}{exp_num}"


class PlotTools:
    @staticmethod
    def show_no_data(axes: Axes, message: str) -> None:
        axes.text(0.5, 0.5, message, ha="center", va="center", transform=axes.transAxes)
        axes.set_axis_off()

    @staticmethod
    def show_grid(axes: Axes, plot_context: PlotContext) -> None:
        config = plot_context.plotConfig()
        if config.is_grid_enabled():
            if plot_context.plot_type in {PlotType.BAR, PlotType.BOX}:
                axes.grid(axis="y", color="black", alpha=0.1)
            else:
                axes.grid(visible=True, color="black", alpha=0.4)

    @staticmethod
    def show_legend(axes: Axes, plot_context: PlotContext) -> None:
        config = plot_context.plotConfig()
        if config.is_legend_enabled() and len(config.legend_items()) > 0:
            axes.legend(config.legend_items(), config.legend_labels(), numpoints=1)

    @staticmethod
    def finalize_plot(
        plot_context: PlotContext,
        figure: Figure,
        axes: Axes,
        default_x_label: str = "Unnamed",
        default_y_label: str = "Unnamed",
    ) -> None:
        PlotTools.show_legend(axes, plot_context)
        PlotTools.show_grid(axes, plot_context)

        PlotTools._setup_labels(plot_context, default_x_label, default_y_label)

        PlotTools.set_labels_for_axes_from_context(axes, plot_context)

        axes.set_xlim(auto=False)
        axes.set_ylim(auto=False)

        PlotTools.set_title(axes, plot_context)

        if plot_context.is_date_support_active():
            figure.autofmt_xdate()

        PlotTools.remove_spines(axes, ["right", "left", "top"])

    @staticmethod
    def set_title(axes: Axes, plot_context: PlotContext) -> None:
        title = plot_context.plotConfig().title()
        if title is not None:
            axes.set_title(title)

    @staticmethod
    def _setup_labels(
        plot_context: PlotContext, default_x_label: str, default_y_label: str
    ) -> None:
        config = plot_context.plotConfig()

        if config.x_label() is None:
            config.set_x_label(default_x_label)

        if config.y_label() is None:
            config.set_y_label(default_y_label)

    @staticmethod
    def labels_on_hover(
        plot_type: PlotType,
        axes: Axes,
        figure: Figure,
        data: list[list[Line2D]]
        | PathCollection
        | list[PathCollection]
        | list[BarContainer],
        labels: list[str],
        **options: Any,
    ) -> None:
        hover_box = axes.annotate(
            "",
            xy=(0, 0),
            xytext=(-30, 10),
            textcoords="offset points",
            bbox={"boxstyle": "round,pad=0.5", "fc": "white", "alpha": 0.7},
        )
        hover_box.set_visible(False)

        hover_color = options.get("hover_color")
        disable_values = options.get("disable_values", False)

        try:
            tooltip_manager = create_tooltip_manager(
                data,
                labels,
                plot_type,
                hover_box,
                figure,
                axes,
                hover_color=hover_color,
                disable_values=disable_values,
            )
        except (TypeError, ValueError) as e:
            logger.warning(f"Failed to create tooltip manager: {e}")
            return

        wrong_event_type_flagged = False

        def _handle_event(event: Event) -> None:
            if not isinstance(event, MouseEvent):
                nonlocal wrong_event_type_flagged
                if not wrong_event_type_flagged:
                    logger.warning(f"Expected a MouseEvent, got {type(event).__name__}")
                    wrong_event_type_flagged = True
                return
            if event.inaxes != axes:
                hover_box.set_visible(False)
                figure.canvas.draw_idle()
                return
            custom_event = ValidatedMouseEvent(event, axes)
            tooltip_manager.on_hover(custom_event)

        figure.canvas.mpl_connect(
            "motion_notify_event",
            _handle_event,
        )

    @staticmethod
    def set_labels_for_axes_from_context(axes: Axes, plot_context: PlotContext) -> None:
        config = plot_context.plotConfig()
        if (x_label := config.x_label()) is not None:
            axes.set_xlabel(x_label)
        if (y_label := config.y_label()) is not None:
            axes.set_ylabel(y_label)

    @staticmethod
    def remove_spines(axes: Axes, spines_to_remove: list[str]) -> None:
        for spine in spines_to_remove:
            axes.spines[spine].set_visible(False)

    @staticmethod
    def array_is_constant(data: pd.Series | pd.DataFrame) -> bool:
        array = data.to_numpy()
        return array.shape[0] == 0 or (array[0] == array).all()

    @staticmethod
    def array_is_empty_or_non_numeric(data: pd.Series | pd.DataFrame) -> bool:
        return data.empty or not pd.api.types.is_numeric_dtype(data)
