from __future__ import annotations

import itertools
from typing import Any

from .plot_color_palettes import TABLEAU_10_COLOR_CYCLE
from .plot_style import PlotStyle
from .statistics_style import (
    BAND_AREA_STYLE,
    STATISTICS,
)


class PlotConfig:
    def __init__(
        self,
        plot_settings: dict[str, Any] | None = None,
        title: str | None = "Unnamed",
        x_label: str | None = None,
        y_label: str | None = None,
    ) -> None:
        self._title = title
        self._plot_settings = plot_settings
        if self._plot_settings is None:
            self._plot_settings = {"SHOW_HISTORY": True}

        self.set_line_color_cycle(TABLEAU_10_COLOR_CYCLE)

        self._legend_items: list[Any] = []
        self._legend_labels: list[str] = []

        self._x_label = x_label
        self._y_label = y_label

        self._default_style = PlotStyle(
            name="Default", color=None, marker="", alpha=0.8
        )

        self._history_style = PlotStyle(
            name="History",
            alpha=0.8,
            marker=".",
            width=2.0,
            enabled=self._plot_settings["SHOW_HISTORY"],
        )

        self._observations_style = PlotStyle(
            name="Observations",
            line_style="-",
            alpha=0.8,
            marker=".",
            width=1.0,
            color="#000000",
        )

        self._histogram_style = PlotStyle(name="Histogram", width=2.0)
        self._distribution_style = PlotStyle(
            name="Distribution", line_style="", marker="o", alpha=0.5, size=10.0
        )
        self._current_color: tuple[str, float] | None = None

        self._legend_enabled = True
        self._grid_enabled = True

        self._statistics_style = {
            statistic: PlotStyle(style.label, line_style="")
            for statistic, style in STATISTICS.items()
        }

        self._std_dev_factor = 1  # sigma 1 is default std dev

        self.flip_response_axis = False
        self.flip_observation_axis = False

    def set_statistics_options(
        self,
        enabled_statistics: set[str],
        *,
        fill_bands: bool,
    ) -> None:
        for statistic, style in self._statistics_style.items():
            if statistic not in enabled_statistics:
                style.line_style = ""
            elif fill_bands and STATISTICS[statistic].is_band:
                style.line_style = BAND_AREA_STYLE
            else:
                style.line_style = STATISTICS[statistic].line_style

    def get_number_of_colors(self) -> int:
        return len(self._line_color_cycle_colors)

    def set_current_color(self, index: int) -> None:
        self._current_color = self._line_color_cycle_colors[
            index % len(self._line_color_cycle_colors)
        ]

    def current_color(self) -> tuple[str, float]:
        if self._current_color is None:
            return self.next_color()

        return self._current_color

    def next_color(self) -> tuple[str, float]:
        color = next(self._line_color_cycle)
        self._current_color = color
        return self._current_color

    def set_line_color_cycle(self, color_list: list[tuple[str, float]]) -> None:
        self._line_color_cycle_colors = color_list
        self._line_color_cycle = itertools.cycle(color_list)

    def line_color_cycle(self) -> list[tuple[str, float]]:
        return self._line_color_cycle_colors

    def add_legend_item(self, label: str, item: Any) -> None:
        self._legend_items.append(item)
        self._legend_labels.append(label)

    def title(self) -> str:
        return self._title if self._title is not None else "Unnamed"

    def set_title(self, title: str | None) -> None:
        self._title = title

    def is_unnamed(self) -> bool:
        return self._title is None

    def default_style(self) -> PlotStyle:
        style = PlotStyle("Default style")
        style.copy_style_from(self._default_style)
        style.color, style.alpha = self.current_color()
        return style

    def observations_color(self) -> tuple[str, float]:
        assert self._observations_style.color
        return (self._observations_style.color, self._observations_style.alpha)

    def observations_style(self) -> PlotStyle:
        style = PlotStyle("Observations style")
        style.copy_style_from(self._observations_style)
        return style

    def history_style(self) -> PlotStyle:
        style = PlotStyle("History style")
        style.copy_style_from(self._history_style)
        return style

    def histogram_style(self) -> PlotStyle:
        style = PlotStyle("Histogram style")
        style.copy_style_from(self._histogram_style)
        style.color, style.alpha = self.current_color()
        return style

    def distribution_style(self) -> PlotStyle:
        style = PlotStyle("Distribution style")
        style.copy_style_from(self._distribution_style)
        style.color, style.alpha = self.current_color()
        return style

    def x_label(self) -> str | None:
        return self._x_label

    def y_label(self) -> str | None:
        return self._y_label

    def legend_items(self) -> list[Any]:
        return self._legend_items

    def legend_labels(self) -> list[str]:
        return self._legend_labels

    def set_x_label(self, label: str | None) -> None:
        self._x_label = label

    def set_y_label(self, label: str | None) -> None:
        self._y_label = label

    def set_observations_enabled(self, enabled: bool) -> None:
        self._observations_style.set_enabled(enabled)

    def is_observations_enabled(self) -> bool:
        return self._observations_style.is_enabled()

    def set_history_enabled(self, enabled: bool) -> None:
        self._history_style.set_enabled(enabled)

    def is_history_enabled(self) -> bool:
        return self._history_style.is_enabled()

    def is_legend_enabled(self) -> bool:
        return self._legend_enabled

    def set_standard_deviation_factor(self, value: int) -> None:
        self._std_dev_factor = value

    def get_standard_deviation_factor(self) -> int:
        return self._std_dev_factor

    def set_legend_enabled(self, enabled: bool) -> None:
        self._legend_enabled = enabled

    def is_grid_enabled(self) -> bool:
        return self._grid_enabled

    def set_grid_enabled(self, enabled: bool) -> None:
        self._grid_enabled = enabled

    def get_statistics_style(self, statistic: str) -> PlotStyle:
        style = self._statistics_style[statistic]
        copy_style = PlotStyle(style.name)
        copy_style.copy_style_from(style)
        copy_style.color, copy_style.alpha = self.current_color()
        return copy_style

    def set_observations_color(self, color_tuple: tuple[str, float]) -> None:
        self._observations_style.color, self._observations_style.alpha = color_tuple
