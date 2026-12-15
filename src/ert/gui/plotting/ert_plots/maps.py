from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
import shapely
from matplotlib.collections import TriMesh
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path
from matplotlib.ticker import EngFormatter
from matplotlib.transforms import offset_copy

from ert.gui.plotting.ert_plots.cross import _join_obs_with_response_data
from ert.gui.plotting.ert_plots.misfits import (
    add_signed_misfit,
)
from ert.gui.plotting.utils.plot_tools import PlotTools

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ert.gui.plotting.plot_api import EnsembleObject, PlotApiKeyDefinition
    from ert.gui.plotting.utils import PlotContext
    from ert.gui.plotting.utils.plot_types import ObservationPlotLocations

MISFIT_MAP_TITLE = "Mean signed χ² Misfit"
OBSERVATIONS_MAP_TITLE = "Observations"
MEAN_SIMULATED_RESPONSE_MAP_TITLE = "Mean Simulated Response"
NO_MAP_SELECTED_MESSAGE = (
    "No map selected."
    "\n\nFrom the Map options (on the right-side panel),"
    "\nplease select at least one of the map options."
)
NOT_ENOUGH_LOCATIONS_MESSAGE = (
    "Not enough locations to draw a map"
    "\n\n At least three matched locations that do not lie"
    "\non a single line are required."
)


class MapsPlot:
    def __init__(self) -> None:
        self.dimensionality = 2
        self.requires_observations = True

    def plot(
        self,
        figure: Figure,
        plot_context: PlotContext,
        ensemble_to_data_map: dict[EnsembleObject, pd.DataFrame],
        observation_data: pd.DataFrame,
        std_dev_images: dict[str, npt.NDArray[np.float32]],
        obs_loc: ObservationPlotLocations | None,
        key_def: PlotApiKeyDefinition | None = None,
    ) -> None:
        assert key_def is not None, "key_def must be provided"
        response_type = key_def.metadata["data_origin"]
        plot_context.deactivate_date_support()
        if observation_data.empty:
            figure.text(
                0.5,
                0.5,
                "No observation data available",
                ha="center",
                va="center",
                fontsize=12,
            )
            return

        maps: list[tuple[str, Callable[[Axes], bool]]] = []
        if plot_context.observations_map:
            maps.append(
                (
                    OBSERVATIONS_MAP_TITLE,
                    lambda axes: draw_observations_map(
                        figure, axes, plot_context, observation_data
                    ),
                )
            )

        if plot_context.misfit_map:
            maps.append(
                (
                    MISFIT_MAP_TITLE,
                    lambda axes: draw_misfit_map(
                        figure,
                        axes,
                        plot_context,
                        ensemble_to_data_map,
                        observation_data,
                        response_type,
                        key_def,
                    ),
                )
            )

        if plot_context.mean_simulated_response_map:
            maps.append(
                (
                    MEAN_SIMULATED_RESPONSE_MAP_TITLE,
                    lambda axes: draw_mean_simulated_response_map(
                        figure,
                        axes,
                        plot_context,
                        ensemble_to_data_map,
                        observation_data,
                        response_type,
                        key_def,
                    ),
                )
            )

        if not maps:
            figure.text(
                0.5,
                0.5,
                NO_MAP_SELECTED_MESSAGE,
                ha="center",
                va="center",
                fontsize=12,
            )
            return

        boundaries = (
            plot_context.observation_boundaries if plot_context.polygon_outline else []
        )

        first_axes: Axes | None = None
        gridspec = figure.add_gridspec(
            2, len(maps), height_ratios=(0.8, 0.2), wspace=0.1
        )
        for column, (title, draw) in enumerate(maps):
            axes = figure.add_subplot(
                gridspec[0, column], sharex=first_axes, sharey=first_axes
            )
            first_axes = first_axes or axes
            if draw(axes) and boundaries:
                for boundary in boundaries:
                    _draw_polygon_outline(axes, boundary)
                _grey_out_outside_boundaries(axes, boundaries)
            axes.set_title(title)
            if column > 0:
                axes.tick_params(axis="y", labelleft=False)
                axes.set_ylabel("")

        figure_title = plot_context.plotConfig().title()
        if figure_title is not None:
            figure.suptitle(figure_title)


def draw_observations_map(
    figure: Figure,
    axes: Axes,
    plot_context: PlotContext,
    observation_data: pd.DataFrame,
) -> bool:

    observation = pl.from_pandas(observation_data.T)
    east = observation.get_column("EAST").to_numpy()
    north = observation.get_column("NORTH").to_numpy()
    if not _locations_can_be_triangulated(east, north):
        PlotTools.show_no_data(axes, NOT_ENOUGH_LOCATIONS_MESSAGE)
        return False

    observation_values = observation.get_column("OBS").to_numpy()

    observation_tripcolor = axes.tripcolor(
        east, north, observation_values, shading="gouraud", cmap="viridis"
    )
    _finalize_map(figure, axes, observation_tripcolor, plot_context)
    return True


def draw_misfit_map(
    figure: Figure,
    axes: Axes,
    plot_context: PlotContext,
    ensemble_to_data_map: dict[EnsembleObject, pd.DataFrame],
    observation_data: pd.DataFrame,
    response_type: Literal["seismic"],
    key_def: PlotApiKeyDefinition,
) -> bool:
    misfits_by_realization = _preprocess_ensemble_data(
        ensemble_to_data_map, observation_data, axes, "misfit", response_type, key_def
    )
    if misfits_by_realization is None:
        return False

    east = misfits_by_realization["EAST"].to_numpy()
    north = misfits_by_realization["NORTH"].to_numpy()
    misfit_values = misfits_by_realization["misfit"].to_numpy()

    vmin, vmax = (None, None)
    if plot_context.colorbar_range is not None:
        vmin, vmax = plot_context.colorbar_range
    misfit_tripcolor = axes.tripcolor(
        east,
        north,
        misfit_values,
        shading="gouraud",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    _finalize_map(figure, axes, misfit_tripcolor, plot_context)
    return True


def draw_mean_simulated_response_map(
    figure: Figure,
    axes: Axes,
    plot_context: PlotContext,
    ensemble_to_data_map: dict[EnsembleObject, pd.DataFrame],
    observation_data: pd.DataFrame,
    response_type: Literal["seismic"],
    key_def: PlotApiKeyDefinition,
) -> bool:

    responses_by_realization = _preprocess_ensemble_data(
        ensemble_to_data_map, observation_data, axes, "response", response_type, key_def
    )

    if responses_by_realization is None:
        return False

    responses_tripcolor = axes.tripcolor(
        responses_by_realization["EAST"].to_numpy(),
        responses_by_realization["NORTH"].to_numpy(),
        responses_by_realization["response"].to_numpy(),
        shading="gouraud",
        cmap="viridis",
    )

    _finalize_map(figure, axes, responses_tripcolor, plot_context)

    return True


def _locations_can_be_triangulated(
    east: npt.NDArray[np.float64], north: npt.NDArray[np.float64]
) -> bool:
    locations = np.unique(np.column_stack([east, north]), axis=0)
    if len(locations) < 3:
        return False
    return bool(np.linalg.matrix_rank(locations - locations.mean(axis=0)) == 2)


def _finalize_map(
    figure: Figure, axes: Axes, tripcolor: TriMesh, plot_context: PlotContext
) -> None:
    # Anchor the top edge so increasing map height grows the colorbar downward.
    colorbar_axes = axes.inset_axes(
        (0, -0.025, 1, 0.025),
        transform=offset_copy(axes.transAxes, fig=figure, y=-0.65, units="inches"),
    )
    colorbar_axes.set_in_layout(False)
    cbar = figure.colorbar(
        tripcolor,
        cax=colorbar_axes,
        orientation="horizontal",
    )

    cbar.ax.set_visible(plot_context.plotConfig().is_legend_enabled())
    cbar.ax.ticklabel_format(useOffset=False, style="plain")
    axes.xaxis.set_major_formatter(EngFormatter(sep=""))
    axes.yaxis.set_major_formatter(EngFormatter(sep=""))
    axes.set_aspect("equal")
    axes.set_anchor("C")
    PlotTools.finalize_plot(
        plot_context,
        figure,
        axes,
        default_x_label="east coordinate",
        default_y_label="north coordinate",
    )


def _preprocess_ensemble_data(
    ensemble_to_data_map: dict[EnsembleObject, pd.DataFrame],
    observation_data: pd.DataFrame,
    axes: Axes,
    column: Literal["misfit", "response"],
    response_type: Literal["seismic"],
    key_def: PlotApiKeyDefinition,
) -> pl.DataFrame | None:

    if not ensemble_to_data_map:
        PlotTools.show_no_data(axes, "No ensemble data available")
        return None

    if len(ensemble_to_data_map) > 1:
        PlotTools.show_no_data(
            axes, "Multiple ensembles selected; this map supports one at a time"
        )
        return None

    _, ensemble_data = next(iter(ensemble_to_data_map.items()))
    if ensemble_data.empty:
        PlotTools.show_no_data(axes, f"No {column} data available")
        return None
    ensemble_by_realization = _join_obs_with_response_data(
        ensemble_data.rename_axis("realization"),
        observation_data,
        response_type,
        key_def,
    )
    if column == "misfit":
        ensemble_by_realization = add_signed_misfit(ensemble_by_realization)
    if ensemble_by_realization.is_empty():
        PlotTools.show_no_data(axes, f"No {column} data available")
        return None

    aggregated = (
        ensemble_by_realization.group_by(["EAST", "NORTH"])
        .agg(pl.col(column).mean())
        .sort(["EAST", "NORTH"])
    )
    if not _locations_can_be_triangulated(
        aggregated["EAST"].to_numpy(), aggregated["NORTH"].to_numpy()
    ):
        PlotTools.show_no_data(axes, NOT_ENOUGH_LOCATIONS_MESSAGE)
        return None
    return aggregated


def _draw_polygon_outline(axes: Axes, outline: list[tuple[float, float]]) -> None:
    axes.add_patch(
        Polygon(outline, closed=True, fill=False, edgecolor="black", linewidth=1.5)
    )


def _grey_out_outside_boundaries(
    axes: Axes, boundaries: list[list[tuple[float, float]]]
) -> None:
    xlim, ylim = axes.get_xlim(), axes.get_ylim()
    outside = shapely.box(xlim[0], ylim[0], xlim[1], ylim[1]).difference(
        shapely.union_all([shapely.Polygon(boundary) for boundary in boundaries])
    )
    rings: list[Path] = []
    for polygon in shapely.get_parts(outside):
        oriented = shapely.geometry.polygon.orient(polygon)
        rings.extend(
            Path(np.asarray(ring.coords), closed=True)
            for ring in (oriented.exterior, *oriented.interiors)
        )
    if rings:
        axes.add_patch(
            PathPatch(
                Path.make_compound_path(*rings),
                facecolor="grey",
                edgecolor="none",
                alpha=0.6,
            )
        )
    axes.set_xlim(xlim)
    axes.set_ylim(ylim)
