from __future__ import annotations

from importlib.resources import files
from string import Template
from types import ModuleType

from PyQt6.QtCore import QDir
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

from ert.ensemble_evaluator.state import REAL_STATE_TO_COLOR
from ert.gui import eds_colors
from ert.gui.detect_mode import is_dark_mode
from ert.gui.ertwidgets.suggestor import _colors as suggestor_colors


def _colors(*modules: ModuleType) -> dict[str, str]:
    return {
        name: value
        for module in modules
        for name, value in vars(module).items()
        if name.isupper() and isinstance(value, str)
    }


def theme_colors() -> dict[str, str]:
    """The colour tokens of the active (light or dark) EDS colour scheme."""
    colors = _colors(eds_colors, suggestor_colors)
    if is_dark_mode():
        colors |= eds_colors.DARK_COLORS
    return colors


def _realization_state_rules() -> str:
    rules = [
        f'QLabel[realization_state="{state}"] {{ background-color: '
        f"{QColor(*color).name()}; }}"
        for state, color in REAL_STATE_TO_COLOR.items()
    ]
    rules.append(
        'QLabel[realization_state][legend_swatch="true"] '
        "{ border: 1px solid $TEXT_DEFAULT; }"
    )
    return "\n".join(rules)


def render_eds_stylesheet() -> str:
    name = "eds_dark.qss" if is_dark_mode() else "eds_light.qss"
    template = files("ert.gui").joinpath("resources/eds", name).read_text("utf-8")
    template += _realization_state_rules()
    return Template(template).substitute(theme_colors())


def _eds_palette(palette: QPalette) -> QPalette:
    colors = theme_colors()
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            palette.setColor(group, role, QColor(colors["TEXT_DEFAULT"]))
        palette.setColor(
            QPalette.ColorGroup.Disabled, role, QColor(colors["DARK_GREY"])
        )
    return palette


def apply_eds_theme(app: QApplication) -> None:
    """Style the application like the Equinor Design System."""
    QDir.addSearchPath("img", str(files("ert.gui").joinpath("resources/eds/icons")))
    app.setPalette(_eds_palette(app.palette()))
    app.setStyleSheet(render_eds_stylesheet())
