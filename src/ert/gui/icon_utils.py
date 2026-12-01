from __future__ import annotations

from collections.abc import Callable
from importlib.resources import files
from typing import override

from PyQt6.QtCore import QPoint, QRect, QRectF, QSize, Qt
from PyQt6.QtGui import QIcon, QIconEngine, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer

from .detect_mode import is_dark_mode


class SvgIconEngine(QIconEngine):
    """Paints an SVG at the requested size, tinting ``currentColor``.

    Rendering on demand keeps the icon sharp at any icon size or pixel ratio.
    ``trailing_gap`` reserves transparent space to the right of the glyph, as
    a fraction of its width, to widen the gap to a label drawn beside it.
    """

    def __init__(
        self,
        svg_bytes: bytes,
        color_provider: Callable[[QIcon.Mode, QIcon.State], str],
        trailing_gap: float = 0.0,
    ) -> None:
        super().__init__()
        self._svg_bytes = svg_bytes
        self._color_provider = color_provider
        self._trailing_gap = trailing_gap

    @override
    def paint(
        self,
        painter: QPainter | None,
        rect: QRect,
        mode: QIcon.Mode,
        state: QIcon.State,
    ) -> None:
        if painter is None:
            return
        color = self._color_provider(mode, state)
        data = self._svg_bytes.replace(b"currentColor", color.encode())
        target = QRectF(rect)
        target.setWidth(target.width() / (1 + self._trailing_gap))
        QSvgRenderer(data).render(painter, target)

    @override
    def pixmap(self, size: QSize, mode: QIcon.Mode, state: QIcon.State) -> QPixmap:
        pixmap = QPixmap(size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        self.paint(painter, QRect(QPoint(0, 0), size), mode, state)
        painter.end()
        return pixmap

    @override
    def clone(self) -> SvgIconEngine:
        return SvgIconEngine(self._svg_bytes, self._color_provider, self._trailing_gap)


def _read_svg(name: str) -> bytes:
    path = files("ert.gui").joinpath(f"resources/eds/icons/{name}")
    if not path.is_file():
        path = files("ert.gui").joinpath(f"resources/gui/img/{name}")
    return bytes(path.read_bytes())


def load_icon(name: str, color: str | None = None) -> QIcon:
    """Load an SVG icon tinted for the current colour theme."""
    color = color or ("white" if is_dark_mode() else "#3d3d3d")
    return QIcon(SvgIconEngine(_read_svg(name), lambda _mode, _state: color))


def load_stateful_icon(
    name: str,
    resting: str,
    active: str,
    disabled: str,
    trailing_gap: float = 0.0,
) -> QIcon:
    """Load an SVG icon tinted per state (resting, active and disabled).

    The On state is used by checked (active) buttons. ``trailing_gap`` adds
    transparent space to the right of the glyph, as a fraction of its width,
    to widen the gap to a label drawn beside the icon; set the widget's icon
    size to the matching aspect ratio.
    """

    def color_provider(mode: QIcon.Mode, state: QIcon.State) -> str:
        if mode == QIcon.Mode.Disabled:
            return disabled
        return active if state == QIcon.State.On else resting

    return QIcon(SvgIconEngine(_read_svg(name), color_provider, trailing_gap))
