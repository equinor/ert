from __future__ import annotations

from typing import Any, Literal, Self, override

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtSvgWidgets import QSvgWidget
from PyQt6.QtWidgets import (
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ert.gui.eds_theme import theme_colors
from ert.gui.ertwidgets.copy_button import CopyButton
from ert.gui.icon_utils import read_svg

MessageKind = Literal["error", "warning", "deprecation"]
_COLOR_PREFIX: dict[MessageKind, str] = {
    "error": "RED",
    "warning": "YELLOW",
    "deprecation": "BLUE",
}


def _load_icon(image_name: str, color: str) -> QSvgWidget:
    widget = QSvgWidget()
    widget.load(read_svg(f"{image_name}.svg").replace(b"currentColor", color.encode()))
    widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return widget


class _CopyButton(CopyButton):
    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    @override
    def copy(self) -> None:
        self.copy_text(self.message)


class SuggestorMessage(QWidget):
    def __init__(
        self,
        kind: MessageKind,
        header: str,
        icon_name: str,
        message: str,
        locations: list[str],
    ) -> None:
        super().__init__()
        colors = theme_colors()
        self.setObjectName("suggestor_message")
        self.setProperty("kind", kind)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        header_text_color = colors[f"{_COLOR_PREFIX[kind]}_TEXT"]
        shadowEffect = QGraphicsDropShadowEffect()
        shadowEffect.setColor(QColor.fromRgb(0, 0, 0, int(0.12 * 255)))
        shadowEffect.setBlurRadius(5)
        shadowEffect.setXOffset(2)
        shadowEffect.setYOffset(4)
        self.setGraphicsEffect(shadowEffect)
        self.setContentsMargins(0, 0, 0, 0)

        self._icon = _load_icon(icon_name, header_text_color)
        self._message = message.replace("<", "&lt;").replace(">", "&gt;")
        self._locations = [loc for loc in locations if loc]

        if self._locations and not self._locations[0]:
            self._locations.pop(0)

        self._header = header
        self._header_text_color = header_text_color
        self._text_color = colors["TEXT_DEFAULT"]

        self._hbox = QHBoxLayout()
        self._hbox.setContentsMargins(16, 16, 16, 16)
        self._hbox.addWidget(self._icon, alignment=Qt.AlignmentFlag.AlignTop)
        self.setLayout(self._hbox)

        self.lbl = QLabel(self._collapsed_text())
        self.lbl.setOpenExternalLinks(False)
        self.lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl.setWordWrap(True)
        self._expanded = False
        if len(self._locations) > 1:
            self._expand_collapse_label = QLabel(self._expand_link())
            self._expand_collapse_label.setOpenExternalLinks(False)
            self._expand_collapse_label.linkActivated.connect(self._toggle_expand)

            self._vbox = QWidget()
            layout = QVBoxLayout()
            self._vbox.setLayout(layout)
            layout.addWidget(self.lbl)
            layout.addWidget(self._expand_collapse_label)
            self._hbox.addWidget(self._vbox, alignment=Qt.AlignmentFlag.AlignTop)
        else:
            self._expand_collapse_label = QLabel()
            self._hbox.addWidget(self.lbl, alignment=Qt.AlignmentFlag.AlignTop)
        self._hbox.addWidget(_CopyButton(message), alignment=Qt.AlignmentFlag.AlignTop)

    def _toggle_expand(self, _link: Any) -> None:
        if self._expanded:
            self.lbl.setText(self._collapsed_text())
            self._expand_collapse_label.setText(self._expand_link())
        else:
            self.lbl.setText(self._expanded_text())
            self._expand_collapse_label.setText(self._hide_link())
        self._expanded = not self._expanded

    def _link(self, text: str) -> str:
        return (
            f"<a href=#morelocations><span style='color: {self._header_text_color};'>"
            f"{text}</span></a>"
        )

    def _hide_link(self) -> str:
        return f" {self._link('show less')}"

    def _expand_link(self) -> str:
        return f" <a href=#morelocations>and {len(self._locations) - 1} more</a>"

    def _collapsed_text(self) -> str:
        location_paragraph = ""
        if self._locations:
            location_paragraph = (
                "<p>"
                + self._color_bold("location: ")
                + f"<div style='color: {self._text_color};'>{self._locations[0]}"
                + "</div></p>"
            )

        return self._text(location_paragraph)

    def _expanded_text(self) -> str:
        location_paragraphs = ""
        first = True
        for loc in self._locations:
            if first:
                location_paragraphs += (
                    f"<p>{self._color_bold('location:')}"
                    f"<div style='color: {self._text_color};'>"
                    f"{loc}</div></p>"
                )
                first = False
            else:
                location_paragraphs += (
                    f"<p style='color: {self._text_color};'>{loc}</p>"
                )

        return self._text(location_paragraphs)

    def _text(self, location: str) -> str:
        return (
            '<div style="font-size: 16px; line-height: 24px;">'
            + self._color_bold(self._header)
            + f"<p style='white-space: pre-wrap; color: {self._text_color};'>"
            + f"{self._message}</p>"
            + location
            + "</div>"
        )

    def _color_bold(self, text: str) -> str:
        return f'<b style="color: {self._header_text_color}">{text}</b>'

    @classmethod
    def error_msg(cls, message: str, locations: list[str]) -> Self:
        return cls("error", "Error: ", "error", message, locations)

    @classmethod
    def warning_msg(cls, message: str, locations: list[str]) -> Self:
        return cls("warning", "Warning: ", "warning", message, locations)

    @classmethod
    def deprecation_msg(cls, message: str, locations: list[str]) -> Self:
        return cls("deprecation", "Deprecation: ", "bell", message, locations)
