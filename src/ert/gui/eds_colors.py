"""Colour tokens from the Equinor Design System.

Copyright (c) 2020 Equinor ASA, MIT License.
Source: https://github.com/equinor/design-system
The license text is in ``resources/eds/LICENSE``.
"""

LIGHT_GREY = "#f7f7f7"
MEDIUM_GREY = "#eaeaea"
HEAVY_GREY = "#dcdcdc"
DARK_GREY = "#bebebe"
LIGHT_GREEN = "#deedee"
MEDIUM_GREEN = "#007079"
DARK_GREEN = "#004f55"
SELECTED_HIGHLIGHT = "#e6faec"
TEXT_DEFAULT = "#3d3d3d"
TEXT_TERTIARY = "#6f6f6f"
WHITE = "#ffffff"
TEXT_ON_ACCENT = "#ffffff"
# background.input, border.interactive.neutral.emphasis and border.interactive.focus
INPUT_BACKGROUND = "#f8f8f8"
INPUT_BORDER = "#696969"
FOCUS = "#5cade5"
# background.non-interactive.accent-muted, text.on-muted.accent
BACKGROUND_ACCENT_MUTED = "#eefbfd"
TEXT_ON_MUTED_ACCENT = "#20474b"
# Mid-tone fills for status bars that carry text, from the EDS
# success, warning and danger scales
SUCCESS_FILL = "#85dd80"
WARNING_FILL = "#ffa955"
DANGER_FILL = "#ff8086"
BACKGROUND_WARNING_MUTED = "#fff5e7"
TEXT_ON_MUTED_WARNING = "#603204"

BLUE_BACKGROUND = "#d5eaf4"
BLUE_TEXT = "#045e8d"
RED_BACKGROUND = "#ffd2d1"
RED_TEXT = "#90042c"
YELLOW_BACKGROUND = "#ffe7d6"
YELLOW_TEXT = "#7f4600"

# Name of the drop-down arrow that contrasts with the select background
ARROW_DROP_DOWN_ICON = "arrow_drop_down.svg"

# The colours above are used in light mode. These are the corresponding
# tokens of the EDS dark color scheme, keyed by the same names. For example
# LIGHT_GREY is the canvas (neutral-1), WHITE the surface (neutral-15) and
# MEDIUM_GREEN the accent (accent-9).
DARK_COLORS = {
    "ARROW_DROP_DOWN_ICON": "arrow_drop_down_light.svg",
    "LIGHT_GREY": "#191a1a",
    "MEDIUM_GREY": "#1b1c1d",
    "HEAVY_GREY": "#2c2e30",
    "DARK_GREY": "#738696",
    "LIGHT_GREEN": "#273030",
    "MEDIUM_GREEN": "#8cd2da",
    "DARK_GREEN": "#ace3e9",
    "SELECTED_HIGHLIGHT": "#3c6266",
    "TEXT_DEFAULT": "#f5fdff",
    "TEXT_TERTIARY": "#738696",
    "WHITE": "#030303",
    "TEXT_ON_ACCENT": "#030303",
    "INPUT_BACKGROUND": "#191a1a",
    "INPUT_BORDER": "#b4c7d7",
    "FOCUS": "#2d8bc5",
    "BACKGROUND_ACCENT_MUTED": "#171a1a",
    "TEXT_ON_MUTED_ACCENT": "#d7fafd",
    "SUCCESS_FILL": "#227e22",
    "WARNING_FILL": "#a64c00",
    "DANGER_FILL": "#c6002d",
    "BACKGROUND_WARNING_MUTED": "#1d1916",
    "TEXT_ON_MUTED_WARNING": "#ffe7c3",
    "BLUE_BACKGROUND": "#171a1c",
    "BLUE_TEXT": "#a1e0ff",
    "RED_BACKGROUND": "#1f1717",
    "RED_TEXT": "#ffacab",
    "YELLOW_BACKGROUND": "#1d1916",
    "YELLOW_TEXT": "#ffc68d",
}
