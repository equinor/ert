from __future__ import annotations

from typing import TYPE_CHECKING

from ert.plugins.plugin_manager import hook_specification

if TYPE_CHECKING:
    from ert.plugins.gui_message import GuiMessage


@hook_specification
def gui_startup_messages() -> list[GuiMessage]:  # type: ignore
    """Provide messages to show in a banner when the Ert GUI starts.

    Called during startup, so keep it fast. Exceptions are logged and ignored.

    :return: List of messages
    """
