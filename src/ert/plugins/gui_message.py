from dataclasses import dataclass
from enum import StrEnum


class MessageSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class GuiMessage:
    text: str
    severity: MessageSeverity = MessageSeverity.INFO
    url: str | None = None
