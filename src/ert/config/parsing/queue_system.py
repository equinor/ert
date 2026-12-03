from enum import StrEnum, auto
from typing import override


def _ignore_case(enum: type[StrEnum], value: str) -> StrEnum | None:
    value = value.lower()
    for member in enum:
        if member.value.lower() == value:
            return member
    return None


class QueueSystem(StrEnum):
    LSF = auto()
    LOCAL = auto()
    TORQUE = auto()
    SLURM = auto()

    @classmethod
    @override
    def _missing_(cls, value: object) -> StrEnum | None:
        assert isinstance(value, str)
        return _ignore_case(cls, value)

    @staticmethod
    def ert_config_case() -> str:
        return "upper"

    @property
    def formatted_name(self) -> str:
        return {
            self.LSF: "LSF",
            self.LOCAL: "Local",
            self.TORQUE: "Torque/OpenPBS",
            self.SLURM: "Slurm",
        }[self]
