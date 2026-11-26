from collections.abc import Mapping
from typing import Any
from uuid import UUID

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass


@dataclass
class _Experiment:
    name: str


@dataclass(config=ConfigDict(from_attributes=True))
class ExperimentOut(_Experiment):
    id: UUID
    ensemble_ids: list[UUID]
    userdata: Mapping[str, Any]
    parameters: Mapping[str, dict[str, Any]]
    responses: Mapping[str, dict[str, Any]]
    observations: Mapping[str, dict[str, list[str]]]
