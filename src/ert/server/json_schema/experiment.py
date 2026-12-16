from collections.abc import Mapping
from typing import Any
from uuid import UUID

from pydantic import BaseModel


class ExperimentOut(BaseModel, extra="forbid"):
    id: UUID
    name: str
    ensemble_ids: list[UUID]
    userdata: Mapping[str, Any]
    parameters: Mapping[str, dict[str, Any]]
    responses: Mapping[str, dict[str, Any]]
    observations: Mapping[str, dict[str, list[str]]]
