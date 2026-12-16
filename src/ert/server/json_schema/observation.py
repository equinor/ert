from collections.abc import Mapping
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class ObservationTransformationOut(BaseModel, extra="forbid"):
    id: UUID
    name: str
    active: list[bool]
    scale: list[float]
    observation_id: UUID


class ObservationOut(BaseModel, extra="forbid"):
    id: UUID
    name: str
    errors: list[float]
    values: list[float]
    x_axis: list[Any]
    east: list[float | None] | None = None
    north: list[float | None] | None = None
    radius: list[float | None] | None = None
    records: list[UUID] | None = None
    boundary: list[list[tuple[float, float]]] | None = None
    transformation: ObservationTransformationOut | None = None
    userdata: Mapping[str, Any] = Field(default_factory=dict)
