from collections.abc import Mapping
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from ert.storage.realization_storage_state import RealizationStorageState


class EnsembleOut(BaseModel, extra="forbid"):
    id: UUID
    size: int
    active_realizations: list[int] = []
    experiment_id: UUID | None = None
    userdata: Mapping[str, Any]
    realization_storage_states: Mapping[RealizationStorageState, int] | None = None
