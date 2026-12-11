from __future__ import annotations

import logging
import types
from typing import TYPE_CHECKING, Self

from .local_ensemble import LocalEnsemble
from .mode import Mode

if TYPE_CHECKING:
    from .local_experiment import LocalExperiment
    from .local_storage import LocalStorage

logger = logging.getLogger(__name__)


class EnsembleTransaction:
    """
    A new ensemble that is written to the swap directory of the storage and
    only becomes part of the storage when committed.

    Leaving the context without committing removes the staged ensemble and
    restores the index of the experiment, so a failure while filling the
    ensemble leaves the storage unchanged.
    """

    def __init__(
        self,
        storage: LocalStorage,
        experiment: LocalExperiment,
        ensemble: LocalEnsemble,
    ) -> None:
        self._storage = storage
        self._experiment = experiment
        self._experiment_index = experiment._index.model_copy(deep=True)
        self._ensemble = ensemble
        self._committed = False

    @property
    def ensemble(self) -> LocalEnsemble:
        """The staged ensemble, which is only valid until the transaction ends."""
        return self._ensemble

    def commit(self) -> LocalEnsemble:
        """
        Moves the staged ensemble into the storage.

        Returns
        -------
        local_ensemble : LocalEnsemble
            The ensemble at its final location in the storage.
        """
        if self._committed:
            raise RuntimeError(f"Ensemble '{self._ensemble.name}' is already committed")
        path = self._storage._ensemble_path(self._ensemble.id)
        ensemble = LocalEnsemble(self._storage, self._ensemble.mount_point, Mode.WRITE)
        self._experiment._add_ensemble_id(self._ensemble.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._ensemble.mount_point.rename(path)
        self._committed = True
        ensemble._path = path
        self._storage._ensembles[ensemble.id] = ensemble
        return ensemble

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception: type[BaseException] | None,
        exception_type: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        if not self._committed:
            self._discard()

    def _discard(self) -> None:
        try:
            self._storage._remove_swap_entry(self._ensemble.mount_point)
            self._experiment._restore_index(self._experiment_index)
        except Exception:
            logger.exception("Failed to discard ensemble '%s'", self._ensemble.name)
