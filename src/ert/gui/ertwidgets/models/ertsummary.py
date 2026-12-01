from collections import Counter, defaultdict
from collections.abc import Iterable

from typing_extensions import TypedDict

from ert.config import ErtConfig


class ObservationCount(TypedDict):
    observation_key: str
    count: int


class ErtSummary:
    def __init__(self, ert_config: ErtConfig) -> None:
        self.ert_config = ert_config

    def getForwardModels(self) -> list[str]:
        return self.ert_config.forward_model_step_name_list()

    def getObservations(self) -> list[ObservationCount]:
        return count_observations(
            (obs.name, obs.type) for obs in self.ert_config.observation_declarations
        )


def count_observations(
    declarations: Iterable[tuple[str, str]],
) -> list[ObservationCount]:
    """Count observation declarations per name, given (name, type) pairs.

    Names used by more than one observation type get the type appended.
    """
    declarations = list(declarations)
    name_to_types = defaultdict(set)
    for name, obs_type in declarations:
        name_to_types[name].add(obs_type)

    multi_type_names = {name for name, types in name_to_types.items() if len(types) > 1}

    counts = Counter(
        f"{name}[{obs_type}]" if name in multi_type_names else name
        for name, obs_type in declarations
    )
    counts_list = [
        ObservationCount({"observation_key": key, "count": count})
        for key, count in counts.items()
    ]
    return sorted(counts_list, key=lambda k: k["observation_key"].lower())
