from pathlib import Path

info = (
    "Added the everest_batch_success flag to ensembles. "
    "No change to current storage: ensembles without the flag read it as False."
)


def migrate(path: Path) -> None:
    pass
