import numpy as np
import polars as pl

from ert.config import GenKwConfig
from ert.storage import RealizationStorageState, open_storage


def test_that_refreshing_ensemble_state_with_many_genkw_keys_is_fast(
    benchmark, tmp_path
):
    reals = 200
    num_keys = 2000
    parameter_configs = [
        GenKwConfig(
            name=f"P{i}",
            distribution={"name": "uniform", "min": 0.0, "max": 1.0},
        )
        for i in range(num_keys)
    ]

    with open_storage(tmp_path / "storage", mode="w") as storage:
        experiment = storage.create_experiment(
            experiment_config={
                "parameter_configuration": [
                    pc.model_dump(mode="json") for pc in parameter_configs
                ]
            },
        )
        ensemble = experiment.create_ensemble(ensemble_size=reals, name="default")
        values = (
            np.random.default_rng(42)
            .standard_normal(size=(reals, num_keys))
            .astype(np.float32)
        )
        df = pl.DataFrame(values, schema=[cfg.name for cfg in parameter_configs])
        ensemble.save_parameters(
            df.insert_column(
                0, pl.Series("realization", np.arange(reals, dtype=np.int32))
            )
        )

        benchmark(ensemble.refresh_ensemble_state)

        assert all(
            RealizationStorageState.PARAMETERS_LOADED in state
            for state in ensemble.get_ensemble_state()
        )
