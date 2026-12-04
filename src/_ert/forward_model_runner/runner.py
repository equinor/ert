import hashlib
import json
import os
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _ert.forward_model_runner.fm_dispatch import ForwardModelDescriptionJSON
from _ert.events import StdStream
from _ert.forward_model_runner.forward_model_step import ForwardModelStep
from _ert.forward_model_runner.reporting.message import (
    Checksum,
    Exited,
    Finish,
    Init,
    Manifest,
    Message,
)


class ForwardModelRunner:
    def __init__(self, steps_data: "ForwardModelDescriptionJSON") -> None:
        self.steps_data = (
            steps_data  # On disk, this is called jobs.json for legacy reasons
        )
        self.simulation_id = steps_data.get("run_id")
        self.experiment_id = steps_data.get("experiment_id")
        self.ens_id = steps_data.get("ens_id")
        self.real_id = steps_data.get("real_id")
        self.ert_pid = steps_data.get("ert_pid")
        self.utc_offset_seconds = steps_data.get("utc_offset_seconds")
        self.global_environment = steps_data.get("global_environment")
        if self.simulation_id is not None:
            os.environ["ERT_RUN_ID"] = self.simulation_id

        self.steps: list[ForwardModelStep] = []
        for index, step_data in enumerate(steps_data["jobList"]):
            self.steps.append(ForwardModelStep(step_data, index))
        self._currently_running_step: ForwardModelStep | None = None
        self._set_environment()

    def _read_manifest(self) -> dict[str, Manifest] | None:
        if not Path("manifest.json").exists():
            return None
        data = json.loads(Path("manifest.json").read_text(encoding="utf-8"))
        return {
            name: {"type": "file", "path": str(Path(file).absolute())}
            for name, file in data.items()
        }

    @staticmethod
    def _existing_std_stream_paths(step: ForwardModelStep) -> dict[StdStream, str]:
        files: dict[StdStream, str | None] = {
            "stdout": step.std_out,
            "stderr": step.std_err,
        }
        return {
            stream: str(Path(file).absolute())
            for stream, file in files.items()
            if file and Path(file).is_file()
        }

    def _populate_checksums(
        self, manifest: dict[str, Manifest] | None
    ) -> dict[str, Manifest]:
        if not manifest:
            return {}
        for info in manifest.values():
            path = Path(info["path"])
            if path.exists():
                info["md5sum"] = hashlib.md5(path.read_bytes()).hexdigest()
            else:
                info["error"] = f"Expected file {path} not created by forward model!"
        return manifest

    def run(
        self,
        names_of_steps_to_run: list[str],
        indices_of_steps_to_run: list[int] | None = None,
    ) -> Generator[Message]:
        indices = set(indices_of_steps_to_run or [])
        if not names_of_steps_to_run and not indices:
            step_queue = self.steps
        else:
            step_queue = [
                step
                for step in self.steps
                if step.name() in names_of_steps_to_run or step.index + 1 in indices
            ]
        init_message = Init(
            step_queue,
            self.simulation_id,
            self.ert_pid,
            self.ens_id,
            self.real_id,
            self.experiment_id,
            self.utc_offset_seconds,
        )

        unused = set(names_of_steps_to_run) - {step.name() for step in step_queue}
        unused_indices = indices - {step.index + 1 for step in step_queue}
        if unused or unused_indices:
            missing = sorted(unused) + sorted(unused_indices)
            init_message.with_error(
                f"{missing} does not exist. "
                f"Available forward_model steps: "
                f"{[(step.index + 1, step.name()) for step in self.steps]}"
            )
            yield init_message
            yield Finish().with_error(
                "Not all forward model steps completed successfully."
            )
            return
        else:
            yield init_message

        for step in step_queue:
            self._currently_running_step = step
            for status_update in step.run():
                if isinstance(status_update, Exited):
                    status_update.std_stream_paths = self._existing_std_stream_paths(
                        step
                    )
                yield status_update
                if not status_update.success():
                    yield Checksum(checksum_dict={}, run_path=str(Path.cwd()))
                    yield Finish().with_error(
                        "Not all forward model steps completed successfully."
                    )
                    return

        checksum_dict = self._populate_checksums(self._read_manifest())
        yield Checksum(checksum_dict=checksum_dict, run_path=str(Path.cwd()))
        yield Finish()

    def _set_environment(self) -> None:
        if self.global_environment:
            for key, value in self.global_environment.items():
                expanded_value = value
                for env_key, env_val in os.environ.items():
                    expanded_value = expanded_value.replace(f"${env_key}", env_val)
                os.environ[key] = expanded_value
