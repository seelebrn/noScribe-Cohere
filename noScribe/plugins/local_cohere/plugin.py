"""Plugin adapter for the bundled Cohere Transcribe 2 worker."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib import resources
from pathlib import Path

from ...inference import LocalInferenceBackend
from ...models import ModelDescriptor, ModelRef
from ..manifest import PluginManifest
from .catalog import DISPLAY_NAMES, MODEL_IDS, normalize_language
from .settings import CohereWorkerSettings


def _load_manifest() -> PluginManifest:
    resource = resources.files(__package__) / "backend.json"
    with resource.open("r", encoding="utf-8") as stream:
        return PluginManifest.from_mapping(json.load(stream))


class LocalCoherePlugin:
    def __init__(self, host: LocalInferenceBackend, models_dir: Path | None = None, *,
                 settings: CohereWorkerSettings | None = None, settings_store=None):
        self.manifest = _load_manifest()
        self._host = host
        self.models_dir = Path(models_dir) if models_dir is not None else None
        self.settings = settings or CohereWorkerSettings()
        self._settings_store = settings_store
        self.settings_path = settings_store.path_for(self.manifest.id) if settings_store else None

    def list_models(self) -> list[ModelDescriptor]:
        return [
            ModelDescriptor(
                ref=ModelRef(self.manifest.id, model_id),
                display_name=DISPLAY_NAMES[model_id],
                engine=self.manifest.engine or "cohere-transcribe",
                capabilities=self.manifest.capabilities,
            )
            for model_id in MODEL_IDS
        ]

    def transcribe(self, request, on_segment, *, device_override=None, **callbacks):
        from .worker import cohere_proc_entrypoint

        if request.model.backend_id != self.manifest.id or request.model.model_id not in MODEL_IDS:
            raise ValueError(f"Unknown Cohere Transcribe model: {request.model}")
        # Reject unsupported languages before starting a worker.
        language = normalize_language(request.language, request.multilingual)
        worker_args = {
            "model_id": request.model.model_id,
            "models_dir": str(self.models_dir) if self.models_dir is not None else None,
            "allow_download": self.settings.allow_download,
            "device": device_override or self.settings.device,
            "cpu_threads": self.settings.cpu_threads,
            "vad_threshold": self.settings.vad_threshold,
            "audio_path": request.audio_path,
            "language": language,
            # noScribe's "disfluencies" option maps to Cohere's transcript modes.
            "transcript_mode": "verbatim" if request.include_disfluencies else "clean",
        }
        callbacks = {name: callback for name, callback in callbacks.items()
                     if name in ("on_log", "on_status", "on_progress", "is_cancelled")
                     and callback is not None}
        return self._host.run_transcription_worker(
            cohere_proc_entrypoint, worker_args, on_segment=on_segment, **callbacks)

    def force_cpu(self) -> None:
        self.settings.device = "cpu"
        if self._settings_store is not None:
            values = self._settings_store.load(self.manifest.id)
            values.update(asdict(self.settings))
            self._settings_store.save(self.manifest.id, values)

    def cancel(self) -> None:
        self._host.cancel()

    def close(self) -> None:
        self._host.close()
