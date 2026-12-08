"""Models offered by the Cohere Transcribe plugin and the automatic model choice.

Pure data and functions: no heavy imports, so the GUI and tests can use them.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CohereModel:
    model_id: str          # stable noScribe model ID (part of the stored ModelRef)
    display_name: str      # shown in the model menu
    repo_id: str           # Hugging Face repository
    folder: str            # sub-folder of the plugin's model directory
    approx_size: str       # download size, for the user


LARGE = CohereModel(
    "cohere-transcribe-2", "Cohere Transcribe 2",
    "CohereLabs/cohere-transcribe-2.0", "cohere-transcribe-2.0", "4.3 GB",
)
NANO = CohereModel(
    "cohere-transcribe-2-nano", "Cohere Transcribe 2 Nano",
    "CohereLabs/cohere-transcribe-2.0-nano", "cohere-transcribe-2.0-nano", "1 GB",
)
AUTO_ID = "cohere-transcribe-2-auto"
AUTO_DISPLAY_NAME = "Cohere Transcribe 2 (auto)"

CONCRETE_MODELS = {model.model_id: model for model in (LARGE, NANO)}
MODEL_IDS = (AUTO_ID, LARGE.model_id, NANO.model_id)
DISPLAY_NAMES = {AUTO_ID: AUTO_DISPLAY_NAME, **{m.model_id: m.display_name for m in CONCRETE_MODELS.values()}}

# Languages the models were trained on (model card).
SUPPORTED_LANGUAGES = frozenset({
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
})

# The 2B model takes ~4.3 GB of GPU memory in bfloat16, plus activations.
MIN_VRAM_GB_FOR_LARGE = 6.0


def resolve_model(model_id: str, cuda_available: bool, vram_gb: float | None) -> tuple[CohereModel, str]:
    """Return (model, device) for a requested model ID.

    The auto model uses the 2B model on a CUDA GPU with enough memory and the
    Nano model otherwise (on the GPU if there is one, else on the CPU). On CPU,
    Nano is about as accurate and several times faster than the 2B model."""
    device = "cuda" if cuda_available else "cpu"
    if model_id == AUTO_ID:
        if cuda_available and (vram_gb or 0) >= MIN_VRAM_GB_FOR_LARGE:
            return LARGE, device
        return NANO, device
    try:
        return CONCRETE_MODELS[model_id], device
    except KeyError:
        raise ValueError(f"Unknown Cohere Transcribe model: {model_id!r}") from None


def normalize_language(language: str | None, multilingual: bool) -> str | None:
    """Map noScribe's language choice to a Cohere language code (None = auto-detect)."""
    if multilingual or not language or language == "auto":
        return None
    code = language.lower().replace("_", "-").split("-", 1)[0]
    if code not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Cohere Transcribe 2 does not support the language {language!r}. "
            f"Supported languages: {', '.join(sorted(SUPPORTED_LANGUAGES))}. "
            "Choose another language or a Whisper model."
        )
    return code
