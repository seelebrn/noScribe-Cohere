"""Cohere Transcribe 2 worker (runs in a child process, see inference.py).

Messages follow the local worker protocol used by whisper_mp_worker.py:
log, status, progress, segment, state and a final result.
"""

from __future__ import annotations

import gc
import os
import platform
from pathlib import Path

from ...worker_errors import WorkerState
from . import segments as seg
from .catalog import CohereModel, resolve_model

SAMPLING_RATE = 16000
# Files needed for inference; the rest of the repository (README assets,
# tests, FP8 scales for other runtimes) is not downloaded.
_DOWNLOAD_IGNORE = ["assets/*", "tests/*", "fp8_scales.safetensors", "*.md"]
_COMPLETE_MARKER = ".noscribe-complete"


def _status(q, message_id, params=None, level="info"):
    q.put({"type": "status", "level": level, "message_id": message_id, "params": params or {}})


def _model_dir(model: CohereModel, models_dir: str | None, allow_download: bool, q) -> str:
    """Local folder of the model, downloaded once if needed and allowed."""
    if models_dir is None:
        # No noScribe folder given (e.g. tests): use the Hugging Face cache.
        from huggingface_hub import snapshot_download
        return snapshot_download(model.repo_id, ignore_patterns=_DOWNLOAD_IGNORE)
    folder = Path(models_dir) / model.folder
    if (folder / _COMPLETE_MARKER).exists():
        return str(folder)
    if not allow_download:
        raise FileNotFoundError(
            f"The model {model.display_name} is not installed in {folder} and downloads are "
            "disabled (allow_download: false in plugin-settings/local-cohere.yml). Download "
            f"https://huggingface.co/{model.repo_id} into that folder.")
    from huggingface_hub import snapshot_download
    _status(q, "cohere_download", {"model": model.display_name, "size": model.approx_size})
    folder.mkdir(parents=True, exist_ok=True)
    snapshot_download(model.repo_id, local_dir=str(folder), ignore_patterns=_DOWNLOAD_IGNORE)
    (folder / _COMPLETE_MARKER).write_text(model.repo_id + "\n", encoding="utf-8")
    _status(q, "cohere_download_done")
    return str(folder)


def _speech_chunks(audio, vad_threshold: float):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    try:
        options = VadOptions(threshold=vad_threshold, min_silence_duration_ms=500,
                             speech_pad_ms=200, max_speech_duration_s=seg.MAX_WINDOW_S)
    except TypeError:
        options = VadOptions(onset=vad_threshold, min_silence_duration_ms=500,
                             speech_pad_ms=200, max_speech_duration_s=seg.MAX_WINDOW_S)
    return get_speech_timestamps(audio, options)


def cohere_proc_entrypoint(args: dict, q):
    state = WorkerState(q, args.get("device"))
    try:
        state.update("imports")
        # transformers fetches optimised kernels from the Hugging Face Hub when the
        # `kernels` package is present. They need Triton (absent on Windows) and
        # would download code at run time: stay with plain PyTorch.
        os.environ["USE_HUB_KERNELS"] = "NO"
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        import torch
        from faster_whisper.audio import decode_audio

        state.update("device_selection")
        requested = args.get("device") or "auto"
        if requested == "cpu":
            cuda = False
        elif requested == "cuda":
            cuda = True
        else:
            cuda = platform.system() in ("Windows", "Linux") and torch.cuda.is_available()
        vram_gb = None
        if cuda:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        model_info, device = resolve_model(args["model_id"], cuda, vram_gb)
        if args["model_id"] != model_info.model_id and model_info.model_id.endswith("nano"):
            _status(q, "cohere_auto_nano")
        _status(q, "cohere_using", {"model": model_info.display_name, "device": device.upper()})

        state.update("model_loading", device=device)
        path = _model_dir(model_info, args.get("models_dir"), bool(args.get("allow_download", True)), q)
        os.environ["HF_HUB_OFFLINE"] = "1"  # everything needed is local from here on
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        if device == "cpu":
            torch.set_num_threads(int(args.get("cpu_threads", 4)))
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        # device_map loads the weights straight onto the GPU, but needs
        # `accelerate`, which noScribe does not ship; without it, load on the
        # CPU and move the model afterwards.
        import importlib.util
        load_kwargs = {"dtype": dtype, "local_files_only": True}
        if device != "cpu" and importlib.util.find_spec("accelerate") is not None:
            load_kwargs["device_map"] = device
        model = AutoModelForSpeechSeq2Seq.from_pretrained(path, **load_kwargs)
        model = model.to(device).eval()

        from .ctc_align import align_word_timestamps, install_fallback
        install_fallback(processor)

        state.update("audio_loading", device=device)
        audio_path = args.get("audio_path")
        if not audio_path or not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio path does not exist: {audio_path}")
        audio = decode_audio(audio_path, sampling_rate=SAMPLING_RATE)
        duration = len(audio) / SAMPLING_RATE

        _status(q, "vad")
        state.update("preprocessing")
        windows = seg.plan_windows(_speech_chunks(audio, float(args.get("vad_threshold", 0.5))),
                                   SAMPLING_RATE)

        language = args.get("language")
        mode = args.get("transcript_mode", "verbatim")
        batch_size = 8 if device == "cuda" else 1
        word_timestamps = True
        _status(q, "start_transcription")
        state.update("transcription")
        done_s = 0.0
        speech_s = sum(end - start for start, end in windows) / SAMPLING_RATE or 1.0
        for first in range(0, len(windows), batch_size):
            batch = windows[first:first + batch_size]
            pieces = [audio[start:end] for start, end in batch]
            inputs = processor.apply_transcription_request(
                pieces, language=language, transcript_mode=mode,
            ).to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                outputs = model.generate(**inputs, return_alignment_logits=word_timestamps)
            sequences = outputs.sequences if word_timestamps else outputs
            texts = processor.decode(sequences, skip_special_tokens=True)
            aligned = None
            if word_timestamps:
                try:
                    aligned = align_word_timestamps(
                        processor, texts, outputs.alignment_logits, inputs["attention_mask"],
                        language=language)
                except Exception as error:  # keep transcribing, with coarser timing
                    word_timestamps = False
                    q.put({"type": "log", "level": "warn",
                           "msg": f"Cohere: word timestamps unavailable ({error}); using segment times."})

            for row, ((start, end), text) in enumerate(zip(batch, texts)):
                start_s, end_s = start / SAMPLING_RATE, end / SAMPLING_RATE
                if aligned is not None and aligned[row]["chunks"]:
                    words = seg.build_words(text, aligned[row]["chunks"],
                                            aligned[row]["unaligned_words"], start_s, end_s)
                    produced = seg.split_segments(words)
                else:
                    produced = [s for s in (seg.window_segment(text, start_s, end_s),) if s]
                for segment in produced:
                    q.put({"type": "segment", "segment": segment})
                done_s += (end - start) / SAMPLING_RATE
            q.put({"type": "progress", "pct": min(100.0, 100.0 * done_s / speech_s)})
            del inputs, outputs

        q.put({"type": "result", "ok": True, "info": {
            "duration": duration,
            "language": language,
            "sample_rate": SAMPLING_RATE,
            "extensions": {"local-cohere": {"model": model_info.model_id, "device": device,
                                            "word_timestamps": word_timestamps}},
        }})

        del model, processor
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    except Exception as e:
        try:
            q.put(state.failure(e))
        except Exception:
            pass
