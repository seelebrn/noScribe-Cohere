"""Cohere Transcribe plugin: catalogue, routing, segment building, alignment."""
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from noScribe.inference import LocalWorkerSettings, TranscriptionRequest, TranscriptionSegment
from noScribe.models import ModelRef
from noScribe.plugins.factory import create_builtin_registry
from noScribe.plugins.local_cohere import LocalCoherePlugin
from noScribe.plugins.local_cohere import catalog, segments
from noScribe.plugins.local_cohere.ctc_align import forced_align, merge_tokens
from noScribe.plugins.local_cohere.settings import CohereWorkerSettings
from noScribe.plugins.local_nemotron.segmentation import WordSpans

SR = 16000


# --- catalogue ---------------------------------------------------------------

@pytest.mark.parametrize(("cuda", "vram", "expected", "device"), [
    (True, 8.0, catalog.LARGE, "cuda"),
    (True, 4.0, catalog.NANO, "cuda"),
    (False, None, catalog.NANO, "cpu"),
])
def test_auto_model_uses_2b_only_on_a_large_enough_gpu(cuda, vram, expected, device):
    assert catalog.resolve_model(catalog.AUTO_ID, cuda, vram) == (expected, device)


def test_explicit_models_keep_their_size_and_unknown_ids_fail():
    assert catalog.resolve_model(catalog.LARGE.model_id, False, None) == (catalog.LARGE, "cpu")
    assert catalog.resolve_model(catalog.NANO.model_id, True, 24.0) == (catalog.NANO, "cuda")
    with pytest.raises(ValueError, match="Unknown Cohere"):
        catalog.resolve_model("whisper-large", True, 24.0)


@pytest.mark.parametrize(("language", "multilingual", "expected"), [
    ("fr", False, "fr"), ("fr-FR", False, "fr"), ("pt_BR", False, "pt"),
    (None, False, None), ("auto", False, None), ("fr", True, None),
])
def test_language_mapping(language, multilingual, expected):
    assert catalog.normalize_language(language, multilingual) == expected


def test_unsupported_language_is_rejected_with_a_helpful_message():
    with pytest.raises(ValueError, match="does not support the language 'sv'.*Whisper"):
        catalog.normalize_language("sv", False)


def test_settings_validate_values():
    assert CohereWorkerSettings.from_mapping({"device": "cpu", "allow_download": False}).device == "cpu"
    for bad in ({"device": "mps"}, {"cpu_threads": 0}, {"allow_download": "yes"}, {"unknown": 1}):
        with pytest.raises(ValueError):
            CohereWorkerSettings.from_mapping(bad)


# --- plugin ------------------------------------------------------------------

class _Host:
    def __init__(self):
        self.calls = []

    def run_transcription_worker(self, entrypoint, worker_args, **callbacks):
        self.calls.append((entrypoint, worker_args, callbacks))
        return "info"


def test_registry_lists_cohere_models_and_inherits_machine_defaults(tmp_path):
    registry = create_builtin_registry(
        {"precise": "models/precise"},
        LocalWorkerSettings(cpu_threads=8, force_whisper_cpu=True, vad_threshold=0.4),
        settings_dir=tmp_path / "plugin-settings",
    )
    plugin = registry.get("local-cohere")
    assert plugin.settings.device == "cpu"
    assert plugin.settings.cpu_threads == 8
    assert plugin.settings.vad_threshold == 0.4
    assert plugin.models_dir == tmp_path / "cohere_models"
    labels = list(registry.model_options("transcription"))
    assert "Cohere Transcribe 2 (auto)" in labels
    assert "Cohere Transcribe 2 Nano" in labels


def test_plugin_settings_file_overrides_defaults(tmp_path):
    settings_dir = tmp_path / "plugin-settings"
    settings_dir.mkdir()
    (settings_dir / "local-cohere.yml").write_text("device: cuda\nallow_download: false\n", encoding="utf-8")
    registry = create_builtin_registry({}, LocalWorkerSettings(force_whisper_cpu=True), settings_dir)
    plugin = registry.get("local-cohere")
    assert plugin.settings.device == "cuda"
    assert plugin.settings.allow_download is False


@pytest.mark.parametrize(("disfluencies", "mode"), [(True, "verbatim"), (False, "clean")])
def test_transcribe_passes_job_options_to_the_worker(disfluencies, mode):
    host = _Host()
    plugin = LocalCoherePlugin(host, None, settings=CohereWorkerSettings(cpu_threads=6))
    request = TranscriptionRequest("audio.wav", ModelRef("local-cohere", catalog.AUTO_ID),
                                   language="fr", include_disfluencies=disfluencies)
    on_segment = lambda segment: None
    assert plugin.transcribe(request, on_segment, device_override="cpu",
                             on_log=print, on_reset=lambda: None) == "info"
    entrypoint, args, callbacks = host.calls[0]
    assert entrypoint.__name__ == "cohere_proc_entrypoint"
    assert args["transcript_mode"] == mode
    assert args["language"] == "fr"
    assert args["device"] == "cpu"
    assert args["cpu_threads"] == 6
    assert set(callbacks) == {"on_segment", "on_log"}


def test_unsupported_language_fails_before_starting_a_worker():
    host = _Host()
    plugin = LocalCoherePlugin(host, None)
    request = TranscriptionRequest("audio.wav", ModelRef("local-cohere", catalog.NANO.model_id), language="sv")
    with pytest.raises(ValueError, match="does not support"):
        plugin.transcribe(request, lambda segment: None)
    assert host.calls == []


# --- windows and segments ----------------------------------------------------

def test_windows_merge_close_speech_and_split_long_silences():
    chunks = [{"start": 0, "end": 5 * SR}, {"start": 6 * SR, "end": 10 * SR},   # 1 s gap: merged
              {"start": 15 * SR, "end": 20 * SR}]                                 # 5 s gap: new window
    assert segments.plan_windows(chunks, SR) == [(0, 10 * SR), (15 * SR, 20 * SR)]


def test_windows_never_exceed_the_maximum_length():
    chunks = [{"start": i * 10 * SR, "end": (i * 10 + 9) * SR} for i in range(5)]
    windows = segments.plan_windows(chunks, SR, max_window_s=28)
    assert all(end - start <= 28 * SR for start, end in windows)
    assert windows[0] == (0, 19 * SR)
    long = segments.plan_windows([{"start": 0, "end": 70 * SR}], SR, max_window_s=28)
    assert long == [(0, 28 * SR), (28 * SR, 56 * SR), (56 * SR, 70 * SR)]


def _aligned(pairs):
    return [{"text": text, "timestamp": times} for text, times in pairs]


def test_build_words_keeps_untimed_punctuation_and_shifts_times():
    text = "C'est l'école du quartier, là ? Oui."
    aligned = _aligned([("C'est", (0.1, 0.3)), ("l'école", (0.3, 0.7)), ("du", (0.7, 0.8)),
                        ("quartier,", (0.8, 1.2)), ("là", (1.2, 1.4)), ("Oui.", (2.0, 2.3))])
    words = segments.build_words(text, aligned, [], offset_s=10.0, window_end_s=13.0)
    assert "".join(w["word"] for w in words) == " " + text
    assert [w["word"] for w in words][-2:] == [" là ?", " Oui."]
    assert words[0]["start"] == pytest.approx(10.1)
    assert words[-1]["end"] == pytest.approx(12.3)


def test_build_words_times_unaligned_words_between_neighbours():
    words = segments.build_words(
        "un deux trois", _aligned([("un", (0.0, 0.2)), ("trois", (1.0, 1.2))]),
        [{"text": "deux", "index": 1}], offset_s=0.0, window_end_s=2.0)
    assert [w["word"] for w in words] == [" un", " deux", " trois"]
    assert words[1]["start"] == pytest.approx(0.2)
    assert words[1]["end"] == pytest.approx(1.0)
    starts = [w["start"] for w in words]
    ends = [w["end"] for w in words]
    assert starts == sorted(starts) and ends == sorted(ends)


def test_segments_split_at_sentences_and_pauses_and_fit_nemotron_segmentation():
    text = "Bonjour à tous. On commence ? Oui"
    aligned = _aligned([("Bonjour", (0.0, 0.4)), ("à", (0.4, 0.5)), ("tous.", (0.5, 0.9)),
                        ("On", (1.0, 1.1)), ("commence", (1.1, 1.6)), ("Oui", (4.0, 4.3))])
    words = segments.build_words(text, aligned, [], 0.0, 5.0)
    produced = segments.split_segments(words)
    assert [s["text"] for s in produced] == [" Bonjour à tous.", " On commence ?", " Oui"]
    for item in produced:
        segment = TranscriptionSegment.from_mapping(item)
        assert segment.text.startswith(" ")
        if len(segment.words) >= 2:
            # Nemotron's speaker segmentation can use the word timings.
            assert WordSpans.from_segment(segment) is not None


def test_window_segment_without_word_times():
    assert segments.window_segment("  Bonjour   tout le monde ", 1.0, 3.0) == {
        "start": 1.0, "end": 3.0, "text": " Bonjour tout le monde", "words": []}
    assert segments.window_segment("   ", 1.0, 3.0) is None


# --- CTC alignment fallback --------------------------------------------------

@pytest.mark.skipif(importlib.util.find_spec("torchaudio") is None, reason="needs torchaudio as reference")
@pytest.mark.parametrize("seed", range(5))
def test_fallback_alignment_matches_torchaudio(seed):
    import torch
    import torchaudio.functional as F

    generator = torch.Generator().manual_seed(seed)
    num_frames, num_classes, blank = 60, 12, 11
    log_probs = torch.randn(1, num_frames, num_classes, generator=generator).log_softmax(-1)
    targets = torch.randint(0, blank, (1, 15), generator=generator)
    expected_labels, expected_scores = F.forced_align(log_probs, targets, blank=blank)
    labels, scores = forced_align(log_probs, targets, blank=blank)
    assert labels.tolist() == expected_labels.tolist()
    assert np.allclose(scores.numpy(), expected_scores.numpy(), atol=1e-5)
    expected = F.merge_tokens(expected_labels[0], expected_scores[0], blank=blank)
    spans = merge_tokens(labels[0], scores[0], blank=blank)
    assert [(s.token, s.start, s.end) for s in spans] == [(s.token, s.start, s.end) for s in expected]
    assert [s.score for s in spans] == pytest.approx([s.score for s in expected], abs=1e-5)


def test_fallback_alignment_handles_repeated_labels():
    import torch

    log_probs = torch.full((1, 6, 3), -10.0)
    for t, label in enumerate([0, 2, 0, 2, 1, 1]):   # blank = 2 between the repeated 0s
        log_probs[0, t, label] = 0.0
    labels, _ = forced_align(log_probs, torch.tensor([[0, 0, 1]]), blank=2)
    assert labels.tolist() == [[0, 2, 0, 2, 1, 1]]
    assert [(s.token, s.start, s.end) for s in merge_tokens(labels[0], torch.zeros(6), blank=2)] == [
        (0, 0, 1), (0, 2, 3), (1, 4, 6)]


def test_fallback_alignment_handles_long_targets():
    """Over 127 CTC states the backtrace once overflowed an int8 (NumPy 2)."""
    import torch

    num_labels, blank = 200, 10
    targets = [i % 10 for i in range(num_labels)]   # no two equal neighbours
    expected = [label for label in targets for label in (label, blank)]
    log_probs = torch.full((1, len(expected), 11), -10.0)
    for t, label in enumerate(expected):
        log_probs[0, t, label] = 0.0
    labels, _ = forced_align(log_probs, torch.tensor([targets]), blank=blank)
    assert labels.tolist() == [expected]


# --- desktop CPU retry -------------------------------------------------------

def test_cohere_gpu_failure_is_retried_on_cpu(monkeypatch):
    import noScribe.main as m
    from noScribe.worker_errors import WorkerError, error_result

    settings = SimpleNamespace(device="auto")
    registry = SimpleNamespace(get=lambda _: SimpleNamespace(settings=settings))
    app = SimpleNamespace(cancel=False, inference_backend=registry, logn=lambda *args: None)
    job = m.TranscriptionJob()
    job.transcription_model = ModelRef("local-cohere", catalog.AUTO_ID)
    error = WorkerError(error_result(RuntimeError("CUDA out of memory"), "cuda", "transcription"))
    assert m.App._handle_cuda_fallback(app, "whisper", error, job) is True
    assert job.whisper_cpu_fallback is True
