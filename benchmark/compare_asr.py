"""
Compare Whisper (as used by noScribe) and Cohere Transcribe 2.0 on French audio.

For each audio file in --audio-dir, each engine and each device, the script:
  * transcribes the file and saves the transcript,
  * measures the processing time and the real-time factor (RTF = processing time / audio length),
  * if a reference transcript exists (same name, .txt), computes WER and CER.

Results go to benchmark/results/<date-time>/ : one .txt per transcript, results.csv, summary.md.

Example:
  python benchmark/compare_asr.py --audio-dir samples
  python benchmark/compare_asr.py --audio-dir samples --engines whisper-turbo,cohere-nano --devices cpu --cpu-limit-seconds 120

See benchmark/README.md for details.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# transformers downloads optimised kernels from the Hub (liger-kernels) when the `kernels`
# package is installed; they need Triton, which does not exist on Windows. Without Triton,
# turn them off so the model falls back to plain PyTorch.
try:
    import triton  # noqa: F401
except ImportError:
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

# Import torch before faster-whisper: on Windows this puts torch's bundled CUDA/cuDNN
# DLLs on the search path, which CTranslate2 needs.
import torch

SAMPLE_RATE = 16000
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".webm"}
REPO_ROOT = Path(__file__).resolve().parent.parent

ENGINES = {
    # name: (family, model id, description)
    "whisper-turbo": ("whisper", "large-v3-turbo", "Whisper large-v3-turbo (noScribe 'precise')"),
    "whisper-large-v3": ("whisper", "large-v3", "Whisper large-v3"),
    "cohere": ("cohere", "CohereLabs/cohere-transcribe-2.0", "Cohere Transcribe 2.0 (2B)"),
    "cohere-nano": ("cohere", "CohereLabs/cohere-transcribe-2.0-nano", "Cohere Transcribe 2.0 Nano (450M)"),
    # CPU only: linear layers quantized to int8 (PyTorch dynamic quantization) after loading.
    "cohere-int8": ("cohere-int8", "CohereLabs/cohere-transcribe-2.0", "Cohere Transcribe 2.0 (2B), int8, CPU"),
    "cohere-nano-int8": ("cohere-int8", "CohereLabs/cohere-transcribe-2.0-nano", "Cohere Transcribe 2.0 Nano, int8, CPU"),
}

# Hesitations and backchannels commonly found in French interview transcripts.
FRENCH_FILLERS = {
    "euh", "euhm", "heu", "hum", "hmm", "mmh", "mh", "mm", "hm", "ben", "bah", "beh",
    "hein", "ah", "oh", "eh", "bon", "pff", "ouais",
}


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def load_audio(path: Path) -> np.ndarray:
    """Decode any audio/video file to 16 kHz mono float32 (same decoder as noScribe)."""
    from faster_whisper.audio import decode_audio
    return decode_audio(str(path), sampling_rate=SAMPLE_RATE).astype(np.float32)


def split_at_quiet_points(audio: np.ndarray, window_s: float, search_s: float = 10.0) -> list[np.ndarray]:
    """Cut long audio into windows of about `window_s` seconds, each cut placed at the
    quietest 100 ms frame within the last `search_s` seconds of the window. This keeps
    memory bounded for long interviews; Cohere splits each window further on its own."""
    n = len(audio)
    win = int(window_s * SAMPLE_RATE)
    if n <= win:
        return [audio]
    frame = SAMPLE_RATE // 10
    pieces, start = [], 0
    while n - start > win:
        lo = start + win - int(search_s * SAMPLE_RATE)
        hi = start + win
        seg = audio[lo:hi]
        n_frames = len(seg) // frame
        energy = (seg[: n_frames * frame].reshape(n_frames, frame) ** 2).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * frame + frame // 2
        pieces.append(audio[start:cut])
        start = cut
    pieces.append(audio[start:])
    return pieces


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

@dataclass
class Run:
    file: str
    engine: str
    device: str
    variant: str
    audio_s: float
    load_s: float
    transcribe_s: float
    text: str
    excerpt: bool = False
    wer: float | None = None
    cer: float | None = None
    wer_no_fillers: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        return self.transcribe_s / self.audio_s if self.audio_s else float("nan")


def read_noscribe_prompt(language: str, include_disfluencies: bool) -> str:
    """Same hotwords prompt noScribe passes to faster-whisper."""
    import yaml
    name = "prompt.yml" if include_disfluencies else "prompt_nd.yml"
    try:
        with open(REPO_ROOT / "prompts" / name, encoding="utf-8") as f:
            return (yaml.safe_load(f) or {}).get(language, "") or ""
    except OSError:
        return ""


class WhisperEngine:
    """faster-whisper with the settings noScribe uses (whisper_mp_worker.py)."""

    def __init__(self, model_id: str, device: str, cpu_threads: int, language: str, disfluencies: bool):
        from faster_whisper import WhisperModel
        from faster_whisper.vad import VadOptions
        self.model = WhisperModel(model_id, device=device, compute_type="auto", cpu_threads=cpu_threads)
        self.vad = VadOptions(min_silence_duration_ms=500, threshold=0.5, speech_pad_ms=50)
        self.language = language
        self.prompt = read_noscribe_prompt(language, disfluencies)
        self.variant = "disfluencies" if disfluencies else "no-disfluencies"

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=5,
            word_timestamps=True,
            hotwords=self.prompt,
            vad_filter=True,
            vad_parameters=self.vad,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    def close(self):
        del self.model


def quantize_linear_int8(model: torch.nn.Module) -> None:
    """Replace every nn.Linear by a dynamically quantized int8 Linear, one layer at a time,
    so peak RAM stays close to the bf16 model (~2 bytes/param) instead of fp32 (4 bytes/param).
    Remaining parameters (convolutions, norms, embeddings) are converted to float32, which
    CPUs compute fast. Weights end at ~1 byte/param for the linear layers."""
    import torch.ao.nn.quantized.dynamic as nnqd
    from torch.ao.quantization import default_dynamic_qconfig
    targets = [(parent, name, child)
               for parent in model.modules()
               for name, child in parent.named_children()
               if type(child) is torch.nn.Linear]
    for parent, name, child in targets:
        child.float()
        child.qconfig = default_dynamic_qconfig
        setattr(parent, name, nnqd.Linear.from_float(child))
        del child
    gc.collect()
    model.float()


class CohereEngine:
    """Cohere Transcribe 2.0 through Hugging Face transformers."""

    def __init__(self, model_id: str, device: str, cpu_threads: int, language: str,
                 mode: str, cpu_dtype: str, window_s: float, num_beams: int, int8: bool = False):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        if int8 and device != "cpu":
            raise RuntimeError("int8 variants run on CPU only")
        if device == "cpu":
            torch.set_num_threads(cpu_threads)
            dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[cpu_dtype]
        else:
            dtype = torch.bfloat16
        if int8:
            dtype = torch.bfloat16  # load at 2 bytes/param, then quantize layer by layer
        self.processor = AutoProcessor.from_pretrained(model_id)
        # device_map loads the weights straight onto the target device instead of staging
        # a full copy in RAM first (matters on 16 GB laptops).
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype, device_map=device).eval()
        if int8:
            quantize_linear_int8(self.model)
        self.language = language
        self.mode = mode
        self.variant = mode
        self.window_s = window_s
        self.num_beams = num_beams

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray) -> str:
        texts = []
        for piece in split_at_quiet_points(audio, self.window_s):
            inputs = self.processor.apply_transcription_request(
                piece, language=self.language, transcript_mode=self.mode
            ).to(self.model.device, dtype=self.model.dtype)
            gen_kwargs = {"num_beams": self.num_beams} if self.num_beams > 1 else {}
            outputs = self.model.generate(**inputs, **gen_kwargs)
            text = self.processor.decode(
                outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
            )[0]
            texts.append(text.strip())
        return " ".join(t for t in texts if t).strip()

    def close(self):
        del self.model
        del self.processor


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

# "E :", "Enquêteur :", "Interviewé 2 :", "SPEAKER_01:", "S1 :" at the start of a line.
SPEAKER_LABEL = re.compile(r"^\s*[A-ZÀ-Ý][^\s:]{0,24}(?:\s+(?:\d+|[A-ZÀ-Ý][^\s:]{0,24}))?\s*:\s+", re.MULTILINE)
TIMESTAMP = re.compile(r"\[?\(?\b\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?\b\)?\]?")
ANNOTATION = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>")


def normalize_fr(text: str, strip_speakers: bool = True, drop_fillers: bool = False) -> str:
    """Normalisation applied identically to reference and hypothesis before WER.
    Lowercase, remove annotations ([rires], (inaudible)), timestamps and speaker labels,
    unify apostrophes, turn punctuation (incl. apostrophes and hyphens) into spaces."""
    text = unicodedata.normalize("NFC", text)
    if strip_speakers:
        text = SPEAKER_LABEL.sub(" ", text)
    text = TIMESTAMP.sub(" ", text)
    text = ANNOTATION.sub(" ", text)
    text = text.lower().replace("’", "'").replace("ʼ", "'").replace("œ", "oe").replace("æ", "ae")
    text = re.sub(r"[^\w\s]|_", " ", text)  # keeps letters with accents and digits
    words = text.split()
    if drop_fillers:
        words = [w for w in words if w not in FRENCH_FILLERS]
    return " ".join(words)


def score(run: Run, reference: str, strip_speakers: bool) -> None:
    import jiwer
    ref = normalize_fr(reference, strip_speakers)
    hyp = normalize_fr(run.text, strip_speakers=False)
    if not ref:
        return
    run.wer = jiwer.wer(ref, hyp)
    run.cer = jiwer.cer(ref, hyp)
    ref_nf = normalize_fr(reference, strip_speakers, drop_fillers=True)
    hyp_nf = normalize_fr(run.text, strip_speakers=False, drop_fillers=True)
    if ref_nf:
        run.wer_no_fillers = jiwer.wer(ref_nf, hyp_nf)


# ---------------------------------------------------------------------------
# Memory measurement
# ---------------------------------------------------------------------------

class MemorySampler:
    """Samples, in a background thread, this process's RAM and the GPU's used memory.
    Reports the peak above the level measured when the sampler started, i.e. what loading
    and running the model cost. GPU memory is read device-wide (torch.cuda.mem_get_info), so
    it also covers CTranslate2 (Whisper); keep other GPU programs idle during the benchmark."""

    def __init__(self, interval: float = 0.1):
        import psutil
        import threading
        self.proc = psutil.Process()
        self.interval = interval
        self.cuda = torch.cuda.is_available()
        self.ram0 = self.ram_peak = self._ram()
        self.vram0 = self.vram_peak = self._vram()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _ram(self) -> int:
        return self.proc.memory_info().rss

    def _vram(self) -> int:
        if not self.cuda:
            return 0
        free, total = torch.cuda.mem_get_info()
        return total - free

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.ram_peak = max(self.ram_peak, self._ram())
            self.vram_peak = max(self.vram_peak, self._vram())

    def stop(self) -> tuple[float, float]:
        """Returns (peak extra RAM, peak extra VRAM) in GB."""
        self._stop.set()
        self._thread.join()
        return (self.ram_peak - self.ram0) / 2**30, (self.vram_peak - self.vram0) / 2**30


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_engine(name: str, variant: str, device: str, args):
    family, model_id, _ = ENGINES[name]
    if family == "whisper":
        return WhisperEngine(model_id, device, args.cpu_threads, args.language, variant == "disfluencies")
    return CohereEngine(model_id, device, args.cpu_threads, args.language, variant,
                        args.cohere_cpu_dtype, args.cohere_window_s, args.cohere_beams,
                        int8=family == "cohere-int8")


def engine_variants(name: str, args) -> list[str]:
    if ENGINES[name][0] == "whisper":
        return ["disfluencies" if args.whisper_disfluencies else "no-disfluencies"]
    return args.cohere_modes


def fmt(x, pct=True):
    if x is None:
        return "–"
    return f"{100 * x:.1f}%" if pct else f"{x:.2f}"


def write_summary(runs: list[Run], out: Path, args) -> None:
    lines = [
        f"# ASR comparison — {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Language: `{args.language}` · GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}"
        f" · CPU threads: {args.cpu_threads}",
        "",
        "WER/CER computed after normalisation (lowercase, no punctuation, no annotations). "
        "'WER w/o fillers' also removes hesitations (euh, ben, hein…) from both sides. "
        "RTF = processing time / audio duration (lower is faster; 0.5 means 10 min of audio takes 5 min).",
        "",
        "## Average per engine",
        "",
        "| Engine | Variant | Device | Files | WER | WER w/o fillers | CER | RTF | Load (s) | Peak RAM | Peak GPU mem |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups: dict[tuple, list[Run]] = {}
    for r in runs:
        groups.setdefault((r.engine, r.variant, r.device), []).append(r)
    for (eng, var, dev), rs in groups.items():
        scored = [r for r in rs if r.wer is not None]
        total_ref = None
        if scored:
            # Mean over files, weighted by audio duration.
            w = np.array([r.audio_s for r in scored])
            mean = lambda attr: float(np.average([getattr(r, attr) for r in scored], weights=w)) \
                if all(getattr(r, attr) is not None for r in scored) else None
            total_ref = (mean("wer"), mean("wer_no_fillers"), mean("cer"))
        rtf = sum(r.transcribe_s for r in rs) / sum(r.audio_s for r in rs)
        load = np.mean([r.load_s for r in rs])
        wer, wer_nf, cer = total_ref or (None, None, None)
        ram = max(r.extra.get("ram_gb", 0) for r in rs)
        vram = max((r.extra.get("vram_gb") or 0) for r in rs) if dev == "cuda" else None
        lines.append(f"| {eng} | {var} | {dev} | {len(rs)} | {fmt(wer)} | {fmt(wer_nf)} | {fmt(cer)} "
                     f"| {rtf:.3f} | {load:.0f} | {ram:.1f} GB | {'–' if vram is None else f'{vram:.1f} GB'} |")
    lines += ["", "Peak RAM / GPU memory: extra memory used by loading and running the model, "
              "on top of what was in use before (Windows, other applications…)."]
    lines += ["", "## Per file", "",
              "| File | Engine | Variant | Device | Audio (s) | Time (s) | RTF | WER | WER w/o fillers | CER |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        name = r.file + (" (excerpt)" if r.excerpt else "")
        lines.append(f"| {name} | {r.engine} | {r.variant} | {r.device} | {r.audio_s:.0f} | {r.transcribe_s:.1f} "
                     f"| {r.rtf:.3f} | {fmt(r.wer)} | {fmt(r.wer_no_fillers)} | {fmt(r.cer)} |")
    if any(r.excerpt for r in runs):
        lines += ["", "*(excerpt)*: CPU run limited to the first "
                  f"{args.cpu_limit_seconds:.0f} s by --cpu-limit-seconds; speed only, no WER."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio-dir", type=Path, required=True,
                   help="Folder with audio files; references are <name>.txt next to them.")
    p.add_argument("--engines", default="whisper-turbo,cohere,cohere-nano",
                   help=f"Comma-separated, among: {', '.join(ENGINES)}")
    p.add_argument("--devices", default="cuda,cpu", help="Comma-separated: cuda, cpu")
    p.add_argument("--language", default="fr")
    p.add_argument("--cohere-modes", default="verbatim,clean",
                   help="Cohere transcript modes to test: verbatim, clean or both.")
    p.add_argument("--whisper-disfluencies", action="store_true",
                   help="Use noScribe's 'include disfluencies' prompt for Whisper (default: noScribe's default prompt without).")
    p.add_argument("--cpu-threads", type=int, default=4, help="CPU threads (noScribe's default is 4).")
    p.add_argument("--cpu-limit-seconds", type=float, default=0,
                   help="On CPU, only transcribe the first N seconds of each file (speed test only, no WER). 0 = whole file.")
    p.add_argument("--cohere-cpu-dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--cohere-window-s", type=float, default=180,
                   help="Feed Cohere windows of this many seconds (bounds memory on long files).")
    p.add_argument("--cohere-beams", type=int, default=1, help="Beam size for Cohere (1 = greedy, the model's default).")
    p.add_argument("--no-strip-speakers", action="store_true",
                   help="Do not remove 'Name:' speaker labels at line starts in references.")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    args.cohere_modes = [m.strip() for m in args.cohere_modes.split(",") if m.strip()]
    for e in engines:
        if e not in ENGINES:
            p.error(f"Unknown engine '{e}'. Choose among: {', '.join(ENGINES)}")
    if "cuda" in devices and not torch.cuda.is_available():
        print("! CUDA not available in this environment: skipping GPU runs.")
        devices = [d for d in devices if d != "cuda"]
    if any(ENGINES[e][0].startswith("cohere") for e in engines):
        try:
            from transformers import AutoConfig
            AutoConfig.from_pretrained(ENGINES["cohere-nano"][1])
        except Exception as ex:
            print(f"! Cannot load the Cohere config ({ex}).\n  Your transformers version may be too old:\n"
                  '  pip install \"transformers @ git+https://github.com/huggingface/transformers\"')
            return 1

    files = sorted(f for f in args.audio_dir.iterdir() if f.suffix.lower() in AUDIO_EXTS)
    if not files:
        p.error(f"No audio files found in {args.audio_dir}")

    out = args.out / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=True)
    print(f"Results: {out}")

    print("Loading audio...")
    audio = {f: load_audio(f) for f in files}
    refs = {}
    for f in files:
        ref = f.with_suffix(".txt")
        if ref.exists() and ref.read_text(encoding="utf-8-sig").strip():
            refs[f] = ref.read_text(encoding="utf-8-sig")
    print(f"{len(files)} file(s), {len(refs)} with a reference transcript.")

    runs: list[Run] = []
    csv_path = out / "results.csv"
    fields = ["file", "engine", "variant", "device", "excerpt", "audio_s", "load_s", "transcribe_s", "rtf",
              "wer", "wer_no_fillers", "cer", "ram_gb", "vram_gb"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fields)
        writer.writeheader()
        for device in devices:
            for name in engines:
                if ENGINES[name][0] == "cohere-int8" and device != "cpu":
                    continue  # int8 variants are CPU-only
                for variant in engine_variants(name, args):
                    label = f"{name} [{variant}] on {device}"
                    print(f"\n=== {label}: loading model ===")
                    gc.collect()
                    sampler = MemorySampler()
                    t0 = time.perf_counter()
                    try:
                        engine = build_engine(name, variant, device, args)
                    except Exception as ex:
                        sampler.stop()
                        print(f"! Could not load {label}: {ex}")
                        continue
                    load_s = time.perf_counter() - t0
                    print(f"loaded in {load_s:.1f} s")
                    # Short warm-up so CUDA initialisation is not counted in the first file's time.
                    try:
                        engine.transcribe(next(iter(audio.values()))[: 5 * SAMPLE_RATE])
                    except Exception:
                        pass
                    for f in files:
                        a = audio[f]
                        excerpt = device == "cpu" and args.cpu_limit_seconds > 0 \
                            and len(a) > args.cpu_limit_seconds * SAMPLE_RATE
                        if excerpt:
                            a = a[: int(args.cpu_limit_seconds * SAMPLE_RATE)]
                        print(f"  {f.name} ({len(a) / SAMPLE_RATE:.0f} s)...", end=" ", flush=True)
                        if device == "cuda":
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        try:
                            text = engine.transcribe(a)
                        except Exception as ex:
                            print(f"FAILED: {ex}")
                            continue
                        if device == "cuda":
                            torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        run = Run(f.name, name, device, variant, len(a) / SAMPLE_RATE, load_s, dt, text, excerpt)
                        # Peak so far for this model (loading + all files transcribed up to now).
                        run.extra["ram_gb"] = (sampler.ram_peak - sampler.ram0) / 2**30
                        run.extra["vram_gb"] = (sampler.vram_peak - sampler.vram0) / 2**30 if device == "cuda" else None
                        if f in refs and not excerpt:
                            score(run, refs[f], not args.no_strip_speakers)
                        runs.append(run)
                        suffix = "_excerpt" if excerpt else ""
                        (out / f"{f.stem}.{name}.{variant}.{device}{suffix}.txt").write_text(text + "\n", encoding="utf-8")
                        print(f"{dt:.1f} s, RTF {run.rtf:.3f}"
                              + (f", WER {100 * run.wer:.1f}%" if run.wer is not None else ""))
                        writer.writerow({
                            "file": f.name, "engine": name, "variant": variant, "device": device,
                            "excerpt": excerpt, "audio_s": round(run.audio_s, 2), "load_s": round(load_s, 2),
                            "transcribe_s": round(dt, 2), "rtf": round(run.rtf, 4),
                            "wer": None if run.wer is None else round(run.wer, 4),
                            "wer_no_fillers": None if run.wer_no_fillers is None else round(run.wer_no_fillers, 4),
                            "cer": None if run.cer is None else round(run.cer, 4),
                            "ram_gb": round(run.extra["ram_gb"], 2),
                            "vram_gb": None if run.extra["vram_gb"] is None else round(run.extra["vram_gb"], 2),
                        })
                        fcsv.flush()
                    ram_gb, vram_gb = sampler.stop()
                    print(f"  peak memory for this model: RAM +{ram_gb:.1f} GB"
                          + (f", GPU +{vram_gb:.1f} GB" if device == "cuda" else ""))
                    engine.close()
                    del engine
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    # Normalised reference, to check what the WER is computed against.
    for f, ref in refs.items():
        (out / f"{f.stem}.reference_normalized.txt").write_text(
            normalize_fr(ref, not args.no_strip_speakers) + "\n", encoding="utf-8")

    write_summary(runs, out, args)
    print(f"\nDone. Summary: {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
