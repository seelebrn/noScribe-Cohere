"""
Cut short excerpts from long interviews, for compare_asr.py.

For each audio file, the script looks inside a region of the recording (by default between
20 % and 80 % of its length, to skip the introduction and the goodbyes), runs voice activity
detection, and picks windows of about --seconds seconds that:
  * start and end in a pause (no word cut in half, which would distort the WER),
  * contain as much speech as possible.
Excerpts are saved as 16 kHz mono WAV, with an empty <name>.txt next to each one for the
reference transcript, and their position in the original recording is written to
excerpts.csv.

Only the searched region is decoded, so multi-hour files are fine.

Example:
  python benchmark/make_excerpts.py "C:/.../Entretiens" samples --seconds 45 --per-file 1
"""

from __future__ import annotations

import argparse
import csv
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".webm"}


def duration_s(path: Path) -> float:
    import av
    with av.open(str(path)) as c:
        if c.duration:
            return c.duration / 1e6
        s = c.streams.audio[0]
        return float(s.duration * s.time_base)


def decode_region(path: Path, start_s: float, end_s: float) -> np.ndarray:
    """Decode [start_s, end_s] to 16 kHz mono float32, seeking instead of decoding from the start."""
    import av
    out = []
    with av.open(str(path)) as c:
        stream = c.streams.audio[0]
        c.seek(int(start_s * 1e6), any_frame=False, backward=True)  # container time base (µs)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        first_t = None
        for frame in c.decode(stream):
            if frame.time is None:
                continue
            if first_t is None:
                first_t = frame.time
            if frame.time > end_s:
                break
            for rf in resampler.resample(frame):
                out.append(rf.to_ndarray().reshape(-1))
    audio = np.concatenate(out) if out else np.zeros(0, np.float32)
    # The seek lands on a frame at or before start_s: drop the extra.
    skip = int(max(0.0, start_s - (first_t or start_s)) * SR)
    return audio[skip: skip + int((end_s - start_s) * SR)]


def speech_spans(audio: np.ndarray) -> list[tuple[int, int]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(min_silence_duration_ms=300, threshold=0.5, speech_pad_ms=0)
    return [(t["start"], t["end"]) for t in get_speech_timestamps(audio, opts)]


def pick_windows(spans, n_samples: int, target: int, count: int, margin: int):
    """Candidate windows start at a speech onset and end at the last speech offset before
    start+target (so both edges are pauses). Score = speech ratio; keep the best non-overlapping."""
    cands = []
    for i, (s0, _) in enumerate(spans):
        start = max(0, s0 - margin)
        end, speech = None, 0
        for a, b in spans[i:]:
            if b - start > target * 1.15:
                break
            end, speech = b, speech + (b - a)
        if end is None or end - start < target * 0.8:
            continue
        end = min(n_samples, end + margin)
        cands.append((speech / (end - start), start, end))
    cands.sort(reverse=True)
    chosen = []
    for score, s, e in cands:
        if all(e <= cs or s >= ce for _, cs, ce in chosen):
            chosen.append((score, s, e))
        if len(chosen) == count:
            break
    return sorted(chosen, key=lambda c: c[1])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path, help="Folder with the full recordings.")
    p.add_argument("dst", type=Path, help="Folder where excerpts are written.")
    p.add_argument("--seconds", type=float, default=45)
    p.add_argument("--per-file", type=int, default=1)
    p.add_argument("--region", default="0.2,0.8", help="Fractions of the recording to search in.")
    p.add_argument("--pattern", default="*", help="Only files matching this pattern, e.g. \"Jardin*\".")
    args = p.parse_args()

    lo, hi = (float(x) for x in args.region.split(","))
    args.dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(f for f in args.src.glob(args.pattern) if f.suffix.lower() in AUDIO_EXTS):
        dur = duration_s(path)
        print(f"{path.name}: {dur / 60:.1f} min, searching {dur * lo / 60:.1f}–{dur * hi / 60:.1f} min...")
        # One excerpt per equal slice of the region, so excerpts are spread over the interview.
        edges = np.linspace(dur * lo, dur * hi, args.per_file + 1)
        for k in range(args.per_file):
            r0, r1 = float(edges[k]), float(edges[k + 1])
            audio = decode_region(path, r0, r1)
            wins = pick_windows(speech_spans(audio), len(audio), int(args.seconds * SR), 1, int(0.15 * SR))
            if not wins:
                print(f"  ! no suitable window found in {r0 / 60:.1f}–{r1 / 60:.1f} min")
                continue
            score, s, e = wins[0]
            name = f"{path.stem}_{k + 1:02d}" if args.per_file > 1 else path.stem
            name = unicodedata.normalize("NFC", name).replace(" ", "_")
            sf.write(args.dst / f"{name}.wav", audio[s:e], SR, subtype="PCM_16")
            ref = args.dst / f"{name}.txt"
            if not ref.exists():
                ref.write_text("", encoding="utf-8")
            t0 = r0 + s / SR
            print(f"  {name}.wav: {t0 // 60:.0f}:{t0 % 60:04.1f} → +{(e - s) / SR:.1f} s, speech {100 * score:.0f}%")
            rows.append({"excerpt": f"{name}.wav", "source": path.name, "start_s": round(t0, 2),
                         "duration_s": round((e - s) / SR, 2), "speech_ratio": round(score, 3)})
    with open(args.dst / "excerpts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["excerpt", "source", "start_s", "duration_s", "speech_ratio"])
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
