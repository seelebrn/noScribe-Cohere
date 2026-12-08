"""
Build excerpt sets (WAV + reference .txt) for compare_asr.py from two public French corpora.

SUMM-RE (CC BY-SA 4.0), spontaneous meetings, one track per participant, manual
transcripts with word timings. Download a few parquet files of the *test* split from
https://huggingface.co/datasets/linagora/SUMM-RE (the train split was transcribed by Whisper:
do not use it as a reference).

CFPP2000 (free use, cite http://cfpp2000.univ-paris3.fr/ and Branca-Rosoff et al. 2012),
non-directive interviews about Paris, Transcriber (.trs) files aligned by speaker turn.
CFPP.zip from https://huggingface.co/datasets/datasets-CNRS/CFPP

Excerpts are cut on transcript boundaries (segments / speaker turns) so the reference text
matches the audio exactly. Passages that cannot be scored reliably are avoided: overlapping
speech and inaudible passages in CFPP, gaps where other participants speak in SUMM-RE.

Examples:
  python benchmark/prepare_datasets.py summre path/to/summre/data/test out/summre --count 8
  python benchmark/prepare_datasets.py cfpp path/to/CFPP.zip out/cfpp --count 8
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def decode(src, start_s: float | None = None, end_s: float | None = None) -> np.ndarray:
    """Decode an audio file or file-like object to 16 kHz mono float32, optionally a region."""
    import av
    out = []
    with av.open(src) as c:
        stream = c.streams.audio[0]
        if start_s:
            c.seek(int(start_s * 1e6), any_frame=False, backward=True)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        first_t = None
        for frame in c.decode(stream):
            if frame.time is None:
                continue
            if first_t is None:
                first_t = frame.time
            if end_s is not None and frame.time > end_s:
                break
            for rf in resampler.resample(frame):
                out.append(rf.to_ndarray().reshape(-1))
    audio = np.concatenate(out) if out else np.zeros(0, np.float32)
    if start_s:
        audio = audio[int(max(0.0, start_s - first_t) * SR):]
    if end_s is not None:
        audio = audio[: int((end_s - (start_s or 0.0)) * SR)]
    return audio


def save(dst: Path, name: str, audio: np.ndarray, text: str) -> None:
    name = unicodedata.normalize("NFC", name)
    sf.write(dst / f"{name}.wav", audio, SR, subtype="PCM_16")
    (dst / f"{name}.txt").write_text(text.strip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# SUMM-RE
# ---------------------------------------------------------------------------

def clean_summre(text: str) -> str:
    """SPPAS conventions -> plain orthographic text (see the SUMM-RE dataset card)."""
    text = re.sub(r"\{[^}]*\}", " ", text)                     # {comment}
    text = re.sub(r"\[([^\],]*),[^\]]*\]", r"\1", text)        # [spelling,pronunciation] -> spelling
    text = re.sub(r"\[[^\]]*\]", " ", text)                     # [comment]
    text = re.sub(r"<([^>,]*),[^>]*>", r"\1", text)             # <variant1,variant2> -> variant1
    text = re.sub(r"=\w+=", " ", text)                          # =n= liaison
    text = re.sub(r"\(([^)]*)\)", r"\1", text)                  # elided letters: keep them
    text = text.replace("$", " ").replace("_", " ")             # proper names, multi-word units
    words = [w for w in text.split() if w not in {"*", "@", "+", "#"} and not w.endswith("-")]
    return " ".join(words)


def summre(args) -> list[dict]:
    import pyarrow.parquet as pq
    tracks = []
    for f in sorted(Path(args.src).glob("*.parquet")):
        for row in pq.read_table(f, columns=["meeting_id", "audio_id", "segments"]).to_pylist():
            segs = [s for s in row["segments"] if s["transcript"].strip()]
            tracks.append((f, row["meeting_id"], row["audio_id"], segs))

    def best_window(segs):
        """Consecutive segments spanning ~args.seconds, maximising the share of time this
        participant speaks (gaps are where others talk and may bleed into this microphone)."""
        best = None
        for i in range(len(segs)):
            for j in range(i, len(segs)):
                dur = segs[j]["end"] - segs[i]["start"]
                if dur > args.seconds * 1.15:
                    break
                if dur < args.seconds * 0.7:
                    continue
                gaps = [segs[k + 1]["start"] - segs[k]["end"] for k in range(i, j)]
                if gaps and max(gaps) > 2.0:
                    continue
                speech = sum(s["end"] - s["start"] for s in segs[i:j + 1])
                score = speech / dur
                if best is None or score > best[0]:
                    best = (score, i, j)
        return best

    # One track per meeting first, then more if needed, so meetings are spread out.
    cands = []
    for f, meeting, audio_id, segs in tracks:
        w = best_window(segs)
        if w:
            cands.append((meeting, w[0], f, audio_id, segs, w))
    cands.sort(key=lambda c: -c[1])
    chosen, seen = [], set()
    for c in cands:
        if c[0] not in seen:
            chosen.append(c); seen.add(c[0])
    for c in cands:
        if len(chosen) >= args.count:
            break
        if c not in chosen:
            chosen.append(c)
    chosen = chosen[: args.count]

    rows = []
    for meeting, score, f, audio_id, segs, (_, i, j) in chosen:
        row = next(r for r in pq.read_table(f, columns=["audio_id", "audio"]).to_pylist()
                   if r["audio_id"] == audio_id)
        audio = decode(io.BytesIO(row["audio"]["bytes"]))
        prev_end = segs[i - 1]["end"] if i > 0 else 0.0
        next_start = segs[j + 1]["start"] if j + 1 < len(segs) else len(audio) / SR
        t0 = max(prev_end, segs[i]["start"] - 0.2)
        t1 = min(next_start, segs[j]["end"] + 0.2)
        text = clean_summre(" ".join(s["transcript"] for s in segs[i:j + 1]))
        name = f"summre_{audio_id}"
        save(args.dst, name, audio[int(t0 * SR): int(t1 * SR)], text)
        rows.append({"excerpt": f"{name}.wav", "source": audio_id, "start_s": round(t0, 2),
                     "duration_s": round(t1 - t0, 2), "speakers": 1, "note": f"speech {100 * score:.0f}%"})
        print(f"  {name}: {t0:.1f}s +{t1 - t0:.1f}s, {len(text.split())} words")
    return rows


# ---------------------------------------------------------------------------
# CFPP2000
# ---------------------------------------------------------------------------

UNSCORABLE = re.compile(r"incompr|inaudib|xxx|illisible|chevauch", re.I)


def parse_trs(raw: bytes) -> list[dict]:
    root = ET.fromstring(raw)
    turns = []
    for t in root.iter("Turn"):
        speakers = (t.get("speaker") or "").split()
        parts, bad = [], False
        if t.text:
            parts.append(t.text)
        for el in t:
            if el.tag == "Who":
                bad = True  # overlapping speech
            if el.tag == "Comment" and UNSCORABLE.search(el.get("desc", "")):
                bad = True
            if el.tail:
                parts.append(el.tail)
        text = " ".join(" ".join(parts).split())
        turns.append({"start": float(t.get("startTime")), "end": float(t.get("endTime")),
                      "speakers": speakers, "text": text,
                      "bad": bad or len(speakers) > 1 or bool(UNSCORABLE.search(text))})
    return turns


def clean_cfpp(text: str) -> str:
    text = re.sub(r"\([^)]*\)", "", text)  # concierge(s): uncertain inflection -> drop the parenthesis
    return " ".join(text.split())


def cfpp(args) -> list[dict]:
    z = zipfile.ZipFile(args.src)
    pairs = []
    for n in z.namelist():
        if n.endswith(".trs"):
            mp3 = n[:-4] + ".mp3"
            if mp3 in z.namelist():
                pairs.append((n, mp3))
    random.Random(args.seed).shuffle(pairs)

    rows = []
    cache = args.dst / "_mp3"
    cache.mkdir(exist_ok=True)
    for trs, mp3 in pairs:
        if len(rows) >= args.count:
            break
        turns = parse_trs(z.read(trs))
        if not turns:
            continue
        total = turns[-1]["end"]
        lo, hi = total * 0.1, total * 0.9
        best = None
        for i, ti in enumerate(turns):
            if ti["start"] < lo or ti["bad"] or not ti["text"]:
                continue
            for j in range(i, len(turns)):
                tj = turns[j]
                if tj["bad"] or tj["end"] > hi:
                    break
                dur = tj["end"] - ti["start"]
                if dur > args.seconds * 1.15:
                    break
                if dur < args.seconds * 0.7:
                    continue
                spk = {s for t in turns[i:j + 1] for s in t["speakers"] if t["text"]}
                # Prefer real exchanges (2+ speakers), then more turn changes.
                score = (min(len(spk), 2), j - i)
                if best is None or score > best[0]:
                    best = (score, i, j)
        if not best:
            continue
        (n_spk, _), i, j = best
        t0, t1 = turns[i]["start"], turns[j]["end"]
        local = cache / Path(mp3).name
        if not local.exists():
            local.write_bytes(z.read(mp3))
        audio = decode(str(local), t0, t1)
        text = clean_cfpp(" ".join(t["text"] for t in turns[i:j + 1]))
        name = "cfpp_" + re.sub(r"[^\w-]+", "_", Path(mp3).stem)[:40]
        save(args.dst, name, audio, text)
        rows.append({"excerpt": f"{name}.wav", "source": Path(mp3).name, "start_s": round(t0, 2),
                     "duration_s": round(t1 - t0, 2), "speakers": n_spk, "note": f"{j - i + 1} turns"})
        print(f"  {name}: {t0:.1f}s +{t1 - t0:.1f}s, {n_spk} speaker(s), {j - i + 1} turns, {len(text.split())} words")
        local.unlink()  # keep only the excerpt
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("corpus", choices=["summre", "cfpp"])
    p.add_argument("src", type=Path, help="SUMM-RE: folder of test parquet files. CFPP: CFPP.zip")
    p.add_argument("dst", type=Path)
    p.add_argument("--count", type=int, default=8, help="Number of excerpts.")
    p.add_argument("--seconds", type=float, default=45, help="Target excerpt length.")
    p.add_argument("--seed", type=int, default=0, help="CFPP: which interviews are picked.")
    args = p.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)
    rows = summre(args) if args.corpus == "summre" else cfpp(args)
    with open(args.dst / "excerpts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["excerpt", "source", "start_s", "duration_s", "speakers", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} excerpt(s), {sum(r['duration_s'] for r in rows) / 60:.1f} min -> {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
