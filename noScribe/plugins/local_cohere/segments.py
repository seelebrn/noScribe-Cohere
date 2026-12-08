"""Turn Cohere Transcribe output into noScribe transcription segments.

Pure functions without heavy imports, so they can be tested without a model.

noScribe expects Whisper-shaped segments: ``text`` starts with a space, and the
``words`` (each also starting with a space) concatenate to exactly that text,
with non-decreasing start and end times. Nemotron's speaker segmentation
relies on this to split segments between speakers.
"""

from __future__ import annotations

import re

# Speech is transcribed in windows of at most this length. Cohere splits longer
# audio itself (at 35 s), but doing it here keeps each window one row of the
# batch, so word times map back to the recording directly.
MAX_WINDOW_S = 28.0
# Speech chunks closer than this are transcribed together (more context);
# longer silences start a new window so pauses stay visible in the transcript.
MAX_MERGE_GAP_S = 1.5
# A new segment starts after a sentence end, or after a pause this long.
SEGMENT_PAUSE_S = 1.2
# Avoid very long segments when nobody uses a full stop.
MAX_SEGMENT_WORDS = 60

_SENTENCE_END = re.compile(r"[.!?…]+[\"'»”)\]]*$")
_HAS_WORD_CHAR = re.compile(r"\w")


def plan_windows(speech_chunks: list[dict], sampling_rate: int,
                 max_window_s: float = MAX_WINDOW_S,
                 max_gap_s: float = MAX_MERGE_GAP_S) -> list[tuple[int, int]]:
    """Group VAD speech chunks ({'start','end'} in samples) into windows."""
    windows: list[list[int]] = []
    max_window = int(max_window_s * sampling_rate)
    max_gap = int(max_gap_s * sampling_rate)
    for chunk in speech_chunks:
        start, end = int(chunk["start"]), int(chunk["end"])
        if end <= start:
            continue
        if windows and start - windows[-1][1] <= max_gap and end - windows[-1][0] <= max_window:
            windows[-1][1] = end
            continue
        # A chunk longer than a window (VAD normally prevents this) is cut evenly.
        while end - start > max_window:
            windows.append([start, start + max_window])
            start += max_window
        windows.append([start, end])
    return [(start, end) for start, end in windows]


def build_words(text: str, aligned: list[dict], unaligned: list[dict] | None,
                offset_s: float, window_end_s: float) -> list[dict]:
    """Words of ``text`` with times shifted by ``offset_s``.

    ``aligned`` and ``unaligned`` are ``align_word_timestamps``' "chunks"
    ({'text', 'timestamp': (start, end)}) and "unaligned_words" ({'text', 'index'}).
    Tokens that carry no letter or digit (e.g. the French " ?") were not timed by
    Cohere: they are attached to the previous word so the text stays complete.
    Words that could not be timed get the time of their neighbours.
    """
    # The timed words in order, with untimed ones at their position.
    timed: list[tuple[str, tuple[float, float] | None]] = [
        (item["text"], tuple(item["timestamp"])) for item in aligned
    ]
    for item in sorted(unaligned or [], key=lambda item: item["index"]):
        timed.insert(min(int(item["index"]), len(timed)), (item["text"], None))

    words: list[dict] = []
    pointer = 0
    for token in text.split():
        times = None
        if pointer < len(timed) and timed[pointer][0] == token:
            times = timed[pointer][1]
            pointer += 1
        elif not _HAS_WORD_CHAR.search(token) and words:
            words[-1]["word"] += " " + token
            continue
        else:
            # Re-synchronise if the aligner skipped or split differently.
            for look in range(pointer, min(pointer + 4, len(timed))):
                if timed[look][0] == token:
                    times = timed[look][1]
                    pointer = look + 1
                    break
        start = end = None
        if times is not None:
            start, end = offset_s + float(times[0]), offset_s + float(times[1])
        words.append({"word": " " + token, "start": start, "end": end, "prob": None})

    _fill_missing_times(words, offset_s, window_end_s)
    return words


def _fill_missing_times(words: list[dict], window_start: float, window_end: float) -> None:
    """Give untimed words their neighbours' times and keep times non-decreasing."""
    last_end = window_start
    for i, word in enumerate(words):
        if word["start"] is None:
            following = next((w["start"] for w in words[i + 1:] if w["start"] is not None), window_end)
            word["start"] = last_end
            word["end"] = max(last_end, min(following, window_end))
        word["start"] = max(word["start"], words[i - 1]["start"] if i else window_start)
        word["end"] = max(word["end"], word["start"], last_end)
        last_end = word["end"]


def split_segments(words: list[dict], pause_s: float = SEGMENT_PAUSE_S,
                   max_words: int = MAX_SEGMENT_WORDS) -> list[dict]:
    """Group words into sentence-like segments ({'start','end','text','words'})."""
    segments, current = [], []
    for i, word in enumerate(words):
        current.append(word)
        following = words[i + 1] if i + 1 < len(words) else None
        sentence_end = bool(_SENTENCE_END.search(word["word"].strip()))
        long_pause = following is not None and following["start"] - word["end"] >= pause_s
        if following is None or sentence_end or long_pause or len(current) >= max_words:
            segments.append({
                "start": current[0]["start"],
                "end": current[-1]["end"],
                "text": "".join(w["word"] for w in current),
                "words": current,
            })
            current = []
    return segments


def window_segment(text: str, start_s: float, end_s: float) -> dict | None:
    """One segment for a whole window, when no word timestamps are available."""
    text = " ".join(text.split())
    if not text:
        return None
    return {"start": start_s, "end": end_s, "text": " " + text, "words": []}
