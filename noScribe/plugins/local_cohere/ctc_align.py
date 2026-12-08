"""CTC forced alignment without torchaudio.

Cohere's processor times words with ``torchaudio.functional.forced_align`` and
``merge_tokens``. noScribe's packaged builds exclude torchaudio, so when it is
missing these drop-in replacements are installed into the processor module.
They follow torchaudio's semantics (Viterbi path over the CTC topology, the
emission log-probability of each frame's label as its score).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TokenSpan:
    token: int
    start: int
    end: int
    score: float

    def __len__(self) -> int:
        return self.end - self.start


def _viterbi(log_probs: np.ndarray, targets: list[int], blank: int) -> np.ndarray:
    """Most likely frame labels for ``targets`` (CTC topology), shape (T,)."""
    num_frames = log_probs.shape[0]
    states = [blank]
    for label in targets:
        states += [label, blank]
    states = np.asarray(states)
    num_states = len(states)
    if num_frames < len(targets) + sum(a == b for a, b in zip(targets, targets[1:])):
        raise ValueError("Not enough frames to align the targets.")

    emissions = log_probs[:, states]  # (T, S)
    # A label may be reached from two states back when it differs from the
    # label there (blank in between can be skipped).
    can_skip = np.zeros(num_states, dtype=bool)
    can_skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])

    neg_inf = -np.inf
    score = np.full(num_states, neg_inf)
    score[0] = emissions[0, 0]
    if num_states > 1:
        score[1] = emissions[0, 1]
    back = np.zeros((num_frames, num_states), dtype=np.int8)  # 0: stay, 1: from s-1, 2: from s-2
    for t in range(1, num_frames):
        stay = score
        step = np.concatenate(([neg_inf], score[:-1]))
        skip = np.where(can_skip, np.concatenate(([neg_inf, neg_inf], score[:-2])), neg_inf)
        best = np.argmax(np.stack([stay, step, skip]), axis=0)
        score = np.choose(best, [stay, step, skip]) + emissions[t]
        back[t] = best
    # The path ends on the last label or the final blank.
    state = num_states - 1
    if num_states > 1 and score[num_states - 2] > score[num_states - 1]:
        state = num_states - 2
    path = np.empty(num_frames, dtype=np.int64)
    for t in range(num_frames - 1, -1, -1):
        path[t] = states[state]
        # int(): with NumPy 2, subtracting an int8 would make `state` an int8,
        # which overflows past 127 states (about 63 tokens).
        state -= int(back[t, state])
    return path


def forced_align(log_probs, targets, input_lengths=None, target_lengths=None, blank: int = 0):
    """Batch-of-one equivalent of ``torchaudio.functional.forced_align``."""
    import torch

    if log_probs.shape[0] != 1 or targets.shape[0] != 1:
        raise ValueError("forced_align supports a batch of one.")
    frames = log_probs[0].detach().float().cpu().numpy()
    labels = [int(x) for x in targets[0].tolist()]
    if input_lengths is not None:
        frames = frames[: int(input_lengths[0])]
    if target_lengths is not None:
        labels = labels[: int(target_lengths[0])]
    path = _viterbi(frames, labels, blank)
    scores = frames[np.arange(len(path)), path]
    return torch.from_numpy(path)[None], torch.from_numpy(scores.astype(np.float32))[None]


def merge_tokens(tokens, scores, blank: int = 0) -> list[TokenSpan]:
    """Equivalent of ``torchaudio.functional.merge_tokens``."""
    tokens = [int(x) for x in tokens.tolist()]
    scores = scores.tolist()
    spans, start = [], 0
    for t in range(1, len(tokens) + 1):
        if t == len(tokens) or tokens[t] != tokens[start]:
            if tokens[start] != blank:
                spans.append(TokenSpan(tokens[start], start, t, float(np.mean(scores[start:t]))))
            start = t
    return spans


def install_fallback(processor) -> bool:
    """Use these functions in the processor's module if torchaudio is missing,
    or too recent to have them (forced_align is removed from torchaudio 2.9).

    Returns True when the fallback was installed."""
    import importlib
    import importlib.util

    module = importlib.import_module(type(processor).__module__)
    if (importlib.util.find_spec("torchaudio") is not None
            and callable(getattr(module, "forced_align", None))
            and callable(getattr(module, "merge_tokens", None))):
        return False
    module.forced_align = forced_align
    module.merge_tokens = merge_tokens
    return True


def align_word_timestamps(processor, *args, **kwargs):
    """Call the processor's ``align_word_timestamps`` without its torchaudio check
    when the fallback is installed."""
    method = type(processor).align_word_timestamps
    function = getattr(method, "__wrapped__", method)
    return function(processor, *args, **kwargs)
