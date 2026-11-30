"""Confidence statistics and input representations for one submission and part."""

from collections import Counter
import random

import numpy as np


PARTS = ("P1", "P3", "P4", "P5")
CONFIDENCE = (
    "mean_prob", "std_prob", "p10_prob", "p25_prob",
    "frac_prob_lt_0.5", "frac_prob_lt_0.8", "frac_prob_lt_0.9",
)
LENGTHS = ("word_count", "n_recordings", "n_nonempty_recordings")
SHUFFLES = {
    "train": (7001, 7002, 7003),
    "dev": (8001, 8002, 8003),
    "eval": (9001, 9002, 9003),
}
TASK = {
    "P1": "Task: Speak & Improve Part 1",
    "P3": "Task: Speak & Improve Part 3 (Opinion Presentation)",
    "P4": "Task: Speak & Improve Part 4",
    "P5": "Task: Speak & Improve Part 5",
}
GUIDE = "Word confidence tags: [very-low] (<0.50), [low] (0.50-0.80); unmarked words >=0.80."
TAGS = ("[very-low]", "[low]")
EMPTY = "[no speech recognized]"


def features(recordings):
    """Pool all registered CTM words before calculating the seven statistics."""
    p = np.asarray([value for recording in recordings for _, value in recording], dtype=np.float64)
    result = dict(zip(LENGTHS, (p.size, len(recordings), sum(bool(seq) for seq in recordings))))
    if p.size:
        if not np.all(np.isfinite(p) & (p >= 0.) & (p <= 1.)):
            raise ValueError("Invalid CTM probability")
        values = [
            p.mean(), p.std(ddof=0), *np.percentile(p, [10, 25], method="linear"),
            *(np.mean(p < cutoff) for cutoff in (0.5, 0.8, 0.9)),
        ]
        result.update(dict(zip(CONFIDENCE, map(float, values))))
    return result


def summary_line(stats):
    a, b, c, d, e, f, g = (stats[key] for key in CONFIDENCE)
    return (f"ASR confidence summary: mean={a:.2f}, std={b:.2f}, p10={c:.2f}, p25={d:.2f}, "
            f"lt0.5={100*e:.1f}%, lt0.8={100*f:.1f}%, lt0.9={100*g:.1f}%")


def annotated(words, labels):
    return " ".join(word if tag is None else f"{word} {tag}" for word, tag in zip(words, labels))


def render(part, units, stats, split):
    """Each unit contains (question number, recording ID, question text, CTM word/prob pairs)."""
    header = TASK[part] + "\n"
    single = part in ("P3", "P4")
    if not units or single and len(units) != 1:
        raise ValueError(f"Unexpected number of listed recordings for {part}")
    bodies = []
    for number, recording_id, prompt, seq in units:
        asr = " ".join(word for word, _ in seq) or EMPTY
        if single:
            header += f"Prompt: {prompt}\n"
            bodies.append("Transcript: " + asr)
        else:
            bodies.append(f"Q{number}\nPrompt: {prompt}\nTranscript: {asr}")
    body = "\n\n".join(bodies)
    summary = summary_line(stats)
    texts = {"G1": header + body, "G2": header + summary + "\n" + body}
    if part != "P3":
        return texts

    _, recording_id, _, seq = units[0]
    prefix = header + summary + "\n" + GUIDE + "\nTranscript: "
    words = [word for word, _ in seq]
    if any(marker in word for word in words for marker in TAGS):
        raise ValueError("A CTM word contains a reserved confidence marker")
    labels = [TAGS[0] if p < .50 else TAGS[1] if p < .80 else None for _, p in seq]
    counts = Counter(labels)
    texts["G3"] = prefix + (annotated(words, labels) or EMPTY)
    for index, draw in enumerate(SHUFFLES[split]):
        # Start from the fixed bin order, independent of the observed word positions.
        positions = [tag for tag in (*TAGS, None) for _ in range(counts[tag])]
        random.Random(f"{draw}/{recording_id}").shuffle(positions)
        texts[f"G4_{index}"] = prefix + (annotated(words, positions) or EMPTY)
    texts["G4"] = texts["G4_0"]
    return texts
