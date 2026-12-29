"""Measure speech features for each clip.

    python -m src.features

Silent-pause share (pauses of at least 200 ms), presence of "um"/"uh", words per
second of speaking time, and pitch variation in semitones. Only what is inside
the clip counts. Values that can't be measured are left blank.

Reads:  data/clips/, data/processed/clips.csv, corpus labels in data/raw/
Writes: data/processed/features.csv
        (clip_id, pause_share, has_filler, words_per_sec, pitch_sd_semitones)
        data/processed/fillers.csv (each filler and its times; git ignores it)
"""
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf

from src.config import (
    CLIP_SAMPLES, CLIP_SECONDS, CLIPS_CSV, CLIPS_DIR, FEATURES_CSV, MIN_PAUSE_SECONDS, RAW_DIR,
    SAMPLE_RATE,
)
from src.corpus import FILLERS, find_recordings

FEATURES = ["pause_share", "has_filler", "words_per_sec", "pitch_sd_semitones"]
MIN_SPEAKING_SECONDS = 1.0
MIN_VOICED_SECONDS = 0.5
PITCH_STEP = 0.01  # seconds between pitch frames
WIDE_PITCH_RANGE = (60.0, 600.0)  # Hz, first pass
MAIN_CLUSTER = 7.0  # semitones


def read_clip(path):
    audio, rate = sf.read(path, dtype="float64")
    if rate != SAMPLE_RATE or audio.shape != (CLIP_SAMPLES,):
        raise ValueError(f"{path}: expected {CLIP_SAMPLES} mono samples at {SAMPLE_RATE} Hz, "
                         f"got shape {audio.shape} at {rate} Hz")
    return audio


def silent_pauses(words, start, end):
    """Return the lengths of the silent pauses inside [start, end]."""
    merged = []
    for label in words:
        if label.tag != "SIL" or label.end <= label.start:
            continue
        begin, stop = max(label.start, start), min(label.end, end)
        if stop <= begin:
            continue
        if merged and begin - merged[-1][1] < 1e-6:  # one pause given two labels
            merged[-1][1] = stop
        else:
            merged.append([begin, stop])
    lengths = [stop - begin for begin, stop in merged]
    return [length for length in lengths if length >= MIN_PAUSE_SECONDS - 1e-9]


def label_features(words, start, end):
    """Return ({feature: value}, [fillers found]) from the word labels."""
    def midpoint_inside(piece):
        return start <= (piece[1] + piece[2]) / 2 < end

    spoken = [piece for label in words for piece in label.split()]
    pause_seconds = sum(silent_pauses(words, start, end))
    fillers = [piece for piece in spoken if piece[0] in FILLERS]
    filler_seconds = sum(max(0.0, min(f[2], end) - max(f[1], start)) for f in fillers)
    found = [f for f in fillers if midpoint_inside(f)]
    n_words = sum(piece[0] not in FILLERS and midpoint_inside(piece) for piece in spoken)
    speaking_seconds = CLIP_SECONDS - pause_seconds - filler_seconds
    return {
        "pause_share": min(pause_seconds / CLIP_SECONDS, 1.0),
        "has_filler": int(bool(found)),
        "words_per_sec": (n_words / speaking_seconds
                          if speaking_seconds >= MIN_SPEAKING_SECONDS else np.nan),
    }, found


def voiced_pitch(audio, floor, ceiling):
    """Return the pitch in Hz of each voiced frame."""
    pitch = parselmouth.Sound(audio, SAMPLE_RATE).to_pitch_ac(
        time_step=PITCH_STEP, pitch_floor=floor, pitch_ceiling=ceiling)
    hz = pitch.selected_array["frequency"]
    return hz[hz > 0]


def pitch_range(clips):
    """Return a speaker's (floor, ceiling) in Hz, from a wide first pass over their clips.

    0.75 x the first quartile and 1.5 x the third (Hirst's two-pass method). The
    quartiles use only pitch within MAIN_CLUSTER semitones of the most common
    value. Otherwise creaky voice, an octave or so lower, widens the range enough
    to let octave jumps in.
    """
    hz = np.concatenate([voiced_pitch(audio, *WIDE_PITCH_RANGE) for audio in clips])
    if len(hz) == 0:
        return WIDE_PITCH_RANGE
    semitones = 12 * np.log2(hz / 100)
    grid = np.arange(semitones.min(), semitones.max() + 0.1, 0.1)
    near = [(np.abs(semitones - center) <= 1.5).sum() for center in grid]
    mode = grid[int(np.argmax(near))]
    low, high = np.percentile(hz[np.abs(semitones - mode) <= MAIN_CLUSTER], [25, 75])
    return max(0.75 * low, 50.0), 1.5 * high


def pitch_sd(audio, floor, ceiling):
    hz = voiced_pitch(audio, floor, ceiling)
    if len(hz) * PITCH_STEP < MIN_VOICED_SECONDS:
        return np.nan
    return float(np.std(12 * np.log2(hz / 100)))


def run(raw_dir=RAW_DIR, clips_dir=CLIPS_DIR, clips_csv=CLIPS_CSV, features_csv=FEATURES_CSV):
    clips = pd.read_csv(clips_csv, dtype={"clip_id": str, "speaker_id": str})
    if clips.empty or clips["clip_id"].isna().any() or clips["clip_id"].duplicated().any():
        raise ValueError(f"{clips_csv} must have one unique clip_id per row")
    recordings = find_recordings(raw_dir)

    rows, all_fillers, ranges = {}, [], {}
    for speaker, group in clips.groupby("speaker_id"):
        audio = {clip_id: read_clip(clips_dir / f"{clip_id}.wav") for clip_id in group["clip_id"]}
        ranges[speaker] = pitch_range(list(audio.values()))
        words = {source: recordings[source.removesuffix(".wav")].words()
                 for source in group["source_file"].unique()}
        for clip in group.itertuples():
            values, fillers = label_features(words[clip.source_file], clip.start, clip.end)
            values["pitch_sd_semitones"] = pitch_sd(audio[clip.clip_id], *ranges[speaker])
            rows[clip.clip_id] = {"clip_id": clip.clip_id, **values}
            all_fillers += [{
                "clip_id": clip.clip_id, "filler": word,
                "start_in_clip": round(begin - clip.start, 3),
                "end_in_clip": round(end - clip.start, 3),
            } for word, begin, end in fillers]

    features = pd.DataFrame([rows[clip_id] for clip_id in clips["clip_id"]],
                            columns=["clip_id", *FEATURES])
    if not features["pause_share"].between(0, 1).all():
        raise ValueError("pause_share is outside 0 to 1")
    features.to_csv(features_csv, index=False, float_format="%.6f")
    pd.DataFrame(all_fillers, columns=["clip_id", "filler", "start_in_clip", "end_in_clip"]).to_csv(
        features_csv.with_name("fillers.csv"), index=False)

    print("Pitch search range (Hz): " + ", ".join(
        f"{speaker} {low:.0f}-{high:.0f}" for speaker, (low, high) in ranges.items()))
    print("Blank values:\n" + features[FEATURES].isna().sum().to_string())
    print(f"Clips with a filler: {features['has_filler'].sum()} of {len(features)}")
    print("Largest pitch_sd_semitones (check for octave jumps):")
    print(features.nlargest(10, "pitch_sd_semitones")[["clip_id", "pitch_sd_semitones"]]
          .to_string(index=False))
    print(f"Wrote {len(features)} rows to {features_csv}")
    return features


if __name__ == "__main__":
    run()
