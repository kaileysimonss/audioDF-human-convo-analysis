"""Choose clips from the corpus.

    python -m src.sampling                   # needs all 40 speakers in data/raw/
    python -m src.sampling --allow-partial   # use whichever speakers are there

Randomly selects up to 20 non-overlapping clips of CLIP_SAMPLES samples per
speaker. Keeps pauses within a turn; excludes interviewer speech and overlapping
voices. Each speaker has their own random stream, so a speaker's clips don't
depend on which other speakers are present.

Reads:  data/raw/ (speaker zips are unpacked there first)
Writes: data/clips/, data/processed/clips.csv
        (clip_id, speaker_id, source_file, start, end)
"""
import argparse
import math
import re
from collections import Counter

import numpy as np
import pandas as pd
import soundfile as sf

from src.config import (
    CLIP_SAMPLES, CLIPS_CSV, CLIPS_DIR, MAX_CLIPS_PER_SPEAKER, RANDOM_SEED, RAW_DIR,
    SAMPLE_RATE,
)
from src.corpus import KNOWN_TAGS, find_recordings, other_voices, unpack, untranscribed

N_SPEAKERS = 40
COLUMNS = ["clip_id", "speaker_id", "source_file", "start", "end"]
SKIP_TAGS = {"EXCLUDE", "UNKNOWN", "MISALIGNED"}


def read_audio(path):
    """Return a whole recording as 16-bit mono samples at SAMPLE_RATE."""
    audio, rate = sf.read(path, dtype="int16", always_2d=True)
    if audio.shape[1] != 1:
        raise ValueError(f"{path} has {audio.shape[1]} channels; decide which is the speaker's")
    audio = audio[:, 0]
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly
        common = math.gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio.astype(float), SAMPLE_RATE // common, rate // common)
        audio = np.clip(np.round(audio), -32768, 32767).astype("int16")
    return audio


def find_turns(breaks, n_samples):
    """Return the (first, last + 1) sample ranges that no break touches."""
    turns, position = [], 0.0
    for start, end in sorted(breaks) + [(n_samples / SAMPLE_RATE, math.inf)]:
        first = math.ceil(round(position * SAMPLE_RATE, 6))
        last = min(math.floor(round(start * SAMPLE_RATE, 6)), n_samples)
        if last > first:
            turns.append((first, last))
        position = max(position, end)
        if position == math.inf:
            break
    return turns


def eligible_windows(words, log, n_samples, rng):
    """Return (start samples of the eligible windows, tally of what was dropped)."""
    length = n_samples / SAMPLE_RATE
    voices, unpaired = other_voices(words, log, length)
    tally = Counter(unpaired_markers=unpaired)
    # A tag that isn't in the manual could be a mistyped <IVER>, so skip it too
    odd = [label for label in words if label.tag is not None and label.tag not in KNOWN_TAGS]
    tally.update(f"tag {label.text}" for label in odd)
    skip = [label for label in words if label.tag in SKIP_TAGS] + odd
    spoken = [(label.start + label.end) / 2 for label in words if label.spoken]
    starts = []
    for first, last in find_turns(voices + untranscribed(words, length), n_samples):
        n_windows, leftover = divmod(last - first, CLIP_SAMPLES)
        if n_windows == 0:
            continue
        offset = first + int(rng.integers(0, leftover + 1))
        for start in range(offset, offset + n_windows * CLIP_SAMPLES, CLIP_SAMPLES):
            begin, end = start / SAMPLE_RATE, (start + CLIP_SAMPLES) / SAMPLE_RATE
            if any(label.start < end and label.end > begin for label in skip):
                tally["excluded_or_unknown"] += 1
            # Fillers count here, so clips aren't selected on what the study measures
            elif not any(begin <= midpoint < end for midpoint in spoken):
                tally["no_words"] += 1
            else:
                starts.append(start)
    return starts, tally


def sample_speaker(speaker, recordings):
    """Choose one speaker's clips. Returns (rows, {clip_id: samples}, n_eligible, tally)."""
    rng = np.random.default_rng([RANDOM_SEED, int(speaker[1:])])
    windows, audio, tally = [], {}, Counter()
    for recording in recordings:
        audio[recording.name] = read_audio(recording.wav)
        starts, dropped = eligible_windows(
            recording.words(), recording.log(), len(audio[recording.name]), rng)
        windows += [(recording.name, start) for start in starts]
        tally += dropped
    order = rng.permutation(len(windows))[:MAX_CLIPS_PER_SPEAKER]

    rows, clips = [], {}
    for number, (name, start) in enumerate(sorted(windows[i] for i in order), 1):
        clip_id = f"{speaker}_{number:03d}"
        rows.append({
            "clip_id": clip_id, "speaker_id": speaker, "source_file": f"{name}.wav",
            "start": start / SAMPLE_RATE, "end": (start + CLIP_SAMPLES) / SAMPLE_RATE,
        })
        clips[clip_id] = audio[name][start:start + CLIP_SAMPLES]
    return rows, clips, len(windows), tally


def check(clips, clips_dir, recordings):
    """Raise if the saved files break any rule that can be checked automatically."""
    problems = []
    if clips["clip_id"].duplicated().any():
        problems.append("duplicate clip_id")
    if {path.stem for path in clips_dir.glob("*.wav")} != set(clips["clip_id"]):
        problems.append("the WAV files and the rows of clips.csv don't match")
    if (clips.groupby("speaker_id").size() > MAX_CLIPS_PER_SPEAKER).any():
        problems.append("a speaker has too many clips")
    for source, group in clips.groupby("source_file"):
        starts = (group["start"] * SAMPLE_RATE).round().astype(int).sort_values()
        if (starts.diff().dropna() < CLIP_SAMPLES).any():
            problems.append(f"clips overlap in {source}")
        audio = read_audio(recordings[source.removesuffix(".wav")].wav)
        for clip_id, start in zip(group.loc[starts.index, "clip_id"], starts):
            saved, rate = sf.read(clips_dir / f"{clip_id}.wav", dtype="int16")
            if rate != SAMPLE_RATE or saved.shape != (CLIP_SAMPLES,):
                problems.append(f"{clip_id} has the wrong format")
            elif not np.array_equal(saved, audio[start:start + CLIP_SAMPLES]):
                problems.append(f"{clip_id} doesn't match its place in {source}")
    if problems:
        raise ValueError("; ".join(problems))


def run(raw_dir=RAW_DIR, clips_dir=CLIPS_DIR, clips_csv=CLIPS_CSV, allow_partial=False):
    unpack(raw_dir)
    recordings = find_recordings(raw_dir)
    speakers = sorted({recording.speaker for recording in recordings.values()})
    if not speakers:
        raise FileNotFoundError(f"No Buckeye recordings in {raw_dir}")
    if len(speakers) != N_SPEAKERS and not allow_partial:
        raise ValueError(f"Found {len(speakers)} of {N_SPEAKERS} speakers in {raw_dir}. "
                         "Use --allow-partial to sample them anyway.")

    clips_dir.mkdir(parents=True, exist_ok=True)
    rows, total = [], Counter()
    for speaker in speakers:
        mine = [r for r in recordings.values() if r.speaker == speaker]
        new_rows, clips, n_eligible, tally = sample_speaker(speaker, mine)
        for clip_id, samples in clips.items():
            sf.write(clips_dir / f"{clip_id}.wav", samples, SAMPLE_RATE, subtype="PCM_16")
        rows += new_rows
        total += tally
        note = "  <-- fewer than the maximum" if len(clips) < MAX_CLIPS_PER_SPEAKER else ""
        print(f"{speaker}: {len(clips)} clips from {n_eligible} eligible windows{note}")

    clips = pd.DataFrame(rows, columns=COLUMNS)
    # Remove clips left over from an earlier run
    for path in clips_dir.glob("*.wav"):
        if re.fullmatch(r"s\d{2}_\d{3}", path.stem) and path.stem not in set(clips["clip_id"]):
            path.unlink()
    check(clips, clips_dir, recordings)

    text = clips.to_csv(index=False)
    if clips_csv.exists() and clips_csv.read_text() != text:
        print(f"Note: this changes {clips_csv.name}, so features.csv and scores.csv need a rerun")
    clips_csv.parent.mkdir(parents=True, exist_ok=True)
    clips_csv.write_text(text)
    print(f"Dropped windows: {total['excluded_or_unknown']} excluded or unknown, "
          f"{total['no_words']} without words")
    print(f"Overlap or third-talker markers without a partner: {total['unpaired_markers']}")
    odd = {tag[4:]: n for tag, n in total.items() if tag.startswith("tag ")}
    if odd:
        print(f"Tags that aren't in the manual (windows with them were skipped): {odd}")
    print(f"Wrote {len(clips)} clips from {len(speakers)} speakers to {clips_csv}")
    return clips


def main():
    parser = argparse.ArgumentParser(description="Choose clips from the Buckeye Corpus.")
    parser.add_argument("--allow-partial", action="store_true",
                        help="run even if some of the 40 speakers are missing")
    run(allow_partial=parser.parse_args().allow_partial)


if __name__ == "__main__":
    main()
