"""Measure speech features for each clip.

TODO: silent-pause share (pauses of at least 200 ms), presence of "um"/"uh",
words per second, and pitch variation in semitones.

Reads:  data/clips/, data/processed/clips.csv, corpus labels in data/raw/
Writes: data/processed/features.csv
        (clip_id, pause_share, has_filler, words_per_sec, pitch_sd_semitones)
"""
