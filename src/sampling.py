"""Choose clips from the corpus.

TODO: randomly select up to 20 non-overlapping clips of CLIP_SAMPLES samples per speaker.
Keep pauses within a turn; exclude interviewer speech and overlapping voices.

Reads:  data/raw/
Writes: data/clips/, data/processed/clips.csv
        (clip_id, speaker_id, source_file, start, end)
"""
