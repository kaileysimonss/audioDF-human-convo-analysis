"""Score each clip with both frozen detectors.

TODO: run AASIST and the self-supervised model without training or threshold
tuning. Orient scores so that higher means "more likely AI-generated".

Reads:  data/clips/, data/processed/clips.csv, models/
Writes: data/processed/scores.csv (clip_id, detector, score)
"""
