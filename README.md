# Must We Hesitate to Sound Human?

*Project plan for the Boston University AI & Society Symposium 2027*

Imagine telling a friend about your weekend. You pause and say "um" while recalling a detail, then tell the rest in one go. Would a deepfake detector rate one part as more human than the other?

This project tests whether natural features of conversation (pauses, fillers, speaking rate and pitch variation) are associated with the scores that audio deepfake detectors give to real human speech.

**Status:** planning. There are no results yet.

## Research questions

| Research question | What we'll measure |
| --- | --- |
| Do pauses affect how human a clip sounds to a detector? | Scores by the share of each clip spent in silent pauses of at least 200 ms |
| Does saying "um" or "uh" matter? | Scores for clips with and without these fillers, with labels checked against the audio |
| Do faster or steadier voices score differently? | Scores against speaking rate (words per second of speaking time, which leaves out silent pauses of at least 200 ms and "um"/"uh") and pitch variation in semitones |
| Do both detectors show the same pattern? | Direction of each association across models, and how many speakers contributed |

## Study design

### Data

We use the Buckeye Corpus of conversational speech: 40 speakers from Columbus, Ohio, with transcripts and time-aligned speech labels. Register for research access before sampling.

### Sampling

- Randomly select up to 20 non-overlapping clips per speaker (at most 800 clips in total).
- Each clip is exactly 64,600 samples at 16 kHz (4.0375 seconds), the input length AASIST expects. Clips are never padded.
- Keep pauses that occur within a turn.
- Exclude interviewer speech and overlapping voices.

### Models

We run two frozen audio deepfake detectors:

1. AASIST
2. [wav2vec-large-anti-deepfake](https://huggingface.co/nii-yamagishilab/wav2vec-large-anti-deepfake), a self-supervised speech model trained for deepfake detection ([code](https://github.com/nii-yamagishilab/AntiDeepfake)). Backup: XLSR-SLS.

Both detectors score the same clips.

We use each model's continuous score, oriented so that higher means "more likely human." No model training or threshold tuning is needed.

### Analysis

- Compare clips from the same speaker, separately for each detector.
- Weight speakers equally.
- Resample speakers to get 95% confidence intervals.

## Interpreting the results

- A score change alone does not mean the detector flagged a clip as fake.
- A silent pause can have many causes.

## Why this matters

If a school questions a recorded assignment because of a detector score, who should have to prove the recording is genuine? We'll consider what evidence a school should seek before challenging a student.

## Repository layout

```
data/                         # only the three processed CSVs are committed
  raw/                        # Buckeye audio and labels, never edited
  clips/                      # sampled clips, about four seconds each
  processed/                  # clips.csv, features.csv, scores.csv
models/                       # weights not committed
  aasist/
  ssl/                        # wav2vec-large-anti-deepfake
src/
  config.py                   # paths and study constants
  corpus.py                   # read corpus labels, used by sampling.py and features.py
  sampling.py                 # choose clips
  sampling_spec.md            # spec for sampling.py
  features.py                 # pauses, fillers, speaking rate, pitch
  features_spec.md            # spec for features.py
  detectors.py                # score clips with both detectors
  detectors_spec.md           # spec for detectors.py
  stats.py                    # shared within-speaker statistics (done)
  analysis_spec.md            # spec for analysis.py: join the CSVs, run the tests, plot
results/                      # all_tests.csv and one plot per research question
```

The three CSVs in `data/processed/` are shared through git. Never commit Buckeye audio or transcripts: anyone who needs the clips should get their own corpus access, pull `clips.csv`, and run `sampling.py` to recreate them locally.

Run order: `sampling`, then `features` and `detectors` (in either order), then `analysis`, which covers all four research questions. `src/stats.py` is done and tested in `tests/test_stats.py`. `src/analysis.py` hasn't been written yet. `src/sampling.py` and `src/features.py` have been run on the full corpus, and `clips.csv` and `features.csv` are committed. Nobody has listened to the clips yet. `src/detectors.py` is ready: run `python -m src.detectors --download` once to fetch the models, then `python -m src.detectors`.

**Call `run_all` in `src/stats.py` once for the whole project**, with all four features and both detectors. It corrects for multiple testing (Holm) across the 8 tests in that one call, so running it separately for each research question would under-correct. `src/analysis.py` should make that one call, save the table to `results/all_tests.csv`, and make every plot from it.

## Timeline

| Dates | Milestone |
| --- | --- |
| Dec 23–28, 2026 | Speech extraction, detector runs and preliminary plots |
| Dec 29, 2026 – Jan 4, 2027 | Write and submit an anonymous abstract of up to 500 words, **due Jan 4** |
