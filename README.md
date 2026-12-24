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
| Do faster or steadier voices score differently? | Scores against words per second and pitch variation in semitones |
| Do both detectors show the same pattern? | Direction of each association across models, and how many speakers contributed |

## Study design

### Data

We use the Buckeye Corpus of conversational speech: 40 speakers from Columbus, Ohio, with transcripts and time-aligned speech labels. Register for research access before sampling.

### Sampling

- Randomly select up to 20 non-overlapping four-second clips per speaker (at most 800 clips in total).
- Keep pauses that occur within a turn.
- Exclude interviewer speech and overlapping voices.

### Models

We run two frozen audio deepfake detectors:

1. AASIST
2. A self-supervised speech model (specific model to be decided)

We use each model's continuous score, oriented so that higher means "more likely AI-generated." No model training or threshold tuning is needed.

### Analysis

- Compare clips from the same speaker, separately for each detector.
- Weight speakers equally.
- Resample speakers to get 95% confidence intervals.

## Interpreting the results

- A score change alone does not mean the detector flagged a clip as fake.
- A silent pause can have many causes.

## Why this matters

If a school questions a recorded assignment because of a detector score, who should have to prove the recording is genuine? We'll consider what evidence a school should seek before challenging a student.

## Timeline

| Dates | Milestone |
| --- | --- |
| Dec 23–28, 2026 | Speech extraction, detector runs and preliminary plots |
| Dec 29, 2026 – Jan 4, 2027 | Write and submit an anonymous abstract of up to 500 words, **due Jan 4** |
