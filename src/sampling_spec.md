# Spec: `src/sampling.py`

Choose clips of natural speech, about four seconds each, from the Buckeye Corpus. Feature extraction, detector scoring and the analysis all use these clips, so this step comes first.

Every clip is exactly `CLIP_SAMPLES` long: 64,600 samples at 16 kHz, or 4.0375 seconds. That is the input length AASIST expects, so no clip ever needs padding.

Items marked **(proposed)** are suggested defaults that the project plan doesn't settle. Change them if the corpus calls for it, and update this file.

## Input

Buckeye recordings and their time-aligned labels in `data/raw/`. Register for corpus access first.

## Output

**`data/clips/<clip_id>.wav`**: one mono file per clip at `SAMPLE_RATE`, exactly `CLIP_SAMPLES` long. Don't normalize the volume, remove noise or trim silence, because any of these could change detector scores.

**`data/processed/clips.csv`**: one row per clip.

| Column | Type | Meaning | Example |
| --- | --- | --- | --- |
| `clip_id` | text | Unique ID: speaker plus a three-digit number | `s01_001` |
| `speaker_id` | text | Corpus speaker ID | `s01` |
| `source_file` | text | Recording the clip came from | `s0101a.wav` |
| `start` | number | Clip start, in seconds within the source recording: `start_sample / SAMPLE_RATE`, not rounded | `12.4` |
| `end` | number | Clip end: `(start_sample + CLIP_SAMPLES) / SAMPLE_RATE`, not rounded | `16.4375` |

Use the paths and constants in `src/config.py`: `RAW_DIR`, `CLIPS_DIR`, `CLIPS_CSV`, `SAMPLE_RATE`, `CLIP_SAMPLES`, `MAX_CLIPS_PER_SPEAKER` and `RANDOM_SEED`.

## Rules

1. Up to `MAX_CLIPS_PER_SPEAKER` (20) clips per speaker, with no overlap between clips.
2. Cut by sample count, not by rounded seconds: `audio[start_sample : start_sample + CLIP_SAMPLES]`. If a recording isn't at `SAMPLE_RATE`, resample the whole recording before cutting.
3. Skip any window that doesn't fit. Never pad, stretch or shorten a clip.
4. A clip must fall within one turn by the corpus speaker. **(proposed)** A turn is a stretch with no interviewer speech in it.
5. Keep pauses that fall within a turn. Don't filter clips by pauses, fillers, speaking rate or pitch: those are what the study measures.
6. Exclude interviewer speech and overlapping voices.
7. **(proposed)** Skip windows with no words by the speaker, and windows the corpus marks as excluded or unknown.
8. Choose at random, using `RANDOM_SEED`, so a rerun gives the same clips.
9. If a speaker has fewer than 20 eligible windows, keep them all and report the count.

## Suggested method (proposed)

For each speaker:

1. Use the labels to find every eligible turn, and convert its start and end to sample positions: round the start up and the end down. Skip turns shorter than `CLIP_SAMPLES`.
2. Divide each turn into back-to-back windows of `CLIP_SAMPLES`, starting from a random offset within the leftover samples.
3. Drop windows that break a rule above.
4. Shuffle the remaining windows across all of the speaker's recordings and keep the first 20.

## Check against the corpus

- The sample rate and number of channels of the recordings.
- How interviewer speech, silence, noise and laughter are labeled.
- Whether the labels mark overlapping voices. If not, listen to a sample of clips to find out how often overlap gets through, and tell the team.

## How the code settles these

From the [corpus manual](https://buckeyecorpus.osu.edu/sites/default/files/2022-05/BuckeyeCorpusmanual.pdf). Checked against all 255 recordings. The label parser is in `src/corpus.py`.

- **Run it:** put the speaker zips (`s01.zip`, ...) or unpacked files in `data/raw/`, then run `python -m src.sampling`. It stops if any of the 40 speakers is missing, unless given `--allow-partial`.
- **Recordings:** all are already 16 kHz mono, so nothing is resampled.
- **Interviewer:** `<IVER>` labels in `.words` end a turn. So do `{B_THIRD_SPKR}` ... `{E_THIRD_SPKR}`.
- **Overlap:** `<IVER_overlap-start>` and `<IVER_overlap-end>` in `.log` are read as points in time, and the span between them ends a turn. A marker without a partner excludes everything up to the next marker (or back to the previous one). There are 103 of these. Median overlap is 0.4 seconds. Short freehand notes such as "iver overlap" also count. Whether any overlap goes unmarked still has to be checked by listening.
- **Skipped windows:** any that touch `<EXCLUDE...>`, `<UNKNOWN>`, a tag the manual doesn't list, or labels whose times run backwards. Audio outside `{B_TRANS}` ... `{E_TRANS}` is never used, except that s0503b and s1801a have no usable `{B_TRANS}` and start at 0.
- **"No words":** a window with only "um" or "uh" is kept, so that clips aren't selected on fillers.
- **Result:** 800 clips, 20 from each of the 40 speakers. The fewest eligible windows for one speaker is 188.
- **Randomness:** each speaker has their own random stream from `RANDOM_SEED` and the speaker number. Clips are numbered in recording order.

## Done when

- [ ] Every row in `clips.csv` has a matching WAV file, and every WAV file has a row.
- [ ] Every `clip_id` is unique.
- [ ] Every WAV file is mono, at `SAMPLE_RATE`, and exactly `CLIP_SAMPLES` long.
- [ ] For every row, `round(start * SAMPLE_RATE)` gives the exact sample the clip was cut from.
- [ ] No two clips from the same recording share a sample.
- [ ] No speaker has more than 20 clips, and clip counts per speaker are printed.
- [ ] Running it twice gives an identical `clips.csv`.
- [ ] Someone has listened to at least one clip per speaker and heard only that speaker.
