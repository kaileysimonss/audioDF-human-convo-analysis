# Spec: `src/features.py`

Measure four speech features for each clip chosen by `src/sampling.py`.

Compute every feature on exactly the window the detectors receive: the `CLIP_SAMPLES` samples from `start` to `end`. Nothing outside that window counts toward a value.

Items marked **(proposed)** are suggested defaults that the project plan doesn't settle. Change them if needed, and update this file.

## Input

- `data/processed/clips.csv` and `data/clips/<clip_id>.wav`
- The corpus's time-aligned labels in `data/raw/`. Use `source_file`, `start` and `end` to find the labels for each clip.

## Output

**`data/processed/features.csv`**: exactly one row per clip in `clips.csv`.

| Column | Type | Meaning | Example |
| --- | --- | --- | --- |
| `clip_id` | text | Same ID as in `clips.csv` | `s01_001` |
| `pause_share` | 0 to 1 | Share of the clip spent in silent pauses of at least 200 ms | `0.18` |
| `has_filler` | 0 or 1 | 1 if the clip contains "um" or "uh" | `1` |
| `words_per_sec` | number | Speaking rate: words per second of speaking time | `3.72` |
| `pitch_sd_semitones` | number | Pitch variation in semitones | `2.3` |

If a value can't be measured, leave it blank. Don't use 0, and don't drop the row.

Use the paths and constants in `src/config.py`: `CLIPS_CSV`, `CLIPS_DIR`, `FEATURES_CSV`, `SAMPLE_RATE`, `CLIP_SAMPLES`, `CLIP_SECONDS` and `MIN_PAUSE_SECONDS`.

## Definitions

### `pause_share`

Total silent-pause time in the clip, divided by `CLIP_SECONDS`.

- Count only silences of at least 200 ms.
- Noise, laughter, breaths marked as vocal noise, and fillers are not silent pauses.
- If a clip edge cuts through a pause, use only the part inside the clip, both for the 200 ms rule and for the total.

### `has_filler`

1 if "um" or "uh" occurs in the clip, otherwise 0.

- Don't count words that merely contain those letters, or responses such as "uh-huh".
- **(proposed)** Assign a filler to the clip that contains its midpoint.
- These labels come from the corpus's own transcripts and are not checked against the audio. A list of the fillers found, with their times, is a useful extra.

### `words_per_sec`

Number of words in the clip, divided by speaking time:

```
speaking_seconds = CLIP_SECONDS - silent pauses of at least 200 ms - "um"/"uh" time
words_per_sec = words / speaking_seconds
```

- Count only the parts of pauses and fillers that are inside the clip.
- Use the same pauses as `pause_share`. Silences shorter than 200 ms stay in the speaking time.
- "um" and "uh" don't count as words.
- If `speaking_seconds` is under 1 second, leave the value blank.
- **(proposed)** Count a word if its midpoint is inside the clip.

### `pitch_sd_semitones`

Standard deviation of pitch over the voiced parts of the clip, after converting to semitones:

```
semitones = 12 * log2(pitch_hz / reference_hz)
```

Any fixed reference works, because it cancels out in the standard deviation.

- Use voiced frames only. Never treat unvoiced frames as 0 Hz.
- **(proposed)** Set the pitch search range per speaker. The range may be chosen from the speaker's other speech, but the pitch values come only from the clip. A poor range causes octave jumps, which inflate this measure.
- **(proposed)** Leave the value blank if the clip has less than 0.5 seconds of voiced speech.

## How the code settles these

- **Pauses:** only `<SIL>` labels count. Touching `<SIL>` labels are one pause.
- **Fillers:** "um", "uh", and tagged versions such as `<EXT-um>`. The corpus also uses "ah", "mm" and "hm" for hesitations; these count as words. Fillers found are listed in `data/processed/fillers.csv`, which git ignores.
- **Words:** words inside tags such as `<LAUGH-yeah>` count. A cut-off or mispronounced word counts as one word. When one label holds several words, they share its time equally.
- **Pitch:** Praat autocorrelation, every 10 ms. The range per speaker is 0.75 x the first quartile to 1.5 x the third quartile of pitch across that speaker's clips, from a first pass at 60-600 Hz. The quartiles use only pitch within 7 semitones of the speaker's most common pitch: without that, creaky voice in s04 and s05 widened the range and roughly tripled their values. The SD is the population SD.

## Done when

- [ ] `features.csv` has the same set of `clip_id` values as `clips.csv`, with no duplicates.
- [ ] Every clip was checked to be `CLIP_SAMPLES` long before measuring.
- [ ] `pause_share` is between 0 and 1, and `has_filler` is only 0 or 1.
- [ ] `words_per_sec` is blank for every clip with under 1 second of speaking time.
- [ ] The number of blank values in each column is printed.
- [ ] About 10 clips have been checked by hand against the audio, including some with fillers and some with long pauses.
- [ ] The largest `pitch_sd_semitones` values have been checked for octave jumps.
- [ ] Running it twice gives an identical file.
