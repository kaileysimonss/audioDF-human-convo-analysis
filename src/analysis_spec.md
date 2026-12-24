# Spec: `src/analysis.py`

Join the three CSVs, run the statistics once, and make one plot per research question. This is the last step, and it needs no audio or model weights.

Items marked **(proposed)** are suggested defaults that the project plan doesn't settle. Change them if needed, and update this file.

## Input

From `data/processed/`, using the paths in `src/config.py`:

| File | One row per | Used for |
| --- | --- | --- |
| `clips.csv` | clip | `clip_id`, `speaker_id` |
| `features.csv` | clip | `clip_id` and the four features |
| `scores.csv` | clip and detector | `clip_id`, `detector`, `score` |

Scores are oriented so that **higher = more likely human**.

## Output

Everything goes in `results/` at the top of the repo, and can be committed.

| File | Contents |
| --- | --- |
| `all_tests.csv` | The table from `run_all`, unchanged: 8 rows (4 features × 2 detectors) |
| `rq1_pauses.png` | `pause_share` |
| `rq2_fillers.png` | `has_filler` |
| `rq3_rate_pitch.png` | `words_per_sec` and `pitch_sd_semitones`, in separate panels |
| `rq4_detector_agreement.png` | All four features, both detectors |

Columns of `all_tests.csv`: `feature`, `detector`, `mean_effect`, `ci_low`, `ci_high`, `p_raw`, `p_holm`, `n_speakers`.

## Steps

1. **Load and check.** Stop with a clear error if `clip_id` is duplicated in `clips.csv` or `features.csv`, if a clip and detector pair is duplicated in `scores.csv`, if the three files don't cover the same clips, or if the detector names aren't exactly `aasist` and `ssl`.
2. **Join.** Pivot `scores.csv` to one column per detector, then join all three files on `clip_id`. The result has one row per clip. Keep blank values: `run_all` drops them separately for each test.
3. **Test.** Call `run_all(df, FEATURES, ["aasist", "ssl"])` from `src/stats.py` **once**, and save the table.
4. **Plot.** Make every plot from that saved table.

## Rules

1. Call `run_all` once, with all four features and both detectors. The Holm correction has to see all 8 tests together.
2. Don't call `holm` or `sign_flip_p` directly, and don't write new statistics here. Changes to the method belong in `src/stats.py`.
3. Don't drop clips or speakers by hand, and don't change the features or tests after seeing the results.

## Plots

- Show `mean_effect` as a point with its interval from `ci_low` to `ci_high`, one per detector, with a line at zero.
- Label the direction: above zero = more human, below zero = more AI-like.
- Say in the caption that the intervals are unadjusted 95% intervals. Show `p_holm` and `n_speakers` for each detector.
- Effects are in score SDs per one unit of the feature, and the units differ. Give each feature its own panel and scale, and don't rank features by effect size.
- **(proposed)** For RQ1-3, also show each speaker's slope as a faint dot. Get the slopes from `speaker_effects`, after dividing each detector's scores by their SD across all clips, as `run_all` does. The average of the dots should equal `mean_effect`.

## What each research question reads

| RQ | Rows | What to report |
| --- | --- | --- |
| 1 | `pause_share` | Effect, interval and `p_holm` for each detector |
| 2 | `has_filler` | The same; the effect is mean(with filler) − mean(without) |
| 3 | `words_per_sec`, `pitch_sd_semitones` | The same |
| 4 | All 8 | For each feature, whether `mean_effect` has the same sign for both detectors, and `n_speakers` for each |

RQ4 has no p-value. One significant result and one non-significant result do not show that the detectors differ.

## Before running: check the filler labels

RQ2 needs the "um"/"uh" labels checked against the audio, by someone with corpus access.

- **(proposed)** Listen to a random sample of clips with and without a filler label. Record `clip_id`, the label and what was heard in `data/processed/label_check.csv`, which git ignores.
- Correct any errors in `features.csv`, and report how many were found.
- Finish this before looking at the results.

## Reading the results

- Use `p_holm`, not `p_raw` or the intervals, to say whether a result is significant.
- A result that isn't significant doesn't show there is no effect.
- These are associations. Write "is associated with," not "causes" or "affects."
- A score change alone does not mean a detector flagged a clip as fake.

## Done when

- [ ] `python -m src.analysis` makes the table and all four plots in one run.
- [ ] It was first tested on made-up data, saved outside `data/processed/` and `results/`.
- [ ] The joined table has the same number of rows as `clips.csv`.
- [ ] `all_tests.csv` has 8 rows, and running it twice gives identical numbers.
- [ ] The values in each plot match `all_tests.csv`.
- [ ] Any new package, such as `matplotlib`, is added to `requirements.txt`.
