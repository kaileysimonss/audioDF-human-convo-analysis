# Spec: `src/detectors.py`

Score every clip chosen by `src/sampling.py` with two frozen audio deepfake detectors. Both detectors get the same clips.

Items marked **(proposed)** are suggested defaults that the project plan doesn't settle. Change them if needed, and update this file.

## Input

- `data/processed/clips.csv` and `data/clips/<clip_id>.wav`
- Pretrained weights in `models/aasist/` and `models/ssl/`. Git ignores these folders, so note in this file where each checkpoint can be downloaded.

Clips arrive as mono audio at `SAMPLE_RATE` (16 kHz), exactly `CLIP_SAMPLES` (64,600) long.

Before the clips are ready, you can set up and test both models on any speech recordings cut to that length.

## Output

**`data/processed/scores.csv`**: one row per clip **and** detector, so 800 clips give 1,600 rows.

| Column | Type | Meaning | Example |
| --- | --- | --- | --- |
| `clip_id` | text | Same ID as in `clips.csv` | `s01_001` |
| `detector` | text | Exactly `aasist` or `ssl` | `aasist` |
| `score` | number | Continuous score; **higher = more likely human** | `3.17` |

A clip with the wrong length or sample rate is an error (see rule 5). If a clip can't be scored for any other reason, keep its row, leave `score` blank and print the `clip_id`.

Use the paths in `src/config.py`: `CLIPS_CSV`, `CLIPS_DIR`, `SCORES_CSV`, `MODELS_DIR`, `SAMPLE_RATE` and `CLIP_SAMPLES`.

## Models

| Name in `scores.csv` | Model | Code | Checkpoint and version used |
| --- | --- | --- | --- |
| `aasist` | AASIST, official pretrained weights **(proposed)** | [clovaai/aasist](https://github.com/clovaai/aasist) | *fill in* |
| `ssl` | [nii-yamagishilab/wav2vec-large-anti-deepfake](https://huggingface.co/nii-yamagishilab/wav2vec-large-anti-deepfake) | [nii-yamagishilab/AntiDeepfake](https://github.com/nii-yamagishilab/AntiDeepfake) | *fill in* |

**Backup for `ssl`:** [XLSR-SLS](https://github.com/QiShanZhang/SLSforASVspoof-2021-DF). Use it only if the first choice can't be made to run, and decide before scoring any study clips. If you switch, update this file and the README.

### What the published code says

Read on Dec 23, 2026. Confirm each point in the version you download.

| | `aasist` | `ssl` |
| --- | --- | --- |
| Input length | 64,600 samples (`nb_samp` in `config/AASIST.conf`) | Any length, 16 kHz |
| Preprocessing | None beyond loading the audio | Mono, 16 kHz, then `layer_norm` over the whole clip |
| Output order | Index 0 = AI, index 1 = real | Index 0 = AI, index 1 = real |
| Training data | ASVspoof 2019 LA | About 30 datasets, listed in `protocols/README.md` |

- Both models' own code treats higher as more likely real, the same direction we use, so don't flip the sign. AASIST's script saves only the real logit, though, and the `ssl` code reports probabilities. We save the difference in rule 2 for both.
- In AASIST's `data_utils.py`, use the evaluation function `pad`, which returns a 64,600-sample clip unchanged. Don't use `pad_random`: it is for training, and fails on a clip of exactly that length.

## Rules

1. **Frozen models only.** No training, fine-tuning, calibration or threshold tuning. Run in evaluation mode with gradients off.
2. **Save the continuous score**, not a real/fake label. For both detectors, score = real logit minus AI logit, taken before any softmax. Softmax probabilities bunch up near 0 and 1, which hides differences between clips.
3. **Confirm the logit order for each model**, both in its code and by scoring known real and known AI-generated recordings that are not study clips. The real recordings should score higher.
4. **Follow each model's own preprocessing**, and add nothing to it. For `ssl`, use the steps in the AntiDeepfake repo. Don't trim silence, remove noise or change the volume in any other way: pauses are one of the things being studied.
5. **Never pad, crop or resample.** Raise an error if a clip isn't exactly `CLIP_SAMPLES` long or isn't at `SAMPLE_RATE`. Also raise an error if `nb_samp` in AASIST's official config isn't equal to `CLIP_SAMPLES`.
6. **Run locally.** Don't upload clips to an online detector: access to the corpus is restricted.
7. **Don't choose models or settings based on how the study clips score.** Settle them first.

## Done when

- [ ] Every clip in `clips.csv` has exactly one `aasist` row and one `ssl` row.
- [ ] For both models, known real recordings score higher on average than known AI-generated ones.
- [ ] Scores vary between clips and aren't all bunched at one value.
- [ ] The number of blank scores is printed for each detector.
- [ ] Running it twice on the same machine gives the same scores, apart from tiny rounding differences.
- [ ] The checkpoint, download source and version are filled in for both models above.
- [ ] AASIST's official config was checked and expects 64,600 samples.
- [ ] A clip of the wrong length raises an error.
- [ ] Buckeye is confirmed not to be in either detector's training data, including the speech used to pretrain the self-supervised model.
- [ ] Any overlap between the two detectors' training sets is noted below.

## Training data notes

- **Buckeye:** not in the AntiDeepfake training table, and not part of ASVspoof 2019 LA, whose real speech comes from VCTK. Still to check: the pretraining data for `ssl`. The model page and the repo's config name different wav2vec 2.0 base models, so find out which was used.
- **Overlap:** yes. The `ssl` training set includes ASVspoof 2019 LA (train and evaluation sets), which AASIST was trained on, plus several other datasets built from VCTK. If both detectors show the same pattern in RQ4, shared training data could be part of the reason. Report this.
- **Backup model:** XLSR-SLS was also trained on ASVspoof 2019 LA, so switching would not remove the overlap.
