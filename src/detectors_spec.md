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
| `aasist` | AASIST, official pretrained weights **(proposed)** | [clovaai/aasist](https://github.com/clovaai/aasist) | [`models/weights/AASIST.pth`](https://github.com/clovaai/aasist/blob/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/models/weights/AASIST.pth) at commit `a04c986` |
| `ssl` | [nii-yamagishilab/wav2vec-large-anti-deepfake](https://huggingface.co/nii-yamagishilab/wav2vec-large-anti-deepfake) | [nii-yamagishilab/AntiDeepfake](https://github.com/nii-yamagishilab/AntiDeepfake) | [`model.safetensors`](https://huggingface.co/nii-yamagishilab/wav2vec-large-anti-deepfake/tree/7ccfcbb27d3098dafeb67596d4bb26e51e4627fc) at revision `7ccfcbb` (default variant, not NDA) |

`python -m src.detectors --download` fetches both into `models/` (1.3 GB). `src/detectors.py` pins the full versions and SHA-256 hashes, and refuses to run with any other file.

AASIST runs from its official code. `ssl` runs the same wav2vec 2.0 layers through `transformers`, because `fairseq` is hard to install. On 12 test clips, its scores matched the model card's own `fairseq` code to within 0.00004.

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
- [x] For both models, known real recordings score higher on average than known AI-generated ones.
- [ ] Scores vary between clips and aren't all bunched at one value.
- [ ] The number of blank scores is printed for each detector.
- [x] Running it twice on the same machine gives the same scores, apart from tiny rounding differences.
- [x] The checkpoint, download source and version are filled in for both models above.
- [x] AASIST's official config was checked and expects 64,600 samples.
- [x] A clip of the wrong length raises an error.
- [x] Buckeye is confirmed not to be in either detector's training data, including the speech used to pretrain the self-supervised model.
- [x] Any overlap between the two detectors' training sets is noted below.

## Test on known recordings

Run on Dec 24, 2026, with public recordings that are not study clips: a random sample of utterances at least 64,600 samples long, cut to that length. Mean score (real logit minus AI logit), and AUC (1 = perfect separation, 0.5 = chance):

| Test set | Clips (real / AI) | `aasist` real | `aasist` AI | `aasist` AUC | `ssl` real | `ssl` AI | `ssl` AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ASVspoof 2019 LA (eval) | 21 / 30 | 11.30 | -7.74 | 1.00 | 7.25 | -10.03 | 1.00 |
| In-the-Wild | 30 / 30 | -1.68 | -2.04 | **0.54** | 8.79 | -9.38 | 1.00 |

- The logit order is confirmed for both models: index 1 is real.
- **AASIST barely separated real from AI speech on In-the-Wild** (60 clips, so the AUC is approximate). Its scores on Buckeye may say little about how human a clip sounds, so report this limit with RQ1-4.
- The ASVspoof 2019 LA evaluation set is in the `ssl` training data, so that row is not an independent test of `ssl`.
- Repeat runs on the same machine gave identical scores (all 110 clips for `aasist`, 13 for `ssl`).

## Training data notes

- **Buckeye:** not in the AntiDeepfake training table, and not part of ASVspoof 2019 LA, whose real speech comes from VCTK. Not in the pretraining data for `ssl` either. The model page and the repo name different wav2vec 2.0 base models, so we compared weights: four tensors that the detector training never updates are identical to those in [wav2vec2-large-robust](https://huggingface.co/facebook/wav2vec2-large-robust) (the base the repo names), and differ from those in `wav2vec2-large-lv60`. `wav2vec2-large-robust` was pretrained on Libri-Light, CommonVoice, Switchboard and Fisher. The last two are American conversational telephone speech, so `ssl` has seen speech in a style similar to Buckeye's.
- **Overlap:** yes. The `ssl` training set includes ASVspoof 2019 LA (train and evaluation sets), which AASIST was trained on, plus several other datasets built from VCTK. If both detectors show the same pattern in RQ4, shared training data could be part of the reason. Report this.
- **Backup model:** XLSR-SLS was also trained on ASVspoof 2019 LA, so switching would not remove the overlap.
