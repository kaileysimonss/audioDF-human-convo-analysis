"""Score each clip with both frozen detectors.

    python -m src.detectors --download      # once: fetch the pinned models
    python -m src.detectors a.wav b.wav     # print scores for any test audio
    python -m src.detectors                 # score every clip in clips.csv

score = real logit minus AI logit, so higher means "more likely human".
Everything runs locally, on the CPU, one clip at a time, so a clip's score never
depends on which other clips were scored with it.

Reads:  data/clips/, data/processed/clips.csv, models/
Writes: data/processed/scores.csv (clip_id, detector, score)
"""
import argparse
import hashlib
import importlib.util
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.config import (
    CLIP_SAMPLES, CLIPS_CSV, CLIPS_DIR, MODELS_DIR, SAMPLE_RATE, SCORES_CSV,
)

AI, REAL = 0, 1  # output order of both models

AASIST_URL = ("https://raw.githubusercontent.com/clovaai/aasist/"
              "a04c9863f63d44471dde8a6abcb3b082b07cd1d1/")
SSL_URL = ("https://huggingface.co/nii-yamagishilab/wav2vec-large-anti-deepfake/"
           "resolve/7ccfcbb27d3098dafeb67596d4bb26e51e4627fc/")

# Local path: (source, SHA-256)
MODEL_FILES = {
    MODELS_DIR / "aasist" / "AASIST.py": (
        AASIST_URL + "models/AASIST.py",
        "9e0d3e80937dd0577beea7883098465a479da23a198ebc0d712abcc59b0bec50"),
    MODELS_DIR / "aasist" / "AASIST.conf": (
        AASIST_URL + "config/AASIST.conf",
        "c25023331685027cce90e1b9a0d2df10aa04b2a27d9b27d5afa36e6815b0fe76"),
    MODELS_DIR / "aasist" / "AASIST.pth": (
        AASIST_URL + "models/weights/AASIST.pth",
        "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0"),
    MODELS_DIR / "ssl" / "model.safetensors": (
        SSL_URL + "model.safetensors",
        "b27943fefaff677bc95890051cf27b14fd72ab66e55eca6d3395cdb5788c2bb5"),
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_models():
    """Fetch any model file that is missing or doesn't match its hash."""
    for path, (url, digest) in MODEL_FILES.items():
        if path.exists() and sha256(path) == digest:
            print(f"ok          {path.name}")
            continue
        print(f"downloading {path.name}")
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, partial)
        if sha256(partial) != digest:
            raise ValueError(f"{url} doesn't match its expected SHA-256")
        partial.replace(path)


def verified(folder, name):
    """Return the path of a model file, after checking it is the pinned one."""
    path = MODELS_DIR / folder / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m src.detectors --download")
    if sha256(path) != MODEL_FILES[path][1]:
        raise ValueError(f"{path} is not the pinned version. Delete it and download again.")
    return path


def load_aasist():
    """Return a function from a waveform to AASIST's two logits."""
    config = json.loads(verified("aasist", "AASIST.conf").read_text())["model_config"]
    if config["nb_samp"] != CLIP_SAMPLES:
        raise ValueError(f"AASIST expects {config['nb_samp']} samples, not {CLIP_SAMPLES}")

    spec = importlib.util.spec_from_file_location("aasist_official", verified("aasist", "AASIST.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = module.Model(config)
    weights = torch.load(verified("aasist", "AASIST.pth"), map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return lambda wav: model(wav.unsqueeze(0))[1][0]


# AntiDeepfake checkpoints use fairseq's names for the wav2vec 2.0 layers. These
# are the same layers in transformers, which is much easier to install.
FAIRSEQ_TO_TRANSFORMERS = [
    ("m_ssl.model.", ""),
    ("encoder.pos_conv.0.bias", "encoder.pos_conv_embed.conv.bias"),
    ("encoder.pos_conv.0.weight_g", "encoder.pos_conv_embed.conv.parametrizations.weight.original0"),
    ("encoder.pos_conv.0.weight_v", "encoder.pos_conv_embed.conv.parametrizations.weight.original1"),
    (".self_attn_layer_norm.", ".layer_norm."),
    (".self_attn.", ".attention."),
    (".fc1.", ".feed_forward.intermediate_dense."),
    (".fc2.", ".feed_forward.output_dense."),
    ("post_extract_proj.", "feature_projection.projection."),
]
# Used only for self-supervised pretraining, never when scoring.
PRETRAINING_ONLY = ("mask_emb", "quantizer.", "project_q.", "final_proj.")


def transformers_name(name):
    for old, new in FAIRSEQ_TO_TRANSFORMERS:
        name = name.replace(old, new)
    if name.startswith("feature_extractor."):
        name = name.replace(".2.1.", ".layer_norm.")
        parts = name.split(".")
        if parts[3] == "0":
            parts[3] = "conv"
        name = ".".join(parts)
    elif name.startswith("layer_norm."):
        name = "feature_projection." + name
    return name


def load_ssl():
    """Return a function from a waveform to wav2vec-large-anti-deepfake's two logits."""
    from safetensors.torch import load_file
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    weights = load_file(verified("ssl", "model.safetensors"))
    head = torch.nn.Linear(1024, 2)
    head.load_state_dict({k: weights.pop(f"proj_fc.{k}") for k in ("weight", "bias")})

    encoder = Wav2Vec2Model(Wav2Vec2Config(
        hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
        intermediate_size=4096, feat_extract_norm="layer", conv_bias=True,
        do_stable_layer_norm=True, apply_spec_augment=False, mask_time_prob=0.0,
    ))
    renamed = {transformers_name(k): v for k, v in weights.items()}
    renamed = {k: v for k, v in renamed.items() if not k.startswith(PRETRAINING_ONLY)}
    # Every layer used for scoring must come from the checkpoint.
    missing, unexpected = encoder.load_state_dict(renamed, strict=False)
    if set(missing) - {"masked_spec_embed"} or unexpected:
        raise ValueError(f"Checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    encoder.eval()
    head.eval()

    def logits(wav):
        wav = torch.nn.functional.layer_norm(wav, wav.shape)  # as in AntiDeepfake
        frames = encoder(wav.unsqueeze(0)).last_hidden_state
        return head(frames.mean(dim=1))[0]

    return logits


DETECTORS = {"aasist": load_aasist, "ssl": load_ssl}


class ClipFormatError(ValueError):
    """The clip isn't mono, SAMPLE_RATE and exactly CLIP_SAMPLES long."""


def read_clip(path):
    """Return the clip as a float tensor. Never pads, crops or resamples."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE or audio.shape != (CLIP_SAMPLES, 1):
        raise ClipFormatError(
            f"{path}: need {CLIP_SAMPLES} mono samples at {SAMPLE_RATE} Hz, got "
            f"{audio.shape[0]} samples, {audio.shape[1]} channel(s), {rate} Hz")
    return torch.from_numpy(audio[:, 0])


def score_clip(get_logits, path):
    """Return real logit minus AI logit, before any softmax."""
    with torch.inference_mode():
        logits = get_logits(read_clip(path))
    score = float(logits[REAL] - logits[AI])
    if not np.isfinite(score):
        raise ValueError(f"score is {score}")
    return score


def score_all(paths, detectors=DETECTORS):
    """Score {clip_id: path} with each detector. Unscorable clips are left blank."""
    rows = []
    for name, load in detectors.items():
        get_logits = load()
        n_blank = 0
        for i, (clip_id, path) in enumerate(paths.items(), 1):
            try:
                score = score_clip(get_logits, path)
            except ClipFormatError:
                raise
            except Exception as error:
                print(f"{name}: could not score {clip_id}: {error}")
                score = np.nan
                n_blank += 1
            rows.append({"clip_id": clip_id, "detector": name, "score": score})
            if i % 50 == 0:
                print(f"{name}: {i}/{len(paths)}", flush=True)
        if n_blank == len(paths):
            raise RuntimeError(f"{name}: no clip could be scored")
        print(f"{name}: {len(paths)} clips, {n_blank} blank scores")
    return pd.DataFrame(rows, columns=["clip_id", "detector", "score"])


def main():
    parser = argparse.ArgumentParser(description="Score clips with both frozen detectors.")
    parser.add_argument("--download", action="store_true", help="fetch the pinned models and stop")
    parser.add_argument("files", nargs="*", type=Path,
                        help="print scores for these files instead of scoring the study clips")
    args = parser.parse_args()

    if args.download:
        download_models()
        return
    if args.files:
        scores = score_all({str(path): path for path in args.files})
        print(scores.pivot(index="clip_id", columns="detector", values="score").to_string())
        return

    clip_ids = pd.read_csv(CLIPS_CSV, dtype={"clip_id": str})["clip_id"]
    if clip_ids.empty or clip_ids.isna().any() or clip_ids.duplicated().any():
        raise ValueError(f"{CLIPS_CSV} must have one unique clip_id per row")
    scores = score_all({clip_id: CLIPS_DIR / f"{clip_id}.wav" for clip_id in clip_ids})
    scores.to_csv(SCORES_CSV, index=False, float_format="%.6f")
    print(f"Wrote {len(scores)} rows to {SCORES_CSV}")


if __name__ == "__main__":
    main()
