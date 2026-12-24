"""Tests for src/detectors.py. They use made-up audio and need no model weights."""
import numpy as np
import pytest
import soundfile as sf
import torch

from src.config import CLIP_SAMPLES, SAMPLE_RATE
from src.detectors import ClipFormatError, read_clip, score_all, score_clip


def write_clip(path, samples=CLIP_SAMPLES, rate=SAMPLE_RATE, channels=1):
    noise = np.random.default_rng(0).normal(0, 0.1, (samples, channels))
    sf.write(path, noise, rate)
    return path


def fake_logits(wav):
    return torch.tensor([1.0, 3.5])  # AI, real


@pytest.mark.parametrize("bad", [
    {"samples": CLIP_SAMPLES - 1}, {"samples": CLIP_SAMPLES + 1},
    {"rate": 8000}, {"channels": 2},
])
def test_wrong_format_raises(tmp_path, bad):
    path = write_clip(tmp_path / "bad.wav", **bad)
    with pytest.raises(ClipFormatError):
        score_all({"bad": path}, {"fake": lambda: fake_logits})


def test_clip_is_read_unchanged(tmp_path):
    path = write_clip(tmp_path / "a.wav")
    expected, _ = sf.read(path, dtype="float32")
    np.testing.assert_array_equal(read_clip(path).numpy(), expected)


def test_score_is_real_minus_ai(tmp_path):
    assert score_clip(fake_logits, write_clip(tmp_path / "a.wav")) == 2.5


def test_unscorable_clip_keeps_a_blank_row(tmp_path, capsys):
    paths = {"s01_001": write_clip(tmp_path / "a.wav"), "s01_002": tmp_path / "missing.wav"}
    scores = score_all(paths, {"x": lambda: fake_logits, "y": lambda: fake_logits})
    assert list(scores.columns) == ["clip_id", "detector", "score"]
    assert len(scores) == 4
    assert scores.set_index("clip_id").loc["s01_002", "score"].isna().all()
    assert "s01_002" in capsys.readouterr().out


def test_all_clips_failing_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="no clip could be scored"):
        score_all({"a": tmp_path / "missing.wav"}, {"x": lambda: fake_logits})
