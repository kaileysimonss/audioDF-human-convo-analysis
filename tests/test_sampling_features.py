"""Tests for corpus.py, sampling.py and features.py, on a made-up corpus."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src import features, sampling
from src.config import CLIP_SAMPLES, CLIP_SECONDS, SAMPLE_RATE
from src.corpus import FILLERS, Label, find_recordings, other_voices, read_labels, untranscribed

HEADER = "signal x\ntype 0\ncolor 121\nseparator ;\nnfields 1\n#\n"


def label_file(rows):
    lines = []
    for time, text in rows:
        extra = "" if text[:1] in "<{" else "; x; x; NN"
        lines.append(f"  {time:.6f}  121 {text}{extra}")
    return HEADER + "\n".join(lines) + "\n"


def parse(tmp_path, rows):
    path = tmp_path / "x.words"
    path.write_text(label_file(rows))
    return read_labels(path)


def make_recording(folder, name, words, log=(), seconds=60, rate=SAMPLE_RATE, channels=1):
    folder.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(int(name[1:5])).normal(0, 0.05, (int(seconds * rate), channels))
    sf.write(folder / f"{name}.wav", noise, rate, subtype="PCM_16")
    (folder / f"{name}.words").write_text(label_file(words))
    (folder / f"{name}.log").write_text(label_file(log))


def steady_words(start, end):
    return [(t, "word") for t in np.arange(start + 0.5, end + 0.01, 0.5)]


# Interviewer at 20-22 s, overlap at 40-41 s, excluded name at 50-50.5 s
WORDS = ([(1.0, "{B_TRANS}")] + steady_words(1, 20) + [(22.0, "<IVER>")]
         + steady_words(22, 50) + [(50.5, "<EXCLUDE-name>")] + steady_words(50.5, 58)
         + [(59.0, "{E_TRANS}")])
LOG = [(40.0, "<IVER_overlap-start>"), (41.0, "<IVER_overlap-end>")]


@pytest.fixture
def corpus(tmp_path):
    raw = tmp_path / "raw"
    for speaker in ("s01", "s02"):
        for part in ("01a", "01b", "02a"):
            make_recording(raw / speaker, speaker + part, WORDS, LOG)
    return {"raw_dir": raw, "clips_dir": tmp_path / "clips", "clips_csv": tmp_path / "clips.csv"}


def test_label_parsing():
    def label(text):
        return Label(0, 1, text)
    assert label("<LAUGH-you_know>").spoken == ["you", "know"]
    assert label("<LAUGH>").spoken == []
    assert label("<IVER-hello>").spoken == []
    assert label("<IVER_overlap-start>").tag == "IVER"
    assert len(label("<CUTOFF-thi=this>").spoken) == 1
    assert label("<LAUGH=yeah>").spoken == ["yeah"]
    assert label("B_THIRD_SPKR}").tag == "B_THIRD_SPKR"
    assert label("<LAUGH=uh_that's>").split() == [("uh", 0, 0.5), ("that's", 0.5, 1)]
    assert label("um").spoken == ["um"] and label("<EXT-uh>").spoken == ["uh"]
    for text in ("uh-huh", "um-hum", "umbrella", "<CUTOFF-um=umbrella>", "<SIL>"):
        assert not FILLERS & set(label(text).spoken)


def test_backwards_and_negative_times(tmp_path):
    labels = parse(tmp_path, [(-1.0, "<SIL>"), (1, "a"), (2, "b"), (1.5, "c"), (3, "d"), (4, "e")])
    assert [(l.start, l.end, l.text) for l in labels] == [
        (0, 1, "a"), (1, 2, "<MISALIGNED>"), (2, 3, "<MISALIGNED>"), (3, 4, "e")]


def test_unpaired_overlap_marker_excludes_the_rest(tmp_path):
    log = parse(tmp_path, [(5, "<IVER_overlap-start>")])
    assert other_voices([], log, 60) == ([(5, 60)], 1)


def test_freehand_overlap_note_excludes_its_span(tmp_path):
    log = parse(tmp_path, [(5, "<VOICE=modal>"), (6, "iver overlap"), (9, "noise overlap")])
    assert other_voices([], log, 60) == ([(5, 6)], 0)


def test_missing_transcription_start(tmp_path):
    labels = parse(tmp_path, [(5, "a"), (6, "{E_TRANS}")])
    assert untranscribed(labels, 10) == [(5, 10)]


def test_untranscribed_ends(tmp_path):
    labels = parse(tmp_path, [(1, "{B_TRANS}"), (5, "a"), (6, "{E_TRANS}")])
    assert untranscribed(labels, 10) == [(0.0, 1), (5, 10)]


def test_sampling_follows_the_rules(corpus):
    clips = sampling.run(**corpus, allow_partial=True)
    assert set(clips["speaker_id"]) == {"s01", "s02"}
    for clip in clips.itertuples():
        for start, end in [(0, 1), (20, 22), (40, 41), (50, 50.5), (58, 60)]:
            assert clip.end <= start or clip.start >= end
        assert round((clip.end - clip.start) * SAMPLE_RATE) == CLIP_SAMPLES
    on_disk = pd.read_csv(corpus["clips_csv"])
    recordings = find_recordings(corpus["raw_dir"])
    sampling.check(on_disk, corpus["clips_dir"], recordings)  # times survive the CSV


def test_sampling_is_repeatable_and_per_speaker(corpus):
    first = sampling.run(**corpus, allow_partial=True)
    text = corpus["clips_csv"].read_text()
    stale = corpus["clips_dir"] / "s01_099.wav"
    stale.write_bytes(b"")
    sampling.run(**corpus, allow_partial=True)
    assert corpus["clips_csv"].read_text() == text and not stale.exists()
    for path in (corpus["raw_dir"] / "s01").iterdir():
        path.unlink()
    alone = sampling.run(**corpus, allow_partial=True)
    expected = first[first["speaker_id"] == "s02"].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, expected)


def test_no_speaker_gets_more_than_the_maximum(corpus, monkeypatch):
    monkeypatch.setattr(sampling, "MAX_CLIPS_PER_SPEAKER", 5)
    clips = sampling.run(**corpus, allow_partial=True)
    assert (clips.groupby("speaker_id").size() == 5).all()


def test_missing_speakers_are_an_error(corpus):
    with pytest.raises(ValueError, match="2 of 40"):
        sampling.run(**corpus)
    assert not corpus["clips_csv"].exists()


def test_windows_without_words_or_with_odd_tags_are_dropped(tmp_path):
    rng = np.random.default_rng(0)
    seconds = CLIP_SAMPLES / SAMPLE_RATE
    for text, starts in [("<SIL>", []), ("<IVR>", []), ("um", [0])]:
        words = parse(tmp_path, [(0, "{B_TRANS}"), (seconds, text)])
        assert sampling.eligible_windows(words, [], CLIP_SAMPLES, rng)[0] == starts


def test_nested_zips_and_resampling(tmp_path):
    source, raw = tmp_path / "source", tmp_path / "raw"
    raw.mkdir()
    make_recording(source, "s0101a", WORDS, LOG, rate=8000)
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as archive:
        for path in source.iterdir():
            archive.write(path, path.name)
    with zipfile.ZipFile(raw / "s01.zip", "w") as archive:
        archive.writestr("s01/s0101a.zip", inner.getvalue())
    clips = sampling.run(raw, tmp_path / "clips", tmp_path / "clips.csv", allow_partial=True)
    assert len(clips) > 0


def test_stereo_is_an_error(tmp_path):
    make_recording(tmp_path, "s0101a", WORDS, channels=2)
    with pytest.raises(ValueError, match="2 channels"):
        sampling.read_audio(tmp_path / "s0101a.wav")


def test_label_features(tmp_path):
    # Clip is 10 to 14.0375. The first pause has 0.5 s inside, the 0.15 s one is too short.
    words = parse(tmp_path, [
        (9, "x"), (10.5, "<SIL>"), (11, "one"), (11.15, "<SIL>"), (11.5, "um"),
        (11.8, "<SIL>"), (12.1, "<SIL>"), (13, "uh-huh"), (13.5, "<LAUGH-two>"),
        (13.9, "<VOCNOISE>"), (15, "late")])
    values, found = features.label_features(words, 10, 10 + CLIP_SECONDS)
    pauses = 0.5 + 0.6  # the two adjacent labels are one pause
    assert values["pause_share"] == pytest.approx(pauses / CLIP_SECONDS)
    assert values["has_filler"] == 1 and [f[0] for f in found] == ["um"]
    assert values["words_per_sec"] == pytest.approx(3 / (CLIP_SECONDS - pauses - 0.35))


def test_pause_cut_below_200_ms_by_the_edge_does_not_count(tmp_path):
    words = parse(tmp_path, [(10.1, "<SIL>"), (14, "word")])
    assert features.label_features(words, 10, 10 + CLIP_SECONDS)[0]["pause_share"] == 0


def test_too_little_speaking_time_is_blank(tmp_path):
    words = parse(tmp_path, [(3.5, "<SIL>"), (5, "word")])
    assert np.isnan(features.label_features(words, 0, CLIP_SECONDS)[0]["words_per_sec"])


def glide(semitones, hz=120):
    """A buzz whose pitch swings sinusoidally by +/- this many semitones."""
    t = np.arange(CLIP_SAMPLES) / SAMPLE_RATE
    pitch = hz * 2 ** (semitones * np.sin(2 * np.pi * t) / 12)
    phase = 2 * np.pi * np.cumsum(pitch) / SAMPLE_RATE
    return 0.1 * sum(np.sin(k * phase) / k for k in range(1, 8))


@pytest.mark.parametrize("hz", [110, 210])
def test_pitch_sd(hz):
    clip = glide(4, hz)
    result = features.pitch_sd(clip, *features.pitch_range([clip]))
    assert result == pytest.approx(4 / np.sqrt(2), rel=0.05)


def test_creaky_voice_does_not_widen_the_pitch_range():
    clear = features.pitch_range([glide(2, 190)] * 2)
    with_creak = features.pitch_range([glide(2, 190)] * 2 + [glide(1, 80)])
    assert with_creak == pytest.approx(clear, rel=0.05)
    assert with_creak[0] > 100


def test_mostly_unvoiced_clip_is_blank():
    clip = glide(2)
    clip[int(0.4 * SAMPLE_RATE):] = 0
    assert np.isnan(features.pitch_sd(clip, 75, 300))


def test_features_end_to_end(corpus, tmp_path):
    clips = sampling.run(**corpus, allow_partial=True)
    out = tmp_path / "features.csv"
    result = features.run(**corpus, features_csv=out)
    text = out.read_text()
    assert list(result["clip_id"]) == list(clips["clip_id"])
    assert list(result.columns) == ["clip_id", *features.FEATURES]
    features.run(**corpus, features_csv=out)
    assert out.read_text() == text
