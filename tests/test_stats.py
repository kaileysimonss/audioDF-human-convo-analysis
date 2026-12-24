"""Tests for src/stats.py. All data here is synthetic."""
import numpy as np
import pandas as pd
import pytest

from src.stats import (
    FEATURES, FILLER_COL, SPEAKER_COL, holm, run_all, sign_flip_p, speaker_effects,
)

SCORES = ["detector_a", "detector_b"]


def make_clips(n_speakers=8, n_clips=20, seed=1):
    """Random features and scores; every speaker has half filler clips."""
    rng = np.random.default_rng(seed)
    n = n_speakers * n_clips
    return pd.DataFrame({
        SPEAKER_COL: np.repeat([f"s{i:02d}" for i in range(n_speakers)], n_clips),
        "pause_share": rng.uniform(0, 0.6, n),
        FILLER_COL: np.tile([0, 1], n // 2),
        "words_per_sec": rng.normal(3, 0.7, n),
        "pitch_sd_semitones": rng.normal(2.5, 0.6, n),
        "detector_a": rng.normal(0, 1, n),
        "detector_b": rng.normal(5, 10, n),
    })


def test_recovers_built_in_slope():
    df = make_clips()
    noise = np.random.default_rng(2).normal(0, 0.01, len(df))
    df["detector_a"] = 0.5 * df["words_per_sec"] + noise
    effects = speaker_effects(df, "words_per_sec", "detector_a")
    assert len(effects) == 8
    np.testing.assert_allclose(effects, 0.5, atol=0.02)


def test_speaker_offsets_do_not_change_slopes():
    df = make_clips()
    shifted = df.copy()
    shifted["detector_a"] += shifted[SPEAKER_COL].str[1:].astype(int) * 100.0
    for feature in FEATURES:
        pd.testing.assert_series_equal(
            speaker_effects(df, feature, "detector_a"),
            speaker_effects(shifted, feature, "detector_a"),
        )


def test_filler_slope_is_difference_in_means():
    df = make_clips()
    # Unequal group sizes, so this is not just a balanced-design coincidence.
    df[FILLER_COL] = np.tile([1] * 6 + [0] * 14, 8)
    means = df.groupby([SPEAKER_COL, FILLER_COL])["detector_a"].mean().unstack()
    effects = speaker_effects(df, FILLER_COL, "detector_a")
    np.testing.assert_allclose(effects, means[1] - means[0])


def test_speaker_without_fillers_is_dropped():
    df = make_clips()
    before = run_all(df, FEATURES, SCORES).set_index(["feature", "detector"])
    df.loc[df[SPEAKER_COL] == "s03", FILLER_COL] = 0
    after = run_all(df, FEATURES, SCORES).set_index(["feature", "detector"])

    assert "s03" not in speaker_effects(df, FILLER_COL, "detector_a").index
    dropped = before["n_speakers"] - after["n_speakers"]
    assert (dropped.loc[FILLER_COL] == 1).all()
    assert (dropped.drop(FILLER_COL) == 0).all()


def test_false_positive_rate_is_about_five_percent():
    n_sims, n_speakers, n_clips = 1000, 12, 10
    rng = np.random.default_rng(3)
    speakers = np.repeat(np.arange(n_speakers), n_clips)
    hits = 0
    for sim in range(n_sims):
        offsets = rng.normal(0, 3, n_speakers)[speakers]
        df = pd.DataFrame({
            SPEAKER_COL: speakers,
            "words_per_sec": rng.normal(3, 1, len(speakers)),
            "detector_a": offsets + rng.normal(0, 1, len(speakers)),
        })
        effects = speaker_effects(df, "words_per_sec", "detector_a")
        hits += sign_flip_p(effects, n_resamples=499, seed=sim) < 0.05
    # Three standard errors around 5% for 1000 simulations is about +/- 2%.
    assert 0.03 <= hits / n_sims <= 0.07


def test_holm_known_values():
    adjusted = holm([0.001, 0.004, 0.008, 0.012, 0.030, 0.045, 0.200, 0.600])
    expected = [0.008, 0.028, 0.048, 0.060, 0.120, 0.135, 0.400, 0.600]
    np.testing.assert_allclose(adjusted, expected)


def test_same_seed_gives_identical_results():
    df = make_clips()
    first = run_all(df, FEATURES, SCORES)
    second = run_all(df, FEATURES, SCORES)
    pd.testing.assert_frame_equal(first, second, check_exact=True)


# Additions beyond the seven requested tests.

def test_run_all_output_scaling_and_holm_family():
    df = make_clips()
    results = run_all(df, FEATURES, SCORES)
    assert list(results.columns) == [
        "feature", "detector", "mean_effect", "ci_low", "ci_high",
        "p_raw", "p_holm", "n_speakers",
    ]
    assert len(results) == 8
    np.testing.assert_allclose(results["p_holm"], holm(results["p_raw"]))
    for row in results.itertuples():
        raw = speaker_effects(df, row.feature, row.detector).mean()
        assert row.mean_effect == pytest.approx(raw / df[row.detector].std())


def test_run_all_rejects_fewer_than_two_speakers():
    with pytest.raises(ValueError, match="at least 2 eligible speakers, got 1"):
        run_all(make_clips(n_speakers=1), FEATURES, SCORES)
