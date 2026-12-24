"""Within-speaker association between speech features and detector scores.

Each speaker contributes one OLS slope, and speakers are weighted equally.
Clips are never pooled across speakers. Higher score = more likely
AI-generated.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.config import ALPHA, MIN_CLIPS, MIN_PER_FILLER_GROUP, N_RESAMPLES, SEED

SPEAKER_COL = "speaker_id"
FILLER_COL = "has_filler"
FEATURES = ["pause_share", FILLER_COL, "words_per_sec", "pitch_sd_semitones"]


def speaker_effects(df, feature, score):
    """Return one OLS slope (score on feature) per eligible speaker.

    Rows missing the feature or score are dropped first. Speakers are then
    dropped if they have fewer than MIN_CLIPS clips or a constant feature. For
    the filler feature they also need MIN_PER_FILLER_GROUP clips in each group.
    """
    data = df[[SPEAKER_COL, feature, score]].dropna()
    if not np.isfinite(data[[feature, score]].to_numpy(dtype=float)).all():
        raise ValueError(f"Infinite values in {feature!r} or {score!r}")
    if feature == FILLER_COL and not data[feature].isin([0, 1]).all():
        raise ValueError(f"{feature!r} must contain only 0 and 1")

    slopes = {}
    for speaker, clips in data.groupby(SPEAKER_COL):
        x = clips[feature].to_numpy(dtype=float)
        y = clips[score].to_numpy(dtype=float)
        if len(x) < MIN_CLIPS or np.isclose(x.min(), x.max(), rtol=1e-12, atol=1e-12):
            continue
        if feature == FILLER_COL:
            n_with = int(x.sum())
            if min(n_with, len(x) - n_with) < MIN_PER_FILLER_GROUP:
                continue
        dx = x - x.mean()
        slopes[speaker] = dx @ (y - y.mean()) / (dx @ dx)

    effects = pd.Series(slopes, dtype=float, name="slope")
    effects.index.name = SPEAKER_COL
    return effects


def bootstrap_ci(effects, n_resamples=N_RESAMPLES, seed=SEED):
    """Return the (low, high) unadjusted 95% percentile interval for the mean.

    Speakers are resampled with replacement. The interval is NOT adjusted for
    multiple testing, so it can disagree with a Holm-adjusted p-value.
    """
    values = np.asarray(effects, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(n_resamples, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def sign_flip_p(effects, n_resamples=N_RESAMPLES, seed=SEED):
    """Return the two-sided sign-flip p-value for a mean effect of zero."""
    values = np.asarray(effects, dtype=float)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(values)))
    flipped = np.abs((signs * values).mean(axis=1))
    observed = abs(values.mean())
    # Exact ties must count as >=, even if rounding differs in the last digits.
    tolerance = 1e-12 * np.abs(values).max()
    count = int((flipped >= observed - tolerance).sum())
    return (1 + count) / (n_resamples + 1)


def holm(p_values):
    """Return Holm-adjusted p-values in the original order."""
    return multipletests(p_values, alpha=ALPHA, method="holm")[1]


def run_all(df, features, scores):
    """Test every feature against every detector, with one Holm correction.

    Call this once with all 4 features and both score columns: the Holm family
    is whatever is passed in. Each detector's scores are divided by their SD
    across all clips, so mean_effect is in score SDs per unit of the feature.
    ci_low and ci_high are unadjusted 95% intervals; only p_holm is corrected
    for multiple testing.
    """
    scaled = df.copy()
    for score in scores:
        sd = df[score].std()
        if not np.isfinite(sd) or sd == 0:
            raise ValueError(f"Cannot scale {score!r}: its SD across clips is {sd}")
        scaled[score] = df[score] / sd

    rows = []
    for feature in features:
        for score in scores:
            effects = speaker_effects(scaled, feature, score)
            if len(effects) < 2:
                raise ValueError(
                    f"{feature!r} vs {score!r}: need at least 2 eligible "
                    f"speakers, got {len(effects)}"
                )
            ci_low, ci_high = bootstrap_ci(effects)
            rows.append({
                "feature": feature,
                "detector": score,
                "mean_effect": effects.mean(),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p_raw": sign_flip_p(effects),
                "n_speakers": len(effects),
            })

    results = pd.DataFrame(rows)
    results.insert(results.columns.get_loc("p_raw") + 1, "p_holm", holm(results["p_raw"]))
    return results
