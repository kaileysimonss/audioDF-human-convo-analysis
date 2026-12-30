"""Join the three CSVs, run the planned tests once, and plot each question.

See analysis_spec.md. Run from the repo root: python -m src.analysis
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CLIPS_CSV, FEATURES_CSV, ROOT, SCORES_CSV
from src.stats import FEATURES, SPEAKER_COL, run_all, speaker_effects

RESULTS_DIR = ROOT / "results"
DETECTORS = ["aasist", "ssl"]
DETECTOR_NAMES = {"aasist": "AASIST", "ssl": "wav2vec"}
COLORS = {"aasist": "tab:blue", "ssl": "tab:orange"}
PANEL_TITLES = {
    "pause_share": "Pauses\n(per 1.0 of pause share)",
    "has_filler": "Fillers\n(with minus without um/uh)",
    "words_per_sec": "Speaking rate\n(per word per second)",
    "pitch_sd_semitones": "Pitch variation\n(per semitone of SD)",
}
# File name, features shown, and whether to draw each speaker's slope
PLOTS = [
    ("rq1_pauses.png", ["pause_share"], True),
    ("rq2_fillers.png", ["has_filler"], True),
    ("rq3_rate_pitch.png", ["words_per_sec", "pitch_sd_semitones"], True),
    ("rq4_detector_agreement.png", FEATURES, False),
]


def load_data(clips_csv, features_csv, scores_csv):
    """Check the three files and join them into one row per clip.

    Blank values are kept: run_all drops them separately for each test.
    """
    clips = pd.read_csv(clips_csv)
    features = pd.read_csv(features_csv)
    scores = pd.read_csv(scores_csv)

    for name, table, keys in [
        ("clips.csv", clips, ["clip_id"]),
        ("features.csv", features, ["clip_id"]),
        ("scores.csv", scores, ["clip_id", "detector"]),
    ]:
        repeated = table[table.duplicated(keys)]
        if len(repeated):
            raise ValueError(
                f"{name} has duplicated {keys}, e.g. {repeated[keys].iloc[0].tolist()}"
            )

    found = set(scores["detector"])
    if found != set(DETECTORS):
        raise ValueError(f"Detectors must be exactly {DETECTORS}, found {found}")

    ids = set(clips["clip_id"])
    for name, table in [("features.csv", features), ("scores.csv", scores)]:
        differing = ids ^ set(table["clip_id"])
        if differing:
            raise ValueError(
                f"clips.csv and {name} cover different clips "
                f"({len(differing)} differ, e.g. {sorted(differing)[:3]})"
            )

    wide = scores.pivot(index="clip_id", columns="detector", values="score")
    df = clips[["clip_id", SPEAKER_COL]].merge(
        features[["clip_id", *FEATURES]], on="clip_id", validate="one_to_one"
    )
    return df.merge(wide.reset_index(), on="clip_id", validate="one_to_one")


def draw_panel(ax, df, results, feature, show_speakers):
    """Draw one feature: the mean effect and interval for each detector."""
    labels = []
    for position, detector in enumerate(DETECTORS):
        row = results.set_index(["feature", "detector"]).loc[(feature, detector)]
        color = COLORS[detector]
        if show_speakers:
            # Scale as run_all does, so the dots average to mean_effect
            scaled = df.assign(**{detector: df[detector] / df[detector].std()})
            slopes = speaker_effects(scaled, feature, detector)
            jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(slopes))
            ax.scatter(position + 0.2 + jitter, slopes, s=14, color=color, alpha=0.3)
        ax.errorbar(
            position,
            row["mean_effect"],
            yerr=[[row["mean_effect"] - row["ci_low"]],
                  [row["ci_high"] - row["mean_effect"]]],
            fmt="o",
            color=color,
            capsize=5,
        )
        labels.append(
            f"{DETECTOR_NAMES[detector]}\np_holm = {row['p_holm']:.3g}\n"
            f"n = {int(row['n_speakers'])} speakers"
        )
    ax.axhline(0, color="gray", linewidth=1, linestyle="--")
    ax.set_xticks(range(len(DETECTORS)), labels)
    ax.set_xlim(-0.5, len(DETECTORS) - 0.5)
    ax.set_title(PANEL_TITLES[feature])


def make_plot(df, results, features, show_speakers, path):
    """Save one figure with a separate panel and scale for each feature."""
    width = max(5.5, 3.6 * len(features))
    fig, axes = plt.subplots(
        1, len(features), figsize=(width, 5.5), squeeze=False, layout="constrained"
    )
    for ax, feature in zip(axes[0], features):
        draw_panel(ax, df, results, feature, show_speakers)
    axes[0, 0].set_ylabel(
        "Effect in score SDs per unit of feature\n"
        "(above 0 = more human, below 0 = more AI-like)"
    )
    caption = "Bars are unadjusted 95% intervals."
    if show_speakers:
        caption += " Faint dots are individual speakers."
    fig.supxlabel(caption, fontsize=9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(clips_csv=CLIPS_CSV, features_csv=FEATURES_CSV, scores_csv=SCORES_CSV,
         results_dir=RESULTS_DIR):
    df = load_data(clips_csv, features_csv, scores_csv)
    results_dir.mkdir(parents=True, exist_ok=True)

    # The one call for the whole project: Holm has to see all 8 tests together
    table_path = results_dir / "all_tests.csv"
    run_all(df, FEATURES, DETECTORS).to_csv(table_path, index=False)

    results = pd.read_csv(table_path)
    for filename, features, show_speakers in PLOTS:
        make_plot(df, results, features, show_speakers, results_dir / filename)

    print(f"{len(df)} clips joined\n")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()