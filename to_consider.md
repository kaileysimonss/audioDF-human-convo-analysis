# Things to consider

Notes on reading the detector scores, as of Dec 29, 2026. The planned analysis (`run_all`) hasn't been run yet.

## What the scores mean

**The two scales are different.** Each score is a model's "real" output minus its "AI" output. Neither has a fixed minimum or maximum, and a 5 from one isn't equal to a 5 from the other.

| | AASIST | wav2vec |
| --- | --- | --- |
| Observed range | -11.0 to 11.5 | 1.2 to 11.6 |
| Median | 3.90 | 10.46 |
| Standard deviation | 4.03 | 1.20 |
| Clips below 0 | 177 of 800 (22%) | 0 of 800 |

- `run_all` divides each detector's scores by their standard deviation. That puts effects in comparable units, but doesn't make the detectors equally accurate or calibrated.
- Zero is where a model leans neither way. It isn't a tuned cutoff, so avoid "AASIST flagged 22% as fake". Say "22% scored below 0".

**The analysis is global, not local.** Each 4.04-second clip gets one score. We can say that clips containing a filler score differently, but not that the filler itself caused it or which moment mattered. Possible follow-ups:

- Score overlapping windows through a recording and see how scores move around a filler.
- Silence or remove the "um" and rescore the same clip. Editing can change a score by itself, so also make a similar edit somewhere without a filler.

**Every clip is real.** We can study how scores vary across human speech, and which real speech looks less human. We can't measure how well either detector catches fakes, or whether fillers help tell real from fake.

## What could mislead us

**Speakers differ a lot.** About half of AASIST's variation is between speakers (about a fifth for wav2vec). All 20 clips from s03 and 19 of 20 from s02 score below 0.

- Compare clips within a speaker, as planned. Pooled comparisons, including the plot in `results/`, mix in speaker differences.
- Voice, microphone or room could explain s02 and s03. Every recording of both also has markers for a third person talking. The only other recording with these markers is s4002b, so AASIST's two lowest speakers are also the two with a third person in the room. That may be a coincidence. Labeled third-person speech is excluded, but faint unlabeled speech might remain, so listen to these two first.

**wav2vec's scores are bunched near the top.** Little variation makes an association harder to see, and a few low clips can have a large influence. "No association" for wav2vec may partly reflect this.

**The detectors disagree.** Their scores are slightly negatively correlated (-0.11 overall, -0.20 within speakers), so averaging them would hide more than it shows.

**Each feature is tested separately.** An association with one could partly reflect another. The overlap looks small, though: the strongest correlations are fillers with speaking rate (-0.17) and fillers with pauses (0.14).

**The detectors may be out of their element.** AASIST was trained on ASVspoof 2019, which is based on read speech. Buckeye is casual conversation, so low scores may reflect unfamiliar recordings rather than anything "AI-like".

**Buckeye is a narrow sample.** It has 40 middle-class white speakers from Columbus, Ohio, recorded in a quiet room. Results may not carry over to other accents, languages, phones or noisy recordings.

## The filler result so far

These are average changes for the same speaker when a clip has a filler, for the 31 speakers with enough clips of both kinds.

| Detector | Change in score | 95% interval |
| --- | --- | --- |
| AASIST | +0.79 (more human) | 0.22 to 1.36 |
| wav2vec | +0.06 | -0.14 to 0.23 |

- **Preliminary:** the intervals aren't corrected for the 8 planned tests, so use `p_holm` from `run_all` for any claim.
- **Seen early:** we looked at this before checking the filler labels, which `analysis_spec.md` says to do first. Say so in the write-up if the definition or labels change.
- **Definition:** only "um" and "uh" count. Buckeye also uses "ah", "mm" and "hm" for hesitations, and these currently count as words. Keep the main definition fixed and report any wider one as exploratory.
- **Presence only:** `has_filler` ignores how many fillers there are, how long they last and where they fall.

## Before we write this up

- [ ] Listen to at least one clip per speaker for other voices, starting with s02 and s03.
- [ ] Check filler labels by ear on a random set of clips with and without them. `data/processed/fillers.csv` (local only) has the times.
- [ ] Check about 10 clips against their pause, rate and pitch values.
- [ ] Write `src/analysis.py` and call `run_all` once, with all four features and both detectors.
- [ ] Report the blanks: 11 clips have no speaking rate and 14 have no pitch value.
- [ ] Report that 9 of the 40 speakers don't count in the filler analysis.
- [ ] Write "is associated with", not "causes".
