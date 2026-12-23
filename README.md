# rul-deposit-audit

A three-leg reusability audit for public run-to-failure prognostics deposits.

It scores the **dataset**, not a model. Nothing is trained, nothing needs a GPU, and the
whole thing runs on `numpy`, `pandas` and `scipy`.

| Leg | Question | Returns |
|---|---|---|
| 1 | Is the released target determined by the record length alone? | R², exact-identity rate, zero-parameter error, ICC(2,1); verdict `determined` / `not determined` / `by construction` / `not fitted` |
| 2 | How was the failure event established? | grade A / B / C, documentary |
| 3 | Does an informative, independent channel exist whose excursion is not proportional to lifetime? | per-channel profile and one of six verdicts |

A Leg 1 verdict describes the release; it does not grade it. A split recorded to failure is
determined by its record by definition of remaining life (`by construction`). What matters is
whether an evaluation that sees whole records can read the target from their length. A model
that sees only fixed-length windows cannot.

## The part that is new

Trendability rewards any quantity that rises steadily through a record, and elapsed time
rises steadily through every record. A clock passes it. So does monotonicity.

Leg 3 adds a scaling test. Fit `|Δ| = κ · lifetime^β` across units:

* `β → 1` the channel accumulates with elapsed time. It is a **clock**. A unit that survived
  twice as long moved twice as far.
* `β → 0` the channel reaches a comparable end state however long the unit lived, which is
  what a damage indicator would do.

The null is `β = 1`, fixed by the two hypotheses rather than by any observed value.

**Clearance is one-sided.** A channel is cleared only when the whole bootstrap interval on β
lies **below** unity. Not merely when it excludes unity, which is a different and wrong rule:
an interval lying entirely *above* unity also excludes it, and a channel whose excursion
grows faster than the lifetime is driven by elapsed time more strongly than a clock is.
Doubling a unit's survival time more than doubles how far the channel moved, so its terminal
value is set by the timing rather than in spite of it. Both cases block clearance and are
reported separately. The control includes a `β = 2` channel for exactly this reason: a
control built only from exponents in `[0, 1]` cannot tell the two rules apart.

`l3_verdicts` puts every channel in one of six categories, in its `verdict` column:

| `verdict` | meaning |
|---|---|
| `unfitted` | fewer than five usable units, or no spread in lifetime; no interval |
| `superlinear` | interval entirely above 1 |
| `insufficient evidence` | interval covers both 0 and 1, so it separates nothing |
| `clock-like` | interval covers 1 but excludes 0 |
| `indicator` | interval below 1, trendable, not redundant with the target-defining channel |
| `cleared, not indicator` | interval below 1, but fails trendability or redundancy, or is the target-defining channel itself |

**What a clearance shows, and what it does not.** An interval below unity rules out an
excursion proportional to lifetime. It does not rule out a nonlinear dependence on lifetime,
and it does not show that the channel senses damage. A `clock-like` verdict is not a
no-value verdict either: such a channel can still improve a remaining-life model over age
alone. Read the third leg as a screen that names channels to drop, not as a ranking of the best ones.

## Run the control first

```bash
pip install -r requirements.txt   # Python >= 3.9; scipy >= 1.10 is required
python rul_audit.py
```

`scipy >= 1.10` is not optional: the code reads `.statistic` off a `spearmanr` result, which
older releases do not provide.

This scores synthetic channels whose exponents are known by construction. A test that cannot
return one of its two verdicts is indistinguishable from a test that always returns the
other, so if the control does not pass, nothing downstream means anything.

## Leg 2: grading the failure event

Leg 2 is documentary. It is read off the deposit's own descriptor, so there is no function
to call; what the library cannot supply, this section does. Grade the provenance of the
failure event on three levels:

**Grade A.** The event is established independently of the released channels, by teardown,
visual inspection, or a physical observation recorded at the time. A channel may still
supply the timestamp. Timing an event and defining one are different things.

**Grade B.** The event *is* a threshold crossing on a released channel, and no independent
corroboration is distributed with the deposit.

**Grade C.** The descriptor does not state how the event was established.

The ordering that matters is **C below B**, not A above B. A binary "was the target derived
from a released channel?" gets this backwards twice over: it scores a rig that stopped an
accelerated test on a vibration limit and then recorded what the teardown found the same as
one that defined failure as the crossing and shipped nothing else, and it awards a pass to
any deposit that declines to document its labelling at all. Silence is not corroboration.

Grade B is not an accusation. Stopping an accelerated test on a vibration limit is standard
practice and protects the rig. The grade records what the deposit **distributes**, not how
the experiment was run.

Record the basis alongside the grade, in the deposit's own words where possible, so a
reader can disagree with your reading without re-downloading the archive.

## Auditing your own deposit

```python
import pandas as pd
from rul_audit import AuditConfig, leg1, l3_accumulate, l3_verdicts, seed_sweep

cfg = AuditConfig()

# Leg 1 needs two columns: one released target and one record length per unit.
print(leg1(targets=[...], lengths=[...], cfg=cfg))

# Leg 3 needs the signals. `units` maps a unit id to a DataFrame of channels;
# `lifetimes` maps the same ids to that unit's lifetime.
# A `label_channel` that matches no column raises rather than silently disabling the
# independence check, and the accumulator remembers it so the verdict step cannot be
# handed a different one.
acc = l3_accumulate(units, lifetimes, label_channel="acc_horiz_rms", cfg=cfg)
print(l3_verdicts(acc, seed=1, cfg=cfg))
print(l3_verdicts(acc, seed=1, delta_mode="raw", cfg=cfg))   # sensitivity

# Both Leg 3 criteria compare a bootstrap interval to a threshold, so both depend on
# the seed. Sweep it, and report any count that moves as a range rather than an integer.
# One row per channel and test (informative, covers_1, superlinear, indicator, and the
# six-category verdict), each with the fraction of seeds agreeing with the modal value
# and a Wilson interval on that fraction.
print(seed_sweep(acc, seeds=range(1, 21), cfg=cfg))
```

## Design choices worth knowing

**Accumulate and score are separate.** `l3_accumulate` is expensive and deterministic;
`l3_verdicts` is cheap and seed-dependent. Checkpoint the accumulator and a seed sweep, a
changed threshold, or a new criterion costs no access to the raw signals.

**Rows are read positionally.** Progress through a record is row index over row count, so a
frame that is not already in chronological order yields a plausible-looking but meaningless
trend. No index is consulted for ordering. A non-monotonic `DatetimeIndex` is refused, which
catches the common case and not the general one, so sort before calling.

**Gappy channels are scored and flagged, not dropped.** `frac_finite` in the verdict table is
the median fraction of each record that was finite for that channel. A channel scored on five
percent of its samples gets a verdict like any other, and that column is how you notice.

**An absent fit is not a verdict.** With fewer than five usable units, or with no spread in
lifetime, the exponent is not fitted: `verdict` is `unfitted` and `is_clock` is `None`
rather than `True`. Treating a failed fit as a clock fails closed and prints a confident
answer from no evidence. (`is_clock` is True whenever the interval covers unity, so it also
includes `insufficient evidence`; use `verdict` for that split.)

**The excursion is measured three ways.** `l3_accumulate` writes all of them, and
`delta_mode` selects which one `l3_verdicts` scores:

| mode | `|Δ|` is | note |
|---|---|---|
| `endpoint` | last smoothed value minus the first | **the default and the specified definition** |
| `smoothed` | mean of the first and last `k` smoothed values | cleaner start, but the end spans `2k-1` raw samples and `k` grows with the record, which biases β down in long units |
| `raw` | mean of the first and last `k` raw samples | equal windows at both ends |

They disagree. On the deposits in the paper the median absolute change in β between
`endpoint` and `smoothed` is 0.15. Pick one before you look at the answer, report the others
as sensitivity, and do not let the choice be made by which one gives a nicer result.

**The exponent comes with the quality of its own fit.** `beta_fit_r2` is the R² of the
log-log regression. A percentile bootstrap assumes no functional form, so a low value does
not invalidate the interval, but it does mean the excursion carries little systematic
dependence on lifetime and the point estimate should not be read as if it did.

## Thresholds

All fixed before scoring, and all in `AuditConfig`:

| Setting | Default | Role |
|---|---|---|
| `l1_determined_r2` | 0.90 | at or above, the target is determined by the record |
| `rho_min` | 0.30 | trendability cut; the interval's lower bound must clear it |
| `redundant` | 0.80 | \|ρ\| against the target-defining channel |
| `beta_null` | 1.0 | the clock hypothesis |
| `min_units_for_beta` | 5 | below this no interval is produced |
| `burn_in` | 0.10 | leading fraction of each record discarded |
| `n_boot` | 10000 | bootstrap resamples, percentile intervals, resampling units |

## What the exponent identifies, and what it does not

`analysis/` holds two scripts that bound what a clearance is worth. Both are CPU-only and
their simulation parts need no dataset at all. Run them from any folder; they write to
`threshold_confound/` and `interval_method/` in the current directory:

```bash
python analysis/threshold_identifiability.py   # about a minute
python analysis/interval_method.py             # under a minute without per-unit arrays
```

`threshold_identifiability.py` settles what the exponent measures. Write a unit's lifetime
as the point where accumulated damage reaches that unit's threshold, `L = theta / r`, and
let the channel's excursion be the damage accumulated, `Delta = theta`. The log-log slope
is then

    beta  =  var(log theta) / (var(log theta) + var(log r))  ==  omega

the share of log-lifetime variance coming from threshold spread rather than rate spread.
So `omega = 0` is a damage indicator and `omega = 1` is a channel that genuinely tracks
damage on a rig with a random critical flaw size, which this test cannot tell from a clock.
The script confirms the algebra, then measures what a real panel resolves. At 17 units, with
the spread and residual scale measured on FEMTO, a channel with `omega = 0` is cleared in only
0.668 of panels, so the test has low power at that size. A channel with `omega = 1` has an
interval covering unity in 0.912 of panels and is cleared in 0.041. Covering unity includes
the insufficient-evidence case. Failing to clear such a channel is a limit of identification,
not of sample size.

It also measures the second gap. A saturating transient `1 - exp(-t/tau)` depends on
elapsed time and on nothing about the unit, yet it is cleared in 0.547 of panels when `tau`
is a quarter of the median lifetime (0.6435 at a tenth). **A clearance rules out a linear
clock and nothing more.** A cleared channel still has to earn a physical reading from evidence outside this
test.

`interval_method.py` asks whether the verdict depends on how the interval is built. It
scores a percentile, a BCa and an ordinary OLS-`t` interval on the same bootstrap draws,
under three residual regimes, two of which deliberately violate the `t` interval's own
assumptions. Bias correction does **not** repair the small-sample under-coverage: worst
cells are 0.887 percentile, 0.883 BCa, 0.915 OLS-`t` against a nominal 0.95, all in the
heteroscedastic regime. It also rescores the panel under a Bonferroni-equivalent widening,
for a per-channel scan that produces no p-value to adjust. Clearance reads only the upper
bound, so the two-sided interval is widened to level `1 - 2(0.05)/m`, which puts `0.05/m` in
the upper tail and controls the family-wise error of the clearance scan at 0.05. A second
arm repeats this at the stricter family-wise level 0.025.

Both scripts read per-unit arrays for the parts that rescore a real panel. Without them those
sections skip cleanly and the simulation sections run standalone. The paper's arrays are in
`artifacts/accumulators/` (see "Reproducing the paper" below), so
`RUL_ACCUMULATORS=artifacts/accumulators python analysis/interval_method.py` rescores the
paper's panel. To rescore a panel of your own,
point the environment variable `RUL_ACCUMULATORS` at a folder holding one
`<deposit>.json` per deposit, each `{"acc": <the dict l3_accumulate returns, without
__meta__>, "meta": {"label_channel": <name or null>}}`. `interval_method.py` loops over the
paper's deposit names in its `DEPOSITS` list, so edit that list for your own; its four
headline checks name channels of the paper's panel and are skipped for other deposits.
`threshold_identifiability.py` reads `femto.json` only, and its section (3) is specific to
the paper's FEMTO channel `acc_horiz_kurt` and to the two calibration constants measured on
that deposit, which are fixed in the script and checked only when the arrays are supplied.

## Changes since the first release

* Leg 1 verdicts are renamed: `FAIL` is now `determined`, or `by construction` when the target
  is the record length by definition; `PASS` is `not determined`; `NOT FITTED` is
  `not fitted`. `AuditConfig.l1_fail_r2` is renamed `l1_determined_r2`, so code passing the
  old keyword raises `TypeError`.
* `l3_verdicts` has a `verdict` column with six categories (see the table above), and
  `l3_category` and `VERDICTS` are exported.
* `seed_sweep` names the interval-covers-unity test `covers_1` (it was `clock`), adds a
  `verdict` row per channel, and reports a Wilson interval on every agreement fraction.
* `analysis/interval_method.py` adds a family-wise 0.025 arm (`bonferroni025`).
* New: `analysis/downstream_benchmark.py`, the downstream remaining-life benchmark, with a
  synthetic demo, a C-MAPSS loader and the random and ranking arms; it needs scikit-learn.
* New: `extraction/` (raw deposit files to per-unit arrays, one module per deposit),
  `checks/` (the file-count and timestamp checks), `analysis/stratified_resampling.py`,
  `analysis/threshold_sensitivity.py`, `analysis/grouped_resampling.py`,
  `analysis/h3_fold_labels.py`, `VERSIONS.md`, and the derived per-unit arrays in
  `artifacts/`. See "Reproducing the paper".
* README figures corrected: a channel with `omega = 0` is cleared in 0.668 of panels at
  17 units (not every time), one with `omega = 1` covers unity in 0.912 (not 92.8%), and a
  saturating transient with `tau` a quarter of the median lifetime is cleared in 0.547
  (not 100%); the Bonferroni level is two-sided `1 - 2(0.05)/m`.

## The downstream benchmark

`analysis/downstream_benchmark.py` asks whether the audit's channel labels track what a
channel is worth to a remaining-life model. It is the protocol the paper's benchmark uses:

* inputs at evaluation time `t` are the unit's age and, per channel, four features from
  samples `1..t` only (trailing-window mean, standard deviation and slope, and the window
  mean minus the mean of the first window); the record length and lifetime are withheld;
* units are split by stratified grouped K-fold over repeated shuffles, and the Leg 3 audit is
  re-run on the training units of every fold, so no test unit decides a label;
* the reference is the mean residual life `E[L - t | L > t]` from the training lifetimes;
* arms: age alone, indicators, clock-like channels, every non-indicator, every channel;
  gradient boosting and ridge regression; skill is `1 - RMSE_arm / RMSE_ref` with the
  squared error averaged within each unit first, and a bootstrap over units;
* optional random arms (`n_draws > 0`) separate channel count from label: random subsets of
  the indicators the size of the clock-like set, and random subsets of all live channels at
  that size and at the indicator set's size. A random arm uses a different subset in each
  shuffle, so `score_single_shuffle` scores these within each shuffle; averaging their
  predictions over shuffles would turn them into ensembles;
* optional ranking arms (`rank_ks`, for example `(3, 5, 7, 9)`) test whether the scaling
  exponent orders channels. In each fold the live channels are sorted by the upper bound of
  their exponent interval on the training units (`channel_bounds`, with the same resamples
  and seeds as the default fold audit), and the model is refitted on the `k` channels with
  the highest upper bound (`HIGH_k`, nearest a clock), the `k` with the lowest (`LOW_k`), the `k` with the highest trendability
  lower bound (`TREND_k`) and random `k`-subsets (`RAND_<k>`). `score_ranking` scores them
  within each shuffle and reports `LOW_k - HIGH_k`, `LOW_k - RAND_k`, `LOW_k - TREND_k` and
  `RAND_k - HIGH_k` with one shared unit bootstrap.

```bash
python analysis/downstream_benchmark.py   # synthetic demo, about two minutes
```

The demo builds a fleet with a damage channel (same end state in every unit), a clock channel
and a noise channel, and checks that the damage channel is labelled an indicator in every fold
and beats the clock; it also runs the ranking arms at `k = 1`. The fold audit inside the
benchmark is the one behind the paper's numbers: it applies the Leg 3 rules with 2,000
resamples but draws bootstrap indices over units in their given order, where `rul_audit` sorts
them first, so a channel sitting exactly on a threshold can take a different label under the
two. `fold_labels(..., audit="library")` uses `rul_audit`.
On the public C-MAPSS training files (`train_FD001.txt` to `train_FD004.txt` in one folder),
`python analysis/downstream_benchmark.py --cmapss DIR` recomputes the fold-internal labels of
the paper's benchmark without fitting a model, and `--cmapss DIR --fit` runs the full
benchmark, random and ranking arms included, which takes a few hours on a laptop. Scikit-learn
versions can move the fitted predictions slightly; the fold labels and ranking sets do not
depend on it.
To run it on your own deposit, pass per-unit frames, lifetimes and strata to `run_benchmark`,
with `normalise` if your channels need per-regime scaling fitted on training units.

## Reproducing the paper

Everything below runs from the repository root, on a CPU. `VERSIONS.md` lists the public copy
of each deposit the paper read, with its version, file manifest and the checksums that exist.

**From the raw deposits to per-unit arrays.** `extraction/` holds one module per deposit. Each
`load(directory)` returns the frames (unit -> channels in time order), lifetimes, strata and
label channel exactly as the paper audited them, and the command line writes the accumulator
(`rul_audit.l3_accumulate`, burn-in 0.10) that every script below reads. `--units` also writes
the per-unit table of lifetimes and strata. `DIR` is the local folder of the public copy.

| Command | What it reduces |
|---|---|
| `python -m extraction.polymer DIR --out accumulators/polymer.json --units units/units_polymer.csv` | six 1 Hz channels; the 1 kHz current to a per-second RMS; the back-EMF residual `v - R i` with `R` fitted per run by least squares. Reads the Zenodo archives zipped or unpacked |
| `python -m extraction.cmapss DIR --variant raw --out accumulators/cmapss_raw.json` | the four training sets as released |
| `python -m extraction.cmapss DIR --variant norm --out accumulators/cmapss_norm.json --units units/units_cmapss.csv` | the same, regime z-scored per sub-dataset |
| `python -m extraction.femto DIR --out accumulators/femto.json --units units/units_femto.csv` | 17 run-to-failure bearings; RMS and kurtosis per axis at a snapshot stride of 5, temperature; lifetime from the unstrided count |
| `python -m extraction.ims DIR --out accumulators/ims.json` | three tests; RMS and kurtosis per bearing at a file stride of 8 |

**The release-versus-documentation checks** behind the five discrepancies the paper reports.
They read file names, row counts and timestamps only, and print each measured value next to
the documented one.

| Command | Checks |
|---|---|
| `python -m checks.polymer_release DIR` | records stop at the event (median duration minus lifetime) against 10 s of recording after it; 27,801 documented low-frequency samples against the rows present, and which run holds the shortfall; the start offset between the 1 Hz and 1 kHz files of every run against a 36 ms maximum |
| `python -m checks.femto_bearing1_4 COPY_A [COPY_B]` | Bearing1_4's `Full_Test_Set` file count against its stated residual life of 339 s, with the other ten test bearings as controls; with two copies, every bearing folder is compared between them |
| `python -m checks.ims_filecount DIR [--readme PDF]` | file count and timestamp span of each test against the readme; tests 1 and 2 are controls |

**Derived outputs.** `artifacts/` holds the paper's per-unit arrays (`accumulators/`), the
per-unit lifetimes and strata (`units/`) and the per-split Leg 1 values (`leg1_panel.json`),
described in `artifacts/README.md`. They are summary statistics, not signals, and they are
enough to rerun every script in this section that does not start from the raw files:

```python
import json, rul_audit as R
d = json.load(open("artifacts/accumulators/cmapss_norm.json"))
# the label channel is stored in "meta", outside "acc", so pass it explicitly
print(R.l3_verdicts(d["acc"], seed=1, label_channel=d["meta"]["label_channel"]))
```

At seed 1 this counts 10 indicators on C-MAPSS normalised, 0 as released, 1 on FEMTO, 2 on
the polymer deposit and 0 on IMS.

**Analyses on the per-unit arrays.**

| Command | Reproduces |
|---|---|
| `python analysis/stratified_resampling.py --acc artifacts/accumulators --units artifacts/units` | every Leg 3 verdict with units resampled within their operating group (C-MAPSS sub-dataset, FEMTO condition, polymer failure mode), against the pooled resampling, over 20 seeds; the pooled arm is checked against `l3_verdicts`; plus exponents fitted within each group. About four minutes |
| `python analysis/leg1_panel.py --cmapss DIR --femto DIR --polymer DIR --check artifacts/leg1_panel.json` | the Leg 1 panel from the raw deposit files: R^2 of the released target on the record length per split, compared with the stored values |
| `python analysis/threshold_sensitivity.py --acc artifacts/accumulators --leg1 artifacts/leg1_panel.json` | the range of Leg 1 cuts that leaves every verdict unchanged, and the Leg 3 indicator counts over a grid of trendability (0.20 to 0.40) and redundancy (0.70 to 0.90) cuts |
| `python analysis/grouped_resampling.py --acc artifacts/accumulators --benchmark artifacts/benchmark` | a two-stage group bootstrap and leave-one-group-out for every Leg 3 verdict, and for the benchmark's H1, H1b and H2 contrasts |
| `python analysis/h3_fold_labels.py --benchmark artifacts/benchmark` | the single-channel ranking test (H3) with each channel labelled on the fold's training units rather than on the full panel, with a channel-level permutation null |

`artifacts/benchmark/` holds the outputs of the paper's benchmark run (`per_unit_errors.csv`,
`oof_predictions.csv.gz`, `per_channel_oof.csv.gz`, `per_channel_skill.csv`,
`fold_audits.json`, `summary.json` and `units_<deposit>.csv`; about 58 MB, the file schemas are
in each script's docstring). `analysis/downstream_benchmark.py` returns the same predictions and
fold labels in memory rather than writing them, and does not fit the single-channel models H3
uses, so these saved files are what the H3 and grouped benchmark checks read.
Without `--benchmark`, `grouped_resampling.py` runs its Leg 3 part only, from
`--units artifacts/units`. The last three scripts check the paper's published values first
and stop if they are not reproduced; `--no-published-check` skips that for a panel of your
own.

## Citation

If you use this, please cite the accompanying paper:

M. Daga, S. P. Ramu, "Reusability of public run-to-failure datasets for reliability prognostics:
A three-leg audit of target determination, event provenance, and clock-like channels",
Results in Engineering 33 (2027) 114829. https://doi.org/10.1016/j.rineng.2026.114829

```bibtex
@article{daga2027reusability,
  title   = {Reusability of public run-to-failure datasets for reliability prognostics: A three-leg audit of target determination, event provenance, and clock-like channels},
  author  = {Daga, Miit and Ramu, Swarna Priya},
  journal = {Results in Engineering},
  volume  = {33},
  pages   = {114829},
  year    = {2027},
  doi     = {10.1016/j.rineng.2026.114829}
}
```

## Licence

The code is released under the MIT licence (`LICENSE`). The files in `artifacts/` are per-unit
summaries derived from the public deposits and keep the terms of their sources:

* polymer extrusion filter: derived from the Zenodo record doi:10.5281/zenodo.25037472 by
  Ferreira et al., licensed CC BY 4.0; `artifacts/units/units_polymer.csv` restates its
  per-run lifetimes and failure modes, with credit to the authors;
* C-MAPSS: derived from the NASA Prognostics Center of Excellence data repository;
* FEMTO / PRONOSTIA and IMS: summary statistics and file counts only, derived from the public
  challenge and test-stand data named in `VERSIONS.md`; no signal is redistributed.
