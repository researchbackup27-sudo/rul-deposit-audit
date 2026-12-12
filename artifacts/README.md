# Derived outputs

Per-unit summary statistics derived from the four public deposits, sufficient to rescore every
Leg 3 verdict, interval and count in the paper without the raw files. No signal is stored here.
The folder is self-contained and can be removed without affecting the library or the scripts
that run without data.

## `accumulators/<deposit>.json`

One file per audited panel: `polymer`, `cmapss_raw` (C-MAPSS as released), `cmapss_norm`
(C-MAPSS regime-normalised), `femto`, `ims`. These are the files behind the paper, produced
by the reduction and accumulation that `extraction/` ships; running `extraction/` on the copies
listed in `VERSIONS.md` writes files of the same layout, with a few more `meta` entries.

```
{
  "meta": {"n_units": int, "label_channel": str or null, ...deposit notes (stride, hf_runs)},
  "acc":  {"<channel>": {
              "rho":   [...],   # |Spearman| of the channel against progress through the record
              "delta": [...],   # excursion: last minus first value of the smoothed series
              "life":  [...],   # the unit's lifetime, native unit (s, or cycles for C-MAPSS)
              "mono":  [...],   # monotonicity of the smoothed series
              "start": [...],   # mean of the first k smoothed values
              "end":   [...],   # mean of the last k smoothed values
              "red":   [...]    # |Spearman| against the label channel (empty if none)
           }, ...}
}
```

Each list holds one entry per unit in which the channel was present and not constant, in the
order the units were read (see `extraction/`), after discarding the first 10% of each record.
The smoothing window is `k = max(3, n // 20)` samples. The files also hold the alternative
excursions `delta_smoothed` and `delta_raw`; they lack the `frac_finite` field that
`rul_audit.l3_accumulate` also writes. The verdicts use only the fields above.

The label channel sits in `meta`, outside `acc`, so pass it explicitly:

```python
import json, rul_audit as R
d = json.load(open("artifacts/accumulators/polymer.json"))
R.l3_verdicts(d["acc"], seed=1, label_channel=d["meta"]["label_channel"])
```

With seed 1 and the default configuration this gives 10 indicators on `cmapss_norm`, 0 on
`cmapss_raw`, 1 on `femto`, 2 on `polymer` and 0 on `ims`.

## `units/units_<deposit>.csv`

One row per unit, in accumulation order: `unit`, `lifetime`, `stratum` (C-MAPSS sub-dataset,
FEMTO operating condition, polymer failure mode). `units_cmapss.csv` serves both C-MAPSS
panels. Read by `analysis/stratified_resampling.py` and `analysis/grouped_resampling.py` to
attach each unit's group.

## `leg1_panel.json`

Leg 1 per split: `leg1` (deposit, split, number of units, in-sample R² of the released target
on the record length, Spearman, exact-identity rate, note), `l1_ci` (percentile bootstrap
intervals on R² for the splits not determined by construction) and `polymer_leg1` (OLS fit of
the polymer lifetime on the row count). Read by `analysis/threshold_sensitivity.py`.
