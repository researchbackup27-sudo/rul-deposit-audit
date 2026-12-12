"""Polymer extrusion filter: three release-versus-descriptor checks.

`directory` holds the public copy (see extraction/polymer.py: Labels.csv plus the two signal
archives, zipped or unpacked). Both channels carry an ISO wall-clock `Timestamp` column.

  1. The descriptor says recording continued for 10 s after the failure event. If it did,
     the 1 Hz record duration (last minus first timestamp) would exceed the labelled
     lifetime by about 10 s. Reported: median and interquartile range of duration - lifetime.
  2. The descriptor gives 27,801 low-frequency (1 Hz) samples. Reported: the row total over
     the 60 files, the shortfall, and the per-run difference between row count and labelled
     lifetime, which locates the shortfall.
  3. The descriptor gives 36 ms as the worst-case timestamp mismatch between the 1 Hz and the
     1 kHz files of a run. Reported: the start offset of every run (first 1 kHz timestamp
     minus first 1 Hz timestamp) and every run offset by more than 1 s.

    python -m checks.polymer_release DIR [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from extraction.polymer import locate, read_csv, read_labels

DOCUMENTED = {"post_event_recording_s": 10.0, "lf_samples": 27_801, "max_channel_offset_ms": 36.0}


def parse_time(series):
    """Absolute seconds. The Timestamp column is ISO text, so pd.to_numeric alone would
    return all-NaN and every duration would silently vanish.

    Seconds are taken as a timedelta from the epoch rather than from the integer view of the
    datetime, whose unit (ns or us) depends on the pandas version."""
    for fmt in ("ISO8601", None):
        try:
            dt = pd.to_datetime(series, errors="coerce", format=fmt)
        except (ValueError, TypeError):
            continue
        if dt.notna().mean() > 0.9:
            if getattr(dt.dt, "tz", None) is not None:
                dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
            return ((dt - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(float)
    v = pd.to_numeric(series, errors="coerce")
    if v.notna().mean() > 0.9:
        return v.to_numpy(dtype=float)
    return np.full(len(series), np.nan)


def time_column(columns):
    hit = [c for c in columns if re.search(r"^timestamp", str(c), flags=re.I)]
    return hit[0] if hit else columns[0]


def per_run_table(directory):
    """One row per paired, labelled run: rows, start, duration, label, 1 kHz start."""
    lf, hf, labels_path = locate(directory)
    labels = read_labels(labels_path).set_index("run")
    rows = []
    for r in sorted(set(lf) & set(hf)):
        d = read_csv(lf[r])
        t = parse_time(d[time_column(list(d.columns))])
        fin = np.isfinite(t)
        h = read_csv(hf[r], nrows=1)
        t0_hf = parse_time(h[time_column(list(h.columns))])[0]
        rows.append({
            "run": r, "n_rows": len(d),
            "t_start": float(np.nanmin(t)) if fin.any() else np.nan,
            "duration_s": float(t[fin].max() - t[fin].min()) if fin.sum() > 1 else float(len(d)),
            "t_start_hf": float(t0_hf),
            "lifetime_s": float(labels.loc[r, "lifetime_s"]) if r in labels.index else np.nan,
            "mode": labels.loc[r, "mode"] if r in labels.index else None})
    t = pd.DataFrame(rows)
    t["dur_minus_life_s"] = t.duration_s - t.lifetime_s
    t["rows_minus_life"] = t.n_rows - t.lifetime_s
    t["offset_ms"] = (t.t_start_hf - t.t_start) * 1000.0
    t["offset_days"] = t.offset_ms / 86_400_000
    return t


def check(t):
    out = {}
    print("1. Recording after the failure event")
    x = t.dur_minus_life_s.dropna()
    med, iqr = float(x.median()), float(x.quantile(0.75) - x.quantile(0.25))
    print(f"   documented: recording continued {DOCUMENTED['post_event_recording_s']:.0f} s after "
          f"the event, so duration - lifetime would be about "
          f"+{DOCUMENTED['post_event_recording_s']:.0f} s")
    print(f"   measured:   duration - lifetime median {med:+.2f} s, interquartile range "
          f"{iqr:.2f} s, range [{x.min():+.0f}, {x.max():+.0f}] s over {len(x)} runs")
    out["post_event"] = {"documented_s": DOCUMENTED["post_event_recording_s"], "median_s": med,
                         "iqr_s": iqr, "min_s": float(x.min()), "max_s": float(x.max()),
                         "n_runs": int(len(x))}

    print("\n2. Low-frequency sample count")
    total = int(t.n_rows.sum()); short = DOCUMENTED["lf_samples"] - total
    print(f"   documented: {DOCUMENTED['lf_samples']:,} samples")
    print(f"   measured:   {total:,} rows in {len(t)} files, shortfall {short:,}")
    dev = t[t.rows_minus_life != 0][["run", "n_rows", "lifetime_s", "rows_minus_life"]]
    big = dev[dev.rows_minus_life.abs() > 1]
    print(f"   label lifetimes sum to {t.lifetime_s.sum():,.0f}; rows equal the labelled "
          f"lifetime in {int((t.rows_minus_life == 0).sum())}/{len(t)} runs")
    print("   runs where rows and lifetime differ:")
    print("   " + dev.to_string(index=False).replace("\n", "\n   "))
    rest = float(dev[dev.rows_minus_life.abs() <= 1].rows_minus_life.sum())
    for _, r in big.iterrows():
        print(f"   run {int(r.run)} is short by {-r.rows_minus_life:.0f} rows; the other "
              f"differences are one row each and net to {rest:+.0f}")
    out["lf_samples"] = {"documented": DOCUMENTED["lf_samples"], "measured": total,
                         "shortfall": short,
                         "runs_off_by_more_than_one": big.astype(float).to_dict("records"),
                         "net_of_one_row_differences": rest}

    print("\n3. Timestamp mismatch between the 1 Hz and the 1 kHz files")
    bad = t[t.offset_ms.abs() > 1000][["run", "offset_ms", "offset_days"]]
    exact = int((t.offset_ms == 0).sum())
    print(f"   documented: worst-case mismatch {DOCUMENTED['max_channel_offset_ms']:.0f} ms")
    print(f"   measured:   {exact}/{len(t)} runs start at the same instant; "
          f"{len(bad)} offset by more than 1 s:")
    print("   " + bad.to_string(index=False).replace("\n", "\n   "))
    out["offset"] = {"documented_ms": DOCUMENTED["max_channel_offset_ms"],
                     "n_exact": exact, "n_runs": int(len(t)),
                     "over_1s": bad.astype(float).to_dict("records")}
    both = sorted(set(big.run) & set(bad.run))
    if both:
        print(f"\n   run(s) {both} carry both the row shortfall and a multi-day offset")
    out["runs_in_both"] = [int(r) for r in both]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Polymer deposit: release versus descriptor")
    p.add_argument("directory", help="local folder holding the public copy of the deposit")
    p.add_argument("--json", default=None, help="optional JSON file for the results")
    p.add_argument("--table", default=None, help="optional CSV file for the per-run table")
    a = p.parse_args(argv)
    t = per_run_table(a.directory)
    if a.table:
        t.to_csv(a.table, index=False)
    out = check(t)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
