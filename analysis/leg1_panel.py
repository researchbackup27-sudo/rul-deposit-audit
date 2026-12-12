"""
Leg 1 panel from the raw deposit files: R^2 of the released target on the record length.

For each split the released target is regressed on the number of records per unit (ordinary
least squares, in sample). Splits whose units run to failure give R^2 = 1 by construction.
For the polymer deposit the identity R^2 (target against row count, no fitted line) is also
reported, since its released lifetime is meant to equal the row count.

Inputs (any subset; a missing folder skips that deposit):
  --cmapss DIR   folder with train_FD00x.txt, test_FD00x.txt and RUL_FD00x.txt
  --femto DIR    folder with Test_set/ and Full_Test_Set/ (one subfolder per bearing, acc_*.csv)
  --polymer DIR  folder with Labels.csv and the unzipped Extruder Parameters (Run<N>_extruder.csv)
  --check FILE   artifacts/leg1_panel.json; prints the difference from each stored value

Usage:
  python analysis/leg1_panel.py --cmapss data/CMAPSSData --polymer data/polymer \
      --check artifacts/leg1_panel.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

DT_FEMTO = 10.0  # seconds between FEMTO snapshots


def r2_ols(n, target):
    n = np.asarray(n, float); y = np.asarray(target, float)
    b = np.polyfit(n, y, 1)
    return float(1 - ((y - np.polyval(b, n)) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def r2_identity(n, target):
    n = np.asarray(n, float); y = np.asarray(target, float)
    return float(1 - ((y - n) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def units_per_file(path):
    counts = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if parts:
                counts[int(parts[0])] = counts.get(int(parts[0]), 0) + 1
    return [counts[k] for k in sorted(counts)]


def cmapss_rows(d):
    rows = []
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        tr = units_per_file(d / f"train_{fd}.txt")
        rows.append({"deposit": "C-MAPSS", "split": f"{fd} train", "n_units": len(tr),
                     "r2": r2_ols(tr, tr)})
        te = units_per_file(d / f"test_{fd}.txt")
        rul = [float(x) for x in (d / f"RUL_{fd}.txt").read_text().split()]
        if len(te) != len(rul):
            raise SystemExit(f"{fd}: {len(te)} test units but {len(rul)} RUL values")
        rows.append({"deposit": "C-MAPSS", "split": f"{fd} test", "n_units": len(te),
                     "r2": r2_ols(te, rul)})
    return rows


def femto_rows(d):
    def counts(sub):
        base = d / sub
        return {p.name: sum(1 for f in p.iterdir() if f.name.lower().startswith("acc") and f.suffix == ".csv")
                for p in sorted(base.iterdir()) if p.is_dir()}
    test, full = counts("Test_set"), counts("Full_Test_Set")
    names = sorted(set(test) & set(full))
    n_test = [test[b] for b in names]; n_full = [full[b] for b in names]
    true_rul = [(f - t) * DT_FEMTO for t, f in zip(n_test, n_full)]
    return [{"deposit": "FEMTO", "split": "Full_Test_Set", "n_units": len(names),
             "r2": r2_ols(n_full, [x * DT_FEMTO for x in n_full])},
            {"deposit": "FEMTO", "split": "Test_set", "n_units": len(names),
             "r2": r2_ols(n_test, true_rul)}]


def polymer_rows(d):
    lab = {int(r["run_id"]): float(r["lifetime (s)"]) for r in csv.DictReader(open(d / "Labels.csv"))}
    n = {}
    for f in d.rglob("*_extruder.csv"):
        m = re.search(r"Run(\d+)_", f.name)
        if m:
            with open(f) as fh:
                n[int(m.group(1))] = sum(1 for _ in fh) - 1   # minus the header row
    ids = sorted(lab)
    missing = [i for i in ids if i not in n]
    if missing:
        raise SystemExit(f"polymer: no extruder file for runs {missing}")
    x = [n[i] for i in ids]; y = [lab[i] for i in ids]
    return [{"deposit": "Polymer extrusion filter", "split": f"all ({len(ids)} runs)", "n_units": len(ids),
             "r2": r2_identity(x, y), "r2_ols": r2_ols(x, y),
             "exact_identity": int(sum(a == b for a, b in zip(x, y)))}]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cmapss", type=Path); ap.add_argument("--femto", type=Path)
    ap.add_argument("--polymer", type=Path); ap.add_argument("--check", type=Path)
    a = ap.parse_args(argv)
    rows = []
    if a.cmapss: rows += cmapss_rows(a.cmapss)
    if a.femto: rows += femto_rows(a.femto)
    if a.polymer: rows += polymer_rows(a.polymer)
    if not rows:
        ap.error("give at least one of --cmapss, --femto, --polymer")
    ref = {}
    if a.check:
        ref = {(r["deposit"], r["split"]): r for r in json.load(open(a.check))["leg1"]}
    for r in rows:
        extra = f"  OLS {r['r2_ols']:.12f}  exact {r['exact_identity']}/{r['n_units']}" if "r2_ols" in r else ""
        line = f"{r['deposit']:<26} {r['split']:<16} n={r['n_units']:<4} R2 {r['r2']:.10f}{extra}"
        if (r["deposit"], r["split"]) in ref:
            line += f"  | stored {ref[(r['deposit'], r['split'])]['r2']:.10f}"
        print(line)


if __name__ == "__main__":
    main()
