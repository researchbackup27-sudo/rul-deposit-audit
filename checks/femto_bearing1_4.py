"""FEMTO Bearing1_4: snapshot count of the released run-to-failure record versus the stated
residual life.

The challenge documentation gives each truncated test bearing's actual remaining life
("Actual RULs to be estimated"); for Bearing1_4 it is 339 s. One snapshot is recorded every
10 s, so the run-to-failure record in `Full_Test_Set` should hold the `Test_set` snapshots plus
339 / 10 more. The check counts `acc_*.csv` files per bearing folder in `Test_set` and
`Full_Test_Set` and reports, for all eleven test bearings, the residual life the release
implies, (N_full - N_test) * 10 s, against the documented value; the other ten serve as
controls.

Pass one or more local copies. With two, every bearing folder of every split is also compared
between them (the paper used Kaggle datasets egorefimow/smallone and
alanhabrony/ieee-phm-2012-data-challenge).

    python -m checks.femto_bearing1_4 COPY_A [COPY_B]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Documented actual RULs (s) of the eleven truncated test bearings.
OFFICIAL_RUL_S = {"Bearing1_3": 5730, "Bearing1_4": 339, "Bearing1_5": 1610,
                  "Bearing1_6": 1460, "Bearing1_7": 7570, "Bearing2_3": 7530,
                  "Bearing2_4": 1390, "Bearing2_5": 3090, "Bearing2_6": 1290,
                  "Bearing2_7": 580, "Bearing3_3": 820}
SNAPSHOT_S = 10.0
SPLITS = ("Learning_set", "Test_set", "Full_Test_Set")


def count_acc(d):
    return sum(1 for f in d.iterdir()
               if f.name.lower().startswith("acc") and f.suffix.lower() == ".csv")


def copy_counts(root, tag):
    """acc file count per bearing folder per split; splits the copy lacks are skipped."""
    rows = []
    for split in SPLITS:
        sd = next((c for c in Path(root).rglob(split) if c.is_dir()), None)
        if sd is None:
            print(f"  {tag}: no {split}/ in this copy")
            continue
        for b in sorted(p for p in sd.iterdir() if p.is_dir()):
            rows.append({"copy": tag, "split": split, "bearing": b.name, "n_acc": count_acc(b)})
    return pd.DataFrame(rows)


def residual_life_table(c):
    t = c[c.split == "Test_set"].set_index("bearing").n_acc.rename("n_test")
    f = c[c.split == "Full_Test_Set"].set_index("bearing").n_acc.rename("n_full")
    v = pd.concat([t, f], axis=1).dropna().astype(int)
    v["release_rul_s"] = (v.n_full - v.n_test) * SNAPSHOT_S
    v["documented_rul_s"] = [OFFICIAL_RUL_S.get(b) for b in v.index]
    v["match"] = v.release_rul_s == v.documented_rul_s
    return v


def main(argv=None):
    p = argparse.ArgumentParser(description="FEMTO Bearing1_4: file count versus stated RUL")
    p.add_argument("copies", nargs="+", help="one or two local copies of the FEMTO deposit")
    a = p.parse_args(argv)
    counts = []
    for i, root in enumerate(a.copies):
        tag = f"copy{i + 1}"
        c = copy_counts(root, tag)
        if not len(c):
            print(f"  {tag} ({root}): no FEMTO split folders found")
            continue
        counts.append(c)
        print(f"\n{tag}: {root}")
        v = residual_life_table(c)
        print(v.to_string())
        print(f"  {int(v.match.sum())}/{len(v)} bearings reproduce the documented residual life")
        if "Bearing1_4" in v.index:
            r = v.loc["Bearing1_4"]
            implied = r.n_test + OFFICIAL_RUL_S["Bearing1_4"] / SNAPSHOT_S
            excess = r.n_full - implied
            print(f"\n  Bearing1_4 documented: residual life {OFFICIAL_RUL_S['Bearing1_4']} s, "
                  f"implying {r.n_test} + {OFFICIAL_RUL_S['Bearing1_4'] / SNAPSHOT_S:.1f} = "
                  f"{implied:,.1f} files")
            print(f"  Bearing1_4 measured:   {r.n_full:,} files in Full_Test_Set, an excess of "
                  f"{excess:.1f} files = {excess * SNAPSHOT_S:,.0f} s, "
                  f"{excess * SNAPSHOT_S / OFFICIAL_RUL_S['Bearing1_4'] * 100:.1f}% of the "
                  f"stated value")
    if len(counts) >= 2:
        allc = pd.concat(counts, ignore_index=True)
        piv = allc.pivot_table(index=["split", "bearing"], columns="copy", values="n_acc",
                               aggfunc="first")
        agree = piv.nunique(axis=1).eq(1) & piv.notna().all(axis=1)
        print(f"\nacross copies: {int(agree.sum())}/{len(piv)} bearing folders hold the same "
              f"number of acc files")
        if not agree.all():
            print(piv[~agree].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
