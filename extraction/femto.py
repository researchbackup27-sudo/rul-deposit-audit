"""FEMTO / PRONOSTIA bearing deposit (IEEE PHM 2012 challenge data).

`directory` is the folder holding `Learning_set/` and `Full_Test_Set/` (in the copy the paper
read, Kaggle dataset egorefimow/smallone, that folder is `Pronostia dataset/`; the second copy,
alanhabrony/ieee-phm-2012-data-challenge, has the same layout). The 17 run-to-failure bearings
are the six of `Learning_set` and the eleven of `Full_Test_Set`; `Test_set` holds the same
eleven truncated and is not audited at Leg 3.

Each bearing folder holds one `acc_*.csv` snapshot per 10 s (columns hour, minute, second,
microsecond, horizontal and vertical acceleration) and, for most bearings, `temp_*.csv` files
whose fifth column is the RTD temperature. Snapshots are read at a stride of five; each is
reduced to an RMS value and an excess kurtosis per axis:
  acc_horiz_rms, acc_vert_rms, acc_horiz_kurt, acc_vert_kurt
  temp_rtd   mean of each temperature file, read at a stride of max(1, stride // 6) and mapped
             onto the strided snapshot sequence by linear interpolation (bearings with fewer
             than ten temperature files have no temp_rtd)
Lifetime is the full, unstrided snapshot count times 10 s. The stratum is the operating
condition (Bearing1 / Bearing2 / Bearing3). The label channel is acc_horiz_rms.

    python -m extraction.femto DIR --out accumulators/femto.json --units units/units_femto.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

LABEL_CHANNEL = "acc_horiz_rms"
SPLITS = ("Learning_set", "Full_Test_Set")
SNAPSHOT_S = 10.0


def read_acc_file(p):
    try:
        df = pd.read_csv(p, header=None)
        if df.shape[1] < 5:
            df = pd.read_csv(p, header=None, sep=";")
    except Exception:
        df = pd.read_csv(p, header=None, sep=";")
    df = df.iloc[:, :6]
    df.columns = ["h", "m", "s", "us", "acc_horiz", "acc_vert"][:df.shape[1]]
    return df


def acc_files(p):
    return sorted(f for f in Path(p).iterdir()
                  if f.name.lower().startswith("acc") and f.suffix == ".csv")


def temp_files(p):
    return sorted(f for f in Path(p).iterdir()
                  if f.name.lower().startswith("temp") and f.suffix == ".csv")


def bearing_frame(p, stride=5):
    """Strided per-snapshot features for one bearing folder, or None if under ten snapshots."""
    all_acc = acc_files(p)
    rows = []
    for f in all_acc[::stride]:
        try:
            d = read_acc_file(f)
            rows.append({
                "acc_horiz_rms": float(np.sqrt(np.mean(d.acc_horiz.to_numpy(float) ** 2))),
                "acc_vert_rms": float(np.sqrt(np.mean(d.acc_vert.to_numpy(float) ** 2))),
                "acc_horiz_kurt": float(stats.kurtosis(d.acc_horiz.to_numpy(float))),
                "acc_vert_kurt": float(stats.kurtosis(d.acc_vert.to_numpy(float)))})
        except Exception:
            continue
    if len(rows) < 10:
        return None, len(all_acc)
    fr = pd.DataFrame(rows)
    tf = temp_files(p)
    if len(tf) >= 10:
        tv = []
        for f in tf[::max(1, stride // 6)]:
            try:
                d = pd.read_csv(f, header=None)
                if d.shape[1] < 5:
                    d = pd.read_csv(f, header=None, sep=";")
                tv.append(float(np.nanmean(d.iloc[:, 4].to_numpy(float))))
            except Exception:
                continue
        if len(tv) >= 10:
            fr["temp_rtd"] = np.interp(np.linspace(0, 1, len(fr)),
                                       np.linspace(0, 1, len(tv)), tv)
    return fr, len(all_acc)


def load(directory, stride=5, progress=print):
    """Frames, lifetimes, strata and label channel as the paper audited them."""
    root = Path(directory)
    src = {}
    for sub in SPLITS:
        d = root / sub
        if d.exists():
            src.update({p.name: p for p in sorted(d.iterdir()) if p.is_dir()})
    if not src:
        raise FileNotFoundError(f"no {' or '.join(SPLITS)} folder under {root}")
    frames, life, strata = {}, {}, {}
    for name, p in src.items():
        fr, n_acc = bearing_frame(p, stride)
        if fr is None:
            continue
        frames[name] = fr
        life[name] = float(n_acc * SNAPSHOT_S)      # true lifetime, unstrided
        strata[name] = name.split("_")[0]
        progress(f"  {name}: {n_acc} snapshots, {len(fr)} read")
    return frames, life, strata, LABEL_CHANNEL


def main(argv=None):
    from . import _common as C
    p = C.parser("FEMTO / PRONOSTIA run-to-failure bearings -> accumulator",
                 "accumulators/femto.json")
    p.add_argument("--stride", type=int, default=5, help="snapshot stride (paper: 5)")
    a = p.parse_args(argv)
    return C.run(a, lambda: load(a.directory, a.stride), lambda fr: {"stride": a.stride})


if __name__ == "__main__":
    raise SystemExit(main())
