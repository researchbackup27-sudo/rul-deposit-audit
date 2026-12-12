"""C-MAPSS (NASA turbofan degradation simulation), the four training sets.

`directory` holds `train_FD001.txt` ... `train_FD004.txt` from the public NASA release. Only the
training sets are audited at Leg 3: their units run to failure, so the lifetime is the number
of cycles. Units are keyed "FD001_1", ... in FD001 to FD004 file order, units in numeric order,
which is the order the per-unit arrays were accumulated in; the stratum is the sub-dataset.

Two variants:
  raw    the 21 sensors and 3 operating settings as released
  norm   per-sub-dataset regime z-scoring: the operating settings are rounded to define the
         regime, each sensor is centred and scaled by its regime mean and standard deviation
         pooled over that sub-dataset's units, and a sensor with no spread in a regime is
         dropped. The settings themselves are not kept.
C-MAPSS releases no channel the failure was timed from, so the label channel is None.

    python -m extraction.cmapss DIR --variant raw  --out accumulators/cmapss_raw.json
    python -m extraction.cmapss DIR --variant norm --out accumulators/cmapss_norm.json \\
        --units units/units_cmapss.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CM_COLS = ["unit", "cycle"] + [f"op{i}" for i in (1, 2, 3)] + [f"s{i}" for i in range(1, 22)]
SENSORS = [f"s{i}" for i in range(1, 22)]
OPS = ["op1", "op2", "op3"]
FDS = ("FD001", "FD002", "FD003", "FD004")
NOTES = {"raw": "C-MAPSS releases no target-defining channel; independence undefined",
         "norm": "per-FD regime z-scoring"}


def load_raw(directory):
    frames, life, fd_of = {}, {}, {}
    for fd in FDS:
        tr = pd.read_csv(Path(directory) / f"train_{fd}.txt", sep=r"\s+", header=None).iloc[:, :26]
        tr.columns = CM_COLS
        for u, g in tr.groupby("unit"):
            k = f"{fd}_{u}"
            # the public files are already in cycle order; the stable sort only guards that
            g = g.sort_values("cycle", kind="stable")
            frames[k] = g[SENSORS + OPS].reset_index(drop=True)
            life[k] = float(len(g)); fd_of[k] = fd
    return frames, life, fd_of


def regime(f):
    return f[OPS].round(0).astype(int).astype(str).agg("_".join, axis=1)


def normalise(frames, fd_of):
    """Regime z-scoring per sub-dataset, statistics pooled over that sub-dataset's units."""
    norm = {}
    for fd in FDS:
        ks = [k for k, v in fd_of.items() if v == fd]
        pooled = pd.concat([frames[k] for k in ks], ignore_index=True)
        pooled["_r"] = regime(pooled)
        st = pooled.groupby("_r")[SENSORS].agg(["mean", "std"])
        for k in ks:
            f = frames[k]; rk = regime(f)
            mu = st.xs("mean", axis=1, level=1).reindex(rk).to_numpy(float)
            sd = st.xs("std", axis=1, level=1).reindex(rk).to_numpy(float)
            sd = np.where((sd > 0) & np.isfinite(sd), sd, np.nan)
            norm[k] = pd.DataFrame((f[SENSORS].to_numpy(float) - mu) / sd,
                                   columns=SENSORS).dropna(axis=1, how="all")
    return norm


def load(directory, variant="raw"):
    """Frames, lifetimes, strata and label channel (None) for one variant."""
    if variant not in ("raw", "norm"):
        raise ValueError("variant must be 'raw' or 'norm'")
    frames, life, fd_of = load_raw(directory)
    if variant == "norm":
        frames = normalise(frames, fd_of)
    return frames, life, dict(fd_of), None


def main(argv=None):
    from . import _common as C
    p = C.parser("C-MAPSS training sets -> accumulator", "accumulators/cmapss_raw.json")
    p.add_argument("--variant", choices=("raw", "norm"), default="raw",
                   help="channels as released (raw) or regime-normalised (norm)")
    a = p.parse_args(argv)
    return C.run(a, lambda: load(a.directory, a.variant),
                 lambda fr: {"variant": a.variant, "note": NOTES[a.variant]})


if __name__ == "__main__":
    raise SystemExit(main())
