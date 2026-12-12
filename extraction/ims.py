"""IMS bearing deposit (Center for Intelligent Maintenance Systems), three run-to-failure tests.

`directory` is the folder of the public copy holding `1st_test`, `2nd_test` and `3rd_test`
(Kaggle dataset vinayak123tyagi/bearing-dataset). Inside each test folder the snapshot files
are named by their timestamp, `YYYY.MM.DD.hh.mm.ss`; the folder holding the most such files is
used (for the third test in that copy it is `3rd_test/4th_test/txt`).

Each unit is one test. Files are read at a stride of eight. Each file is reduced, per bearing,
to an RMS value and a kurtosis: the first test logs two accelerometers per bearing (eight
columns), the other two one (four columns), so in the first test the pair is combined, the
RMS over both columns and the kurtosis averaged over the two, so that the same channel names
b1_rms ... b4_kurt exist in all three tests. Lifetime is the full, unstrided file count times
600 s. With three units the exponent cannot be fitted (it needs five), so the Leg 3 verdicts
on IMS are `unfitted`. No label channel; the stratum is the test.

    python -m extraction.ims DIR --out accumulators/ims.json
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TS = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
TESTS = ("1st_test", "2nd_test", "3rd_test")
FILE_INTERVAL_S = 600.0


def bearing_of(j, ncol):
    return (j // 2 + 1) if ncol >= 8 else (j + 1)


def feats(arr):
    out = {}
    for b in range(1, 5):
        cols = [j for j in range(arr.shape[1]) if bearing_of(j, arr.shape[1]) == b]
        if not cols:
            continue
        v = arr[:, cols]
        out[f"b{b}_rms"] = float(np.sqrt(np.mean(v ** 2)))
        out[f"b{b}_kurt"] = float(np.mean([stats.kurtosis(v[:, k]) for k in range(v.shape[1])]))
    return out


def test_dir(root, name):
    """The folder under `root/name` (searched recursively) holding the most timestamp files."""
    base = next((c for c in Path(root).rglob(name) if c.is_dir()), None)
    if base is None:
        return None
    best, bn = None, 0
    for d in [base] + [p for p in base.rglob("*") if p.is_dir()]:
        n = sum(1 for f in d.iterdir() if f.is_file() and TS.match(f.name))
        if n > bn:
            best, bn = d, n
    return best


def snapshot_files(d):
    return sorted(f for f in d.iterdir() if f.is_file() and TS.match(f.name))


def load(directory, stride=8, progress=print):
    """Frames, lifetimes, strata and label channel (None) as the paper audited them."""
    frames, life, strata = {}, {}, {}
    for name in TESTS:
        best = test_dir(directory, name)
        if best is None:
            continue
        files = snapshot_files(best)
        rows = []
        for f in files[::stride]:
            try:
                rows.append(feats(pd.read_csv(f, sep=r"\s+", header=None).to_numpy(float)))
            except Exception:
                continue
        if len(rows) < 10:
            continue
        frames[name] = pd.DataFrame(rows)
        life[name] = float(len(files) * FILE_INTERVAL_S)
        strata[name] = name
        progress(f"  {name}: {len(files):,} files, read {len(rows)}")
    if not frames:
        raise FileNotFoundError(f"no IMS test folder with timestamp files under {directory}")
    return frames, life, strata, None


def main(argv=None):
    from . import _common as C
    p = C.parser("IMS three run-to-failure tests -> accumulator", "accumulators/ims.json")
    p.add_argument("--stride", type=int, default=8, help="file stride (paper: 8)")
    a = p.parse_args(argv)
    return C.run(a, lambda: load(a.directory, a.stride),
                 lambda fr: {"stride": a.stride,
                             "note": "3 units only; beta needs 5, so the clock test cannot be fitted"})


if __name__ == "__main__":
    raise SystemExit(main())
