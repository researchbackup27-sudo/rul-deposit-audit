"""Polymer extrusion filter deposit (Zenodo record 25037472, doi 10.5281/zenodo.25037472).

`directory` holds the public copy: `Labels.csv` and the two signal archives, either still
zipped (`Extruder Current.zip`, `Extruder Parameters.zip`) or unpacked anywhere below
`directory`. Files are matched by name: `Run<N>_extruder.csv` (1 Hz) and `Run<N>_current.csv`
(1 kHz).

Channels, as audited:
  motor_volt, motor_amp, t_feed, t_back, t_mid, t_front   the six 1 Hz channels as released
  backemf_resid    v - R i, with R the least-squares slope of v on i fitted per run
  hf_current_rms   the 1 kHz current reduced to a per-second RMS (non-overlapping blocks of
                   1,000 samples), mapped onto the 1 Hz record length by linear interpolation
Lifetime is the per-run value in Labels.csv, in seconds. The stratum is the failure mode
(clog / burst). The label channel is motor_amp, the channel the failure timestamps were read
from.

    python -m extraction.polymer DIR --out accumulators/polymer.json --units units/units_polymer.csv
"""
from __future__ import annotations

import re
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_CHANNEL = "motor_amp"
COLS = {"motor_volt": "Motor Volt(V)", "motor_amp": "Motor Amp(A)",
        "t_feed": "Feed Temp(C)", "t_back": "Back Temp(C)",
        "t_mid": "Middle Temp(C)", "t_front": "Front Temp(C)"}
LF_NAME = re.compile(r"Run(\d+)_extruder\.csv$", re.I)
HF_NAME = re.compile(r"Run(\d+)_current\.csv$", re.I)


def _open_member(zpath, member):
    return zipfile.ZipFile(zpath).open(member)


def locate(directory):
    """Find the 1 Hz files, the 1 kHz files and Labels.csv.

    Returns (lf, hf, labels_path) where lf and hf map run number -> something pd.read_csv
    accepts (a path, or a zero-argument callable opening the zip member).
    """
    d = Path(directory)
    lf, hf = {}, {}
    for p in sorted(d.rglob("*.csv")):
        if p.name.startswith("._"):
            continue
        for pat, out in ((LF_NAME, lf), (HF_NAME, hf)):
            m = pat.search(p.name)
            if m:
                out.setdefault(int(m.group(1)), p)
    if not lf or not hf:
        # read straight from the archives as distributed, without unpacking them
        for z in sorted(d.rglob("*.zip")):
            with zipfile.ZipFile(z) as Z:
                for info in Z.infolist():
                    name = Path(info.filename).name
                    if info.is_dir() or name.startswith(".") or "__MACOSX" in info.filename:
                        continue
                    for pat, out in ((LF_NAME, lf), (HF_NAME, hf)):
                        m = pat.search(name)
                        if m:
                            out.setdefault(int(m.group(1)), partial(_open_member, z, info.filename))
    labels = d / "Labels.csv"
    if not labels.is_file():
        hits = sorted(p for p in d.rglob("Labels.csv") if not p.name.startswith("._"))
        labels = hits[0] if hits else None
    if not lf or not hf or labels is None:
        raise FileNotFoundError(
            f"under {d}: {len(lf)} 1 Hz files, {len(hf)} 1 kHz files, "
            f"Labels.csv {'found' if labels else 'missing'}")
    return lf, hf, labels


def read_csv(src, **kw):
    """pd.read_csv on a path or on a zip-member opener returned by `locate`."""
    if callable(src):
        with src() as fh:
            return pd.read_csv(fh, **kw)
    return pd.read_csv(src, **kw)


def read_labels(path):
    """Labels.csv: run id, failure mode, lifetime in seconds (read positionally)."""
    labels = pd.read_csv(path)
    labels.columns = [c.strip() for c in labels.columns]
    labels = labels.rename(columns={labels.columns[0]: "run", labels.columns[1]: "mode",
                                    labels.columns[2]: "lifetime_s"})
    labels["run"] = labels["run"].astype(int)
    labels["mode"] = labels["mode"].astype(str).str.strip().str.lower()
    return labels


def hf_rms(cur, n_rows):
    """1 kHz current -> per-second RMS over blocks of 1,000 samples, mapped onto n_rows."""
    ns = len(cur) // 1000
    if ns < 10:
        return None
    rms = np.sqrt(np.nanmean(cur[:ns * 1000].reshape(ns, 1000) ** 2, axis=1))
    return np.interp(np.linspace(0, 1, n_rows), np.linspace(0, 1, len(rms)), rms)


def backemf_residual(v, i):
    """v - R i with R the least-squares slope of v on i in this run, or None if not fittable."""
    ok = np.isfinite(v) & np.isfinite(i)
    if ok.sum() > 10 and np.std(i[ok]) > 0:
        return v - np.polyfit(i[ok], v[ok], 1)[0] * i
    return None


def load(directory, hf_runs=None, progress=print):
    """Frames, lifetimes, strata and label channel as the paper audited them.

    `hf_runs` limits the 1 kHz pass to the first n runs (for a quick check); the paper used all.
    """
    lf, hf, labels_path = locate(directory)
    labels = read_labels(labels_path)
    runs = sorted(set(lf) & set(hf) & set(labels.run))
    frames = {}
    for r in runs:
        d = read_csv(lf[r])
        frames[r] = pd.DataFrame({k: pd.to_numeric(d[v], errors="coerce")
                                  for k, v in COLS.items()})
    # back-EMF residual: voltage and current are one measurement twice over through R_a
    for r, f in frames.items():
        res = backemf_residual(f.motor_volt.to_numpy(float), f.motor_amp.to_numpy(float))
        if res is not None:
            frames[r]["backemf_resid"] = res
    use = runs if hf_runs is None else runs[:hf_runs]
    progress(f"1 kHz -> per-second RMS for {len(use)}/{len(runs)} runs")
    for r in use:
        cur = pd.to_numeric(read_csv(hf[r]).iloc[:, 1], errors="coerce").to_numpy(float)
        rms = hf_rms(cur, len(frames[r]))
        if rms is not None:
            frames[r]["hf_current_rms"] = rms
    lab = labels.set_index("run")
    lifetimes = {r: float(lab.loc[r, "lifetime_s"]) for r in runs}
    strata = {r: str(lab.loc[r, "mode"]) for r in runs}
    return frames, lifetimes, strata, LABEL_CHANNEL


def main(argv=None):
    from . import _common as C
    p = C.parser("Polymer extrusion filter deposit -> accumulator", "accumulators/polymer.json")
    p.add_argument("--hf-runs", type=int, default=None,
                   help="reduce the 1 kHz files of the first N runs only (paper: all)")
    a = p.parse_args(argv)
    return C.run(a, lambda: load(a.directory, a.hf_runs),
                 lambda fr: {"hf_runs": sum("hf_current_rms" in f for f in fr.values())})


if __name__ == "__main__":
    raise SystemExit(main())
