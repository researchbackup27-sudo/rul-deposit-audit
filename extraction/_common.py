"""Shared helpers for the extraction modules: accumulate, write, and the command line."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rul_audit as R  # noqa: E402


def accumulate(frames, lifetimes, label_channel, burn_in=0.10):
    """rul_audit.l3_accumulate with the paper's settings (burn-in 0.10).

    Returns (acc, meta): `acc` without the reserved `__meta__` entry, which is what the
    accumulator files store under "acc", and the library's own meta record.
    """
    cfg = R.AuditConfig(burn_in=burn_in)
    acc = R.l3_accumulate(frames, lifetimes, label_channel=label_channel, cfg=cfg)
    meta = acc.pop(R.META_KEY)
    return acc, meta


def write_accumulator(path, acc, meta):
    """Write {"meta": ..., "acc": ...}, the layout of artifacts/accumulators/*.json.

    `meta` must carry "label_channel": the files keep it outside "acc", so a reader passes
    label_channel=meta["label_channel"] to rul_audit.l3_verdicts.
    """
    if "label_channel" not in meta:
        raise ValueError("meta must record label_channel")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"meta": meta, "acc": acc}, f)
    print(f"accumulator -> {path}  ({len(acc)} channels, {meta.get('n_units')} units)")


def write_units(path, lifetimes, strata):
    """Per-unit table: unit, lifetime, stratum, in accumulation order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"unit": [str(u) for u in lifetimes],
                  "lifetime": [float(v) for v in lifetimes.values()],
                  "stratum": [strata[u] for u in lifetimes]}).to_csv(path, index=False)
    print(f"units -> {path}")


def parser(description, default_out):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("directory", help="local folder holding the public copy of the deposit")
    p.add_argument("--out", default=default_out,
                   help=f"accumulator JSON to write (default: {default_out})")
    p.add_argument("--units", default=None,
                   help="optional CSV to write with one row per unit: unit, lifetime, stratum")
    p.add_argument("--burn-in", type=float, default=0.10,
                   help="leading fraction of each record discarded (paper: 0.10)")
    return p


def run(args, load, meta_extra=None):
    """Load a deposit, accumulate it and write the accumulator (and the unit table).

    `load()` returns (frames, lifetimes, strata, label_channel); `meta_extra(frames)` returns
    deposit-specific entries for the meta record.
    """
    t0 = time.time()
    frames, lifetimes, strata, label = load()
    acc, lib_meta = accumulate(frames, lifetimes, label, burn_in=args.burn_in)
    extra = meta_extra(frames) if meta_extra else {}
    meta = {"n_units": len(frames), "label_channel": label, **extra,
            "burn_in": args.burn_in, "n_units_scored": lib_meta["n_units_scored"],
            "skipped_units": [str(u) for u in lib_meta["skipped_units"]],
            "secs": round(time.time() - t0, 1)}
    write_accumulator(args.out, acc, meta)
    if args.units:
        write_units(args.units, {u: lifetimes[u] for u in frames}, strata)
    return 0
