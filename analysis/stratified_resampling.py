"""
Stratified resampling of the Leg 3 intervals: units resampled within their operating group.

The published intervals resample units from the pooled panel. Units that share a test
environment are not exchangeable with units from another, so this script recomputes the
trendability lower bound and the exponent interval with the bootstrap drawn within each
stratum (each stratum keeps its own size in every draw), and re-derives every verdict:

  C-MAPSS  sub-dataset FD001 ... FD004 (fixes the operating-condition set and fault modes)
  FEMTO    operating condition Bearing1 / Bearing2 / Bearing3 (one load and speed each)
  polymer  failure mode clog / burst
IMS has three units and no fitted exponent, so it is not resampled.

For every channel and seed (1..20 by default, 10,000 resamples) the pooled and the stratified
verdict are reported side by side; the pooled one is checked against rul_audit.l3_verdicts,
which it must reproduce. A second table fits the exponent inside each stratum separately.

Inputs: an accumulator folder (one `<deposit>.json` per deposit, as in artifacts/accumulators)
and a folder holding `units_cmapss.csv`, `units_femto.csv` and `units_polymer.csv` (unit,
lifetime, stratum, in accumulation order; artifacts/units, or written by the extraction
modules with --units). A channel's arrays skip units where it was absent or constant, so each
entry's stratum is recovered from its lifetime: by lookup where lifetimes are unique within
the deposit, otherwise by an order-preserving match.

    python analysis/stratified_resampling.py --acc artifacts/accumulators \\
        --units artifacts/units --out stratified_resampling

About four minutes on a laptop with 20 seeds; `--seeds 1` runs one seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rul_audit as ra  # noqa: E402

CFG = ra.AuditConfig()
N_BOOT = 10_000
DEPS = ["polymer", "femto", "cmapss_norm", "cmapss_raw"]
UNITS_FILE = {"polymer": "units_polymer.csv", "femto": "units_femto.csv",
              "cmapss_norm": "units_cmapss.csv", "cmapss_raw": "units_cmapss.csv"}


def load(acc_dir, name):
    a = json.load(open(Path(acc_dir) / f"{name}.json")); acc = a["acc"]
    acc[ra.META_KEY] = {"label_channel": a["meta"].get("label_channel")}
    return acc, a["meta"]



def contiguous_match(life, L):
    """Map each entry of `life` to an index of `L` so that the matched values are equal, the
    order is kept, and the matched indices form as few contiguous runs as possible. A channel
    that is missing from whole groups is then matched to the groups it is present in, where a
    greedy earliest match can borrow equal lifetimes from the end of an absent group.
    Returns the list of indices, or None when `life` is not a subsequence of `L`."""
    import numpy as np
    n, m = len(life), len(L)
    INF = 10 ** 9
    L = np.asarray(L, float)
    prev = np.full(m, INF)
    back = []
    for i, v in enumerate(life):
        cur = np.full(m, INF)
        arg = np.full(m, -1)
        best, best_k = INF, -1             # min over prev[k] for k < j - 1
        for j in range(m):
            if j >= 2 and prev[j - 2] < best:
                best, best_k = prev[j - 2], j - 2
            if L[j] != v:
                continue
            if i == 0:
                cur[j] = 0
                continue
            c1 = prev[j - 1] if j >= 1 else INF
            c2 = best + 1
            if c1 <= c2 and c1 < INF:
                cur[j], arg[j] = c1, j - 1
            elif c2 < INF:
                cur[j], arg[j] = c2, best_k
        back.append(arg)
        prev = cur
    if n == 0:
        return []
    j = int(np.argmin(prev))
    if prev[j] >= INF:
        return None
    idx = [j]
    for i in range(n - 1, 0, -1):
        j = int(back[i][j]); idx.append(j)
    return idx[::-1]


def strata_for(acc, units):
    """Per channel, one stratum label per accumulated unit, in accumulator order."""
    L = units.lifetime.to_numpy(float); G = units.stratum.astype(str).to_numpy()
    unique = len(set(L)) == len(L)
    lookup = dict(zip(L, G))
    out = {}
    for c, a in acc.items():
        if c == ra.META_KEY:
            continue
        if unique:
            out[c] = [lookup[float(v)] for v in a["life"]]
            continue
        idx = contiguous_match(list(a["life"]), L)   # order-preserving, contiguous where possible
        if idx is None:
            raise SystemExit(f"{c}: lifetimes do not align with the units table")
        out[c] = [G[k] for k in idx]
    return out


# bootstrap of the exponent, pooled (as in rul_audit) and stratified
def beta_ci(d, L, strata, seed, key, stratified, level=0.95):
    d = np.abs(np.asarray(d, float)); L = np.asarray(L, float); s = np.asarray(strata)
    ok = np.isfinite(d) & np.isfinite(L) & (d > 0) & (L > 0)
    d, L, s = d[ok], L[ok], s[ok]
    if len(d) < CFG.min_units_for_beta or np.ptp(np.log(L)) == 0:
        return dict(n=int(len(d)), beta=np.nan, lo=np.nan, hi=np.nan, fitted=False)
    x, y = np.log(L), np.log(d)
    order = np.lexsort((y, x)); x, y, s = x[order], y[order], s[order]
    beta = np.polyfit(x, y, 1)[0]
    rng = np.random.default_rng(ra._seed_for(seed, key))
    if stratified:
        groups = [np.where(s == g)[0] for g in np.unique(s)]
        idx = np.concatenate([g[rng.integers(0, len(g), size=(N_BOOT, len(g)))]
                              for g in groups], axis=1)
    else:
        idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    X, Y = x[idx], y[idx]
    xd = X - X.mean(1, keepdims=True); yd = Y - Y.mean(1, keepdims=True)
    den = (xd * xd).sum(1); good = den > 0
    sl = (xd * yd).sum(1)[good] / den[good]
    a = (1 - level) / 2
    return dict(n=int(len(d)), beta=float(beta), lo=float(np.percentile(sl, 100 * a)),
                hi=float(np.percentile(sl, 100 * (1 - a))), fitted=True)


def trend_lo(rho, strata, seed, key, stratified):
    r = np.asarray(rho, float); s = np.asarray(strata)
    ok = np.isfinite(r); r, s = np.sort(r[ok]), s[ok][np.argsort(np.asarray(rho, float)[ok])]
    if len(r) < 3:
        return np.nan
    rng = np.random.default_rng(ra._seed_for(seed, key))
    if stratified:
        groups = [np.where(s == g)[0] for g in np.unique(s)]
        idx = np.concatenate([g[rng.integers(0, len(g), size=(N_BOOT, len(g)))] for g in groups], 1)
    else:
        idx = rng.integers(0, len(r), size=(N_BOOT, len(r)))
    return float(np.percentile(np.median(r[idx], axis=1), 2.5))


def classify(fitted, lo, hi, informative, independent, is_label):
    """Six-way: indicator / below_one_not_indicator / clock_like / insufficient / superlinear /
    unfitted (the categories of rul_audit.l3_category under shorter names)."""
    if not fitted:
        return "unfitted"
    if lo > CFG.beta_null:
        return "superlinear"
    if lo <= CFG.beta_null <= hi:
        return "insufficient" if lo <= 0 else "clock_like"
    if informative and independent and not is_label:
        return "indicator"
    return "below_one_not_indicator"


def modal(df):
    return df.groupby(["deposit", "channel", "resampling"])["verdict"].agg(
        lambda s: s.value_counts().index[0]).reset_index()


LIB_NAME = {"indicator": "indicator", "cleared, not indicator": "below_one_not_indicator",
            "clock-like": "clock_like", "insufficient evidence": "insufficient",
            "superlinear": "superlinear", "unfitted": "unfitted"}


def main(argv=None):
    p = argparse.ArgumentParser(description="Leg 3 verdicts under within-stratum resampling")
    p.add_argument("--acc", required=True, help="folder of <deposit>.json accumulators")
    p.add_argument("--units", required=True, help="folder of units_<deposit>.csv tables")
    p.add_argument("--out", default="stratified_resampling", help="output folder")
    p.add_argument("--seeds", type=int, default=20, help="seeds 1..N (paper: 20)")
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(1, a.seeds + 1))
    S = {"config": {"seeds": seeds, "n_boot": N_BOOT, "numpy": np.__version__}}
    units = {d: pd.read_csv(Path(a.units) / UNITS_FILE[d], dtype={"unit": str}) for d in DEPS}

    # verdicts under pooled and stratified resampling, every seed
    rows, lib_rows = [], []
    for dep in DEPS:
        acc, meta = load(a.acc, dep); lab = meta.get("label_channel")
        st = strata_for(acc, units[dep])
        for c, x in acc.items():
            if c == ra.META_KEY:
                continue
            red = float(np.median(x["red"])) if x["red"] else np.nan
            independent = (not np.isfinite(red)) or red < CFG.redundant
            for seed in seeds:
                for mode in ("pooled", "stratified"):
                    strat = mode == "stratified"
                    tl = trend_lo(x["rho"], st[c], seed, f"trend|{c}", strat)
                    b = beta_ci(x["delta"], x["life"], st[c], seed, f"beta|{c}", strat)
                    informative = bool(np.isfinite(tl) and tl >= CFG.rho_min)
                    rows.append({"deposit": dep, "channel": c, "seed": seed, "resampling": mode,
                                 "n_units": len(x["rho"]), "beta_n_units": b["n"],
                                 "trend_ci_lo": tl, "beta": b["beta"], "beta_ci_lo": b["lo"],
                                 "beta_ci_hi": b["hi"], "redundancy": red,
                                 "verdict": classify(b["fitted"], b["lo"], b["hi"], informative,
                                                     independent, c == lab)})
        for seed in seeds:
            v = ra.l3_verdicts(acc, seed, cfg=CFG)
            lib_rows.append(v.assign(deposit=dep, seed=seed)[
                ["deposit", "channel", "seed", "beta_ci_lo", "trend_ci_lo", "verdict"]])
        print(f"  {dep}: {len(acc) - 1} channels x {len(seeds)} seeds")
    V = pd.DataFrame(rows); V.to_csv(out / "verdicts_pooled_vs_stratified.csv", index=False)

    # the pooled arm must reproduce the library
    lib = pd.concat(lib_rows, ignore_index=True)
    chk = V[V.resampling == "pooled"].merge(lib, on=["deposit", "channel", "seed"],
                                            suffixes=("", "_lib"))
    fit = chk[chk.beta_ci_lo.notna()]
    max_dev = float(np.nanmax(np.abs(fit.beta_ci_lo - fit.beta_ci_lo_lib)))
    max_dev_t = float(np.nanmax(np.abs(chk.trend_ci_lo - chk.trend_ci_lo_lib)))
    agree = float((chk.verdict == chk.verdict_lib.map(LIB_NAME)).mean())
    S["consistency_with_library"] = {"max_abs_dev_beta_ci_lo": max_dev,
                                     "max_abs_dev_trend_ci_lo": max_dev_t,
                                     "verdict_agreement": agree}
    print(f"pooled vs rul_audit.l3_verdicts: max |d beta_ci_lo| = {max_dev:.2e}, "
          f"max |d trend_ci_lo| = {max_dev_t:.2e}, verdict agreement {agree:.4f}")

    M = modal(V); M.to_csv(out / "verdicts_modal.csv", index=False)
    counts = (M.groupby(["deposit", "resampling", "verdict"]).size().unstack(fill_value=0))
    counts.to_csv(out / "verdict_counts.csv"); print(counts.to_string())
    per_seed_ind = (V[V.verdict == "indicator"].groupby(["deposit", "resampling", "seed"]).size()
                    .groupby(["deposit", "resampling"]).agg(["min", "max"]))
    per_seed_ind.to_csv(out / "indicator_count_range_over_seeds.csv"); print(per_seed_ind.to_string())
    changed = M.pivot_table(index=["deposit", "channel"], columns="resampling", values="verdict",
                            aggfunc="first").dropna()
    changed = changed[changed.pooled != changed.stratified]
    changed.to_csv(out / "verdicts_changed_by_stratification.csv"); print(changed.to_string())
    S["three_way_counts"] = {f"{d}|{r}": counts.loc[(d, r)].to_dict() for d, r in counts.index}
    S["changed_by_stratification"] = changed.reset_index().to_dict("records")

    # condition-specific fits, every stratum separately (seed 1)
    cs = []
    for dep in DEPS:
        acc, meta = load(a.acc, dep); st = strata_for(acc, units[dep])
        for c, x in acc.items():
            if c == ra.META_KEY:
                continue
            s = np.asarray(st[c])
            for g in np.unique(s):
                m = s == g
                b = beta_ci(np.asarray(x["delta"])[m], np.asarray(x["life"])[m], s[m], 1,
                            f"beta|{c}|{g}", False)
                cs.append({"deposit": dep, "channel": c, "stratum": g, "n": int(m.sum()), **b})
    pd.DataFrame(cs).to_csv(out / "condition_specific_exponents.csv", index=False)

    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.generic): return o.item()
        return o
    json.dump(clean(S), open(out / "summary.json", "w"), indent=1)
    print(f"\nwrote {len(list(out.iterdir()))} files to {out}")
    return 0 if agree == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
