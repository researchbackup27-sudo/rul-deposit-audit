"""
Dependence among units that share a test environment or operating group.

Groups: C-MAPSS sub-dataset (FD001-FD004, which fixes the operating-condition set and the fault
modes), FEMTO operating condition (Bearing1/2/3 prefix, one load and speed each), polymer failure
mode (clog / burst). IMS has three units and no exponent, so it is not resampled.

Two analyses, each on saved arrays only:
 (A) Leg 3. (i) Two-stage group bootstrap: draw groups with replacement, then units with
     replacement within each drawn group; the trendability lower bound and the exponent
     interval are recomputed from these draws and the verdicts re-derived under the published
     cuts. (ii) Leave-one-group-out: each group is dropped in turn and the channel is rescored
     with the published unit bootstrap.
 (B) Downstream benchmark (per-unit errors). The same two-stage bootstrap is applied to the
     H1 (indicators vs mean residual life), H1b (indicators vs age-only boosting) and H2
     (indicators vs clock-like channels) contrasts, and every contrast is recomputed with each
     group left out.
Step 0 checks the published Leg 3 counts and the published H1/H1b/H2 point values.

Inputs:
  --acc DIR        accumulators, one <deposit>.json each (artifacts/accumulators)
  --benchmark DIR  saved outputs of the paper's benchmark run: per_unit_errors.csv (deposit,
                   unit, arm, learner, rmse_unit), summary.json (its "decision" block holds the
                   published H1_skill, H1b_ind_beats_age_gbm and H2_diff), and
                   units_<deposit>.csv (unit, lifetime, stratum) for cmapss, femto, polymer.
                   Without it, only part (A) runs, with the unit tables taken from --units.
  --units DIR      folder of units_<deposit>.csv (default: the benchmark folder)

    python analysis/grouped_resampling.py --acc artifacts/accumulators \\
        --benchmark BENCH_DIR --out grouped_resampling.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rul_audit as R  # noqa: E402

cfg = R.AuditConfig()
NB = 10_000
DEPMAP = {"cmapss_norm": "cmapss", "cmapss_raw": "cmapss", "femto": "femto", "polymer": "polymer"}
EXPECT = {"cmapss_norm": 10, "cmapss_raw": 0, "femto": 1, "polymer": 2}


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


def align_groups(life, U):
    """Accumulator arrays keep unit order but drop units where a channel is absent or constant.
    Recover each entry's group by an order-preserving, contiguity-preferring match on lifetime."""
    L = U.lifetime.to_numpy(float); G = U.stratum.to_numpy()
    idx = contiguous_match(list(life), L)
    return None if idx is None else np.asarray([G[k] for k in idx])


def two_stage(groups, rng, n):
    ug = np.unique(groups); idx_by = {g: np.where(groups == g)[0] for g in ug}
    out = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug), replace=True)
        out.append(np.concatenate([rng.choice(idx_by[g], len(idx_by[g]), replace=True) for g in pick]))
    return out


def slope(x, y):
    xd = x - x.mean(); den = (xd * xd).sum()
    return np.nan if den == 0 else float((xd * (y - y.mean())).sum() / den)


def leg3(acc_dir, UNITS, check):
    leg3 = []
    for name, dep in DEPMAP.items():
        dd = json.load(open(Path(acc_dir) / f"{name}.json")); acc = dd["acc"]
        lab = dd["meta"].get("label_channel")
        base = R.l3_verdicts(acc, seed=1, label_channel=lab, cfg=cfg)
        if check:
            assert int(base.indicator.sum()) == EXPECT[name], (name, int(base.indicator.sum()))
        for _, b in base.iterrows():
            c = b.channel; a = acc[c]
            g = align_groups(a["life"], UNITS[dep])
            assert g is not None, (name, c)
            rho = np.asarray(a["rho"], float); d = np.abs(np.asarray(a["delta"], float))
            life = np.asarray(a["life"], float); red = b.redundancy
            rec = {"deposit": name, "channel": c, "base_verdict": b.verdict,
                   "base_indicator": bool(b.indicator), "trend_ci_lo": b.trend_ci_lo,
                   "beta": b.beta, "beta_ci_hi": b.beta_ci_hi,
                   "groups_present": sorted(map(str, np.unique(g)))}
            if not b.beta_fitted:
                leg3.append(rec); continue
            rng = np.random.default_rng(R._seed_for(1, f"cluster|{name}|{c}"))
            ok = np.isfinite(d) & np.isfinite(life) & (d > 0) & (life > 0)
            med, sl = [], []
            for idx in two_stage(g, rng, NB):
                r = rho[idx]; r = r[np.isfinite(r)]
                if r.size: med.append(np.median(r))
                k = idx[ok[idx]]
                if k.size >= 2:
                    s = slope(np.log(life[k]), np.log(d[k]))
                    if np.isfinite(s): sl.append(s)
            tlo = float(np.percentile(med, 2.5)); blo, bhi = np.percentile(sl, [2.5, 97.5])
            informative = tlo >= cfg.rho_min
            independent = (not np.isfinite(red)) or red < cfg.redundant
            verdict = R.l3_category(True, float(blo), float(bhi), informative, independent,
                                    c == lab, cfg)
            rec.update({"cluster_trend_ci_lo": tlo, "cluster_beta_ci": [float(blo), float(bhi)],
                        "cluster_verdict": verdict, "cluster_indicator": verdict == "indicator"})
            # leave one group out, published unit bootstrap
            logo = {}
            for drop in np.unique(g):
                keep = g != drop
                sub = {kk: (list(np.asarray(vv, float)[keep])
                            if isinstance(vv, list) and len(vv) == len(g) else vv)
                       for kk, vv in a.items()}
                v = R.l3_verdicts({c: sub}, seed=1, label_channel=lab if lab == c else None,
                                  cfg=cfg) if lab != c else None
                if v is None:
                    logo[str(drop)] = "label channel"; continue
                r0 = v.iloc[0]
                # redundancy is a per-unit median against the label channel: recompute on kept units
                red_k = float(np.median(np.asarray(a["red"], float)[keep])) if a.get("red") else np.nan
                indep = (not np.isfinite(red_k)) or red_k < cfg.redundant
                vv = R.l3_category(bool(r0.beta_fitted), r0.beta_ci_lo, r0.beta_ci_hi,
                                   bool(r0.informative), indep, False, cfg)
                logo[str(drop)] = vv
            rec["leave_one_group_out"] = logo
            rec["indicator_in_every_logo"] = all(x == "indicator" for x in logo.values())
            leg3.append(rec)
    L3 = pd.DataFrame(leg3)
    summ = {}
    for name in DEPMAP:
        x = L3[L3.deposit == name]
        summ[name] = {"published": sorted(x[x.base_indicator].channel),
                      "cluster_bootstrap": sorted(x[x.get("cluster_indicator", False) == True].channel),
                      "survive_every_logo": sorted(x[(x.base_indicator) & (x.get("indicator_in_every_logo", False) == True)].channel)}
        print(name, summ[name])
    return leg3, summ


def benchmark(DS, UNITS, check):
    pu = pd.read_csv(Path(DS) / "per_unit_errors.csv", dtype={"unit": str})
    bench = {}
    PUB = json.load(open(Path(DS) / "summary.json"))["decision"]
    for dep, U in UNITS.items():
        d = pu[pu.deposit == dep]
        m = lambda a, l: d[(d.arm == a) & (d.learner == l)].set_index("unit").rmse_unit ** 2
        Rf, I, C, Gb = m("AGE", "mrl"), m("IND", "gbm"), m("CLK", "gbm"), m("AGE_GBM", "gbm")
        u = Rf.index.intersection(I.index).intersection(C.index).intersection(Gb.index)
        grp = U.set_index("unit").stratum.reindex(u).to_numpy()
        A = {k: v.loc[u].to_numpy() for k, v in dict(R=Rf, I=I, C=C, G=Gb).items()}

        def stats_(ix):
            r, i, c, gb = (A[k][ix].mean() for k in ("R", "I", "C", "G"))
            return (1 - np.sqrt(i / r), 1 - np.sqrt(i / gb), np.sqrt(c / r) - np.sqrt(i / r))
        allix = np.arange(len(u))
        pt = stats_(allix)
        if check:
            assert abs(pt[0] - PUB[dep]["H1_skill"][0]) < 1e-9 and abs(pt[2] - PUB[dep]["H2_diff"][0]) < 1e-9
            assert abs(pt[1] - PUB[dep]["H1b_ind_beats_age_gbm"][1]) < 1e-9
        rng = np.random.default_rng(11)
        draws = np.array([stats_(ix) for ix in two_stage(grp, rng, 2000)])
        ci = np.percentile(draws, [2.5, 97.5], axis=0)
        logo = {str(gname): dict(zip(["H1", "H1b", "H2"], map(float, stats_(np.where(grp != gname)[0]))))
                for gname in np.unique(grp)}
        bench[dep] = {"point": dict(zip(["H1", "H1b", "H2"], map(float, pt))),
                      "published_ci": {"H1": PUB[dep]["H1_skill"][1:],
                                       "H1b": PUB[dep]["H1b_ind_beats_age_gbm"][2:],
                                       "H2": PUB[dep]["H2_diff"][1:]},
                      "cluster_ci": {k: [float(ci[0, j]), float(ci[1, j])]
                                     for j, k in enumerate(["H1", "H1b", "H2"])},
                      "leave_one_group_out": logo, "n_groups": int(len(np.unique(grp)))}
        print(dep, json.dumps(bench[dep], indent=None, default=float)[:600])
    return bench


def main(argv=None):
    p = argparse.ArgumentParser(description="Group bootstrap and leave-one-group-out")
    p.add_argument("--acc", required=True, help="folder of <deposit>.json accumulators")
    p.add_argument("--benchmark", default=None, help="saved benchmark output folder")
    p.add_argument("--units", default=None,
                   help="folder of units_<deposit>.csv (default: the benchmark folder)")
    p.add_argument("--out", default="grouped_resampling.json", help="output JSON")
    p.add_argument("--no-published-check", action="store_true",
                   help="skip the checks against the paper's published values")
    a = p.parse_args(argv)
    udir = a.units or a.benchmark
    if udir is None:
        p.error("give --units or --benchmark")
    check = not a.no_published_check
    res = {"groups": {}}
    UNITS = {k: pd.read_csv(Path(udir) / f"units_{k}.csv", dtype={"unit": str})
             for k in ("cmapss", "femto", "polymer")}
    for k, u in UNITS.items():
        res["groups"][k] = u.stratum.value_counts().to_dict()
    res["leg3"], res["leg3_summary"] = leg3(a.acc, UNITS, check)
    if a.benchmark:
        res["benchmark"] = benchmark(a.benchmark, UNITS, check)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
