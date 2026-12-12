"""
Sensitivity of the three fixed cuts (Leg 1 R^2 >= 0.90, trendability 0.30, redundancy 0.80).

Leg 1: the verdict depends only on which side of the cut each split's R^2 falls, so the range of
cuts that leaves every verdict unchanged is read directly from the saved per-split values
(artifacts/leg1_panel.json: R^2 per split, bootstrap intervals for the splits that are not
determined by construction, and the polymer OLS fit of lifetime on row count).

Leg 3: the bootstrap intervals do not depend on the cuts, so each panel is scored once with the
library (rul_audit.py, seed 1, the published configuration) and the indicator rule is then
re-applied over a grid of trendability and redundancy cuts. Step 0 checks the published
counts (C-MAPSS normalised 10, as released 0, FEMTO 1, polymer 2, IMS 0).

    python analysis/threshold_sensitivity.py --acc artifacts/accumulators \\
        --leg1 artifacts/leg1_panel.json --out threshold_sensitivity.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rul_audit as R  # noqa: E402

EXPECT = {"cmapss_norm": 10, "cmapss_raw": 0, "femto": 1, "polymer": 2, "ims": 0}
RHO = [0.20, 0.25, 0.30, 0.35, 0.40]
RED = [0.70, 0.75, 0.80, 0.85, 0.90]
cfg = R.AuditConfig()


def leg1(path, check):
    ap = json.load(open(path))
    rows = [{k: r.get(k) for k in ("deposit", "split", "r2", "verdict", "n_units")}
            for r in ap["leg1"]]
    L1 = pd.DataFrame(rows)
    print(L1.to_string())
    # rows with R^2 = 1 by construction are not measurements, so they are excluded
    meas = L1[(L1.r2 < 1.0) & L1.r2.notna()].copy()
    pol = ap["polymer_leg1"]["r2_ols"]
    if check:
        assert abs(pol - 0.999563363306345) < 1e-12
    hi_not = float(meas[meas.r2 < 0.9].r2.max())
    lo_det = float(min([pol] + list(meas[meas.r2 >= 0.9].r2)))
    out = {"measured_rows": meas.to_dict("records"), "polymer_r2_ols": pol,
           "largest_not_determined_r2": hi_not, "smallest_determined_r2": lo_det,
           "cut_range_unchanged": [hi_not, lo_det],
           "note": "any cut strictly above the first and at or below the second gives the same verdicts"}
    print("Leg 1: verdicts unchanged for any cut in (", hi_not, ",", lo_det, "]")
    out["largest_ci_upper_not_determined"] = float(
        max(c["r2_ci_hi"] for c in ap["l1_ci"] if c.get("r2_ci_hi") is not None))
    print("largest CI upper among not-determined splits:", out["largest_ci_upper_not_determined"])
    return out


def indicators(v, lab, rho_min, red_cut):
    fitted = v.beta_fitted.astype(bool)
    cleared = fitted & (v.beta_ci_hi < cfg.beta_null)
    inf = v.trend_ci_lo >= rho_min
    ind = (~v.redundancy.notna()) | (v.redundancy < red_cut)
    return set(v[cleared & inf & ind & (v.channel != lab)].channel)


def main(argv=None):
    p = argparse.ArgumentParser(description="Sensitivity of the Leg 1 and Leg 3 cuts")
    p.add_argument("--acc", required=True, help="folder of <deposit>.json accumulators")
    p.add_argument("--leg1", default=None, help="Leg 1 panel JSON (artifacts/leg1_panel.json)")
    p.add_argument("--out", default="threshold_sensitivity.json", help="output JSON")
    p.add_argument("--no-published-check", action="store_true",
                   help="skip the checks against the paper's published values")
    a = p.parse_args(argv)
    check = not a.no_published_check
    res = {}
    if a.leg1:
        res["leg1"] = leg1(a.leg1, check)

    base_tables, labels = {}, {}
    for name in EXPECT:
        dd = json.load(open(Path(a.acc) / f"{name}.json"))
        labels[name] = dd["meta"].get("label_channel")
        v = R.l3_verdicts(dd["acc"], seed=1, label_channel=labels[name], cfg=cfg)
        n = int(v.indicator.sum())
        if check:
            assert n == EXPECT[name], (name, n)
        base_tables[name] = v
        print(name, "baseline indicators", n, sorted(v[v.indicator].channel))
    res["leg3_baseline"] = {k: sorted(v[v.indicator].channel) for k, v in base_tables.items()}

    grid = []
    for name, v in base_tables.items():
        lab = labels[name]
        b = indicators(v, lab, 0.30, 0.80)
        assert b == set(res["leg3_baseline"][name])
        for rm in RHO:
            for rc in RED:
                s = indicators(v, lab, rm, rc)
                grid.append({"deposit": name, "rho_min": rm, "redundant": rc, "n_ind": len(s),
                             "added": sorted(s - b), "dropped": sorted(b - s)})
    G = pd.DataFrame(grid)
    res["leg3_grid"] = grid
    summ = {}
    for name in EXPECT:
        g = G[G.deposit == name]
        summ[name] = {"min": int(g.n_ind.min()), "max": int(g.n_ind.max()),
                      "trend_only": {str(rm): int(g[(g.rho_min == rm) & (g.redundant == 0.80)].n_ind.iloc[0]) for rm in RHO},
                      "red_only": {str(rc): int(g[(g.rho_min == 0.30) & (g.redundant == rc)].n_ind.iloc[0]) for rc in RED},
                      "channels_ever_added": sorted(set(sum(g.added, []))),
                      "channels_ever_dropped": sorted(set(sum(g.dropped, [])))}
        print(name, summ[name])
    res["leg3_summary"] = summ
    # distance of each baseline indicator from the two cuts
    mar = []
    for name, v in base_tables.items():
        for _, r in v.iterrows():
            mar.append({"deposit": name, "channel": r.channel, "verdict": r.verdict,
                        "trend_ci_lo": r.trend_ci_lo, "redundancy": r.redundancy,
                        "beta_ci_hi": r.beta_ci_hi, "indicator": bool(r.indicator)})
    res["leg3_margins"] = mar
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
