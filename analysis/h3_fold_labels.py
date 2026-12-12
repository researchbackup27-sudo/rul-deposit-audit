"""
H3 (single-channel ranking) with fold-internal labels instead of full-panel labels.

Reads only the saved outputs of the paper's downstream benchmark run. No model is refitted:
the single-channel models use channel features only, so their out-of-fold predictions do not
depend on the audit labels. Only the grouping of channels into indicator / clock changes.

Step 0  reproduce the published H3 (full-panel labels): C-MAPSS AUC 0.64, p 0.4396.
Step 1  fold-internal, per fold: each channel's skill on that fold's test units, grouped by the
        label the audit gave it on that fold's TRAINING units (fold_audits.json, repeat 0, the
        same split the per-channel models used). AUC pooled over folds = share of
        (indicator, clock) channel pairs within the same fold where the indicator has the
        higher skill (ties 0.5). Null: labels permuted among the labelled channels within each
        fold, 20,000 permutations, two-sided. This null treats folds as independent and is
        anti-conservative; step 1b is the one to read.
Step 1b channel-level permutation: each channel's vector of fold labels is reassigned to a
        random channel, the same permutation in every fold, 5,000 permutations.
Step 2  modal fold label: each channel labelled by its most frequent fold-internal label over
        the repeat-0 folds, then the published Mann-Whitney test on the full out-of-fold skill.

Input: the benchmark output folder, holding
  oof_predictions.csv.gz   deposit, unit, repeat, fold, arm, learner, age, rul, pred (arm "AGE"
                           with learner "mrl" is the mean-residual-life reference)
  per_channel_oof.csv.gz   deposit, channel, verdict (full-panel label), unit, fold, rul, pred
                           of the single-channel models
  per_channel_skill.csv    deposit, channel, skill (the published per-channel skill)
  fold_audits.json         [{deposit, repeat, fold, labels: {channel: label}}]
  summary.json             config.repeats and decision.cmapss.H3 {auc, p}

    python analysis/h3_fold_labels.py --benchmark BENCH_DIR --out h3_fold_labels.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def unit_mse(df):
    return df.assign(se=(df.pred - df.rul) ** 2).groupby("unit")["se"].mean()


def rmse_w(m):
    return float(np.sqrt(m.mean()))


def main(argv=None):
    p = argparse.ArgumentParser(description="H3 with fold-internal labels")
    p.add_argument("--benchmark", required=True, help="saved benchmark output folder")
    p.add_argument("--out", default="h3_fold_labels.json", help="output JSON")
    p.add_argument("--no-published-check", action="store_true",
                   help="skip the check against the published H3")
    a = p.parse_args(argv)
    D, OUT = Path(a.benchmark), Path(a.out)

    OOF = pd.read_csv(D / "oof_predictions.csv.gz", dtype={"unit": str})
    PC = pd.read_csv(D / "per_channel_oof.csv.gz", dtype={"unit": str})
    FA = json.load(open(D / "fold_audits.json"))
    SUM = json.load(open(D / "summary.json"))
    REP0 = SUM["config"]["repeats"][0]

    res = {"source": D.name}

    # ---- step 0: reproduce
    pcs = []
    for dep in PC.deposit.unique():
        d = OOF[(OOF.deposit == dep) & (OOF.arm == "AGE") & (OOF["repeat"] == REP0)]
        ref = unit_mse(d)
        for c, g in PC[PC.deposit == dep].groupby("channel"):
            m = unit_mse(g); u = m.index.intersection(ref.index)
            pcs.append({"deposit": dep, "channel": c, "verdict": g.verdict.iloc[0],
                        "skill": 1 - rmse_w(m.loc[u]) / rmse_w(ref.loc[u])})
    PCS = pd.DataFrame(pcs)
    saved = pd.read_csv(D / "per_channel_skill.csv")
    mg = PCS.merge(saved, on=["deposit", "channel"], suffixes=("", "_saved"))
    assert len(mg) == len(saved) and np.allclose(mg.skill, mg.skill_saved, atol=1e-10)
    x = PCS[PCS.deposit == "cmapss"]
    a_, b_ = x[x.verdict == "indicator"].skill, x[x.verdict == "clock"].skill
    U = stats.mannwhitneyu(a_, b_, alternative="two-sided")
    auc0, p0 = float(U.statistic / (len(a_) * len(b_))), float(U.pvalue)
    if not a.no_published_check:
        h3s = SUM["decision"]["cmapss"]["H3"]
        assert abs(auc0 - h3s["auc"]) < 1e-12 and abs(p0 - h3s["p"]) < 1e-12, (auc0, p0)
    res["reproduction"] = {"cmapss_auc": auc0, "cmapss_p": p0, "n_ind": len(a_), "n_clock": len(b_),
                           "per_channel_skill_max_abs_diff": float((mg.skill - mg.skill_saved).abs().max())}
    print("reproduced published H3:", res["reproduction"])

    # ---- step 1: fold-internal labels, per fold
    lab = {(f["deposit"], f["fold"]): f["labels"] for f in FA if f["repeat"] == REP0}
    rng = np.random.default_rng(20261212)
    NPERM = 20000
    for dep in ["cmapss", "polymer", "femto"]:
        o = OOF[(OOF.deposit == dep) & (OOF.arm == "AGE") & (OOF["repeat"] == REP0)]
        folds = sorted(PC[PC.deposit == dep].fold.unique())
        per_fold = []
        for f in folds:
            pf_ = PC[(PC.deposit == dep) & (PC.fold == f)]
            ref = unit_mse(o[o.unit.astype(str).isin(pf_.unit.astype(str).unique())])
            ref.index = ref.index.astype(str)
            L = lab[(dep, f)]
            sk = {}
            for c, g in pf_.groupby("channel"):
                m = unit_mse(g); m.index = m.index.astype(str)
                u = m.index.intersection(ref.index)
                if len(u) == 0:
                    continue
                sk[c] = 1 - rmse_w(m.loc[u]) / rmse_w(ref.loc[u])
            ind = [sk[c] for c in sk if L.get(c) == "indicator"]
            clk = [sk[c] for c in sk if L.get(c) == "clock"]
            per_fold.append({"fold": int(f), "skills": sk, "labels": {c: L.get(c) for c in sk},
                             "ind": ind, "clk": clk})

        def pooled_auc(pf):
            num = den = 0.0
            for r in pf:
                for i in r["ind"]:
                    for k in r["clk"]:
                        num += 1.0 if i > k else (0.5 if i == k else 0.0); den += 1
            return (num / den if den else np.nan), den

        auc, npairs = pooled_auc(per_fold)
        null = []
        if npairs:
            for _ in range(NPERM):
                pf = []
                for r in per_fold:
                    v = r["ind"] + r["clk"]
                    if not r["ind"] or not r["clk"]:
                        pf.append(r); continue
                    v = list(rng.permutation(v))
                    pf.append({"ind": v[:len(r["ind"])], "clk": v[len(r["ind"]):]})
                null.append(pooled_auc(pf)[0])
            null = np.asarray(null)
            pval = float(np.mean(np.abs(null - 0.5) >= abs(auc - 0.5) - 1e-12))
        else:
            pval = np.nan
        n_ind_f = [len(r["ind"]) for r in per_fold]; n_clk_f = [len(r["clk"]) for r in per_fold]
        res[f"fold_internal_{dep}"] = {
            "auc_pooled": auc, "n_pairs": int(npairs), "p_perm_two_sided": pval, "n_perm": NPERM,
            "folds": len(per_fold), "n_ind_per_fold": n_ind_f, "n_clock_per_fold": n_clk_f,
            "median_skill_ind": float(np.median(sum([r["ind"] for r in per_fold], []))) if sum(n_ind_f) else None,
            "median_skill_clock": float(np.median(sum([r["clk"] for r in per_fold], []))) if sum(n_clk_f) else None,
            "per_fold_auc": [float(np.mean([1.0 if i > k else (0.5 if i == k else 0.0)
                                            for i in r["ind"] for k in r["clk"]]))
                             if r["ind"] and r["clk"] else None for r in per_fold]}
        print(dep, "fold-internal:", {k: v for k, v in res[f"fold_internal_{dep}"].items()
                                      if k not in ("per_fold_auc",)})

        # ---- step 2: modal fold label
        allc = sorted(set(PCS[PCS.deposit == dep].channel))
        modal = {}
        for c in allc:
            ls = [lab[(dep, f)].get(c) for f in folds if lab[(dep, f)].get(c) is not None]
            modal[c] = pd.Series(ls).mode().sort_values().iloc[0] if ls else None
        x = PCS[PCS.deposit == dep].assign(modal=lambda t: t.channel.map(modal))
        a_, b_ = x[x.modal == "indicator"].skill, x[x.modal == "clock"].skill
        if len(a_) and len(b_):
            U = stats.mannwhitneyu(a_, b_, alternative="two-sided")
            mres = {"auc": float(U.statistic / (len(a_) * len(b_))), "p": float(U.pvalue),
                    "n_ind": len(a_), "n_clock": len(b_)}
        else:
            mres = {"auc": None, "p": None, "n_ind": len(a_), "n_clock": len(b_)}
        agree = int(sum(modal[c] == PCS[(PCS.deposit == dep) & (PCS.channel == c)].verdict.iloc[0]
                        for c in allc))
        mres.update({"modal_labels": modal, "channels": len(allc),
                     "modal_equals_full_panel": agree})
        res[f"modal_{dep}"] = mres
        print(dep, "modal:", {k: v for k, v in mres.items() if k != "modal_labels"})

    # ---- step 1b: channel-level permutation, the same permutation in every fold
    for dep in ["cmapss", "femto"]:
        folds = sorted(PC[PC.deposit == dep].fold.unique())
        o = OOF[(OOF.deposit == dep) & (OOF.arm == "AGE") & (OOF["repeat"] == REP0)]
        S = {}
        for f in folds:
            pf_ = PC[(PC.deposit == dep) & (PC.fold == f)]
            ref = unit_mse(o[o.unit.isin(pf_.unit.unique())])
            for c, g in pf_.groupby("channel"):
                m = unit_mse(g); u = m.index.intersection(ref.index)
                S[(f, c)] = 1 - rmse_w(m.loc[u]) / rmse_w(ref.loc[u])
        chans = sorted({c for (_, c) in S})
        labvec = {c: [lab[(dep, f)].get(c) for f in folds] for c in chans}

        def auc_of(assign):
            num = den = 0.0
            for j, f in enumerate(folds):
                ind = [S[(f, c)] for c in chans if assign[c][j] == "indicator" and (f, c) in S]
                clk = [S[(f, c)] for c in chans if assign[c][j] == "clock" and (f, c) in S]
                for i in ind:
                    for k in clk:
                        num += 1.0 if i > k else (0.5 if i == k else 0.0); den += 1
            return num / den if den else np.nan
        obs = auc_of(labvec)
        rng2 = np.random.default_rng(7)
        null = np.array([auc_of(dict(zip(chans, [labvec[c] for c in rng2.permutation(chans)])))
                         for _ in range(5000)])
        null = null[np.isfinite(null)]
        p2 = float(np.mean(np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12))
        res[f"fold_internal_{dep}"]["auc_check"] = obs
        res[f"fold_internal_{dep}"]["p_channel_perm_two_sided"] = p2
        res[f"fold_internal_{dep}"]["n_channel_perm"] = int(null.size)
        print(dep, "channel-level permutation: auc", obs, "p", p2)
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
