"""
Downstream remaining-life benchmark: does the audit's channel labelling track what a channel is
worth to a remaining-life model?

The protocol is the one the paper's benchmark section specifies:
  * inputs at evaluation time t: the unit's age t and, per channel, four causal features
    computed from samples 1..t only (trailing-window mean, standard deviation and slope, and
    the window mean minus the mean of the record's first window); the record length, the
    lifetime and every later sample are withheld; the target is L - t;
  * units, not samples, are split: stratified grouped K-fold, repeated over fold shuffles;
  * inside each fold the Leg 3 audit is re-run on the training units alone (by default the
    fold audit the paper's benchmark ran, `audit_labels`; `audit="library"` uses
    rul_audit.l3_accumulate / l3_verdicts), and the channel arms are built from those labels;
  * the reference is the mean residual life E[L - t | L > t] from the training lifetimes;
  * arms: AGE_GBM (age alone), IND (indicators), CLK (clock-like), NONIND (every live channel
    that is not an indicator) and ALL; an arm with no channel in a fold receives age alone;
  * learners: histogram gradient boosting and ridge regression;
  * skill = 1 - RMSE_arm / RMSE_ref, with the squared error averaged within each unit first,
    and a percentile bootstrap over units.
Optional random arms separate channel count from label: IND_k (random subsets of the fold's
indicators, the size of its clock-like set), RAND_k (random subsets of all live channels at
that size) and RAND_n (random subsets of all live channels the size of its indicator set). A
random arm uses a different subset in each shuffle, so these are scored within each shuffle
and then averaged (`score_single_shuffle`), never on predictions averaged over shuffles.
Optional ranking arms ask whether the scaling exponent orders channels: in each fold the live
channels are sorted by the upper bound of their exponent interval from the training units, and
the model is refitted on the k channels at each end (HIGH_k, the highest upper bounds, nearest
a clock; LOW_k, the lowest, furthest from one), on the k with the highest trendability lower bound (TREND_k) and on random k-subsets
(RAND_<k>); `score_ranking` scores them within each shuffle.

Run `python analysis/downstream_benchmark.py` for a synthetic demo that needs no dataset, and
`python analysis/downstream_benchmark.py --cmapss DIR` (DIR holding the public C-MAPSS files
train_FD001.txt to train_FD004.txt) to recompute the fold-internal labels on the four C-MAPSS
training sets as the paper does; add `--fit` to run the full benchmark with the ranking arms
(a few hours on a laptop).
CPU only. Requires numpy, pandas, scipy and scikit-learn.
"""
from __future__ import annotations

import hashlib
import sys
import warnings
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rul_audit as R  # noqa: E402

GBM = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
           min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
           random_state=0)
ARMS = ["AGE", "AGE_GBM", "IND", "CLK", "NONIND", "ALL"]
RANK_ARM = r"^(LOW|HIGH|TREND|RAND)_\d+$"    # ranking arms: LOW_3, HIGH_3, TREND_3, RAND_3, ...
STATS = ("mean", "std", "slope", "delta0")


# --------------------------------------------------------------------------- inputs
def causal_features(frame, W, channels):
    """Features at every sample t from samples 0..t only. Never uses the record length."""
    cols = {}
    idx = pd.Series(np.arange(len(frame)), dtype=float)
    for c in channels:
        if c not in frame:
            continue
        s = pd.Series(frame[c].to_numpy(float))
        m = s.rolling(W, min_periods=1).mean()
        sd = s.rolling(W, min_periods=2).std()
        slope = s.rolling(W, min_periods=3).cov(idx) / idx.rolling(W, min_periods=3).var()
        base = s.expanding(min_periods=1).mean()
        if len(base) > W:
            base.iloc[W:] = base.iloc[W - 1]
        cols[f"{c}__mean"], cols[f"{c}__std"] = m, sd
        cols[f"{c}__slope"], cols[f"{c}__delta0"] = slope, m - base
    return pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan)


def build_points(frames, lifetimes, strata, channels, window, stride, age_step=1.0):
    """One row per evaluation time t < lifetime, every `stride` samples."""
    rows = []
    for u, f in frames.items():
        L = lifetimes[u]
        feats = causal_features(f, window, channels)
        age = np.arange(len(f), dtype=float) * age_step
        keep = np.arange(0, len(f), stride)
        keep = keep[(L - age[keep]) > 0]
        if len(keep) == 0:
            continue
        part = feats.iloc[keep].reset_index(drop=True)
        part.insert(0, "rul", L - age[keep]); part.insert(0, "age", age[keep])
        part.insert(0, "stratum", strata[u]); part.insert(0, "unit", str(u))
        rows.append(part)
    P = pd.concat(rows, ignore_index=True)
    P["w"] = 1.0 / P.groupby("unit")["unit"].transform("size")
    return P


def mrl_predict(train_lifetimes, ages):
    """Age-based reliability: mean residual life E[L - t | L > t] from training lifetimes."""
    L = np.sort(np.asarray(train_lifetimes, float))
    csum = np.concatenate([[0.0], np.cumsum(L[::-1])])[::-1]   # sum of L[i:]
    i = np.searchsorted(L, ages, side="right")
    n_above = len(L) - i
    tot = csum[i] if len(csum) > 0 else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(n_above > 0, tot / np.maximum(n_above, 1) - ages, 0.0)
    return np.maximum(out, 0.0)


def fold_split(units, strata, k, rep):
    """Stratified grouped K-fold: shuffle within stratum, deal units round-robin."""
    rng = np.random.default_rng(1000 + rep)
    order = []
    for s in sorted(set(strata[u] for u in units)):
        us = [u for u in units if strata[u] == s]
        order += list(rng.permutation(us))
    k = min(k, len(units))
    return [[order[i] for i in range(len(order)) if i % k == j] for j in range(k)]


def fit_predict(learner, Xtr, ytr, wtr, Xte):
    if learner == "gbm":
        m = HistGradientBoostingRegressor(**GBM).fit(Xtr, ytr, sample_weight=wtr)
    else:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          Ridge(alpha=1.0))
        m.fit(Xtr, ytr, ridge__sample_weight=wtr)
    return np.maximum(m.predict(Xte), 0.0)


# --------------------------------------------------------------------------- the fold audit
# `unit_stats` and `audit_labels` are the fold audit the paper's benchmark ran, kept word for
# word. They apply the Leg 3 rules of rul_audit (burn-in, trendability cut, one-sided clearance,
# redundancy, five-unit minimum) with 2,000 resamples, but draw bootstrap indices over units in
# their given order where rul_audit sorts them first. A channel sitting on a threshold can
# therefore take a different label under the two; `fold_labels(..., audit="library")` uses
# rul_audit instead. Labels: indicator, clock (clock-like), insufficient, superlinear,
# not_cleared (cleared but not an indicator, or unfitted).
BURN_IN, RHO_MIN, REDUNDANT, BETA_NULL, MIN_UNITS_BETA = 0.10, 0.30, 0.80, 1.0, 5
AUDIT_BOOT = 2000

def seed_for(master, key):
    return int(hashlib.md5(f"{master}|{key}".encode()).hexdigest()[:8], 16) % (2 ** 31)

def unit_stats(frames, lifetimes, label=None):
    """Per-unit trendability, endpoint excursion and redundancy, as l3_accumulate does."""
    names = sorted({c for f in frames.values() for c in f.columns})
    acc = {c: {"rho": [], "delta": [], "life": [], "red": []} for c in names}
    for u, full in frames.items():
        f = full.iloc[int(round(BURN_IN * len(full))):].reset_index(drop=True)
        if len(f) < 10:
            continue
        prog = np.arange(len(f)) / (len(f) - 1)
        lab = f[label].to_numpy(float) if (label and label in f) else None
        for c in names:
            if c not in f:
                continue
            v = f[c].to_numpy(float); ok = np.isfinite(v)
            if ok.sum() < 10 or np.std(v[ok]) == 0:
                continue
            a = acc[c]
            a["rho"].append(abs(stats.spearmanr(prog[ok], v[ok]).statistic))
            k = max(3, len(v) // 20)
            sm = pd.Series(v).rolling(k, min_periods=1).mean().to_numpy()
            a["delta"].append(float(sm[-1] - sm[0]))
            a["life"].append(float(lifetimes[u]))
            if lab is not None and c != label:
                both = ok & np.isfinite(lab)
                if both.sum() > 10 and np.std(lab[both]) > 0:
                    a["red"].append(abs(stats.spearmanr(v[both], lab[both]).statistic))
    return acc

def audit_labels(frames, lifetimes, label=None, seed=1, n_boot=AUDIT_BOOT):
    """Channel -> indicator | clock (clock-like) | insufficient | superlinear | not_cleared, from these units only."""
    out = {}
    for c, a in unit_stats(frames, lifetimes, label).items():
        rho = np.asarray(a["rho"], float)
        if len(rho) < 3:
            out[c] = "not_cleared"; continue
        rng = np.random.default_rng(seed_for(seed, f"trend|{c}"))
        lo_rho = np.percentile(np.median(rho[rng.integers(0, len(rho), (n_boot, len(rho)))],
                                         axis=1), 2.5)
        d = np.abs(np.asarray(a["delta"], float)); L = np.asarray(a["life"], float)
        ok = np.isfinite(d) & np.isfinite(L) & (d > 0) & (L > 0)
        x, y = np.log(L[ok]), np.log(d[ok])
        fitted, lo, hi = False, np.nan, np.nan
        if len(x) >= MIN_UNITS_BETA and np.ptp(x) > 0:
            rng = np.random.default_rng(seed_for(seed, f"beta|{c}"))
            idx = rng.integers(0, len(x), (n_boot, len(x)))
            X, Y = x[idx], y[idx]
            xd = X - X.mean(1, keepdims=True); yd = Y - Y.mean(1, keepdims=True)
            den = (xd * xd).sum(1); good = den > 0
            if good.any():
                sl = (xd * yd).sum(1)[good] / den[good]
                lo, hi = np.percentile(sl, [2.5, 97.5]); fitted = True
        red = float(np.median(a["red"])) if a["red"] else np.nan
        informative = lo_rho >= RHO_MIN
        independent = (not np.isfinite(red)) or red < REDUNDANT
        if fitted and lo > BETA_NULL:
            out[c] = "superlinear"
        elif fitted and lo <= BETA_NULL <= hi:
            # covering both 0 and 1 is insufficient evidence, not evidence of a clock
            out[c] = "insufficient" if lo <= 0 else "clock"
        elif fitted and hi < BETA_NULL and informative and independent and c != label:
            out[c] = "indicator"
        else:
            out[c] = "not_cleared"
    return out


def channel_bounds(frames, lifetimes, label=None, seed=1, n_boot=AUDIT_BOOT):
    """Channel -> trendability lower bound and exponent interval (lo, hi), from these units only.

    The resamples and seeds are those of `audit_labels`, so with the default `audit="paper"`
    the bounds are the numbers behind the fold labels. A channel with too few units has NaN bounds.
    """
    out = {}
    for c, a in unit_stats(frames, lifetimes, label).items():
        rho = np.asarray(a["rho"], float)
        if len(rho) < 3:
            out[c] = {"trend_lo": np.nan, "lo": np.nan, "hi": np.nan}; continue
        rng = np.random.default_rng(seed_for(seed, f"trend|{c}"))
        lo_rho = np.percentile(np.median(rho[rng.integers(0, len(rho), (n_boot, len(rho)))],
                                         axis=1), 2.5)
        d = np.abs(np.asarray(a["delta"], float)); L = np.asarray(a["life"], float)
        ok = np.isfinite(d) & np.isfinite(L) & (d > 0) & (L > 0)
        x, y = np.log(L[ok]), np.log(d[ok]); lo = hi = np.nan
        if len(x) >= MIN_UNITS_BETA and np.ptp(x) > 0:
            rng = np.random.default_rng(seed_for(seed, f"beta|{c}"))
            idx = rng.integers(0, len(x), (n_boot, len(x)))
            X, Y = x[idx], y[idx]
            xd = X - X.mean(1, keepdims=True); yd = Y - Y.mean(1, keepdims=True)
            den = (xd * xd).sum(1); good = den > 0
            if good.any():
                sl = (xd * yd).sum(1)[good] / den[good]
                lo, hi = np.percentile(sl, [2.5, 97.5])
        out[c] = {"trend_lo": float(lo_rho), "lo": float(lo), "hi": float(hi)}
    return out


def ranking_sets(bounds, channels, ks, rep, fold, n_draws=10):
    """(arm, draw, channels) for the ranking arms of one fold.

    `channels` are ordered by the upper bound of the exponent interval (a channel with no
    interval goes last, nearest a clock) and by the trendability lower bound (none goes last);
    ties break on the channel name. RAND_<k> draws use the seeds of the paper's run. When 2k
    exceeds the number of channels the two ends overlap, and at k >= that number every arm
    holds every channel.
    """
    if any(2 * k > len(channels) for k in ks):
        warnings.warn(f"ranking arms: some k in {tuple(ks)} exceeds half of the {len(channels)} "
                      "channels, so the ends of the ranking overlap")
    hi = {c: bounds[c]["hi"] if np.isfinite(bounds[c]["hi"]) else np.inf for c in channels}
    tl = {c: bounds[c]["trend_lo"] if np.isfinite(bounds[c]["trend_lo"]) else -np.inf
          for c in channels}
    by_hi = sorted(channels, key=lambda c: (hi[c], c))
    by_tr = sorted(channels, key=lambda c: (-tl[c], c))
    out = []
    for k in ks:
        out += [(f"LOW_{k}", -1, by_hi[:k]), (f"HIGH_{k}", -1, by_hi[-k:]),
                (f"TREND_{k}", -1, by_tr[:k])]
        for d in range(n_draws):
            rng = np.random.default_rng(seed_for(2028, f"RAND|{k}|{rep}|{fold}|{d}"))
            out.append((f"RAND_{k}", d,
                        sorted(rng.choice(channels, size=min(k, len(channels)), replace=False))))
    return out


_LIB = {"indicator": "indicator", "clock-like": "clock", "insufficient evidence": "insufficient",
        "superlinear": "superlinear", "cleared, not indicator": "not_cleared",
        "unfitted": "not_cleared"}


def fold_labels(train_frames, lifetimes, label_channel=None, seed=1, audit="paper"):
    """Leg 3 label per channel from the training units alone.

    audit="paper" runs the benchmark's own fold audit (the one behind the paper's numbers);
    audit="library" runs rul_audit.l3_accumulate / l3_verdicts with 2,000 resamples and maps
    the six categories onto the same five labels.
    """
    if audit == "paper":
        return audit_labels(train_frames, lifetimes, label_channel, seed=seed)
    cfg = R.AuditConfig(n_boot=AUDIT_BOOT)
    acc = R.l3_accumulate(train_frames, {u: lifetimes[u] for u in train_frames},
                          label_channel=label_channel, cfg=cfg)
    v = R.l3_verdicts(acc, seed, cfg=cfg)
    return {c: _LIB[x] for c, x in zip(v.channel, v.verdict)}


def arms_from_labels(labels):
    live = sorted(labels)
    return {"IND": [c for c in live if labels[c] == "indicator"],
            "CLK": [c for c in live if labels[c] == "clock"],
            "NONIND": [c for c in live if labels[c] != "indicator"],
            "ALL": live}


def _feats(chs, P):
    return ["age"] + [f"{c}__{s}" for c in chs for s in STATS if f"{c}__{s}" in P]


# --------------------------------------------------------------------------- the benchmark
def run_benchmark(frames: Mapping[object, pd.DataFrame], lifetimes: Mapping[object, float],
                  strata: Mapping[object, object], label_channel: str | None = None,
                  n_folds: int = 5, repeats: Sequence[int] = (0, 1, 2), window: int = 30,
                  stride: int = 2, age_step: float = 1.0,
                  learners: Sequence[str] = ("gbm", "ridge"),
                  normalise: Callable | None = None, n_draws: int = 0,
                  audit: str = "paper", rank_ks: Sequence[int] = (), n_rank_draws: int = 10,
                  progress: Callable[[str], None] = print):
    """Out-of-fold predictions for every arm, unit, evaluation time, shuffle and fold.

    `normalise(train_ids, all_ids)` may return re-normalised frames fitted on the training
    units only (for example per-regime z-scoring); by default frames are used as given.
    `n_draws > 0` adds the random arms IND_k, RAND_k and RAND_n (boosting only).
    `audit` selects the fold audit (see `fold_labels`).
    `rank_ks`, e.g. (3, 5, 7, 9), adds the ranking arms LOW_k, HIGH_k, TREND_k and RAND_<k>
    (`n_rank_draws` random subsets per size; boosting only) and stores each fold's channel
    bounds under "bounds" in its fold-label dict. The label channel is never ranked.
    Returns (oof DataFrame, list of fold-label dicts).
    """
    units = list(frames)
    if len({type(u) for u in units}) > 1:
        raise ValueError("unit ids must all be of one type (e.g. all str); mixed int and str ids "
                         "would let a test unit be matched as a training unit")
    if len({type(s) for s in strata.values()}) > 1:
        raise ValueError("strata labels must all be of one type")
    rank_ks = tuple(int(k) for k in rank_ks)
    if any(k < 1 for k in rank_ks):
        raise ValueError("rank_ks must be positive")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _run(frames, lifetimes, strata, label_channel, n_folds, repeats, window, stride,
                    age_step, learners, normalise, n_draws, audit, tuple(rank_ks), n_rank_draws,
                    progress, units)


def _run(frames, lifetimes, strata, label_channel, n_folds, repeats, window, stride, age_step,
         learners, normalise, n_draws, audit, rank_ks, n_rank_draws, progress, units):
    oof, audits = [], []
    for rep in repeats:
        for fi, test in enumerate(fold_split(units, strata, n_folds, rep)):
            progress(f"shuffle {rep}, fold {fi + 1}/{min(n_folds, len(units))}")
            train = [u for u in units if u not in set(test)]
            fr = normalise(train, units) if normalise else frames
            labs = fold_labels({u: fr[u] for u in train if u in fr}, lifetimes, label_channel,
                               audit=audit)
            audits.append({"repeat": rep, "fold": fi, "labels": labs})
            groups = arms_from_labels(labs)
            P = build_points({u: fr[u] for u in units if u in fr}, lifetimes, strata,
                             groups["ALL"], window, stride, age_step)
            tr = P[P.unit.isin(map(str, train))]; te = P[P.unit.isin(map(str, test))]
            base = te[["unit", "stratum", "age", "rul"]].copy()
            base["repeat"], base["fold"] = rep, fi
            r = base.copy(); r["arm"], r["learner"], r["draw"] = "AGE", "mrl", -1
            r["pred"] = mrl_predict([lifetimes[u] for u in train], te.age.to_numpy())
            oof.append(r)
            Xy = (tr.rul.to_numpy(), tr.w.to_numpy())
            for learner in learners:
                for arm in ARMS[1:]:
                    f = ["age"] if arm == "AGE_GBM" else _feats(groups[arm], P)
                    r = base.copy(); r["arm"], r["learner"], r["draw"] = arm, learner, -1
                    r["pred"] = fit_predict(learner, tr[f].to_numpy(float), *Xy,
                                            te[f].to_numpy(float))
                    oof.append(r)
            k, n = len(groups["CLK"]), len(groups["IND"])
            for arm, pool, size in (("IND_k", groups["IND"], k), ("RAND_k", groups["ALL"], k),
                                    ("RAND_n", groups["ALL"], n)):
                for d in range(n_draws):
                    # seeds as in the paper's runs; an empty pool or size gives age alone
                    master = 2027 if arm == "RAND_n" else 2026
                    rng = np.random.default_rng(seed_for(master, f"{arm}|{rep}|{fi}|{d}"))
                    chs = sorted(rng.choice(pool, size=min(size, len(pool)), replace=False))
                    f = _feats(chs, P)
                    r = base.copy(); r["arm"], r["learner"], r["draw"] = arm, "gbm", d
                    r["pred"] = fit_predict("gbm", tr[f].to_numpy(float), *Xy,
                                            te[f].to_numpy(float))
                    oof.append(r)
            if rank_ks:
                bounds = channel_bounds({u: fr[u] for u in train if u in fr}, lifetimes,
                                        label_channel)
                audits[-1]["bounds"] = bounds
                pool = [c for c in groups["ALL"] if c != label_channel]
                for arm, d, chs in ranking_sets(bounds, pool, rank_ks, rep, fi, n_rank_draws):
                    f = _feats(chs, P)
                    r = base.copy(); r["arm"], r["learner"], r["draw"] = arm, "gbm", d
                    r["channels"] = ",".join(map(str, chs))
                    r["pred"] = fit_predict("gbm", tr[f].to_numpy(float), *Xy,
                                            te[f].to_numpy(float))
                    oof.append(r)
    return pd.concat(oof, ignore_index=True), audits


# --------------------------------------------------------------------------- statistics
def unit_mse(df):
    return df.assign(se=(df.pred - df.rul) ** 2).groupby("unit")["se"].mean()


def rmse_w(mse):            # equal weight per unit
    return float(np.sqrt(mse.mean()))


def avg_over_repeats(df, keys):
    return df.groupby(keys + ["unit", "age"], as_index=False).agg(
        pred=("pred", "mean"), rul=("rul", "first"), stratum=("stratum", "first"))


def boot_skill(m_arm, m_ref, strata=None, n=2000, seed=7, stratified=False):
    """Percentile interval on 1 - RMSE_arm / RMSE_ref, resampling units (within stratum if
    `stratified`, which needs `strata`: unit id as str -> stratum)."""
    u = m_ref.index.intersection(m_arm.index)
    a, b = m_arm.loc[u].to_numpy(), m_ref.loc[u].to_numpy()
    s = np.asarray([strata[x] for x in u]) if stratified else None
    rng = np.random.default_rng(seed); draws = []
    for _ in range(n):
        if stratified:
            idx = np.concatenate([rng.choice(np.where(s == k)[0], (s == k).sum())
                                  for k in np.unique(s)])
        else:
            idx = rng.integers(0, len(u), len(u))
        draws.append(1 - np.sqrt(a[idx].mean()) / np.sqrt(b[idx].mean()))
    return np.percentile(draws, [2.5, 97.5])


def contrast(oof, a="IND", b="CLK", learner="gbm", n=2000, seed=11):
    """Skill(a) - skill(b) over the mean residual life, predictions averaged over shuffles,
    with a paired unit bootstrap (the H2 contrast of the paper)."""
    fixed = oof[oof.draw == -1]
    ref = unit_mse(avg_over_repeats(fixed[fixed.arm == "AGE"], ["arm", "learner"]))
    ma = unit_mse(avg_over_repeats(fixed[(fixed.arm == a) & (fixed.learner == learner)], ["arm", "learner"]))
    mb = unit_mse(avg_over_repeats(fixed[(fixed.arm == b) & (fixed.learner == learner)], ["arm", "learner"]))
    u = ref.index.intersection(ma.index).intersection(mb.index)
    A, B, Rr = ma.loc[u].to_numpy(), mb.loc[u].to_numpy(), ref.loc[u].to_numpy()
    rng = np.random.default_rng(seed); dd = []
    for _ in range(n):
        i = rng.integers(0, len(u), len(u))
        dd.append(np.sqrt(B[i].mean() / Rr[i].mean()) - np.sqrt(A[i].mean() / Rr[i].mean()))
    point = np.sqrt(B.mean() / Rr.mean()) - np.sqrt(A.mean() / Rr.mean())
    return float(point), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))


def skill_vs(oof, arm, ref_arm="AGE_GBM", learner="gbm", n=2000, seed=7):
    """Skill of `arm` against another arm as the reference (H1b: against age-only boosting)."""
    fixed = oof[(oof.draw == -1) & (oof.learner == learner)]
    ref = unit_mse(avg_over_repeats(fixed[fixed.arm == ref_arm], ["arm", "learner"]))
    m = unit_mse(avg_over_repeats(fixed[fixed.arm == arm], ["arm", "learner"]))
    u = ref.index.intersection(m.index)
    lo, hi = boot_skill(m, ref, n=n, seed=seed)
    return float(1 - rmse_w(m.loc[u]) / rmse_w(ref.loc[u])), float(lo), float(hi)


def score(oof, n_boot=2000, seed=7, strata=None):
    """Skill of each fixed arm over the mean residual life, predictions averaged over shuffles.

    With `strata` (unit id -> stratum) a second interval resamples units within stratum.
    Ranking arms are left out here; `score_ranking` scores them within each shuffle."""
    fixed = oof[(oof.draw == -1) & ~oof.arm.str.match(RANK_ARM)]
    ref = unit_mse(avg_over_repeats(fixed[fixed.arm == "AGE"], ["arm", "learner"]))
    rows = []
    for (arm, learner), g in fixed[fixed.arm != "AGE"].groupby(["arm", "learner"]):
        m = unit_mse(avg_over_repeats(g, ["arm", "learner"]))
        uu = m.index.intersection(ref.index)
        lo, hi = boot_skill(m, ref, n=n_boot, seed=seed)
        row = {"arm": arm, "learner": learner, "n_units": len(uu),
               "skill": 1 - rmse_w(m.loc[uu]) / rmse_w(ref.loc[uu]), "ci_lo": lo, "ci_hi": hi}
        if strata is not None:
            st = {str(k): v for k, v in strata.items()}
            row["strat_ci_lo"], row["strat_ci_hi"] = boot_skill(m, ref, st, n=n_boot, seed=seed,
                                                                stratified=True)
        rows.append(row)
    return pd.DataFrame(rows)


def score_single_shuffle(oof, n_boot=2000, seed=7):
    """Contrasts scored within each shuffle, averaged over shuffles and draws, one bootstrap.

    Returns skill per arm and the contrasts IND - CLK, IND_k - CLK, IND_k - RAND_k and
    IND - RAND_n (gradient boosting), each with a percentile interval from one shared unit
    bootstrap.
    """
    g = oof[(oof.learner.isin(["gbm", "mrl"]))]
    U = sorted(g.unit.unique()); reps = sorted(g.repeat.unique())
    def vec(df):
        return df.assign(se=(df.pred - df.rul) ** 2).groupby("unit")["se"].mean().reindex(U).to_numpy()
    ref = {r: vec(g[(g.arm == "AGE") & (g.repeat == r)]) for r in reps}
    M = {(a, int(d), int(r)): vec(x) for (a, d, r), x in
         g[g.arm.isin(["IND", "CLK", "IND_k", "RAND_k", "RAND_n"])].groupby(["arm", "draw", "repeat"])}
    def skills(idx):
        out = {}
        for arm in ("IND", "CLK", "IND_k", "RAND_k", "RAND_n"):
            v = [1 - np.sqrt(M[k][idx].mean()) / np.sqrt(ref[k[2]][idx].mean())
                 for k in M if k[0] == arm]
            out[arm] = float(np.mean(v)) if v else np.nan
        return out
    def contrasts(s):
        return {"IND - CLK": s["IND"] - s["CLK"], "IND_k - CLK": s["IND_k"] - s["CLK"],
                "IND_k - RAND_k": s["IND_k"] - s["RAND_k"], "IND - RAND_n": s["IND"] - s["RAND_n"]}
    point = skills(np.arange(len(U)))
    rng = np.random.default_rng(seed)
    B = pd.DataFrame([contrasts(skills(rng.integers(0, len(U), len(U)))) for _ in range(n_boot)])
    return point, {k: (v, float(B[k].quantile(0.025)), float(B[k].quantile(0.975)))
                   for k, v in contrasts(point).items()}


def score_ranking(oof, n_boot=2000, seed=7):
    """Ranking arms scored within each shuffle, averaged over shuffles and draws.

    Returns the skill of each ranking arm over the mean residual life and, per size k, the
    contrasts LOW_k - HIGH_k, LOW_k - RAND_k, LOW_k - TREND_k and RAND_k - HIGH_k, each with a
    percentile interval from one shared unit bootstrap.
    """
    R = oof[oof.arm.str.match(RANK_ARM)]
    if R.empty:
        raise ValueError("no ranking arms in oof; pass rank_ks to run_benchmark")
    if not (oof.arm == "AGE").any():
        raise ValueError("oof needs the AGE reference rows")
    ks = sorted({int(a.split("_")[1]) for a in R.arm.unique()})
    U = sorted(R.unit.unique()); reps = sorted(R.repeat.unique())
    def vec(df):
        return df.assign(se=(df.pred - df.rul) ** 2).groupby("unit")["se"].mean().reindex(U).to_numpy()
    ref = {r: vec(oof[(oof.arm == "AGE") & (oof.repeat == r)]) for r in reps}
    M = {(a, int(d), int(r)): vec(g) for (a, d, r), g in R.groupby(["arm", "draw", "repeat"])}
    arms = sorted({k[0] for k in M})
    def skills(idx):
        return {a: float(np.mean([1 - np.sqrt(M[k][idx].mean()) / np.sqrt(ref[k[2]][idx].mean())
                                  for k in M if k[0] == a])) for a in arms}
    def contrasts(s):
        out = {}
        for k in ks:
            for a, b in ((f"LOW_{k}", f"HIGH_{k}"), (f"LOW_{k}", f"RAND_{k}"),
                         (f"LOW_{k}", f"TREND_{k}"), (f"RAND_{k}", f"HIGH_{k}")):
                if a in s and b in s:
                    out[f"{a} - {b}"] = s[a] - s[b]
        return out
    point = skills(np.arange(len(U)))
    rng = np.random.default_rng(seed)
    B = pd.DataFrame([contrasts(skills(rng.integers(0, len(U), len(U)))) for _ in range(n_boot)])
    return point, {k: (float(v), float(B[k].quantile(0.025)), float(B[k].quantile(0.975)))
                   for k, v in contrasts(point).items()}


# --------------------------------------------------------------------------- synthetic demo
def synthetic_fleet(n_units=60, seed=3):
    """Units with a damage channel, a clock channel and a noise channel, lifetimes known.

    `damage` rises to the same end state in every unit, as a channel that tracks wear towards
    a common threshold would (scaling exponent 0); `clock` is elapsed time plus noise of fixed
    scale (exponent 1), so it carries nothing beyond age; `noise` carries nothing.
    """
    rng = np.random.default_rng(seed)
    frames, life, strata = {}, {}, {}
    for u in range(n_units):
        L = int(rng.integers(120, 400)); t = np.arange(L, dtype=float); p = t / (L - 1)
        frames[u] = pd.DataFrame({
            "damage": 10.0 * p ** 2 + rng.normal(0, 0.4, L),
            # noise of fixed scale: a scale that grew with L would leak the lifetime
            "clock": t + rng.normal(0, 5.0, L),
            "noise": rng.normal(0, 1.0, L)})
        life[u] = float(L); strata[u] = u % 2
    return frames, life, strata


# --------------------------------------------------------------------------- C-MAPSS, as in the paper
CM_COLS = ["unit", "cycle"] + [f"op{i}" for i in (1, 2, 3)] + [f"s{i}" for i in range(1, 22)]
CM_SENSORS = [f"s{i}" for i in range(1, 22)]
CM_OPS = ["op1", "op2", "op3"]


def load_cmapss(directory):
    """The four public C-MAPSS training sets, keyed as the paper keys them.

    Unit ids are "FD001_1" ... in FD001 to FD004 file order with units in numeric order; the
    stratum is the sub-dataset. Fold assignment and the fold audit depend on that order.
    """
    raw, life, strata = {}, {}, {}
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        tr = pd.read_csv(Path(directory) / f"train_{fd}.txt", sep=r"\s+", header=None).iloc[:, :26]
        tr.columns = CM_COLS
        for u in sorted(tr.unit.unique()):
            g = tr[tr.unit == u].sort_values("cycle")
            k = f"{fd}_{u}"
            raw[k] = g[CM_SENSORS + CM_OPS].reset_index(drop=True)
            life[k] = float(len(g)); strata[k] = fd
    return raw, life, strata


def cmapss_normaliser(raw, strata):
    """Per-regime z-scoring per sub-dataset, statistics from the training units only.

    Returns normalise(units_fit, units_apply) for `run_benchmark`. Operating settings are
    rounded to define the regime; sensors with no spread in a regime are dropped.
    """
    def normalise(units_fit, units_apply):
        regime = lambda f: f[CM_OPS].round(0).astype(int).astype(str).agg("_".join, axis=1)
        out = {}
        for fd in ("FD001", "FD002", "FD003", "FD004"):
            fit = [k for k in units_fit if strata[k] == fd]
            app = [k for k in units_apply if strata[k] == fd]
            if not fit or not app:
                continue
            pooled = pd.concat([raw[k] for k in fit], ignore_index=True)
            pooled["_r"] = regime(pooled)
            st = pooled.groupby("_r")[CM_SENSORS].agg(["mean", "std"])
            for k in app:
                f = raw[k]; rk = regime(f)
                mu = st.xs("mean", axis=1, level=1).reindex(rk).to_numpy(float)
                sd = st.xs("std", axis=1, level=1).reindex(rk).to_numpy(float)
                sd = np.where((sd > 0) & np.isfinite(sd), sd, np.nan)
                out[k] = pd.DataFrame((f[CM_SENSORS].to_numpy(float) - mu) / sd,
                                      columns=CM_SENSORS).dropna(axis=1, how="all")
        return out
    return normalise


def cmapss_fold_labels(directory, repeats=(0, 1, 2), n_folds=5):
    """The fold-internal labels of the paper's C-MAPSS benchmark, without fitting any model."""
    raw, life, strata = load_cmapss(directory)
    units, norm = list(raw), cmapss_normaliser(raw, strata)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for rep in repeats:
            for fi, test in enumerate(fold_split(units, strata, n_folds, rep)):
                train = [u for u in units if u not in set(test)]
                fr = norm(train, units)
                out.append({"repeat": rep, "fold": fi,
                            "labels": fold_labels({u: fr[u] for u in train}, life, None)})
    return out


def _cmapss_main(directory, fit):
    if not fit:
        for a in cmapss_fold_labels(directory):
            labs = a["labels"]; g = arms_from_labels(labs)
            print(f"shuffle {a['repeat']}, fold {a['fold']}: {len(g['IND'])} indicators, "
                  f"{len(g['CLK'])} clock-like; s6 {labs.get('s6')}, s14 {labs.get('s14')}")
        return 0
    raw, life, strata = load_cmapss(directory)
    oof, _ = run_benchmark(raw, life, strata, n_folds=5, repeats=(0, 1, 2), window=30, stride=2,
                           normalise=cmapss_normaliser(raw, strata), n_draws=20,
                           rank_ks=(3, 5, 7, 9))
    print(score(oof).round(3).to_string(index=False))
    print("IND - CLK (H2):", contrast(oof, "IND", "CLK"))
    print("IND vs age-only boosting (H1b):", skill_vs(oof, "IND"))
    print("single shuffle:", score_single_shuffle(oof)[1])
    print("ranking:", score_ranking(oof)[1])
    return 0


if __name__ == "__main__":
    if "--cmapss" in sys.argv:
        raise SystemExit(_cmapss_main(sys.argv[sys.argv.index("--cmapss") + 1],
                                      "--fit" in sys.argv))
    frames, life, strata = synthetic_fleet()
    oof, audits = run_benchmark(frames, life, strata, n_folds=5, repeats=(0,), window=20,
                                stride=4, n_draws=2, rank_ks=(1,), n_rank_draws=2,
                                progress=lambda m: None)
    print("fold labels (first fold):", audits[0]["labels"])
    sk = score(oof, n_boot=500)
    print(sk[sk.learner == "gbm"].round(3).to_string(index=False))
    s = sk[sk.learner == "gbm"].set_index("arm").skill
    single = score_single_shuffle(oof, n_boot=200)[0]
    print("single-shuffle skills:", {k: round(v, 3) for k, v in single.items()})
    rank = score_ranking(oof, n_boot=200)[0]
    print("ranking skills (k = 1):", {k: round(v, 3) for k, v in rank.items()})
    print("channel nearest a clock, per fold:",
          [ranking_sets(a["bounds"], sorted(a["bounds"]), (1,), 0, 0, 0)[1][2][0] for a in audits])
    ok = (all(np.isfinite(v) for v in single.values()) and all(np.isfinite(v) for v in rank.values())
          and all(a["labels"].get("damage") == "indicator" for a in audits)
          and all(a["labels"].get("clock") in ("clock", "insufficient") for a in audits)
          and s["IND"] > s["CLK"] and s["IND"] > s["AGE_GBM"] and s["IND"] > 0)
    print("\nDEMO PASSED: the damage channel is labelled an indicator in every fold and beats "
          "the clock" if ok else "\nDEMO FAILED")
    raise SystemExit(0 if ok else 1)
