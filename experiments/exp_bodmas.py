"""E6: does the comparison hold on a second corpus with a larger label space?

BODMAS (Yang et al., 2021): static EMBER features (2,381) for PE malware first
seen between Aug. 2019 and Sep. 2020, with family labels. Families with at
least 100 samples are kept (57 families, 51,974 samples). Same scores, same
5% nominal budget, same thresholds-on-calibration rule as exp_deferral.py,
whose functions are imported.

Regimes:
    B1 random   stratified 68/12/20 split (as the main corpus)
    B2 temporal train before 1 Apr. 2020, calibrate on its latest 15%,
                test from 1 Apr. 2020 (includes one family never seen before)
    B3 unseen   one retrain with six families (every 9th by size) removed
                from training and calibration

The classifier is lighter than the main one (200 trees, depth 6) because
2,381 features x 57 classes is expensive on a laptop; the setting is the same
for every regime and every score.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_deferral as ed  # noqa: E402

OUT = Path(__file__).resolve().parent
BOD = Path.home() / "Downloads" / "malware-ai-assistant-archive" / "datasets" / "bodmas" / "BODMAS"
SEED = 42
MIN_FAMILY = 100
HP = dict(n_estimators=200, max_depth=6, learning_rate=0.2, subsample=0.9,
          colsample_bytree=0.5, tree_method="hist", max_bin=128)


def fit(X, y):
    m = xgb.XGBClassifier(**HP, random_state=SEED, n_jobs=8, verbosity=0)
    m.fit(X, y)
    return m


def evaluate(name, m, Xc, yc, Xt, yt, n_classes, unseen=None):
    Pc, Zc = ed.pz(m, Xc)
    Pt, Zt = ed.pz(m, Xt)
    D = ed.Deferral(Pc, Xc, yc, n_classes)
    th = ed.thresholds_on_cal(D.score(Pc, Xc, Zc))
    S = D.score(Pt, Xt, Zt)
    small = sum(1 for n in D.fold_sizes.values() if n < 30)
    res = {"n_cal": int(len(yc)), "n_test": int(len(Xt)), "families": int(n_classes),
           "calibration_folds_below_30": int(small),
           "median_fold": int(np.median(list(D.fold_sizes.values()))), "scores": {}}
    if unseen is None:
        err = S["pred"] != yt
        res["accuracy"] = round(float((~err).mean()), 4)
        res["macro_f1"] = round(float(f1_score(yt, S["pred"], average="macro")), 4)
        res["n_errors"] = int(err.sum())
        target = err
    else:
        target = unseen
        res["n_unseen"] = int(unseen.sum())
    for k in ed.SCORES:
        flag = S[k] > th[k]
        r = {"auroc": round(float(roc_auc_score(target, S[k])), 4),
             "deferred_pct": round(100 * float(flag.mean()), 2),
             "caught_pct": round(100 * float(flag[target].mean()), 1),
             "false_defer_pct": round(100 * float(flag[~target].mean()), 2)}
        if unseen is None:
            r["aurc_x1000"] = round(1000 * ed.aurc(S[k], target), 3)
            r["retained_acc"] = round(float((~target[~flag]).mean()), 4)
        res["scores"][k] = r
    res["ci"] = {f"msp_minus_{k}": ed.boot_auroc_diff(target, S["msp"], S[k])
                 for k in ("cred", "geo", "msp_geo", "energy", "maha", "knn")}
    ed.say(f"--- {name}: " + ", ".join(f"{k}={v}" for k, v in res.items()
                                       if k not in ("scores", "ci")))
    for k in ed.SCORES:
        ed.say(f"  {k:<8} {res['scores'][k]}")
    ed.say("  paired bootstrap AUROC(msp) - AUROC(x): " + ", ".join(
        f"{k} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in res["ci"].items()))
    return res


def main():
    t0 = time.time()
    d = np.load(BOD / "bodmas.npz")
    meta = pd.read_csv(BOD / "bodmas_metadata.csv")
    mal = meta.family.notna().to_numpy()
    vc = meta.family[mal].value_counts()
    keep_fam = vc[vc >= MIN_FAMILY].index
    idx = np.where(mal & meta.family.isin(keep_fam).to_numpy())[0]
    X = d["X"][idx].astype(np.float32)
    fam = meta.family.to_numpy()[idx]
    t = pd.to_datetime(meta.timestamp.to_numpy()[idx], utc=True)
    classes = sorted(keep_fam)
    cid = {c: i for i, c in enumerate(classes)}
    y = np.array([cid[f] for f in fam])
    ed.say(f"BODMAS: {len(y):,} samples, {len(classes)} families (>= {MIN_FAMILY}), {X.shape[1]} features")
    res = {"n": int(len(y)), "families": len(classes), "features": int(X.shape[1])}

    # ---------------------------------------------------------- B1 random
    ia, ite = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED)
    itr, ical = train_test_split(ia, test_size=0.15, stratify=y[ia], random_state=SEED)
    m = fit(X[itr], y[itr])
    res["b1_random"] = evaluate("B1 random", m, X[ical], y[ical], X[ite], y[ite], len(classes))
    res["b1_random"]["n_train"] = int(len(itr))
    ed.say(f"  ({time.time() - t0:.0f}s)")

    # -------------------------------------------------------- B2 temporal
    boundary = pd.Timestamp("2020-04-01", tz="UTC")
    past = np.where(t < boundary)[0]
    fut = np.where(t >= boundary)[0]
    past = past[np.argsort(t[past].values, kind="stable")]
    n_cal = int(round(0.15 * len(past)))
    tr, cal = past[:-n_cal], past[-n_cal:]
    seen = np.unique(y[tr])
    remap = {c: i for i, c in enumerate(seen)}
    # families absent from training cannot be predicted; they stay in the test
    # set with an impossible label so that they count as errors
    yl = lambda a: np.array([remap.get(c, -1) for c in a])
    m2 = fit(X[tr], yl(y[tr]))
    ycal = yl(y[cal])
    res["b2_temporal"] = evaluate("B2 temporal", m2, X[cal], ycal, X[fut], yl(y[fut]), len(seen))
    res["b2_temporal"].update({"n_train": int(len(tr)),
                               "test_families_unseen_in_training": int(len(set(y[fut]) - set(y[tr]))),
                               "test_samples_of_unseen_families": int((yl(y[fut]) == -1).sum())})
    ed.say(f"  ({time.time() - t0:.0f}s)")

    # ---------------------------------------------------------- B3 unseen
    by_size = [cid[c] for c in vc[vc >= MIN_FAMILY].index]  # largest first
    held = by_size[4::9][:6]
    ed.say("B3 held-out families: " + ", ".join(classes[h] for h in held))
    keep_tr = ~np.isin(y[itr], held)
    keep_c = ~np.isin(y[ical], held)
    known = [c for c in range(len(classes)) if c not in held]
    rm = {c: i for i, c in enumerate(known)}
    m3 = fit(X[itr][keep_tr], np.array([rm[c] for c in y[itr][keep_tr]]))
    unseen = np.isin(y[ite], held)
    res["b3_unseen"] = evaluate("B3 unseen", m3, X[ical][keep_c],
                                np.array([rm[c] for c in y[ical][keep_c]]),
                                X[ite], None, len(known), unseen=unseen)
    res["b3_unseen"]["held_out"] = [classes[h] for h in held]
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "bodmas_results.json").write_text(json.dumps(res, indent=1))
    (OUT / "bodmas.log").write_text("\n".join(ed.LOG) + "\n")
    ed.say(f"wrote {OUT / 'bodmas_results.json'} ({res['runtime_s']}s)")


if __name__ == "__main__":
    main()
