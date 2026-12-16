"""Deferral experiments for the journal paper.

Question: when should a malware family classifier decline to name a family?
Every number in the paper comes from this script's JSON output.

Scores compared (all oriented so that HIGHER means "defer"):
    msp        1 - max softmax probability
    margin     -(p1 - p2)
    entropy    Shannon entropy of the class distribution
    cred       1 - conformal credibility, nonconformity = -p(y_hat | x)
               (Transcend construction: correctly classified calibration samples
               of the predicted family only)
    geo        1 - conformal p-value of the Euclidean distance to the predicted
               family's centroid in a space standardised on the calibration split
    energy     negative log-sum-exp of the raw class margins (Liu et al., 2020)
    maha       conformal p-value of the minimum Mahalanobis distance to any
               family mean, tied Ledoit-Wolf covariance (Lee et al., 2018)
    knn        conformal p-value of the distance to the 10th nearest correctly
               classified calibration sample, L2-normalised (Sun et al., 2022)
    energy, maha and knn were added after reviewer-style literature checks;
    they are baselines, not candidates for the proposed rule.
    dual       1 - min(p_cred, p_geo)     class-conditional credibility + geometry
    msp_geo    1 - min(p_msp, p_geo)      class-AGNOSTIC confidence p-value + geometry.
               Added after E1, E3 and E4 had been run and before E2 was run,
               because E1 and E3 showed class-conditional credibility losing to
               plain confidence; E2 is therefore its only unseen evaluation.

Experiments:
    E1  in distribution: deployed model, validation split = calibration,
        test split = evaluation; risk-coverage and AURC for every score.
    E2  leave-one-family-out: ten retrains, each deleting one family from
        training and calibration; AUROC of unseen-vs-known and detection at a
        5% nominal false-deferral rate set on the calibration split.
    E3  temporal: train on samples dated before 1 Jan 2019, calibrate on the
        most recent 15% of that period, test on 2019 and later.
    E4  mimicry: additive attack towards the most dissimilar family's mean API
        profile; silent evasion under each deferral rule.

Run from the malware-ai-assistant root:
    .venv/bin/python ~/Downloads/Deferral_Paper/experiments/exp_deferral.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path.home() / "Downloads" / "malware-ai-assistant"
OUT = Path(__file__).resolve().parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
SVC = yaml.safe_load((ROOT / "backend" / "service.yaml").read_text())
SEED = CFG["seed"]
T_DEPLOYED = float(SVC["calibration"]["temperature"])
TAU_CONF = float(SVC["decision"]["review_threshold"])      # 0.60
TAU_MARGIN = float(SVC["decision"]["open_set_margin"])     # 0.15
NOMINAL = 0.05                                             # false-deferral target
SCORES = ["msp", "margin", "entropy", "energy", "cred", "geo", "maha", "knn", "dual", "msp_geo"]
K_NN = 10

LOG: list[str] = []


def say(s=""):
    print(s, flush=True)
    LOG.append(str(s))


# ----------------------------------------------------------------- model
def fit_xgb(X, y, n_classes):
    hp = dict(CFG["model"]["xgboost"])
    hp.pop("eval_metric", None)
    m = xgb.XGBClassifier(**hp, random_state=SEED, n_jobs=8, verbosity=0)
    m.fit(X, y)
    return m


def proba_T(model, X, T=1.0):
    z = np.asarray(model.predict(X, output_margin=True), dtype=float) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def margins_T(model, X, T=1.0):
    return np.asarray(model.predict(X, output_margin=True), dtype=float) / T


def pz(model, X, T=1.0):
    """Probabilities and raw margins together."""
    Zm = margins_T(model, X, T)
    z = Zm - Zm.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True), Zm


# ------------------------------------------------------- deferral scores
class Deferral:
    """Fitted on a calibration split; scores any later arrival."""

    def __init__(self, P_cal, X_cal, y_cal, n_classes):
        pred = P_cal.argmax(1)
        ok = pred == y_cal
        self.n_classes = n_classes
        self.alpha_folds = {c: np.sort(-P_cal[(pred == c) & ok, c]) for c in range(n_classes)}
        self.mu = X_cal.mean(0)
        sd = X_cal.std(0)
        sd[sd < 1e-9] = 1.0
        self.sd = sd
        Z = (X_cal - self.mu) / sd
        self.cent, self.dist_folds = {}, {}
        for c in range(n_classes):
            k = (pred == c) & ok
            if k.sum() < 5:
                continue
            self.cent[c] = Z[k].mean(0)
            self.dist_folds[c] = np.sort(np.linalg.norm(Z[k] - self.cent[c], axis=1))
        self.fold_sizes = {c: int(len(f)) for c, f in self.alpha_folds.items()}
        # class-agnostic fold: confidence of every correctly classified sample
        self.conf_fold = np.sort(-P_cal.max(1)[ok])
        # Mahalanobis: tied shrinkage covariance over correct calibration rows
        Zok, pok = Z[ok], pred[ok]
        self.maha_means = np.vstack([Zok[pok == c].mean(0) if (pok == c).any()
                                     else np.full(Z.shape[1], np.inf) for c in range(n_classes)])
        resid = Zok - self.maha_means[pok]
        self.prec = LedoitWolf().fit(resid).precision_
        self.maha_fold = np.sort(self._maha(Zok))
        # kNN on L2-normalised standardised rows (Sun et al., 2022)
        self.knn_ref = self._l2(Zok)
        self.nn = NearestNeighbors(n_neighbors=K_NN + 1).fit(self.knn_ref)
        dist, _ = self.nn.kneighbors(self.knn_ref)
        self.knn_fold = np.sort(dist[:, K_NN])  # column 0 is the row itself

    @staticmethod
    def _l2(Z):
        n = np.linalg.norm(Z, axis=1, keepdims=True)
        n[n == 0] = 1
        return Z / n

    def _maha(self, Z):
        out = np.full(len(Z), np.inf)
        ZP = Z @ self.prec
        zpz = np.einsum("ij,ij->i", ZP, Z)
        for m in self.maha_means:
            if not np.isfinite(m).all():
                continue
            d = zpz - 2 * ZP @ m + m @ self.prec @ m
            out = np.minimum(out, d)
        return out

    def _pvals(self, fold, a):
        n_ge = len(fold) - np.searchsorted(fold, a, side="left")
        return (n_ge + 1.0) / (len(fold) + 1.0)

    @staticmethod
    def _pval(fold, a):
        # smoothed conformal p-value: share of calibration nonconformities >= a
        if fold is None or len(fold) == 0:
            return 1.0
        n_ge = len(fold) - np.searchsorted(fold, a, side="left")
        return (n_ge + 1.0) / (len(fold) + 1.0)

    def score(self, P, X, Zm=None):
        """Zm: raw (temperature-scaled) class margins, needed for energy."""
        pred = P.argmax(1)
        srt = np.sort(P, axis=1)
        p_cred = np.array([self._pval(self.alpha_folds.get(int(c)), -P[i, c])
                           for i, c in enumerate(pred)])
        Z = (X - self.mu) / self.sd
        dist = np.zeros(len(X))
        p_geo = np.ones(len(X))
        for i, c in enumerate(pred):
            c = int(c)
            if c in self.cent:
                dist[i] = float(np.linalg.norm(Z[i] - self.cent[c]))
                p_geo[i] = self._pval(self.dist_folds[c], dist[i])
        p_msp = np.array([self._pval(self.conf_fold, -v) for v in srt[:, -1]])
        ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
        if Zm is None:
            energy = np.full(len(P), np.nan)
        else:
            mx = Zm.max(1, keepdims=True)
            energy = -(mx[:, 0] + np.log(np.exp(Zm - mx).sum(1)))
        p_maha = self._pvals(self.maha_fold, self._maha(Z))
        dist, _ = self.nn.kneighbors(self._l2(Z), n_neighbors=K_NN)
        p_knn = self._pvals(self.knn_fold, dist[:, K_NN - 1])
        return {
            "pred": pred,
            "conf": srt[:, -1],
            "marg": srt[:, -1] - srt[:, -2],
            "p_cred": p_cred,
            "p_geo": p_geo,
            "msp": 1 - srt[:, -1],
            "margin": -(srt[:, -1] - srt[:, -2]),
            "entropy": ent,
            "cred": 1 - p_cred,
            "geo": 1 - p_geo,
            "energy": energy,
            "maha": 1 - p_maha,
            "knn": 1 - p_knn,
            "dual": 1 - np.minimum(p_cred, p_geo),
            "msp_geo": 1 - np.minimum(p_msp, p_geo),
        }


def thresholds_on_cal(S_cal):
    """Per-score threshold giving a NOMINAL false-deferral rate on calibration.

    The conformal scores have a threshold by construction (p < NOMINAL); the
    heuristic ones get theirs from the calibration quantile, so every score is
    held to the same budget chosen before the test data is seen.
    """
    th = {}
    for s in ["msp", "margin", "entropy", "energy"]:
        th[s] = float(np.quantile(S_cal[s], 1 - NOMINAL))
    th["cred"] = 1 - NOMINAL
    th["geo"] = 1 - NOMINAL
    th["maha"] = 1 - NOMINAL
    th["knn"] = 1 - NOMINAL
    # min of two p-values: Bonferroni keeps the combined rule at the nominal level
    th["dual"] = 1 - NOMINAL / 2
    th["msp_geo"] = 1 - NOMINAL / 2
    return th


def aurc(score, err):
    """Area under the risk-coverage curve (lower is better)."""
    order = np.argsort(score, kind="stable")  # most confident first
    e = err[order].astype(float)
    risk = np.cumsum(e) / np.arange(1, len(e) + 1)
    return float(risk.mean())


def boot_auroc_diff(target, a, b, B=1000, seed=SEED):
    """Paired bootstrap of AUROC(a) - AUROC(b) on the same samples.

    Returns the point difference and a percentile 95% interval. Resamples
    that contain only one class are skipped.
    """
    rng = np.random.default_rng(seed)
    n = len(target)
    point = roc_auc_score(target, a) - roc_auc_score(target, b)
    diffs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        t = target[i]
        if t.all() or not t.any():
            continue
        diffs.append(roc_auc_score(t, a[i]) - roc_auc_score(t, b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": round(float(point), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def at_budget(score, err, y, pred, frac):
    """Defer the top `frac` by score; report what is left and what was caught."""
    k = int(round(frac * len(score)))
    order = np.argsort(-score, kind="stable")
    defer = np.zeros(len(score), bool)
    defer[order[:k]] = True
    keep = ~defer
    return {
        "deferred_pct": round(100 * defer.mean(), 2),
        "retained_acc": round(float((pred[keep] == y[keep]).mean()), 4),
        "retained_macro_f1": round(float(f1_score(y[keep], pred[keep], average="macro")), 4),
        "errors_caught_pct": round(100 * float(err[defer].sum() / max(err.sum(), 1)), 1),
    }


# ============================================================ experiments
def e1_in_distribution(d, classes):
    say("=" * 78)
    say("E1  In distribution: deployed model, calibration = validation split")
    say("=" * 78)
    model = xgb.XGBClassifier()
    model.load_model(str(ROOT / "outputs" / "models" / "fused_xgb.json"))
    Pv, Zv = pz(model, d["X_val"], T_DEPLOYED)
    Pt, Zt = pz(model, d["X_test"], T_DEPLOYED)
    D = Deferral(Pv, d["X_val"], d["y_val"], len(classes))
    S = D.score(Pt, d["X_test"], Zt)
    Sv = D.score(Pv, d["X_val"], Zv)
    y = d["y_test"]
    err = S["pred"] != y
    th = thresholds_on_cal(Sv)
    res = {"n_test": int(len(y)), "n_errors": int(err.sum()),
           "accuracy": round(float((~err).mean()), 4),
           "macro_f1": round(float(f1_score(y, S["pred"], average="macro")), 4),
           "fold_sizes": {classes[c]: n for c, n in D.fold_sizes.items()},
           "scores": {}}
    say(f"accuracy {res['accuracy']}  macro-F1 {res['macro_f1']}  errors {res['n_errors']}")
    say(f"{'score':<8} {'AURCx1e3':>9} {'AUROC(err)':>11} | at 2%: caught  ret.acc | "
        f"at 5%: caught  ret.acc | nominal-5% rule: deferred caught")
    for s in SCORES:
        b2 = at_budget(S[s], err, y, S["pred"], 0.02)
        b5 = at_budget(S[s], err, y, S["pred"], 0.05)
        rule = S[s] > th[s]
        r = {
            "aurc_x1000": round(1000 * aurc(S[s], err), 3),
            "auroc_error": round(float(roc_auc_score(err, S[s])), 4),
            "budget_2pct": b2, "budget_5pct": b5,
            "rule_deferred_pct": round(100 * float(rule.mean()), 2),
            "rule_errors_caught_pct": round(100 * float(err[rule].sum() / err.sum()), 1),
            "rule_retained_acc": round(float((~err[~rule]).mean()), 4),
        }
        res["scores"][s] = r
        say(f"{s:<8} {r['aurc_x1000']:>9.3f} {r['auroc_error']:>11.4f} | "
            f"{b2['errors_caught_pct']:>12.1f}% {b2['retained_acc']:.4f} | "
            f"{b5['errors_caught_pct']:>12.1f}% {b5['retained_acc']:.4f} | "
            f"{r['rule_deferred_pct']:>6.2f}% {r['rule_errors_caught_pct']:>6.1f}%")
    # the deployed EX5/EX7 rule, for reference
    ex = (S["conf"] < TAU_CONF) | (S["marg"] < TAU_MARGIN)
    res["deployed_rule"] = {
        "deferred_pct": round(100 * float(ex.mean()), 2),
        "errors_caught_pct": round(100 * float(err[ex].sum() / err.sum()), 1)}
    res["ci"] = {f"msp_minus_{k}": boot_auroc_diff(err, S["msp"], S[k]) for k in ("cred", "geo", "msp_geo", "energy", "maha", "knn")}
    say("paired bootstrap AUROC(msp) - AUROC(x): " + ", ".join(
        f"{k} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in res["ci"].items()))
    say(f"deployed conf<{TAU_CONF} or margin<{TAU_MARGIN}: defers "
        f"{res['deployed_rule']['deferred_pct']}%, catches {res['deployed_rule']['errors_caught_pct']}% of errors")
    # risk-coverage curves for the figure
    curves = {}
    for s in SCORES:
        order = np.argsort(S[s], kind="stable")
        e = err[order].astype(float)
        risk = np.cumsum(e) / np.arange(1, len(e) + 1)
        idx = np.linspace(len(e) * 0.80, len(e) - 1, 60).astype(int)
        curves[s] = {"coverage": [round((i + 1) / len(e), 4) for i in idx],
                     "risk": [round(float(risk[i]), 5) for i in idx]}
    res["curves"] = curves
    return res


def e2_leave_one_family_out(d, classes):
    say()
    say("=" * 78)
    say("E2  Leave-one-family-out: ten retrains, unseen family vs known families")
    say("=" * 78)
    n = len(classes)
    rows = []
    for hold in range(n):
        t0 = time.time()
        keep_tr = d["y_train"] != hold
        keep_v = d["y_val"] != hold
        others = [c for c in range(n) if c != hold]
        remap = {c: i for i, c in enumerate(others)}
        ytr = np.array([remap[c] for c in d["y_train"][keep_tr]])
        yv = np.array([remap[c] for c in d["y_val"][keep_v]])
        m = fit_xgb(d["X_train"][keep_tr], ytr, n - 1)
        Pv, Zv = pz(m, d["X_val"][keep_v])
        Pt, Zt = pz(m, d["X_test"])
        D = Deferral(Pv, d["X_val"][keep_v], yv, n - 1)
        Sv = D.score(Pv, d["X_val"][keep_v], Zv)
        S = D.score(Pt, d["X_test"], Zt)
        th = thresholds_on_cal(Sv)
        unseen = d["y_test"] == hold
        row = {"family": classes[hold], "n_unseen": int(unseen.sum())}
        for s in SCORES:
            row[f"auroc_{s}"] = round(float(roc_auc_score(unseen, S[s])), 4)
            f = S[s] > th[s]
            row[f"tpr_{s}"] = round(100 * float(f[unseen].mean()), 2)
            row[f"fpr_{s}"] = round(100 * float(f[~unseen].mean()), 2)
        for k in ("cred", "msp_geo", "geo", "energy", "maha", "knn"):
            ci = boot_auroc_diff(unseen, S["msp"], S[k], B=500)
            row[f"ci_msp_minus_{k}"] = ci
        row["mean_conf_unseen"] = round(float(S["conf"][unseen].mean()), 4)
        row["share_conf_ge_0.9_unseen"] = round(100 * float((S["conf"][unseen] >= 0.9).mean()), 1)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        say(f"{classes[hold]:<9} n={row['n_unseen']:>5}  AUROC msp {row['auroc_msp']:.3f} "
            f"cred {row['auroc_cred']:.3f} geo {row['auroc_geo']:.3f} dual {row['auroc_dual']:.3f} "
            f"msp_geo {row['auroc_msp_geo']:.3f} | "
            f"TPR@5% msp {row['tpr_msp']:>5.1f} cred {row['tpr_cred']:>5.1f} "
            f"geo {row['tpr_geo']:>5.1f} dual {row['tpr_dual']:>5.1f} msp_geo {row['tpr_msp_geo']:>5.1f} "
            f"| FPR dual {row['fpr_dual']:.1f} msp_geo {row['fpr_msp_geo']:.1f} "
            f"| conf>=0.9 {row['share_conf_ge_0.9_unseen']:.0f}%  ({row['seconds']}s)")
    summary = {}
    for s in SCORES:
        summary[s] = {
            "mean_auroc": round(float(np.mean([r[f"auroc_{s}"] for r in rows])), 4),
            "min_auroc": round(float(np.min([r[f"auroc_{s}"] for r in rows])), 4),
            "mean_tpr": round(float(np.mean([r[f"tpr_{s}"] for r in rows])), 2),
            "mean_fpr": round(float(np.mean([r[f"fpr_{s}"] for r in rows])), 2),
            "weighted_tpr": round(float(np.average([r[f"tpr_{s}"] for r in rows],
                                                   weights=[r["n_unseen"] for r in rows])), 2),
        }
        say(f"MEAN {s:<8} AUROC {summary[s]['mean_auroc']:.4f} (min {summary[s]['min_auroc']:.4f})"
            f"  TPR {summary[s]['mean_tpr']:.1f}%  FPR {summary[s]['mean_fpr']:.2f}%")
    sig = {}
    for k in ("cred", "msp_geo", "geo", "energy", "maha", "knn"):
        c = [r[f"ci_msp_minus_{k}"] for r in rows]
        sig[k] = {"msp_better": sum(x["lo"] > 0 for x in c),
                  "msp_worse": sum(x["hi"] < 0 for x in c),
                  "undecided": sum(x["lo"] <= 0 <= x["hi"] for x in c)}
        say(f"families where 95% CI of AUROC(msp)-AUROC({k}) is >0: {sig[k]['msp_better']}, "
            f"<0: {sig[k]['msp_worse']}, spans 0: {sig[k]['undecided']}")
    return {"rows": rows, "summary": summary, "ci_counts": sig}


def load_real_rows(d):
    """All 35,225 real samples with their collection dates.

    SMOTE (imbalanced-learn) returns the original rows first, so the first
    len(trainf_sha) rows of X_train are the real training samples; their labels
    are checked against public_labels.csv before anything is used.
    """
    s = np.load(ROOT / "data" / "unified_multimodal" / "split_sha256.npz", allow_pickle=True)
    lab = pd.read_csv(ROOT / "data" / "avast_ctu" / "public_labels.csv").set_index("sha256")
    classes = [str(c) for c in d["class_names"]]
    n_tr = len(s["trainf_sha"])
    X = np.vstack([d["X_train"][:n_tr], d["X_val"], d["X_test"]])
    y = np.concatenate([d["y_train"][:n_tr], d["y_val"], d["y_test"]])
    sha = np.concatenate([s["trainf_sha"], s["val_sha"], s["test_sha"]])
    fam = lab.loc[sha, "classification_family"].to_numpy()
    if not all(fam[i] == classes[y[i]] for i in range(len(y))):
        raise SystemExit("label check failed: sha256 join does not match the stored labels")
    dates = pd.to_datetime(lab.loc[sha, "date"].to_numpy())
    return X, y, np.asarray(dates)


def e3_temporal(d, classes):
    say()
    say("=" * 78)
    say("E3  Temporal: train < 2019-01-01, calibrate on the latest 15% of it, test >= 2019")
    say("=" * 78)
    X, y, dates = load_real_rows(d)
    boundary = np.datetime64("2019-01-01")
    past = np.where(dates < boundary)[0]
    future = np.where(dates >= boundary)[0]
    past = past[np.argsort(dates[past], kind="stable")]
    n_cal = int(round(0.15 * len(past)))
    tr, cal = past[:-n_cal], past[-n_cal:]
    say(f"real rows {len(y):,}: train {len(tr):,}  calibration {len(cal):,}  test {len(future):,}")
    say(f"calibration window {str(dates[cal].min())[:10]} .. {str(dates[cal].max())[:10]}")
    m = fit_xgb(X[tr], y[tr], len(classes))
    Pc, Zc = pz(m, X[cal])
    Pt, Zt = pz(m, X[future])
    D = Deferral(Pc, X[cal], y[cal], len(classes))
    Sc = D.score(Pc, X[cal], Zc)
    S = D.score(Pt, X[future], Zt)
    yt = y[future]
    err = S["pred"] != yt
    th = thresholds_on_cal(Sc)
    res = {"n_train": int(len(tr)), "n_cal": int(len(cal)), "n_test": int(len(future)),
           "accuracy": round(float((~err).mean()), 4),
           "macro_f1": round(float(f1_score(yt, S["pred"], average="macro")), 4),
           "n_errors": int(err.sum()), "scores": {}}
    say(f"no deferral: accuracy {res['accuracy']}  macro-F1 {res['macro_f1']}  errors {res['n_errors']:,}")
    say(f"{'score':<8} {'AURCx1e3':>9} {'AUROC':>7} | rule: deferred  caught  ret.acc ret.mF1 | "
        f"at 10%: caught ret.acc | at 25%: caught ret.acc")
    for s in SCORES:
        rule = S[s] > th[s]
        keep = ~rule
        r = {
            "aurc_x1000": round(1000 * aurc(S[s], err), 3),
            "auroc_error": round(float(roc_auc_score(err, S[s])), 4),
            "rule_deferred_pct": round(100 * float(rule.mean()), 2),
            "rule_errors_caught_pct": round(100 * float(err[rule].sum() / err.sum()), 1),
            "rule_retained_acc": round(float((~err[keep]).mean()), 4),
            "rule_retained_macro_f1": round(float(f1_score(yt[keep], S["pred"][keep], average="macro")), 4),
            "budget_10pct": at_budget(S[s], err, yt, S["pred"], 0.10),
            "budget_25pct": at_budget(S[s], err, yt, S["pred"], 0.25),
        }
        res["scores"][s] = r
        say(f"{s:<8} {r['aurc_x1000']:>9.2f} {r['auroc_error']:>7.4f} | "
            f"{r['rule_deferred_pct']:>13.2f}% {r['rule_errors_caught_pct']:>6.1f}% "
            f"{r['rule_retained_acc']:.4f} {r['rule_retained_macro_f1']:.4f} | "
            f"{r['budget_10pct']['errors_caught_pct']:>6.1f}% {r['budget_10pct']['retained_acc']:.4f} | "
            f"{r['budget_25pct']['errors_caught_pct']:>6.1f}% {r['budget_25pct']['retained_acc']:.4f}")
    ex = (S["conf"] < TAU_CONF) | (S["marg"] < TAU_MARGIN)
    res["deployed_rule"] = {
        "deferred_pct": round(100 * float(ex.mean()), 2),
        "errors_caught_pct": round(100 * float(err[ex].sum() / err.sum()), 1),
        "retained_acc": round(float((~err[~ex]).mean()), 4)}
    res["ci"] = {f"msp_minus_{k}": boot_auroc_diff(err, S["msp"], S[k]) for k in ("cred", "geo", "msp_geo", "energy", "maha", "knn")}
    say("paired bootstrap AUROC(msp) - AUROC(x): " + ", ".join(
        f"{k} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in res["ci"].items()))
    curves = {}
    for s in SCORES:
        order = np.argsort(S[s], kind="stable")
        e = err[order].astype(float)
        risk = np.cumsum(e) / np.arange(1, len(e) + 1)
        idx = np.linspace(len(e) * 0.30, len(e) - 1, 80).astype(int)
        curves[s] = {"coverage": [round((i + 1) / len(e), 4) for i in idx],
                     "risk": [round(float(risk[i]), 5) for i in idx]}
    res["curves"] = curves
    say(f"deployed conf<{TAU_CONF} or margin<{TAU_MARGIN}: defers {res['deployed_rule']['deferred_pct']}%, "
        f"catches {res['deployed_rule']['errors_caught_pct']}%, retained acc {res['deployed_rule']['retained_acc']}")
    # per family: does deferral go where the drift is?
    fam = []
    rule = S["dual"] > th["dual"]
    for c, name in enumerate(classes):
        k = yt == c
        if k.sum() == 0:
            continue
        fam.append({
            "family": name, "n": int(k.sum()),
            "f1": round(float(f1_score(yt == c, S["pred"] == c)), 3),
            "error_pct": round(100 * float(err[k].mean()), 1),
            "deferred_dual_pct": round(100 * float(rule[k].mean()), 1),
            "deferred_msp_pct": round(100 * float((S["msp"] > th["msp"])[k].mean()), 1),
            "deferred_cred_pct": round(100 * float((S["cred"] > th["cred"])[k].mean()), 1),
            "deferred_msp_geo_pct": round(100 * float((S["msp_geo"] > th["msp_geo"])[k].mean()), 1),
        })
    fam.sort(key=lambda r: r["f1"])
    res["per_family"] = fam
    say("per family (sorted by F1): family n F1 err% | deferred dual% msp% cred% msp_geo%")
    for r in fam:
        say(f"  {r['family']:<9} {r['n']:>6} {r['f1']:.3f} {r['error_pct']:>5.1f} | "
            f"{r['deferred_dual_pct']:>5.1f} {r['deferred_msp_pct']:>5.1f} "
            f"{r['deferred_cred_pct']:>5.1f} {r['deferred_msp_geo_pct']:>5.1f}")
    fd = np.array([r["deferred_dual_pct"] for r in fam])
    fe = np.array([r["error_pct"] for r in fam])
    res["per_family_spearman_err_vs_defer"] = round(float(pd.Series(fe).corr(pd.Series(fd), method="spearman")), 3)
    res["per_family_spearman"] = {k: round(float(pd.Series(fe).corr(pd.Series(
        [r[f"deferred_{k}_pct"] for r in fam]), method="spearman")), 3) for k in ("msp", "cred", "dual", "msp_geo")}
    say(f"Spearman(per-family error rate, dual deferral rate) = {res['per_family_spearman_err_vs_defer']}")
    # conformal validity: the nominal rate is a promise about exchangeable data;
    # under drift the observed deferral rate on CORRECT predictions shows the break
    res["deferral_on_correct_pct"] = {s: round(100 * float((S[s] > th[s])[~err].mean()), 2) for s in SCORES}
    say("deferral rate among correct predictions (nominal 5%): " +
        ", ".join(f"{s} {v}%" for s, v in res["deferral_on_correct_pct"].items()))
    return res


def e4_mimicry(d, classes, feature_names):
    say()
    say("=" * 78)
    say("E4  Mimicry towards the most dissimilar family (additive, API block only)")
    say("=" * 78)
    model = xgb.XGBClassifier()
    model.load_model(str(ROOT / "outputs" / "models" / "fused_xgb.json"))
    n_tr = len(np.load(ROOT / "data" / "unified_multimodal" / "split_sha256.npz",
                       allow_pickle=True)["trainf_sha"])
    Xtr, ytr = d["X_train"][:n_tr], d["y_train"][:n_tr]
    api = np.array([str(f).startswith("api::") for f in feature_names])
    mu = np.vstack([Xtr[ytr == c][:, api].mean(0) for c in range(len(classes))])
    dist = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
    target = dist.argmax(1)
    Pv, Zv = pz(model, d["X_val"], T_DEPLOYED)
    D = Deferral(Pv, d["X_val"], d["y_val"], len(classes))
    Sv = D.score(Pv, d["X_val"], Zv)
    th = thresholds_on_cal(Sv)
    X0, y = d["X_test"], d["y_test"]
    rows = []
    say(f"{'alpha':>5} {'acc':>6} | silent evasion: deployed  msp   cred   geo   dual | "
        f"deferred: deployed msp cred geo dual")
    for a in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
        X = X0.copy()
        X[:, api] = X[:, api] + a * np.maximum(mu[target[y]], 0.0)
        P, Zm = pz(model, X, T_DEPLOYED)
        S = D.score(P, X, Zm)
        err = S["pred"] != y
        flags = {"deployed": (S["conf"] < TAU_CONF) | (S["marg"] < TAU_MARGIN)}
        for s in ["msp", "energy", "cred", "geo", "maha", "knn", "dual", "msp_geo"]:
            flags[s] = S[s] > th[s]
        row = {"alpha": a, "accuracy": round(float((~err).mean()), 4),
               "macro_f1": round(float(f1_score(y, S["pred"], average="macro")), 4),
               "hit_target_pct": round(100 * float((S["pred"] == target[y]).mean()), 1)}
        for k, f in flags.items():
            row[f"silent_{k}"] = round(100 * float((err & ~f).mean()), 2)
            row[f"deferred_{k}"] = round(100 * float(f.mean()), 2)
        row["mean_conf"] = round(float(S["conf"].mean()), 4)
        rows.append(row)
        say(f"{a:>5} {row['accuracy']:.4f} | {row['silent_deployed']:>14.2f} {row['silent_msp']:>5.2f} "
            f"{row['silent_cred']:>6.2f} {row['silent_geo']:>5.2f} {row['silent_dual']:>5.2f} | "
            f"{row['deferred_deployed']:>8.2f} {row['deferred_msp']:>5.2f} {row['deferred_cred']:>5.2f} "
            f"{row['deferred_geo']:>5.2f} {row['deferred_dual']:>5.2f} | msp_geo silent "
            f"{row['silent_msp_geo']:.2f} deferred {row['deferred_msp_geo']:.2f}  (-> target {row['hit_target_pct']}%)")
    return {"targets": {classes[c]: classes[t] for c, t in enumerate(target)}, "rows": rows}


def main():
    d = np.load(ROOT / CFG["paths"]["dataset"], allow_pickle=True)
    classes = [str(c) for c in d["class_names"]]
    only = set(sys.argv[1:]) or {"e1", "e2", "e3", "e4"}
    path = OUT / "deferral_results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    if "e1" in only:
        res["e1"] = e1_in_distribution(d, classes)
    if "e3" in only:
        res["e3"] = e3_temporal(d, classes)
    if "e4" in only:
        res["e4"] = e4_mimicry(d, classes, d["feature_names"])
    if "e2" in only:
        res["e2"] = e2_leave_one_family_out(d, classes)
    res["meta"] = {"seed": SEED, "nominal_false_deferral": NOMINAL, "T_deployed": T_DEPLOYED,
                   "tau_conf": TAU_CONF, "tau_margin": TAU_MARGIN,
                   "runtime_s": round(time.time() - t0, 1)}
    path.write_text(json.dumps(res, indent=1))
    (OUT / f"deferral_{'_'.join(sorted(only))}.log").write_text("\n".join(LOG) + "\n")
    say(f"\nwrote {path}")


if __name__ == "__main__":
    main()
