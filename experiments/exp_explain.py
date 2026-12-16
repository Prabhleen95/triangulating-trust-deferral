"""E5: explaining deferrals.

Two questions, both answered from the same models and thresholds as
exp_deferral.py (it is imported, not copied):

1. Reason codes. Under the proposed confidence-plus-geometry rule, which
   p-value triggered each deferral: confidence only, geometry only, or both?
   Reported for in distribution (E1), drift (E3) and mimicry (E4).

2. Evidence composition. Exact TreeSHAP contributions (XGBoost pred_contribs)
   for the predicted class, summed by modality block (static PE, behavioural
   summary, engineered ratios, API calls). Compared between answered and
   deferred samples, and, for the family that drift over-defers most (Emotet),
   the features whose contribution differs most between deferred and answered
   correct predictions.

Run from the malware-ai-assistant root:
    .venv/bin/python ~/Downloads/Deferral_Paper/experiments/exp_explain.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_deferral as ed  # noqa: E402

OUT = Path(__file__).resolve().parent
BLOCKS = ("pe_", "bh_", "eng_", "api::")
BLOCK_NAMES = {"pe_": "static PE", "bh_": "behavioural summary",
               "eng_": "engineered ratios", "api::": "API calls"}


def shap_pred_class(model, X, pred, chunk=1500):
    """Exact TreeSHAP for the predicted class, chunked to bound memory."""
    booster = model.get_booster()
    out = np.zeros((len(X), X.shape[1]), dtype=np.float32)
    for i in range(0, len(X), chunk):
        c = booster.predict(xgb.DMatrix(X[i:i + chunk]), pred_contribs=True)
        out[i:i + chunk] = c[np.arange(len(c)), pred[i:i + chunk], :-1]
    return out


def block_shares(phi, names, mask):
    a = np.abs(phi[mask])
    tot = a.sum(1, keepdims=True)
    tot[tot == 0] = 1
    share = a / tot
    res = {}
    for b in BLOCKS:
        cols = np.array([n.startswith(b) for n in names])
        res[BLOCK_NAMES[b]] = round(100 * float(share[:, cols].sum(1).mean()), 2)
    res["mean_total_abs"] = round(float(a.sum(1).mean()), 3)
    res["n"] = int(mask.sum())
    return res


def reason_codes(S, th):
    eps2 = 1 - th["msp_geo"]
    conf = S["p_conf"] < eps2
    geo = S["p_geo"] < eps2
    d = conf | geo
    n = max(int(d.sum()), 1)
    return {"deferred_pct": round(100 * float(d.mean()), 2),
            "confidence_only_pct": round(100 * float((conf & ~geo).sum()) / n, 1),
            "geometry_only_pct": round(100 * float((geo & ~conf).sum()) / n, 1),
            "both_pct": round(100 * float((conf & geo).sum()) / n, 1)}


def score_with_pconf(D, P, X):
    S = D.score(P, X)
    S["p_conf"] = np.array([D._pval(D.conf_fold, -v) for v in P.max(1)])
    return S


def main():
    d = np.load(ed.ROOT / ed.CFG["paths"]["dataset"], allow_pickle=True)
    classes = [str(c) for c in d["class_names"]]
    names = [str(n) for n in d["feature_names"]]
    res = {}

    # ---------------------------------------------------------------- E1
    model = xgb.XGBClassifier()
    model.load_model(str(ed.ROOT / "outputs" / "models" / "fused_xgb.json"))
    Pv = ed.proba_T(model, d["X_val"], ed.T_DEPLOYED)
    D = ed.Deferral(Pv, d["X_val"], d["y_val"], len(classes))
    th = ed.thresholds_on_cal(D.score(Pv, d["X_val"]))
    Pt = ed.proba_T(model, d["X_test"], ed.T_DEPLOYED)
    S = score_with_pconf(D, Pt, d["X_test"])
    res["e1_reasons"] = reason_codes(S, th)
    ed.say(f"E1 reason codes: {res['e1_reasons']}")

    # ---------------------------------------------------------------- E4
    n_tr = len(np.load(ed.ROOT / "data" / "unified_multimodal" / "split_sha256.npz",
                       allow_pickle=True)["trainf_sha"])
    Xtr, ytr = d["X_train"][:n_tr], d["y_train"][:n_tr]
    api = np.array([n.startswith("api::") for n in names])
    mu = np.vstack([Xtr[ytr == c][:, api].mean(0) for c in range(len(classes))])
    target = np.linalg.norm(mu[:, None] - mu[None], axis=2).argmax(1)
    res["e4_reasons"] = {}
    for a in (0.5, 1.0, 2.0):
        X = d["X_test"].copy()
        X[:, api] += a * np.maximum(mu[target[d["y_test"]]], 0.0)
        S4 = score_with_pconf(D, ed.proba_T(model, X, ed.T_DEPLOYED), X)
        res["e4_reasons"][str(a)] = reason_codes(S4, th)
        ed.say(f"E4 alpha={a} reason codes: {res['e4_reasons'][str(a)]}")

    # ---------------------------------------------------------------- E3
    X, y, dates = ed.load_real_rows(d)
    boundary = np.datetime64("2019-01-01")
    past = np.where(dates < boundary)[0]
    fut = np.where(dates >= boundary)[0]
    past = past[np.argsort(dates[past], kind="stable")]
    n_cal = int(round(0.15 * len(past)))
    tr, cal = past[:-n_cal], past[-n_cal:]
    m3 = ed.fit_xgb(X[tr], y[tr], len(classes))
    Pc = ed.proba_T(m3, X[cal])
    D3 = ed.Deferral(Pc, X[cal], y[cal], len(classes))
    th3 = ed.thresholds_on_cal(D3.score(Pc, X[cal]))
    Pt3 = ed.proba_T(m3, X[fut])
    S3 = score_with_pconf(D3, Pt3, X[fut])
    res["e3_reasons"] = reason_codes(S3, th3)
    ed.say(f"E3 reason codes: {res['e3_reasons']}")

    yt = y[fut]
    pred = S3["pred"]
    err = pred != yt
    defer = S3["msp_geo"] > th3["msp_geo"]
    phi = shap_pred_class(m3, X[fut], pred)
    groups = {"answered, correct": ~defer & ~err, "answered, wrong (silent)": ~defer & err,
              "deferred, correct": defer & ~err, "deferred, wrong": defer & err}
    res["e3_blocks"] = {g: block_shares(phi, names, m) for g, m in groups.items()}
    for g, v in res["e3_blocks"].items():
        ed.say(f"E3 {g:<26} {v}")

    # calibration-period reference for the same model
    phic = shap_pred_class(m3, X[cal], Pc.argmax(1))
    res["e3_blocks"]["calibration (late 2018)"] = block_shares(
        phic, names, Pc.argmax(1) == y[cal])
    ed.say(f"E3 calibration reference      {res['e3_blocks']['calibration (late 2018)']}")

    # Emotet: what separates deferred-correct from answered-correct?
    emo = classes.index("Emotet")
    k_def = (yt == emo) & (pred == emo) & defer
    k_ans = (yt == emo) & (pred == emo) & ~defer
    diff = phi[k_def].mean(0) - phi[k_ans].mean(0)
    order = np.argsort(diff)
    raw = X[fut]
    top = []
    for j in order[:6]:
        top.append({"feature": names[j],
                    "mean_shap_deferred": round(float(phi[k_def, j].mean()), 3),
                    "mean_shap_answered": round(float(phi[k_ans, j].mean()), 3),
                    "mean_value_deferred_z": round(float(raw[k_def, j].mean()), 3),
                    "mean_value_answered_z": round(float(raw[k_ans, j].mean()), 3)})
    res["emotet"] = {"n_deferred_correct": int(k_def.sum()), "n_answered_correct": int(k_ans.sum()),
                     "mean_conf_deferred": round(float(S3["conf"][k_def].mean()), 4),
                     "mean_conf_answered": round(float(S3["conf"][k_ans].mean()), 4),
                     "top_features_lowering_support": top,
                     "total_support_deferred": round(float(phi[k_def].sum(1).mean()), 3),
                     "total_support_answered": round(float(phi[k_ans].sum(1).mean()), 3)}
    ed.say(f"Emotet: {json.dumps(res['emotet'], indent=1)}")

    (OUT / "explain_results.json").write_text(json.dumps(res, indent=1))
    (OUT / "explain.log").write_text("\n".join(ed.LOG) + "\n")
    ed.say(f"wrote {OUT / 'explain_results.json'}")


if __name__ == "__main__":
    main()
