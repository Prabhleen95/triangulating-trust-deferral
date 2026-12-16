"""Seed stability for E1 and E3: retrain the classifier with five seeds and
recompute every deferral score. E1 retrains the deployed configuration on the
deployed (SMOTE-augmented) training matrix instead of loading the saved model;
seed 42 is the one reported in the paper. Temperature T of the deployed model is
used for all seeds, so MSP rankings are unaffected and energy is comparable."""
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_deferral as ed

SEEDS = [42, 7, 123, 2024, 31337]
OUT = Path(__file__).resolve().parent / "seed_results.json"


def run(S, err, th):
    out = {}
    for k in ed.SCORES:
        flag = S[k] > th[k]
        out[k] = {"auroc": round(float(roc_auc_score(err, S[k])), 4),
                  "aurc_x1000": round(1000 * ed.aurc(S[k], err), 3),
                  "deferred_pct": round(100 * float(flag.mean()), 2),
                  "caught_pct": round(100 * float(err[flag].sum() / max(err.sum(), 1)), 1)}
    return out


def main():
    d = np.load(ed.ROOT / ed.CFG["paths"]["dataset"], allow_pickle=True)
    classes = [str(c) for c in d["class_names"]]
    X, y, dates = ed.load_real_rows(d)
    boundary = np.datetime64("2019-01-01")
    past = np.where(dates < boundary)[0]
    fut = np.where(dates >= boundary)[0]
    past = past[np.argsort(dates[past], kind="stable")]
    n_cal = int(round(0.15 * len(past)))
    tr, cal = past[:-n_cal], past[-n_cal:]
    res = {"seeds": SEEDS, "e1": {}, "e3": {}}
    t0 = time.time()
    for sd in SEEDS:
        ed.SEED = sd
        # E1
        m = ed.fit_xgb(d["X_train"], d["y_train"], len(classes))
        Pv, Zv = ed.pz(m, d["X_val"], ed.T_DEPLOYED)
        Pt, Zt = ed.pz(m, d["X_test"], ed.T_DEPLOYED)
        D = ed.Deferral(Pv, d["X_val"], d["y_val"], len(classes))
        S, Sv = D.score(Pt, d["X_test"], Zt), D.score(Pv, d["X_val"], Zv)
        err = S["pred"] != d["y_test"]
        res["e1"][str(sd)] = {"accuracy": round(float((~err).mean()), 4), "n_errors": int(err.sum()),
                              "scores": run(S, err, ed.thresholds_on_cal(Sv)),
                              "ci_msp_minus_cred": ed.boot_auroc_diff(err, S["msp"], S["cred"])}
        ed.say(f"seed {sd} E1 acc {res['e1'][str(sd)]['accuracy']} errors {int(err.sum())} "
               f"msp {res['e1'][str(sd)]['scores']['msp']['auroc']} cred {res['e1'][str(sd)]['scores']['cred']['auroc']} ({time.time()-t0:.0f}s)")
        # E3
        m = ed.fit_xgb(X[tr], y[tr], len(classes))
        Pc, Zc = ed.pz(m, X[cal])
        Pt, Zt = ed.pz(m, X[fut])
        D = ed.Deferral(Pc, X[cal], y[cal], len(classes))
        S, Sc = D.score(Pt, X[fut], Zt), D.score(Pc, X[cal], Zc)
        err = S["pred"] != y[fut]
        res["e3"][str(sd)] = {"accuracy": round(float((~err).mean()), 4), "n_errors": int(err.sum()),
                              "scores": run(S, err, ed.thresholds_on_cal(Sc)),
                              "ci_msp_minus_cred": ed.boot_auroc_diff(err, S["msp"], S["cred"])}
        ed.say(f"seed {sd} E3 acc {res['e3'][str(sd)]['accuracy']} msp {res['e3'][str(sd)]['scores']['msp']['auroc']} "
               f"cred {res['e3'][str(sd)]['scores']['cred']['auroc']} ({time.time()-t0:.0f}s)")
        OUT.write_text(json.dumps(res, indent=1))
    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=1))
    ed.say(f"wrote {OUT}")


if __name__ == "__main__":
    main()
