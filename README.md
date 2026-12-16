# Triangulating Trust in Malware Family Attribution: experiment code

Code, configuration and result files for the conference paper *Triangulating Trust in Malware Family Attribution: An Empirical Comparison of Deferral Signals under Novelty, Concept Drift and Evasion* (author: Prabhleen Kaur, University of East London).

**Copyright (c) 2026 Prabhleen Kaur. All rights reserved.** This code is published for inspection only. It may not be copied, modified, redistributed or reused without the author's written permission. See [LICENSE](LICENSE).

## Contents

- `experiments/exp_deferral.py`: the ten deferral signals, thresholds fitted on a calibration split at a nominal 5% false-deferral rate, and regimes E1 to E4 on the Avast-CTU CAPE corpus.
- `experiments/exp_seeds.py`: five-seed stability runs (seeds 42, 7, 123, 2024, 31337) for E1 and E3.
- `experiments/exp_bodmas.py`: the BODMAS replication (B1 random, B2 temporal, B3 six unseen families).
- `experiments/exp_explain.py`: TreeSHAP diagnostics.
- `experiments/exp_eps_sweep.py`: post-hoc sensitivity to the budget epsilon (1%, 5%, 10%, 20%) for E1 and E3. It was run in a separate environment (Google Colab), so its 5% figures differ slightly from the main tables.
- `results/*.json`: the result files the paper's tables and figures are built from.
- `project/config.yaml`, `project/backend/service.yaml`: the configuration the scripts read. The service file is cut down to the three settings the experiments use, including the temperature T = 1.4333 (fitted by NLL on the deployed model's own validation split).

## What is not included

The datasets are not redistributed. Obtain them from their owners and respect their licences:

- Avast-CTU CAPE: https://github.com/avast/ctu-cape-dataset (labels and reports)
- BODMAS: https://whyisyoung.github.io/BODMAS/

`unified_dataset.npz` and `split_sha256.npz` are the author's pre-processed feature matrices and splits built from the Avast-CTU data (324 features, SHA-256 deduplication before any split). They are not part of this release. The saved deployed model (`outputs/models/fused_xgb.json`) is also not included, so E1 in the main run needs it, while `exp_seeds.py` retrains instead.

## Running

The scripts expect the project at `~/Downloads/malware-ai-assistant/` (see `ROOT` in `exp_deferral.py`) with `config.yaml` at its root, `backend/service.yaml`, and the data under `data/`. Change `ROOT` to move it. Python 3 with numpy, pandas, scikit-learn, xgboost, pyyaml and scipy is required. Exact package versions were not recorded; results differ slightly between environments.

```
python experiments/exp_deferral.py
python experiments/exp_seeds.py
python experiments/exp_bodmas.py
```

All splits and resamples use seed 42 unless a script says otherwise.

## Licence

All rights reserved; see [LICENSE](LICENSE). To request permission to use the code, open an issue or contact the author.
