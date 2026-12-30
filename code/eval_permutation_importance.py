# -*- coding: utf-8 -*-
"""Permutation importance for SPEAR-Mol GBM (EGFR, combined feature group).
OOF 5-fold core-grouped split identical to eval_mmp_stage1.py; permutes each
feature column of the OOF score matrix and measures ROC-AUC decrease,
20 repeats. Saves perm_importance_EGFR.json.
"""
import json
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

IN = "mmp_bond_dataset.jsonl"
SPECTRAL = ["df2", "f2prod", "lam2_drop", "er", "lam2"]
STRUCT = ["degprod", "rot", "arom", "conj", "frag_ratio", "log_core",
          "n_atoms", "n_rings"]
FEATS = STRUCT + SPECTRAL

rows = [json.loads(l) for l in open(IN)]
rows = [r for r in rows if r["label"] in (0, 1)]

cores = sorted({r["core"] for r in rows})
rng = np.random.RandomState(0)
perm = rng.permutation(len(cores))
fold_of = {cores[perm[i]]: i % 5 for i in range(len(cores))}

X = np.array([[r["feats"][f] for f in FEATS] for r in rows], dtype=np.float32)
y = np.array([r["label"] for r in rows])
folds = np.array([fold_of[r["core"]] for r in rows])

p = np.zeros(len(rows))
for f in range(5):
    tr, te = folds != f, folds == f
    m = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.08, random_state=f)
    m.fit(X[tr], y[tr])
    p[te] = m.predict_proba(X[te])[:, 1]

base_auc = roc_auc_score(y, p)
rng2 = np.random.RandomState(42)

# permute each feature at predict time with stored fold models
drops = {name: [] for name in FEATS}
models = []
for f in range(5):
    tr, te = folds != f, folds == f
    m = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.08, random_state=f)
    m.fit(X[tr], y[tr])
    models.append((m, te))
for j, name in enumerate(FEATS):
    for rep in range(20):
        pp = np.zeros(len(rows))
        for m, te in models:
            Xt = X[te].copy()
            Xt[:, j] = rng2.permutation(Xt[:, j])
            pp[te] = m.predict_proba(Xt)[:, 1]
        drops[name].append(float(roc_auc_score(y, pp)))

out = {"base_auc": float(base_auc),
       "auc_drop_mean": {k: float(base_auc - np.mean(v))
                         for k, v in drops.items()},
       "auc_drop_sd": {k: float(np.std(v)) for k, v in drops.items()},
       "n_repeats": 20}
json.dump(out, open("perm_importance_EGFR.json", "w"), indent=1)
print(json.dumps(out["auc_drop_mean"], indent=1))
