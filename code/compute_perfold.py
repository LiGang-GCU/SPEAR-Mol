# -*- coding: utf-8 -*-
"""Per-fold AUCs for the GBM combined feature group, per target.
Replicates eval_mmp_stage1.py exactly (same fold assignment, float64 features,
HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.08,
random_state=fold)). Saves perfold_auc.json: {target: [auc_f0..auc_f4]}.
Run from exp_mol_decision/."""
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SPECTRAL = ["df2", "f2prod", "lam2_drop", "er", "lam2"]
STRUCT = ["degprod", "rot", "arom", "conj", "frag_ratio", "log_core",
          "n_atoms", "n_rings"]
FEATS = STRUCT + SPECTRAL

FILES = {"EGFR": "mmp_bond_dataset.jsonl", "VEGFR2": "mmp_CHEMBL279.jsonl",
         "p38a": "mmp_CHEMBL260.jsonl", "CDK2": "mmp_CHEMBL301.jsonl",
         "FXa": "mmp_CHEMBL244.jsonl", "Thrombin": "mmp_CHEMBL204.jsonl"}

out = {}
for name, path in FILES.items():
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r["label"] in (0, 1)]
    cores = sorted({r["core"] for r in rows})
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(cores))
    fold_of = {cores[perm[i]]: i % 5 for i in range(len(cores))}
    X = np.array([[r["feats"][f] for f in FEATS] for r in rows], dtype=np.float64)
    y = np.array([r["label"] for r in rows])
    folds = np.array([fold_of[r["core"]] for r in rows])
    aucs = []
    for f in range(5):
        tr, te = folds != f, folds == f
        if y[tr].sum() == 0 or y[te].sum() == 0:
            continue
        clf = HistGradientBoostingClassifier(max_iter=300, max_depth=6,
                                             learning_rate=0.08, random_state=f)
        clf.fit(X[tr], y[tr])
        aucs.append(float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1])))
    out[name] = aucs
    print(name, [round(a, 4) for a in aucs], "mean", round(float(np.mean(aucs)), 4))

json.dump(out, open("perfold_auc.json", "w"), indent=1)
print("saved perfold_auc.json")
