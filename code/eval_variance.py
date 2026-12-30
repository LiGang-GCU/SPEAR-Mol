# -*- coding: utf-8 -*-
"""Per-target evaluation variance + random base rates for SPEAR-Mol paper (Round-1 review fixes).
For each target jsonl:
  - GBM(combined) per-fold AUC (mean+-sd across 5 folds) + pooled OOF AUC
  - GBM(combined) top-1 with molecule-level bootstrap 95% CI
  - random top-1 base rate = mean per-molecule high-bond fraction among rankable molecules
"""
import json, sys
from collections import defaultdict
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

STRUCT = ["degprod", "rot", "arom", "conj", "frag_ratio", "log_core", "n_atoms", "n_rings"]
SPECTRAL = ["df2", "f2prod", "lam2_drop", "er", "lam2"]
BOTH = STRUCT + SPECTRAL

FILES = {
    "EGFR": "mmp_bond_dataset.jsonl",
    "VEGFR2": "mmp_CHEMBL279.jsonl",
    "p38a": "mmp_CHEMBL260.jsonl",
    "CDK2": "mmp_CHEMBL301.jsonl",
    "FXa": "mmp_CHEMBL244.jsonl",
    "Thrombin": "mmp_CHEMBL204.jsonl",
}

rng_boot = np.random.RandomState(0)
out = {}
for tgt, fn in FILES.items():
    rows = [json.loads(l) for l in open(fn)]
    rows = [r for r in rows if r["label"] in (0, 1)]
    cores = sorted({r["core"] for r in rows})
    rng = np.random.RandomState(0)  # fresh per target, matches canonical pipeline
    perm = rng.permutation(len(cores))
    fold_of = {cores[perm[i]]: i % 5 for i in range(len(cores))}
    folds = np.array([fold_of[r["core"]] for r in rows])
    y = np.array([r["label"] for r in rows])
    X = np.array([[r["feats"][f] for f in BOTH] for r in rows], dtype=np.float64)

    oof = np.zeros(len(rows)); fold_aucs = []
    for f in range(5):
        tr, te = folds != f, folds == f
        clf = HistGradientBoostingClassifier(max_iter=300, max_depth=6,
                                             learning_rate=0.08, random_state=f)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
        fold_aucs.append(roc_auc_score(y[te], oof[te]))
    pooled = roc_auc_score(y, oof)

    # top-1 per molecule + bootstrap CI + random base rate
    by_mol = defaultdict(list)
    for i, r in enumerate(rows):
        by_mol[r["smi"]].append(i)
    hits, base = [], []
    for smi, ids in by_mol.items():
        lab = y[ids]
        if lab.sum() == 0 or (1 - lab).sum() == 0:
            continue
        hits.append(int(y[ids[int(np.argmax(oof[ids]))]] == 1))
        base.append(float(lab.mean()))
    hits = np.array(hits); base = np.array(base)
    n = len(hits)
    boots = [hits[rng_boot.randint(0, n, n)].mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out[tgt] = {
        "auc_pooled": round(float(pooled), 4),
        "auc_folds_mean": round(float(np.mean(fold_aucs)), 4),
        "auc_folds_sd": round(float(np.std(fold_aucs)), 4),
        "top1": round(float(hits.mean()), 4),
        "top1_ci": [round(float(lo), 4), round(float(hi), 4)],
        "random_base": round(float(base.mean()), 4),
        "n_rankable": n,
    }
    print(tgt, out[tgt], flush=True)

json.dump(out, open("stage1_variance.json", "w"), indent=2)
print("saved stage1_variance.json")
