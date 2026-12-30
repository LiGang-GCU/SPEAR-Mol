# -*- coding: utf-8 -*-
"""SPEAR-Mol pilot stage 1: feature-group evaluation on the MMP bond dataset.

Reads mmp_bond_dataset.jsonl (see build_mmp_dataset.py for the pre-registered
design), runs grouped 5-fold evaluation (groups = core scaffold), and prints
AUC + per-molecule top-1 hit rate for feature groups {struct, spectral, both}.
Decision rule: spectral helps iff AUC_both >= AUC_struct + 0.02 AND
top1_both >= top1_struct + 0.03.
"""
import json
import sys
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

IN = sys.argv[1] if len(sys.argv) > 1 else "mmp_bond_dataset.jsonl"
SPECTRAL = ["df2", "f2prod", "lam2_drop", "er", "lam2"]
STRUCT = ["degprod", "rot", "arom", "conj", "frag_ratio", "log_core",
          "n_atoms", "n_rings"]


def main():
    rows = [json.loads(l) for l in open(IN)]
    rows = [r for r in rows if r["label"] in (0, 1)]
    print(f"labeled rows: {len(rows)} "
          f"(high {sum(r['label'] for r in rows)}, "
          f"low {sum(1 for r in rows if r['label'] == 0)})")

    cores = sorted({r["core"] for r in rows})
    fold_of = {c: i % 5 for i, c in enumerate(cores)}
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(cores))
    fold_of = {cores[perm[i]]: i % 5 for i in range(len(cores))}
    folds = np.array([fold_of[r["core"]] for r in rows])
    y = np.array([r["label"] for r in rows])

    results = {}
    for group, feats in [("struct", STRUCT), ("spectral", SPECTRAL),
                         ("both", STRUCT + SPECTRAL)]:
        X = np.array([[r["feats"][f] for f in feats] for r in rows],
                     dtype=np.float64)
        oof = np.zeros(len(rows))
        for f in range(5):
            tr, te = folds != f, folds == f
            if y[tr].sum() == 0 or y[te].sum() == 0:
                continue
            clf = HistGradientBoostingClassifier(max_iter=300, max_depth=6,
                                                 learning_rate=0.08,
                                                 random_state=f)
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y, oof)

        # per-molecule top-1 hit rate
        by_mol = defaultdict(list)
        for i, r in enumerate(rows):
            by_mol[r["smi"]].append(i)
        hit, tot = 0, 0
        for smi, ids in by_mol.items():
            labels = y[ids]
            if labels.sum() == 0 or (1 - labels).sum() == 0:
                continue  # molecule needs both classes to judge ranking
            pick = ids[int(np.argmax(oof[ids]))]
            hit += int(y[pick] == 1)
            tot += 1
        results[group] = {"auc": float(auc), "top1": hit / max(tot, 1),
                          "n_mol_ranked": tot}
        print(f"{group:8s} AUC {auc:.4f}  top1 {hit}/{tot} "
              f"= {hit / max(tot,1):.4f}", flush=True)

    verdict = (results["both"]["auc"] >= results["struct"]["auc"] + 0.02 and
               results["both"]["top1"] >= results["struct"]["top1"] + 0.03)
    print("\nPRE-REGISTERED VERDICT:",
          "SPECTRAL HELPS" if verdict else "NO SPECTRAL GAIN (negative)")
    json.dump(results, open(IN.replace(".jsonl", "_stage1.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
