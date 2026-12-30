# -*- coding: utf-8 -*-
"""SPEAR-Mol baseline 1: MMP transformation-frequency prior
(the 40-year medicinal-chemistry standard, Hussain & Rea style).

For each bond, its score is the mean impact (max |delta pIC50|) observed in the
TRAINING folds for transformations in the same family. Family key =
(bond aromaticity class) x (variable-fragment heavy-atom bin) x
(attachment degree class). Molecule-level fallback: molecule mean impact;
global fallback: training global mean. 5-fold core-grouped, same folds as
stage 1/2. Output AUC + top-1 hit rate.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score


def family_key(r):
    f = r["feats"]
    arom_cls = int(f["arom"]) * 2 + int(f["conj"])
    size_bin = min(int(f["frag_ratio"] * 4), 3)  # 0..3
    return (arom_cls, size_bin)


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else "mmp_bond_dataset.jsonl"
    out = sys.argv[2] if len(sys.argv) > 2 else "."
    rows = [json.loads(l) for l in open(data)]
    rows = [r for r in rows if r["label"] in (0, 1)]
    cores = sorted({r["core"] for r in rows})
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(cores))
    fold_of = {cores[perm[i]]: i % 5 for i in range(len(cores))}
    folds = np.array([fold_of[r["core"]] for r in rows])
    y = np.array([r["label"] for r in rows])
    imp = np.array([r.get("impact", 0.0) for r in rows])

    oof = np.zeros(len(rows))
    for f in range(5):
        tr, te = folds != f, folds == f
        fam_stat = defaultdict(list)
        mol_stat = defaultdict(list)
        for i in np.where(tr)[0]:
            fam_stat[family_key(rows[i])].append(imp[i])
            mol_stat[rows[i]["smi"]].append(imp[i])
        gmean = float(imp[tr].mean())
        fam_mean = {k: float(np.mean(v)) for k, v in fam_stat.items()}
        mol_mean = {k: float(np.mean(v)) for k, v in mol_stat.items()}
        for i in np.where(te)[0]:
            oof[i] = fam_mean.get(family_key(rows[i]),
                                  mol_mean.get(rows[i]["smi"], gmean))
    auc = roc_auc_score(y, oof)
    by_mol = defaultdict(list)
    for i, r in enumerate(rows):
        by_mol[r["smi"]].append(i)
    hit, tot = 0, 0
    for s, ids in by_mol.items():
        ids = np.array(ids)
        if y[ids].sum() == 0 or (1 - y[ids]).sum() == 0:
            continue
        pick = ids[int(np.argmax(oof[ids]))]
        hit += int(y[pick] == 1)
        tot += 1
    res = {"method": "mmp_frequency_prior", "data": data,
           "oof_auc": float(auc), "top1": hit / max(tot, 1),
           "n_mol": tot, "n_bonds": int(len(y))}
    os.makedirs(out, exist_ok=True)
    tgt = os.path.basename(data).replace("mmp_", "").replace(
        ".jsonl", "").replace("bond_dataset", "CHEMBL203")
    fn = f"{out}/baseline_freqprior_{tgt}.json"
    json.dump(res, open(fn, "w"), indent=1)
    print("FINAL " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
