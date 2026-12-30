# -*- coding: utf-8 -*-
"""SPEAR-Mol pilot: build bond-level "activity-cliff impact" dataset from
ChEMBL203 (EGFR) single-target activities via manual matched molecular pair
(MMP) analysis.

Pre-registered design (2026-12-29):
  Unit    : (molecule, cuttable bond) — cuttable = single, acyclic bond whose
            removal splits the molecule into exactly 2 fragments, both with
            >= 3 heavy atoms, variable fragment <= 13 heavy atoms
            (Hussain-Rea-style filters).
  Pairing : two molecules form an MMP if they share an identical core fragment
            (canonical SMILES) from a single bond cut.
  Label   : impact(m, b) = max |pIC50(m) - pIC50(m')| over all MMPs at bond b.
            high-impact: >= 1.0 (activity cliff); low-impact: <= 0.5;
            the middle band is discarded from training/eval.
  Features: per bond —
            spectral: |df2| (Fiedler endpoint difference), f2*f2 product,
                      lam2_drop (fractional lambda2 decrease on bond removal),
                      edge effective resistance;
            structural: bond betweenness, degree product, in-ring, rotatable,
                      aromatic, fragment size ratio, log core size;
            molecular : n_atoms, n_rings.
  Eval    : (1) bond-level binary AUC, 5-fold GROUPED by core scaffold
            (no core shared between folds — anti-leakage);
            (2) per-molecule top-1 hit rate: model's highest-scored bond of a
            molecule is high-impact.
            Feature groups: {structural only}, {spectral only}, {both}.
  Decision rule: spectral helps iff AUC_both >= AUC_struct + 0.02 AND
            top1_both >= top1_struct + 0.03.
"""
import json
import sys
from collections import defaultdict

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

IN = sys.argv[1] if len(sys.argv) > 1 else "supp_cliff_raw.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "mmp_bond_dataset.jsonl"


def median_pic50(activities):
    by_mol = defaultdict(list)
    for a in activities:
        if a.get("std_type") == "IC50" and a.get("pic50") is not None:
            by_mol[a["smiles"]].append(float(a["pic50"]))
    return {s: float(np.median(v)) for s, v in by_mol.items()}


def graph_spectral(mol):
    """Laplacian spectrum of the molecular graph (dense eigh, n is small)."""
    n = mol.GetNumAtoms()
    A = np.zeros((n, n))
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        A[i, j] = A[j, i] = 1.0
    deg = A.sum(1)
    deg_safe = np.where(deg == 0, 1.0, deg)
    Dm = np.diag(deg_safe ** -0.5)
    L = np.eye(n) - Dm @ A @ Dm
    vals, vecs = np.linalg.eigh(L)
    lam2 = float(vals[1]) if n > 1 else 0.0
    f2 = vecs[:, 1] if n > 1 else np.zeros(n)
    return A, deg, lam2, f2, L


def edge_resistance(L, i, j):
    """Effective resistance via pseudoinverse (small n, fine)."""
    n = L.shape[0]
    e = np.zeros(n)
    e[i], e[j] = 1.0, -1.0
    return float(e @ np.linalg.pinv(L, hermitian=True) @ e)


def fragments_of_cut(mol, bidx):
    """Cut bond bidx, return (core_mol, var_mol, core_atoms, var_atoms)."""
    b = mol.GetBondWithIdx(bidx)
    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    frag = Chem.FragmentOnBonds(mol, [bidx], addDummies=True,
                                dummyLabels=[(i, j)])
    parts = Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False)
    if len(parts) != 2:
        return None
    atomsets = []
    for p in parts:
        atomsets.append({a.GetAtomMapNum() or a.GetIdx() for a in p.GetAtoms()})
    sizes = [sum(1 for a in p.GetAtoms() if a.GetAtomicNum() > 1)
             for p in parts]
    k_core = int(np.argmax(sizes))
    core, var = parts[k_core], parts[1 - k_core]
    return core, var, sizes[k_core], sizes[1 - k_core]


def main():
    raw = json.load(open(IN))
    pic = median_pic50(raw["activities"])
    print(f"molecules with IC50: {len(pic)}", flush=True)

    # pass 1: fragment every molecule at every cuttable bond
    # rows: (smiles, core_key, var_key, bond info, features)
    rows = []
    core_index = defaultdict(list)  # core_key -> list of row ids
    n_skip = 0
    for si, (smi, p) in enumerate(sorted(pic.items())):
        if si % 2000 == 0:
            print(f"frag {si}/{len(pic)}", flush=True)
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() < 8:
            n_skip += 1
            continue
        A, deg, lam2, f2, L = graph_spectral(mol)
        nr = rdMolDescriptors.CalcNumRings(mol)
        for b in mol.GetBonds():
            if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
                continue
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            out = fragments_of_cut(mol, b.GetIdx())
            if out is None:
                continue
            core, var, csz, vsz = out
            if csz < 3 or vsz < 3 or vsz > 13:
                continue
            core_key = Chem.MolToSmiles(core)
            lam2_drop = 0.0
            # lambda2 of graph with bond removed (fractional drop)
            A2 = A.copy(); A2[i, j] = A2[j, i] = 0.0
            d2 = A2.sum(1)
            if d2.min() > 0:  # still connected
                Dm2 = np.diag(d2 ** -0.5)
                L2 = np.eye(len(d2)) - Dm2 @ A2 @ Dm2
                v2 = np.linalg.eigvalsh(L2)
                lam2r = float(v2[1])
                lam2_drop = (lam2 - lam2r) / lam2 if lam2 > 1e-9 else 0.0
            feats = {
                "df2": float(abs(f2[i] - f2[j])),
                "f2prod": float(f2[i] * f2[j]),
                "lam2_drop": float(lam2_drop),
                "er": edge_resistance(L, i, j),
                "degprod": float(deg[i] * deg[j]),
                "rot": int(b.GetIsRotor() if hasattr(b, "GetIsRotor") else 0),
                "arom": int(b.GetIsAromatic()),
                "conj": int(b.GetIsConjugated()),
                "frag_ratio": float(vsz / max(csz, 1)),
                "log_core": float(np.log1p(csz)),
                "n_atoms": mol.GetNumAtoms(),
                "n_rings": int(nr),
                "lam2": lam2,
            }
            rid = len(rows)
            rows.append({"smi": smi, "pic50": p, "bond": [i, j],
                         "core": core_key, "feats": feats})
            core_index[core_key].append(rid)
    print(f"bond rows: {len(rows)}, skipped mols: {n_skip}", flush=True)

    # pass 2: label via MMP pairs sharing core
    for ck, rids in core_index.items():
        if len(rids) < 2:
            continue
        for a in range(len(rids)):
            for b2 in range(a + 1, len(rids)):
                ra, rb = rows[rids[a]], rows[rids[b2]]
                if ra["smi"] == rb["smi"]:
                    continue
                d = abs(ra["pic50"] - rb["pic50"])
                for r in (ra, rb):
                    r["impact"] = max(r.get("impact", 0.0), d)
                    r["paired"] = True

    kept = [r for r in rows if r.get("paired")]
    for r in kept:
        imp = r["impact"]
        r["label"] = 1 if imp >= 1.0 else (0 if imp <= 0.5 else -1)
    with open(OUT, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    n1 = sum(1 for r in kept if r["label"] == 1)
    n0 = sum(1 for r in kept if r["label"] == 0)
    print(f"paired bond rows: {len(kept)}, high {n1}, low {n0}, "
          f"ambiguous {len(kept) - n1 - n0}", flush=True)
    json.dump({"rows": len(kept), "high": n1, "low": n0},
              open(OUT.replace(".jsonl", "_stats.json"), "w"))


if __name__ == "__main__":
    main()
