# -*- coding: utf-8 -*-
"""Render hero-figure molecule panels for SPEAR-Mol paper (runs on server, rdkit env).
Picks an EGFR molecule with both high- and low-impact labelled bonds, trains HistGB
on all OTHER molecules' bonds (chosen molecule fully held out), renders two panels:
(a) bonds coloured by true cliff impact, (b) bonds coloured by predicted score.
"""
import json, collections
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/media/jiuzhang/sda/exp_mol_decision"
FEATS = ["df2", "f2prod", "lam2_drop", "er", "lam2",
         "degprod", "rot", "arom", "conj", "frag_ratio", "log_core", "n_atoms", "n_rings"]

recs = [json.loads(l) for l in open(f"{BASE}/mmp_bond_dataset.jsonl")]
print("records:", len(recs))

# group by molecule
by_smi = collections.defaultdict(list)
for r in recs:
    by_smi[r["smi"]].append(r)

# candidate molecules: >=5 labelled bonds, >=1 high, >=3 low, <=28 atoms
cands = []
for smi, rs in by_smi.items():
    hi = sum(1 for r in rs if r["label"] == 1)
    lo = sum(1 for r in rs if r["label"] == 0)
    if len(rs) >= 5 and hi >= 1 and lo >= 3 and rs[0]["feats"]["n_atoms"] <= 28:
        cands.append((smi, len(rs), hi, lo))
print("candidates:", len(cands))
for c in cands[:15]:
    print(c)
chosen = set(c[0] for c in cands[:20])  # hold out all candidates we might show

# train HistGB on all other molecules
X, y = [], []
for r in recs:
    if r["smi"] in chosen:
        continue
    X.append([r["feats"][f] for f in FEATS]); y.append(r["label"])
clf = HistGradientBoostingClassifier(max_iter=400, random_state=0)
clf.fit(np.array(X), np.array(y))
print("trained on", len(X))

def cmap(v):  # blue(0) -> grey(0.5) -> red(1)
    return tuple(float(c) for c in plt.get_cmap("RdBu_r")(v)[:3])

def render(smi, color_of, path, legend_note="", W=900, H=660, fontsize=26, padding=0.08):
    mol = Chem.MolFromSmiles(smi)
    rdDepictor.Compute2DCoords(mol)
    rs = by_smi[smi]
    vals = {}
    for r in rs:
        b = mol.GetBondBetweenAtoms(r["bond"][0], r["bond"][1])
        if b is not None:
            vals[b.GetIdx()] = color_of(r)
    vmax = max(vals.values()); vmin = min(vals.values())
    rng = (vmax - vmin) or 1.0
    colors = {i: cmap((v - vmin) / rng) for i, v in vals.items()}
    d = rdMolDraw2D.MolDraw2DCairo(W, H)
    d.drawOptions().padding = padding
    d.drawOptions().fixedFontSize = fontsize
    d.drawOptions().minFontSize = max(12, fontsize - 6)
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol, highlightAtoms=[], highlightBonds=list(vals.keys()),
        highlightBondColors=colors)
    d.FinishDrawing()
    open(path, "wb").write(d.GetDrawingText())
    return vmin, vmax, len(vals)

smi0 = cands[0][0]
vmin_t, vmax_t, nb = render(smi0, lambda r: r["impact"], f"{BASE}/hero_true.png")
print("true panel:", smi0, "bonds:", nb, "impact range", vmin_t, vmax_t)

rs = by_smi[smi0]
Xs = np.array([[r["feats"][f] for f in FEATS] for r in rs])
proba = dict(zip([tuple(r["bond"]) for r in rs], clf.predict_proba(Xs)[:, 1]))
vmin_p, vmax_p, _ = render(smi0, lambda r: proba[tuple(r["bond"])], f"{BASE}/hero_pred.png")
print("pred panel: score range", vmin_p, vmax_p)

# TOC-specific panels: tighter crop, larger relative font for small print size
render(smi0, lambda r: r["impact"], f"{BASE}/toc_true.png",
       W=1000, H=520, fontsize=36, padding=0.03)
render(smi0, lambda r: proba[tuple(r["bond"])], f"{BASE}/toc_pred.png",
       W=1000, H=520, fontsize=36, padding=0.03)
print("toc panels saved")
