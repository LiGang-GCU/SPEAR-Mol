# -*- coding: utf-8 -*-
"""SPEAR-Mol baseline 2 (ACES-GNN-style): bond ranking by attribution of an
activity-prediction GNN — the published-state competitor.

Pre-registered (2026-12-29):
  Train  : activity regression GNN (same GINE+VN encoder as the bond scorer,
           graph-level MSE on pIC50), 5-fold core-grouped split, seed 0.
  Score  : for each test molecule, score each cuttable bond by EDGE OCCLUSION:
           remove both directions of the bond from the message-passing graph,
           score = |pred(intact) - pred(occluded)|.
  Eval   : same OOF bond AUC + per-molecule top-1 hit rate as the bond scorer.
  Note   : attribution baseline is deterministic given the trained model, so
           one seed is pre-registered as sufficient.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder


class ActNet(torch.nn.Module):
    def __init__(self, dim=300, layers=5, drop=0.3):
        super().__init__()
        self.layers = layers
        self.drop = drop
        self.dim = dim
        self.atom_encoder = AtomEncoder(dim)
        self.bond_encoders = torch.nn.ModuleList(
            [BondEncoder(dim) for _ in range(layers)])
        self.convs = torch.nn.ModuleList([
            GINEConv(torch.nn.Sequential(
                torch.nn.Linear(dim, 2 * dim), torch.nn.BatchNorm1d(2 * dim),
                torch.nn.ReLU(), torch.nn.Linear(2 * dim, dim)),
                edge_dim=dim) for _ in range(layers)])
        self.bns = torch.nn.ModuleList(
            [torch.nn.BatchNorm1d(dim) for _ in range(layers)])
        self.vn_emb = torch.nn.Embedding(1, dim)
        torch.nn.init.zeros_(self.vn_emb.weight.data)
        self.vn_mlps = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(dim, 2 * dim), torch.nn.BatchNorm1d(2 * dim),
                torch.nn.ReLU(), torch.nn.Linear(2 * dim, dim),
                torch.nn.BatchNorm1d(dim), torch.nn.ReLU())
            for _ in range(layers - 1)])
        self.head = torch.nn.Sequential(
            torch.nn.Linear(dim, dim), torch.nn.ReLU(),
            torch.nn.Dropout(drop), torch.nn.Linear(dim, 1))

    def forward(self, data):
        x = self.atom_encoder(data.x)
        bs = int(data.batch.max().item()) + 1
        vn = self.vn_emb(torch.zeros(bs, dtype=torch.long, device=x.device))
        h = x
        for i in range(self.layers):
            h = h + vn[data.batch]
            ea = self.bond_encoders[i](data.edge_attr)
            h = self.convs[i](h, data.edge_index, ea)
            h = self.bns[i](h)
            if i < self.layers - 1:
                h = F.relu(h)
            h = F.dropout(h, self.drop, training=self.training)
            h = h + x
            if i < self.layers - 1:
                vtmp = global_add_pool(h, data.batch, size=bs) + vn
                vn = vn + F.dropout(self.vn_mlps[i](vtmp), self.drop,
                                    training=self.training)
        return self.head(global_mean_pool(h, data.batch)).squeeze(-1)


def occlusion_scores(model, g, device):
    """|Δpred| for every cuttable bond (i<j) of one molecule graph."""
    model.eval()
    ei = g.edge_index
    with torch.no_grad():
        full = g.clone().to(device)
        full.batch = torch.zeros(g.num_nodes, dtype=torch.long, device=device)
        base = float(model(full))
        scores = {}
        cut_keys = set()
        mask = g.edge_mask.numpy()
        for k in np.where(mask)[0]:
            i, j = int(ei[0, k]), int(ei[1, k])
            key = (min(i, j), max(i, j))
            if key in cut_keys:
                continue
            cut_keys.add(key)
            keep = ~(((ei[0] == i) & (ei[1] == j)) |
                     ((ei[0] == j) & (ei[1] == i)))
            g2 = g.clone()
            g2.edge_index = ei[:, keep]
            g2.edge_attr = g.edge_attr[keep]
            g2 = g2.to(device)
            g2.batch = torch.zeros(g.num_nodes, dtype=torch.long,
                                   device=device)
            scores[key] = abs(base - float(model(g2)))
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available()
                          else "cpu")

    cache = args.data.replace(".jsonl", "_graphs.pt")
    graphs = torch.load(cache, weights_only=False)
    # attach molecule-level pIC50 (median already applied upstream)
    pic = {}
    for line in open(args.data):
        r = json.loads(line)
        pic[r["smi"]] = float(r["pic50"])
    graphs = [g for g in graphs if g.smi in pic]
    for g in graphs:
        g.y = torch.tensor([pic[g.smi]], dtype=torch.float32)
    print(f"graphs: {len(graphs)}", flush=True)

    cores = sorted({g.core for g in graphs})
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(cores))
    fold_of = {cores[perm[i]]: i % 5 for i in range(len(cores))}
    folds = np.array([fold_of[g.core] for g in graphs])

    y_all, p_all, smi_all = [], [], []
    reg_r = []
    for f in range(5):
        va_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]
        tr_loader = DataLoader([graphs[i] for i in tr_idx], batch_size=64,
                               shuffle=True, num_workers=2, drop_last=True)
        model = ActNet().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            model.train()
            for data in tr_loader:
                data = data.to(device)
                opt.zero_grad()
                loss = F.mse_loss(model(data), data.y.squeeze(-1))
                loss.backward()
                opt.step()
            if ep % 20 == 0:
                print(f"fold{f} ep{ep} ({time.time()-t0:.0f}s)", flush=True)
        # occlusion scoring on test fold
        for gi in va_idx:
            g = graphs[gi]
            sc = occlusion_scores(model, g, device)
            for key, s in sc.items():
                # label of that bond from edge_label/edge_mask
                ei = g.edge_index.numpy()
                lab = None
                for k in range(ei.shape[1]):
                    if (int(ei[0, k]), int(ei[1, k])) == key:
                        if g.edge_mask[k]:
                            lab = int(g.edge_label[k])
                        break
                if lab is not None:
                    y_all.append(lab)
                    p_all.append(s)
                    smi_all.append(g.smi)
        print(f"fold{f} occlusion done ({time.time()-t0:.0f}s)", flush=True)

    y = np.array(y_all)
    p = np.array(p_all)
    auc = roc_auc_score(y, p)
    by_mol = defaultdict(list)
    for i, s in enumerate(smi_all):
        by_mol[s].append(i)
    hit, tot = 0, 0
    for s, ids in by_mol.items():
        ids = np.array(ids)
        if y[ids].sum() == 0 or (1 - y[ids]).sum() == 0:
            continue
        pick = ids[int(np.argmax(p[ids]))]
        hit += int(y[pick] == 1)
        tot += 1
    res = {"method": "actgnn_occlusion", "data": args.data,
           "oof_auc": float(auc), "top1": hit / max(tot, 1),
           "n_mol": tot, "n_bonds": int(len(y))}
    os.makedirs(args.out, exist_ok=True)
    tgt = os.path.basename(args.data).replace("mmp_", "").replace(
        ".jsonl", "").replace("bond_dataset", "CHEMBL203")
    fn = f"{args.out}/baseline_occlusion_{tgt}.json"
    json.dump(res, open(fn, "w"), indent=1)
    print("FINAL " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
