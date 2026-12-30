# -*- coding: utf-8 -*-
"""SPEAR-Mol stage 2: GNN bond scorer for activity-cliff modification sites.

Pre-registered (2026-12-29):
  Data   : mmp_bond_dataset.jsonl (EGFR). Each molecule -> one graph; labeled
           edges = cuttable bonds with label in {0,1} (label==-1 discarded).
  Model  : GINE encoder (OGB atom/bond features, 5 layers, dim 300, virtual
           node) -> edge readout MLP over ALL directed edges; scores used only
           at labeled cuttable bonds (edge_mask).
           Variants: gnn (no spectral), gnn+spear (node [f2,|f2|,f2^2] +
           edge [df2, f2prod, lam2_drop, er] + graph lam2).
  Loss   : BCE on labeled edges. Adam lr 1e-3, batch 64 graphs, 60 epochs,
           early stop on inner-val bond AUC (patience 10).
  Split  : 5-fold grouped by core scaffold (same semantics as stage 1).
  Eval   : OOF bond AUC + per-molecule top-1 hit rate. 3 seeds.
           Reference (stage 1 HistGB both): AUC 0.7128, top1 0.6598.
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
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool
from ogb.utils.mol import smiles2graph
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

EDGE_SPEC = ["df2", "f2prod", "lam2_drop", "er"]


def build_graphs(jsonl_path):
    by_mol = defaultdict(list)
    for line in open(jsonl_path):
        r = json.loads(line)
        if r["label"] in (0, 1):
            by_mol[r["smi"]].append(r)
    graphs = []
    for smi, rs in sorted(by_mol.items()):
        g = smiles2graph(smi)
        n = g["num_nodes"]
        ei = g["edge_index"]
        E = ei.shape[1]
        bondrow = {tuple(sorted(r["bond"])): r for r in rs}
        elabel = np.zeros(E, dtype=np.float32)
        emask = np.zeros(E, dtype=bool)
        espec = np.zeros((E, len(EDGE_SPEC)), dtype=np.float32)
        for k in range(E):
            i, j = int(ei[0, k]), int(ei[1, k])
            if i < j:
                key = (i, j)
                if key in bondrow:
                    r = bondrow[key]
                    elabel[k] = r["label"]
                    emask[k] = True
                    espec[k] = [r["feats"][f] for f in EDGE_SPEC]
        A = np.zeros((n, n))
        A[ei[0], ei[1]] = 1.0
        deg = np.where(A.sum(1) == 0, 1.0, A.sum(1))
        L = np.eye(n) - np.diag(deg ** -0.5) @ A @ np.diag(deg ** -0.5)
        vals, vecs = np.linalg.eigh(L)
        lam2 = float(vals[1]) if n > 1 else 0.0
        f2 = vecs[:, 1] if n > 1 else np.zeros(n)
        sgn = np.sign(f2[np.argmax(np.abs(f2))])
        f2 = (f2 * (sgn if sgn != 0 else 1.0)).astype(np.float32)
        d = Data(
            x=torch.tensor(g["node_feat"], dtype=torch.long),
            edge_index=torch.tensor(ei, dtype=torch.long),
            edge_attr=torch.tensor(g["edge_feat"], dtype=torch.long),
            num_nodes=n,
        )
        d.edge_label = torch.from_numpy(elabel)
        d.edge_mask = torch.from_numpy(emask)
        d.edge_spec = torch.from_numpy(espec)
        d.f2 = torch.from_numpy(np.stack([f2, np.abs(f2), f2 ** 2], 1))
        d.lam2 = torch.tensor([lam2], dtype=torch.float32)
        d.smi = smi
        d.core = rs[0]["core"]
        graphs.append(d)
    return graphs


class BondNet(torch.nn.Module):
    def __init__(self, variant, dim=300, layers=5, drop=0.3):
        super().__init__()
        self.variant = variant
        self.layers = layers
        self.drop = drop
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
        self.out_bond = BondEncoder(dim)
        if variant == "gnn+spear":
            self.node_spec = torch.nn.Linear(3, dim)
            edge_in = 2 * dim + dim + len(EDGE_SPEC) + 1
        else:
            edge_in = 2 * dim + dim
        self.edge_mlp = torch.nn.Sequential(
            torch.nn.Linear(edge_in, dim), torch.nn.ReLU(),
            torch.nn.Dropout(drop), torch.nn.Linear(dim, dim // 2),
            torch.nn.ReLU(), torch.nn.Linear(dim // 2, 1))

    def forward(self, data):
        x = self.atom_encoder(data.x)
        if self.variant == "gnn+spear":
            x = x + self.node_spec(data.f2)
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
        src, dst = data.edge_index[0], data.edge_index[1]
        be = self.out_bond(data.edge_attr)
        feats = [h[src], h[dst], be]
        if self.variant == "gnn+spear":
            lam2_e = data.lam2.view(-1, 1)[data.batch[src]]  # (E, 1)
            feats += [data.edge_spec, lam2_e]
        z = torch.cat(feats, dim=1)
        return self.edge_mlp(z).squeeze(-1)  # (E,)


def run_epoch(model, loader, opt, device, train):
    model.train() if train else model.eval()
    tot, nb = 0.0, 0
    ss, ll = [], []
    for data in loader:
        data = data.to(device)
        with torch.set_grad_enabled(train):
            scores = model(data)
            m = data.edge_mask
            l = data.edge_label
            if m.any():
                loss = F.binary_cross_entropy_with_logits(scores[m], l[m])
            else:
                loss = scores.sum() * 0.0
            if train and m.any():
                opt.zero_grad()
                loss.backward()
                opt.step()
        tot += float(loss)
        nb += 1
        ss.append(scores.detach().cpu()[m.cpu()])
        ll.append(l.cpu()[m.cpu()])
    return tot / max(nb, 1), torch.cat(ss), torch.cat(ll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mmp_bond_dataset.jsonl")
    ap.add_argument("--model", choices=["gnn", "gnn+spear"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default="results2")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available()
                          else "cpu")

    cache = args.data.replace(".jsonl", "_graphs.pt")
    if os.path.exists(cache):
        graphs = torch.load(cache, weights_only=False)
    else:
        t0 = time.time()
        graphs = build_graphs(args.data)
        torch.save(graphs, cache)
        print(f"built {len(graphs)} graphs ({time.time()-t0:.0f}s)",
              flush=True)
    print(f"graphs: {len(graphs)}", flush=True)

    cores = sorted({g.core for g in graphs})
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(cores))
    fold_of = {cores[perm[i]]: i % 5 for i in range(len(cores))}
    folds = np.array([fold_of[g.core] for g in graphs])

    y_all, p_all, smi_all = [], [], []
    for f in range(5):
        va_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]
        rng2 = np.random.RandomState(100 + f)
        rng2.shuffle(tr_idx)
        n_in = max(1, int(0.1 * len(tr_idx)))
        in_va, in_tr = tr_idx[:n_in], tr_idx[n_in:]
        tr_loader = DataLoader([graphs[i] for i in in_tr], batch_size=64,
                               shuffle=True, num_workers=2)
        va_loader = DataLoader([graphs[i] for i in in_va], batch_size=256,
                               num_workers=2)
        te_loader = DataLoader([graphs[i] for i in va_idx], batch_size=256,
                               num_workers=2)
        model = BondNet(args.model).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        best_va, best_state, patience = -1.0, None, 0
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            run_epoch(model, tr_loader, opt, device, True)
            _, sv, lv = run_epoch(model, va_loader, None, device, False)
            va_auc = roc_auc_score(lv.numpy(), sv.numpy()) \
                if lv.numel() else 0.5
            if va_auc > best_va:
                best_va = va_auc
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            if ep % 10 == 0:
                print(f"fold{f} ep{ep} vaAUC {va_auc:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            if patience >= 10:
                break
        model.load_state_dict(best_state)
        _, st_, lt_ = run_epoch(model, te_loader, None, device, False)
        # reassemble per-molecule: counts of masked edges per graph, in order
        counts = [int(graphs[i].edge_mask.sum().item()) for i in va_idx]
        pos = 0
        for gi, c in zip(va_idx, counts):
            p_all.extend(st_[pos:pos + c].tolist())
            y_all.extend(lt_[pos:pos + c].tolist())
            smi_all.extend([graphs[gi].smi] * c)
            pos += c
        print(f"fold{f} done best_va {best_va:.4f}", flush=True)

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
    res = {"model": args.model, "seed": args.seed, "oof_auc": float(auc),
           "top1": hit / max(tot, 1), "n_mol": tot, "n_bonds": int(len(y))}
    os.makedirs(args.out, exist_ok=True)
    fn = f"{args.out}/bondgnn_{args.model.replace('+', '_')}_s{args.seed}.json"
    json.dump(res, open(fn, "w"), indent=1)
    print("FINAL " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
