# -*- coding: utf-8 -*-
"""SPEAR-Mol stage 2 control experiment (review round 1, weakness 3).

Two control variants on top of gnn_bond_scorer.py:
  gnn+struct   : GNN + 8 matched-count NON-spectral descriptors
                 (edge [degprod, rot, arom, conj, frag_ratio] +
                  graph [log_core, n_atoms, n_rings]).
                 Tests whether the GNN+S gain comes from generic extra
                 bond features rather than spectral information.
  gnn+shuffled : architecture identical to gnn+spear, but the spectral
                 inputs are decorrelated from the bonds: edge_spec rows
                 permuted globally among labelled edges, lam2 permuted
                 across graphs, node f2 permuted within each graph
                 (seed 42). Marginal distributions preserved.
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
EDGE_STRUCT = ["degprod", "rot", "arom", "conj", "frag_ratio"]
GRAPH_STRUCT = ["log_core", "n_atoms", "n_rings"]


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
        estruct = np.zeros((E, len(EDGE_STRUCT)), dtype=np.float32)
        for k in range(E):
            i, j = int(ei[0, k]), int(ei[1, k])
            if i < j:
                key = (i, j)
                if key in bondrow:
                    r = bondrow[key]
                    elabel[k] = r["label"]
                    emask[k] = True
                    espec[k] = [r["feats"][f] for f in EDGE_SPEC]
                    estruct[k] = [r["feats"][f] for f in EDGE_STRUCT]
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
        d.edge_struct = torch.from_numpy(estruct)
        d.gstruct = torch.tensor(
            [[rs[0]["feats"][f] for f in GRAPH_STRUCT]], dtype=torch.float32)
        d.f2 = torch.from_numpy(np.stack([f2, np.abs(f2), f2 ** 2], 1))
        d.lam2 = torch.tensor([lam2], dtype=torch.float32)
        d.smi = smi
        d.core = rs[0]["core"]
        graphs.append(d)
    return graphs


def shuffle_spectral(graphs, seed=42):
    """Decorrelate spectral inputs from bonds, preserving marginals."""
    rng = np.random.RandomState(seed)
    locs, rows = [], []
    for gi, g in enumerate(graphs):
        idx = torch.nonzero(g.edge_mask).view(-1).tolist()
        for k in idx:
            locs.append((gi, k))
            rows.append(g.edge_spec[k].numpy())
    rows = np.array(rows)
    perm = rng.permutation(len(rows))
    for (gi, k), row in zip(locs, rows[perm]):
        graphs[gi].edge_spec[k] = torch.from_numpy(row)
    lam2s = np.array([float(g.lam2[0]) for g in graphs])
    p2 = rng.permutation(len(lam2s))
    for g, v in zip(graphs, lam2s[p2]):
        g.lam2 = torch.tensor([v], dtype=torch.float32)
    for g in graphs:
        pp = rng.permutation(g.num_nodes)
        g.f2 = g.f2[pp]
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
        if variant in ("gnn+spear", "gnn+shuffled"):
            self.node_spec = torch.nn.Linear(3, dim)
            edge_in = 2 * dim + dim + len(EDGE_SPEC) + 1
        elif variant == "gnn+struct":
            edge_in = 2 * dim + dim + len(EDGE_STRUCT) + len(GRAPH_STRUCT)
        else:
            edge_in = 2 * dim + dim
        self.edge_mlp = torch.nn.Sequential(
            torch.nn.Linear(edge_in, dim), torch.nn.ReLU(),
            torch.nn.Dropout(drop), torch.nn.Linear(dim, dim // 2),
            torch.nn.ReLU(), torch.nn.Linear(dim // 2, 1))

    def forward(self, data):
        x = self.atom_encoder(data.x)
        if self.variant in ("gnn+spear", "gnn+shuffled"):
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
        if self.variant in ("gnn+spear", "gnn+shuffled"):
            lam2_e = data.lam2.view(-1, 1)[data.batch[src]]
            feats += [data.edge_spec, lam2_e]
        elif self.variant == "gnn+struct":
            gs_e = data.gstruct[data.batch[src]]
            feats += [data.edge_struct, gs_e]
        z = torch.cat(feats, dim=1)
        return self.edge_mlp(z).squeeze(-1)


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
    ap.add_argument("--model", choices=["gnn", "gnn+spear", "gnn+struct",
                                        "gnn+shuffled"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default="results2ctl")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available()
                          else "cpu")

    cache = args.data.replace(".jsonl", "_graphsv2.pt")
    lock = cache + ".lock"
    if os.path.exists(cache):
        graphs = torch.load(cache, weights_only=False)
    else:
        # simple file lock so concurrent jobs do not build twice
        while os.path.exists(lock):
            time.sleep(30)
            if os.path.exists(cache):
                graphs = torch.load(cache, weights_only=False)
                break
        if not os.path.exists(cache):
            open(lock, "w").write(str(os.getpid()))
            try:
                t0 = time.time()
                graphs = build_graphs(args.data)
                torch.save(graphs, cache)
                print(f"built {len(graphs)} graphs "
                      f"({time.time()-t0:.0f}s)", flush=True)
            finally:
                if os.path.exists(lock):
                    os.remove(lock)
    print(f"graphs: {len(graphs)}", flush=True)
    if args.model == "gnn+shuffled":
        graphs = shuffle_spectral(graphs)
        print("spectral inputs shuffled (seed 42)", flush=True)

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
    tag = os.path.basename(args.data).replace(".jsonl", "")
    res = {"model": args.model, "seed": args.seed, "data": tag,
           "oof_auc": float(auc), "top1": hit / max(tot, 1),
           "n_mol": tot, "n_bonds": int(len(y))}
    os.makedirs(args.out, exist_ok=True)
    fn = f"{args.out}/ctl_{tag}_{args.model.replace('+', '_')}_s{args.seed}.json"
    json.dump(res, open(fn, "w"), indent=1)
    print("FINAL " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
