# -*- coding: utf-8 -*-
"""SPEAR-Mol baseline 3: DeepDelta-style pairwise delta model adapted to
bond-site scoring (Fralish et al. 2023, J. Cheminform. 15:101).

Pre-registered (2026-12-29):
  Train : siamese GINE encoder -> MLP([hA, hB, |hA-hB|]) predicts signed
          delta pIC50 for MMP pairs (both orders), MSE loss, 5-fold
          core-grouped split, seed 0, 30 epochs, <=40k pairs/epoch.
  Score : for a test row (molecule m, bond b with core c), partner set =
          other molecules whose row shares core c;
          score(m, b) = max over partners of |delta_pred(m, partner)|.
          NOTE: this baseline sees the actual modified partner structure at
          inference - strictly more information than our method gets.
  Sweep : series-density emulation. For cap k in {1,2,4,8,20}, score uses the
          mean of max|dpred| over R=20 random k-subsets of the (<=20) partner
          predictions. cap=0 is the prospective regime where pair-differential
          methods are inapplicable (no measured same-core partner exists).
  Eval  : same OOF bond AUC + per-molecule top-1 hit rate.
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
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_mean_pool
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder


class Encoder(torch.nn.Module):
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

    def forward(self, data):
        x = self.atom_encoder(data.x)
        h = x
        for i in range(self.layers):
            ea = self.bond_encoders[i](data.edge_attr)
            h = self.convs[i](h, data.edge_index, ea)
            h = self.bns[i](h)
            if i < self.layers - 1:
                h = F.relu(h)
            h = F.dropout(h, self.drop, training=self.training)
            h = h + x
        return global_mean_pool(h, data.batch)  # (B, dim)


class PairNet(torch.nn.Module):
    def __init__(self, dim=300):
        super().__init__()
        self.enc = Encoder(dim)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(3 * dim, dim), torch.nn.ReLU(),
            torch.nn.Dropout(0.3), torch.nn.Linear(dim, 1))

    def forward(self, ga, gb):
        ha, hb = self.enc(ga), self.enc(gb)
        z = torch.cat([ha, hb, (ha - hb).abs()], dim=1)
        return self.mlp(z).squeeze(-1)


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
    pic = {}
    for line in open(args.data):
        r = json.loads(line)
        pic[r["smi"]] = float(r["pic50"])
    graphs = [g for g in graphs if g.smi in pic]
    by_smi = {g.smi: g for g in graphs}
    print(f"graphs: {len(graphs)}", flush=True)

    # pair list from rows sharing core
    rows = [json.loads(l) for l in open(args.data)]
    by_core = defaultdict(set)
    for r in rows:
        if r["smi"] in pic:
            by_core[r["core"]].add(r["smi"])
    pairs = []
    for c, smis in by_core.items():
        smis = sorted(smis)
        for a in range(len(smis)):
            for b in range(a + 1, len(smis)):
                if smis[a] in by_smi and smis[b] in by_smi:
                    d = pic[smis[a]] - pic[smis[b]]
                    pairs.append((smis[a], smis[b], d, c))
                    pairs.append((smis[b], smis[a], -d, c))
    print(f"pairs: {len(pairs)}", flush=True)

    cores = sorted(by_core.keys())
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(cores))
    fold_of = {cores[perm[i]]: i % 5 for i in range(len(cores))}
    fold_of_graph = np.array([fold_of[g.core] for g in graphs])

    y_all, p_all, smi_all = [], [], []
    MAX_PAIRS_PER_EPOCH = 40000   # subsample: keeps epoch ~30 s on 2080Ti
    MAX_PARTNERS = 20             # cap partner enumeration at scoring
    os.makedirs(args.out, exist_ok=True)
    for f in range(5):
        tr_pairs = [p for p in pairs if fold_of[p[3]] != f]
        model = PairNet().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            model.train()
            if len(tr_pairs) > MAX_PAIRS_PER_EPOCH:
                ep_pairs = [tr_pairs[i] for i in rng.choice(
                    len(tr_pairs), MAX_PAIRS_PER_EPOCH, replace=False)]
            else:
                ep_pairs = tr_pairs
            rng.shuffle(ep_pairs)
            tot, nb = 0.0, 0
            for s in range(0, len(ep_pairs), 32):
                chunk = ep_pairs[s:s + 32]
                if len(chunk) < 2:
                    continue  # BatchNorm needs >1 sample
                ga = Batch.from_data_list([by_smi[p[0]] for p in chunk]
                                          ).to(device)
                gb = Batch.from_data_list([by_smi[p[1]] for p in chunk]
                                          ).to(device)
                d = torch.tensor([p[2] for p in chunk], dtype=torch.float32,
                                 device=device)
                opt.zero_grad()
                loss = F.mse_loss(model(ga, gb), d)
                loss.backward()
                opt.step()
                tot += float(loss)
                nb += 1
            if ep % 2 == 0:
                print(f"fold{f} ep{ep} mse {tot/max(nb,1):.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        torch.save(model.state_dict(),
                   os.path.join(args.out, f"pairnet_fold{f}.pt"))
        # score test-fold rows; keep per-partner |dpred| for density sweep
        model.eval()
        te_rows = [r for r in rows if r["smi"] in by_smi
                   and fold_of[r["core"]] == f and r["label"] in (0, 1)]
        with torch.no_grad():
            for r in te_rows:
                partners = [s for s in by_core[r["core"]]
                            if s != r["smi"] and s in by_smi]
                if not partners:
                    continue
                if len(partners) > MAX_PARTNERS:
                    partners = [partners[i] for i in rng.choice(
                        len(partners), MAX_PARTNERS, replace=False)]
                ga = Batch.from_data_list(
                    [by_smi[r["smi"]]] * len(partners)).to(device)
                gb = Batch.from_data_list([by_smi[s] for s in partners]
                                          ).to(device)
                dp = model(ga, gb).abs().cpu().numpy()
                y_all.append(r["label"])
                p_all.append(dp)
                smi_all.append(r["smi"])
        print(f"fold{f} scoring done ({time.time()-t0:.0f}s)", flush=True)

    y = np.array(y_all)
    by_mol = defaultdict(list)
    for i, s in enumerate(smi_all):
        by_mol[s].append(i)

    def metrics(scores):
        auc = roc_auc_score(y, scores)
        hit, tot = 0, 0
        for s, ids in by_mol.items():
            ids = np.array(ids)
            if y[ids].sum() == 0 or (1 - y[ids]).sum() == 0:
                continue
            pick = ids[int(np.argmax(scores[ids]))]
            hit += int(y[pick] == 1)
            tot += 1
        return float(auc), hit / max(tot, 1), tot

    # series-density sweep: emulate only `cap` measured neighbours available
    CAPS, R = [1, 2, 4, 8, 20], 20
    rng2 = np.random.RandomState(7)
    sweep = {}
    for cap in CAPS:
        sc = np.zeros(len(y_all))
        for i, dp in enumerate(p_all):
            m = len(dp)
            k = min(cap, m)
            if k >= m:
                sc[i] = dp.max()
            else:
                sc[i] = float(np.mean([
                    dp[rng2.choice(m, k, replace=False)].max()
                    for _ in range(R)]))
        a, t, nmol = metrics(sc)
        sweep[str(cap)] = {"oof_auc": a, "top1": t, "n_mol": nmol}
        print(f"SWEEP cap={cap} auc={a:.4f} top1={t:.4f}", flush=True)

    res = {"method": "deepdelta_adapted", "data": args.data,
           "oof_auc": sweep["20"]["oof_auc"],
           "top1": sweep["20"]["top1"],
           "n_mol": sweep["20"]["n_mol"], "n_bonds": int(len(y)),
           "density_sweep": sweep}
    tgt = os.path.basename(args.data).replace("mmp_", "").replace(
        ".jsonl", "").replace("bond_dataset", "CHEMBL203")
    fn = f"{args.out}/baseline_deepdelta_{tgt}.json"
    json.dump(res, open(fn, "w"), indent=1)
    print("FINAL " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
