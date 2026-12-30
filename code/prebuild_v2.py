# -*- coding: utf-8 -*-
import time
import torch
import gnn_bond_scorer_v2 as m

for d in ["mmp_bond_dataset", "mmp_CHEMBL279", "mmp_CHEMBL204"]:
    t0 = time.time()
    gs = m.build_graphs(d + ".jsonl")
    torch.save(gs, d + "_graphsv2.pt")
    print(d, len(gs), f"{time.time()-t0:.0f}s", flush=True)
print("ALL_CACHES_DONE", flush=True)
