# SPEAR-Mol

**Spectral-Prior Enhanced Activity-cliff-site Ranking for Molecules**

Bond-level activity-cliff site ranking: given one molecule, rank its bonds by
how dangerous it is to modify the molecule at that bond (i.e., how likely an
edit there triggers an activity cliff). SPEAR-Mol scores each bond from
spectral descriptors of the molecular graph — algebraic-connectivity
sensitivity to bond removal (λ₂-drop), Fiedler-vector endpoint differences,
and effective resistance — using gradient-boosted trees or a GINE-based
graph neural network.

This repository accompanies the paper:

> G. Li, *Where to Modify a Molecule Next: Bond-Level Activity-Cliff Site
> Ranking with Spectral Graph Priors*. Manuscript submitted to the
> Journal of Chemical Information and Modeling (JCIM), 2026.
> (LaTeX source and compiled PDF in [`paper/`](paper/).)

## Headline results (MMP-derived benchmark, six ChEMBL targets, 30,160 molecules, 61,839 labelled bonds)

- Spectral descriptors improve bond-level AUC over structural descriptors on
  **all six targets (+2.9 to +7.5 points)**.
- Fused into a GNN, they raise top-1 hit rate by **up to +3.8 points**.
- Beat the 40-year-standard MMP transformation-frequency prior in AUC on
  **six of six targets**.
- Beat occlusion attribution of an activity-prediction GNN by **+25 to +27
  points of top-1 hit rate**.
- Beat DeepDelta-style pair-differential models in sparse measured
  neighbourhoods (**+9.8 points top-1 at one measured neighbour**) and still
  work at zero neighbours, where pair-differential models cannot score at all.

## Repository layout

```
code/       all experiment code (dataset construction, models, baselines, evaluation)
data/       MMP-derived bond-level datasets for six ChEMBL targets (JSONL)
results/    all reported results (stage-1 feature evaluation, baselines,
            GNN runs with 3 seeds, control experiments, audit evidence)
figures/    key paper figures
paper/      manuscript PDF + LaTeX source
```

## Data provenance

Datasets were built from public ChEMBL bioactivity records (single-target
IC50) for EGFR (CHEMBL203), Thrombin (CHEMBL204), Factor Xa (CHEMBL244),
MAPK14 (CHEMBL260), KDR/VEGFR2 (CHEMBL279) and CDK2 (CHEMBL301), via a
pre-registered matched molecular pair (MMP) protocol
(Hussain–Rea-style cut rules). See `code/build_mmp_dataset.py` for the exact
inclusion rules and `code/fetch_activities.py` for the retrieval script.

## Reproduction

Install dependencies (Python 3.10+):

```bash
pip install -r requirements.txt
```

1. **Dataset** (optional — prebuilt JSONL files are in `data/`):
   `python code/fetch_activities.py` then `python code/build_mmp_dataset.py`
2. **Stage 1 — feature-group evaluation (GBM):**
   `python code/eval_mmp_stage1.py data/mmp_CHEMBL204.jsonl` (per target);
   `python code/eval_variance.py` for per-fold variance and random base rates.
3. **Stage 2 — GNN bond scorer (SPEAR-Mol vs. ablations):**
   `python code/gnn_bond_scorer.py --data data/mmp_CHEMBL204.jsonl --model gnn+spear --seed 0`
   (variants: `gnn`, `gnn+spear`; controls in `gnn_bond_scorer_v2.py`:
   `gnn+struct`, `gnn+shuffled`).
4. **Baselines:** `code/baseline1_freqprior.py` (MMP frequency prior),
   `code/baseline2_attribution.py` (occlusion attribution),
   `code/baseline3_deepdelta.py` (pair-differential).
5. **Neighbourhood-density sweep (pair-differential crossover):**
   see `results/` and the paper §5.

All splits are core-scaffold-grouped 5-fold; GNN results are reported over
3 seeds. Pre-registration decisions are documented at the top of each script.

## License

Code is released under the MIT License (see `LICENSE`). Datasets are derived
from ChEMBL (CC-BY-SA 3.0); please respect the ChEMBL license when reusing
them.

## Contact

Gang Li — ligang@gcut.edu.cn
School of Computer Engineering, Guangzhou City University of Technology
