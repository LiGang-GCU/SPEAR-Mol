# -*- coding: utf-8 -*-
"""TOC graphic for JCIM (<= 8.5 cm x 4.5 cm). Two-panel: true impact vs SPEAR-Mol prediction."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

d = os.path.dirname(os.path.abspath(__file__))
fig = plt.figure(figsize=(3.35, 1.77))  # 8.5 cm x 4.5 cm
gs = fig.add_gridspec(1, 2, wspace=0.02, left=0.01, right=0.99, top=0.86, bottom=0.22)
panels = [("toc_true.png", "(a) true impact", "|$\\Delta$pIC$_{50}$|", 0.43, 1.24),
          ("toc_pred.png", "(b) SPEAR-Mol", "score", 0.049, 0.153)]
for k, (png, title, unit, vmin, vmax) in enumerate(panels):
    ax = fig.add_subplot(gs[k]); ax.axis("off")
    ax.imshow(mpimg.imread(os.path.join(d, png)))
    ax.set_title(title, fontsize=7, loc="left", pad=1)
    sm = ScalarMappable(norm=Normalize(vmin, vmax), cmap="RdBu_r")
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.06, pad=0.02)
    cb.set_label(unit, fontsize=6)
    cb.ax.tick_params(labelsize=5, length=1.5)
fig.savefig("toc_graphic.pdf")
fig.savefig("toc_graphic.png", dpi=300)
print("saved toc_graphic.pdf/.png")
