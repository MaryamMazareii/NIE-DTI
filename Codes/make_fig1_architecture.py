"""Regenerate Fig1_architecture (HNC-GAT overview).

Detail level is deliberately schematic: boxes name the mechanism, the
manuscript body carries the equations.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

W, H = 2000.0, 1245.0
BLUE, ORANGE, GREEN, PURPLE = "#1f6fb4", "#c0451b", "#2f7d4f", "#7a4fa3"
DARK, GREY = "#222629", "#9aa0a6"
BANDBG, BANDED = "#f3f4f6", "#b7bbc0"
INK = "#1b1f23"

fig = plt.figure(figsize=(15.35, 9.56))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def band(x0, y0, x1, y1, title, note=None, note_xy=None):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=12",
                                linewidth=1.4, linestyle=(0, (6, 5)),
                                edgecolor=BANDED, facecolor=BANDBG, zorder=0))
    ax.text(x0 + 24, y0 + 36, title, fontsize=15, fontweight="bold",
            color="#33383d", va="center", zorder=3)
    if note:
        ax.text(note_xy[0], note_xy[1], note, fontsize=10.5, fontstyle="italic",
                color="#4c5258", ha="center", va="center", zorder=3)


def box(x0, y0, x1, y1, color=DARK, lw=1.8, fc="white", r=8, ls="solid", z=2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=%g" % r,
                                linewidth=lw, edgecolor=color, facecolor=fc,
                                linestyle=ls, zorder=z))


def lab(x, y, s, size=11, color=INK, weight="normal", style="normal",
        ha="center", family=None, z=4):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
            fontstyle=style, ha=ha, va="center", zorder=z, family=family)


def stack(x, y0, lines, size=11, lh=25, **kw):
    for i, s in enumerate(lines):
        lab(x, y0 + i * lh, s, size=size, **kw)


def arrow(p0, p1, color=DARK, rad=0.0, lw=2.0, ls="-", ms=15, z=3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms,
                                 linewidth=lw, color=color, linestyle=ls,
                                 zorder=z, shrinkA=0, shrinkB=0,
                                 connectionstyle="arc3,rad=%g" % rad))


# ---------------------------------------------------------------- glyphs ----
def molecule(cx, cy, R=20, color="#2b3136"):
    """Small 2D skeleton: an aspirin-like ring with two oxygens."""
    a = np.deg2rad(np.arange(0, 360, 60) + 30)
    xs, ys = cx + R * np.cos(a), cy + R * np.sin(a)
    ax.plot(np.append(xs, xs[0]), np.append(ys, ys[0]), color=color, lw=1.7,
            zorder=4, solid_joinstyle="round")
    for i in (0, 2, 4):
        j = (i + 1) % 6
        p = (np.array([xs[i], ys[i]]) - (cx, cy)) * 0.70 + (cx, cy)
        q = (np.array([xs[j], ys[j]]) - (cx, cy)) * 0.70 + (cx, cy)
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=1.4, zorder=4)
    for ang in (30, -30):
        vx, vy = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        ax.plot([cx + R * vx, cx + 1.75 * R * vx],
                [cy + R * vy, cy + 1.75 * R * vy], color=color, lw=1.6, zorder=4)
        ax.text(cx + 2.10 * R * vx, cy + 2.10 * R * vy, "O", fontsize=8.5,
                color="#b23b2e", ha="center", va="center", zorder=4)


def chain(cx, cy, w=84, amp=11, n=9, color=ORANGE):
    """Bead-on-a-string polypeptide."""
    t = np.linspace(0, 2.2 * np.pi, 220)
    ax.plot(cx - w / 2 + w * t / t[-1], cy + amp * np.sin(t),
            color=color, lw=1.7, zorder=4)
    tb = np.linspace(0, 2.2 * np.pi, n)
    for bx, by in zip(cx - w / 2 + w * tb / tb[-1], cy + amp * np.sin(tb)):
        ax.add_patch(Circle((bx, by), 5.0, facecolor="white", edgecolor=color,
                            lw=1.5, zorder=5))


def knn_glyph(cx, cy, R=34):
    ax.add_patch(Circle((cx, cy), R + 11, fill=False, edgecolor=GREY, lw=1.2,
                        linestyle=(0, (4, 4)), zorder=3))
    for ang in (18, 96, 168, 250, 318):
        vx, vy = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        ax.plot([cx, cx + R * vx], [cy, cy + R * vy], color="#8b9196", lw=1.3,
                zorder=3)
        ax.add_patch(Circle((cx + R * vx, cy + R * vy), 6.5, facecolor="white",
                            edgecolor="#5c6b78", lw=1.4, zorder=4))
    for ang in (55, 212):
        vx, vy = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        ax.add_patch(Circle((cx + (R + 27) * vx, cy + (R + 27) * vy), 5.0,
                            facecolor="white", edgecolor="#c5c9cd", lw=1.2,
                            zorder=4))
    ax.add_patch(Circle((cx, cy), 8.5, facecolor=DARK, edgecolor=DARK, lw=1.0,
                        zorder=5))


def concat_bar(x0, x1, y, h=21):
    parts = [(768, BLUE, "768"), (1280, ORANGE, "1280"), (40, GREEN, "")]
    total = sum(p[0] for p in parts)
    x = x0
    for size, col, text in parts:
        w = (x1 - x0) * size / total
        ax.add_patch(Rectangle((x, y), w, h, facecolor=col, edgecolor="white",
                               lw=1.2, alpha=0.85, zorder=4))
        if text:
            ax.text(x + w / 2, y + h / 2, text, fontsize=9.5, color="white",
                    fontweight="bold", ha="center", va="center", zorder=5)
        x += w


# ----------------------------------------------- band 1: representations ----
band(30, 25, 1975, 300, "FROZEN PRETRAINED REPRESENTATIONS",
     "no encoder is fine-tuned; the trainable model operates on fixed vectors",
     (760, 88))

box(120, 100, 560, 180, BLUE)
molecule(186, 140)
lab(250, 126, "drug SMILES", ha="left")
lab(250, 157, "CC(=O)Oc1ccccc1C(=O)O", size=9, color="#5b6167",
    family="DejaVu Sans Mono", ha="left")

box(75, 197, 395, 247, BLUE)
lab(235, 222, "ChemBERTa (frozen)")
box(75, 247, 395, 297, BLUE)
lab(235, 272, "drug embedding, 768-d")
box(437, 197, 820, 247, BLUE)
lab(628, 222, "Morgan fingerprint, 1024-bit")

arrow((215, 180), (235, 197), BLUE, rad=0.15)
arrow((470, 180), (600, 197), BLUE, rad=-0.25)

box(1310, 100, 1790, 180, ORANGE)
chain(1372, 140)
lab(1440, 126, "protein sequence", ha="left")
lab(1440, 157, "MKTAYIAKQRQISFVKSHF...", size=9, color="#5b6167",
    family="DejaVu Sans Mono", ha="left")

box(1367, 197, 1730, 247, ORANGE)
lab(1548, 222, "ESM-2 (frozen)")
box(1367, 247, 1730, 297, ORANGE)
lab(1548, 272, "protein embedding, 1280-d")
arrow((1548, 180), (1548, 197), ORANGE)

# ------------------------------------------------ band 2: graph building ----
band(30, 315, 1975, 578, "GRAPH CONSTRUCTION",
     "computed once per fold over the full entity set; neighbour pool = training entities only",
     (940, 358))

for i, t in enumerate(["$k$-NN in Tanimoto space", "CSLS local scaling",
                       "drug neighbour table"]):
    box(75, 390 + 52 * i, 445, 442 + 52 * i, BLUE)
    lab(260, 416 + 52 * i, t)
for i, t in enumerate(["$k$-NN in ESM-2 Euclidean space", "CSLS local scaling",
                       "protein neighbour table"]):
    box(1315, 390 + 52 * i, 1730, 442 + 52 * i, ORANGE)
    lab(1522, 416 + 52 * i, t)

box(540, 382, 1020, 456, GREY, lw=1.3, ls=(0, (5, 4)), fc="none")
stack(780, 400, ["features and metric are separate:",
                 "the graph is built from fingerprints,",
                 "the network propagates ChemBERTa"], size=10.5, lh=19,
      color="#3f454b")
box(540, 486, 1020, 552, GREY, lw=1.3, ls=(0, (5, 4)), fc="none")
stack(780, 508, ["cold-start simulation: thin the neighbour",
                 "pool each epoch  ( OFF in the reported model )"],
      size=10.5, lh=21, color="#3f454b")

arrow((538, 419), (452, 419), GREY, lw=1.4, ls=(0, (5, 4)), ms=12)
arrow((538, 519), (452, 519), GREY, lw=1.4, ls=(0, (5, 4)), ms=12)
arrow((1022, 528), (1308, 528), GREY, lw=1.4, ls=(0, (5, 4)), ms=12)

knn_glyph(1160, 424)
lab(1160, 478, "retrieved neighbourhood", size=10, style="italic",
    color="#4c5258")
lab(1160, 497, "(far entities stay out)", size=10, style="italic",
    color="#7c8288")

arrow((235, 297), (215, 390), BLUE, rad=0.12)
arrow((600, 247), (300, 390), BLUE, rad=0.18)
arrow((1548, 297), (1548, 390), ORANGE)

# ------------------------------------------------- band 3: per-batch net ----
band(30, 594, 1975, 892, "PER-BATCH MODEL",
     "the shared low-rank input projection is disabled here: both modalities "
     "keep their native width", (1010, 650))

box(57, 722, 330, 842)
stack(193, 752, ["batch expansion:", "$k$-NN neighbours join as",
                 "message-source nodes"], size=10.5, lh=30)
box(352, 722, 602, 842)
stack(477, 745, ["edge gate", "smooth cut-off at a",
                 "learned radius,", "degree cap"], lh=27)
box(626, 722, 882, 842, lw=2.4)
stack(754, 752, ["native widths kept", "drug 768-d", "protein 1280-d"], lh=30,
      weight="bold")
box(906, 700, 1206, 862)
stack(1056, 722, ["cross-neighbourhood", "selection"], lh=27)
stack(1056, 790, ["GCN scorer $\\rightarrow$ affinity",
                  "$\\rightarrow$ Gumbel $\\rightarrow$ top-$k$",
                  "$\\rightarrow$ straight-through"], lh=27)

box(1230, 690, 1622, 880, lw=2.4)
lab(1426, 716, "cross-graph attention, $\\times$2 layers", weight="bold",
    size=11.5)
box(1252, 736, 1600, 782, BLUE, lw=1.5, r=6)
lab(1426, 759, "intra-graph attention (drug)")
box(1252, 784, 1600, 830, DARK, lw=1.5, r=6)
stack(1426, 798, ["cross-modal attention", "mask applied BEFORE softmax"],
      size=10.5, lh=20)
box(1252, 832, 1600, 872, ORANGE, lw=1.5, r=6)
lab(1426, 852, "intra-graph attention (protein)")

box(1656, 722, 1945, 774)
stack(1800, 736, ["readout:", "batch entities only"], size=10.5, lh=21)
box(1656, 796, 1945, 852)
stack(1800, 812, ["residual connection", "to the input features"], size=10.5,
      lh=21)

arrow((330, 782), (352, 782))
arrow((602, 782), (626, 782))
arrow((882, 782), (906, 782))
arrow((1206, 782), (1230, 782))
arrow((1622, 748), (1656, 748))
arrow((1800, 774), (1800, 796))
arrow((200, 546), (150, 722), BLUE, rad=-0.18)
arrow((1548, 546), (1470, 690), ORANGE, rad=0.16)
arrow((1180, 862), (960, 1002), DARK, rad=0.22)
arrow((1900, 852), (1880, 968), PURPLE, rad=-0.12)

# ---------------------------------------------- band 4: heads and losses ----
band(30, 908, 1975, 1225, "HEADS AND LOSSES")

box(45, 1008, 258, 1092, GREEN)
stack(151, 1032, ["known labels:", "training-split", "positives only"],
      size=10.5, lh=24)

box(278, 994, 668, 1108, GREEN)
lab(473, 1018, "neighbour interaction profiles")
stack(473, 1050, ["edge-weighted mean of each",
                  "neighbour's known labels",
                  "$\\rightarrow$ two scalars  $s_{\\mathrm{drug}}$ , "
                  "$s_{\\mathrm{prot}}$"], size=10.5, lh=24)

box(700, 998, 1066, 1108, lw=2.4)
lab(883, 1024, "concatenate", weight="bold", size=12)
concat_bar(724, 1042, 1048)
lab(1043, 1075, "+2", size=8.5, color=GREEN, weight="bold")
lab(883, 1092, "= 2050-d perceptron input", size=10.5)

box(1092, 1048, 1238, 1100)
lab(1165, 1074, "MLP")
box(1264, 1048, 1492, 1100)
lab(1378, 1074, "interaction score")
box(1520, 1040, 1702, 1108, GREEN)
stack(1611, 1062, ["binary", "cross-entropy"], lh=24)

box(1740, 964, 1934, 1020, PURPLE)
stack(1837, 980, ["projection head", "256-d"], size=10.5, lh=22)
box(1740, 1028, 1934, 1108, PURPLE)
stack(1837, 1048, ["hard-negative NT-Xent", "negatives reweighted",
                   "by hardness"], size=10.5, lh=22)

box(1240, 1140, 1950, 1200, lw=2.4)
lab(1595, 1170, "total objective:  cross-entropy  +  $\\lambda$ $\\cdot$ "
                "hard-negative contrastive", weight="bold", size=10.5)

arrow((258, 1050), (278, 1050), GREEN)
arrow((668, 1050), (700, 1050), GREEN)
arrow((1066, 1074), (1092, 1074))
arrow((1238, 1074), (1264, 1074))
arrow((1492, 1074), (1520, 1074), GREEN)
arrow((1611, 1108), (1611, 1140), GREEN)
arrow((1837, 1020), (1837, 1028), PURPLE)
arrow((1860, 1108), (1830, 1140), PURPLE, rad=0.1)

fig.savefig("Fig1_architecture.png", dpi=300, facecolor="white")
fig.savefig("Fig1_architecture.pdf", facecolor="white")
print("written")
