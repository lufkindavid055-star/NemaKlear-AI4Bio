"""
NemaKlear-AI4Bio | Step 3: Publication-Grade Figures (300 DPI, Visually Audited)
Directly generated from real GPU ESM-2 (650M) outputs and AlphaFold DB v6 3D geometry.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

TM_SPANS = [
    ("TM1", 30, 50),
    ("TM2", 62, 82),
    ("TM3", 108, 128),
    ("TM4", 144, 164),
    ("TM5", 186, 206),
    ("TM6", 327, 347),
    ("TM7", 357, 377),
]


def make_fig1():
    site_df = pd.read_csv(RES / "gpr2_site_summary.csv")
    geom_df = pd.read_csv(RES / "gpr2_3d_geometry.csv")
    full_llr = pd.read_csv(RES / "gpr2_full_llr_406x20.csv", index_col=0)
    merged = site_df.merge(geom_df, on="Position")

    rho_plddt, p_plddt = spearmanr(-merged["Mean_LLR"], merged["AF_pLDDT"])

    fig = plt.figure(figsize=(13.8, 9.4))
    gs = GridSpec(2, 1, height_ratios=[1.12, 1.12], hspace=0.38)

    # --- Panel A: Full-length 406-aa Evolutionary Landscape & AlphaFold pLDDT ---
    ax1 = fig.add_subplot(gs[0])
    pos = merged["Position"].values
    mean_llr = merged["Mean_LLR"].values
    plddt = merged["AF_pLDDT"].values

    for name, s, e in TM_SPANS:
        ax1.axvspan(s, e, color="#dbeafe", alpha=0.65, zorder=0)
        ax1.text((s + e) / 2, 1.05, name, ha="center", va="bottom", fontsize=8.5,
                 fontweight="bold", color="#1d4ed8")

    ax1.axvspan(207, 326, color="#f1f5f9", alpha=0.85, zorder=0)
    ax1.text(266.5, -12.6, "ICL3 (120 aa disordered loop, Gpa1 coupling region)",
             ha="center", va="bottom", fontsize=8.4, style="italic", color="#64748b")

    smooth_llr = pd.Series(mean_llr).rolling(5, center=True, min_periods=1).mean().values
    ax1.plot(pos, mean_llr, color="#94a3b8", lw=0.75, alpha=0.65, label="Site Mean ESM-2 LLR (raw)")
    ax1.plot(pos, smooth_llr, color="#0f4c81", lw=1.85, label="ESM-2 Conservation (5-aa smooth)")
    ax1.axhline(-2.5, color="#16a34a", ls="--", lw=1.0, alpha=0.8, label="Folding-safe (LLR = -2.5)")
    ax1.axhline(-8.0, color="#dc2626", ls=":", lw=1.0, alpha=0.75, label="Invariant core (LLR = -8.0)")

    ax1b = ax1.twinx()
    ax1b.plot(pos, plddt, color="#f59e0b", lw=1.15, alpha=0.68, label="AlphaFold v6 pLDDT")
    ax1b.set_ylabel("AlphaFold v6 pLDDT", color="#b45309", fontsize=9.5)
    ax1b.tick_params(axis="y", colors="#b45309")
    ax1b.set_ylim(18, 112)
    ax1b.spines["top"].set_visible(False)

    # Zero-overlap hand-tuned label positions (xytext in data coordinates)
    annot_cfg = {
        70:  ("D70 (-12.3)",  (18, -11.6),  "#dc2626"),
        84:  ("N84 (-0.9)",   (88, 0.25),   "#15803d"),
        110: ("V110 (-8.0)",  (118, -10.8), "#7c3aed"),
        189: ("R189 (-9.7)",  (145, -11.8), "#dc2626"),
        338: ("W338 (-11.0)", (276, -10.9), "#dc2626"),
        345: ("R345 (-8.5)",  (322, -12.6), "#b91c1c"),
        368: ("V368 (-5.9)",  (375, -5.2),  "#ea580c"),
    }
    for p_site, (txt, xytext, col) in annot_cfg.items():
        y_val = float(merged.loc[merged["Position"] == p_site, "Mean_LLR"].iloc[0])
        ax1.scatter([p_site], [y_val], color=col, s=46, zorder=6, edgecolor="white", linewidth=0.9)
        ax1.annotate(
            txt, xy=(p_site, y_val), xytext=xytext,
            fontsize=8.3, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.85),
            zorder=7,
        )

    ax1.set_xlim(1, 406)
    ax1.set_ylim(-13.4, 2.3)
    ax1.set_xlabel("GPR2 Residue Position (UniProt: G1X9E2, 406 aa)")
    ax1.set_ylabel("ESM-2 Mean Mutational LLR\n(More Negative = Strictly Conserved)")
    ax1.set_title("A. Full-Length ESM-2 (650M) Evolutionary Fitness Landscape vs. AlphaFold v6 Structure (8,120 Variants)", loc="left", pad=28)
    ax1.spines["top"].set_visible(False)

    # Put legend cleanly ABOVE plot area (zero overlap with curves/labels!)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01),
               frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.1, ncol=5)

    # Put Spearman badge neatly in the open mid-ICL3 region (x=266, y=-5.6)
    ax1.text(
        266.5, -5.4,
        f"Structure-Evolution Validation\nSpearman ρ(-LLR, pLDDT) = {rho_plddt:.3f}\np = {p_plddt:.1e} (N = 406)",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#92400e",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#fffbeb", edgecolor="#f59e0b", lw=1.0),
        zorder=8,
    )

    # --- Panel B: 20-AA Zero-Shot Substitution Heatmap ---
    ax2 = fig.add_subplot(gs[1])
    focus_pos = [70, 84, 89, 110, 181, 189, 338, 345, 364, 368]
    sub_mat = full_llr.loc[focus_pos].copy()
    ylabels = []
    for p in focus_pos:
        r = merged.loc[merged["Position"] == p].iloc[0]
        ylabels.append(f"{r['Label']} ({r['Region']}, H={r['Entropy']:.2f})")
    sub_mat.index = ylabels

    sns.heatmap(
        sub_mat, cmap="RdYlGn", center=-3.0, vmin=-12.0, vmax=1.5,
        annot=True, fmt=".1f", annot_kws={"size": 7.6},
        linewidths=0.45, linecolor="#e2e8f0",
        cbar_kws={"label": "ESM-2 Masked Marginal LLR (Log-Odds vs. WT)", "pad": 0.015},
        ax=ax2,
    )
    ax2.set_title("B. Zero-Shot Substitution Matrix at Key NKU-China 2026 Functional Sites (Solid Black = 2026 Mutants; Dashed Blue = AI-Safe Alternatives)", loc="left", pad=10)
    ax2.set_xlabel("Substituted Amino Acid")
    ax2.set_ylabel("")

    aa_cols = list(sub_mat.columns)
    for p, aa in [(84, "V"), (110, "C"), (110, "M"), (368, "R")]:
        ax2.add_patch(patches.Rectangle((aa_cols.index(aa), focus_pos.index(p)), 1, 1, fill=False, edgecolor="#0f172a", lw=2.3, zorder=10))
    for p, aa in [(368, "T"), (110, "I"), (364, "R"), (84, "L")]:
        ax2.add_patch(patches.Rectangle((aa_cols.index(aa), focus_pos.index(p)), 1, 1, fill=False, edgecolor="#1d4ed8", lw=2.1, ls="--", zorder=10))

    fig.savefig(FIG_DIR / "Fig1_GPR2_Evolutionary_Landscape.png")
    plt.close(fig)
    print("[OK] Saved Fig1_GPR2_Evolutionary_Landscape.png")


def make_fig2():
    bench = pd.read_csv(RES / "nku26_benchmark_comparison.csv")
    cr = pd.read_csv(RES / "cross_receptor_tm6_conservation.csv")
    rho_cr, p_cr = spearmanr(cr["GPR2_Mean_LLR"], cr["GPR3_Mean_LLR"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.06, 1.04], "wspace": 0.25})

    # --- Panel A: 2026 Vina Selectivity vs ESM-2 Folding Fitness Pareto Diagnostic ---
    ax1.axhspan(-2.5, 1.8, color="#dcfce7", alpha=0.55, label="Folding-Safe Zone (LLR > -2.5)")
    ax1.axhspan(-11.4, -5.0, color="#fee2e2", alpha=0.45, label="High Folding-Risk Zone (LLR < -5.0)")
    ax1.axhline(0, color="#64748b", lw=0.8)
    ax1.axvline(0, color="#64748b", lw=0.8, ls="--")

    colors = {"Reference": "#475569", "ascr#18": "#0284c7", "ascr#3": "#ea580c", "Reversed (ascr#3)": "#9333ea"}
    markers = {"Reference": "s", "ascr#18": "o", "ascr#3": "^", "Reversed (ascr#3)": "D"}
    label_xy = {
        "WT":         (0.08, 0.55),
        "N84V":       (-0.85, 0.72),
        "V110C":      (-0.86, -6.15),
        "V110M":      (0.04, -4.15),
        "V368R":      (0.05, -9.85),
        "N84V+V110C": (0.04, -7.85),
    }

    for _, row in bench.iterrows():
        d = row["Direction"]
        ax1.scatter(row["ddG"], row["ESM2_LLR"], s=118, color=colors[d], marker=markers[d],
                    edgecolor="white", lw=1.2, zorder=6)
        lx, ly = label_xy[row["Variant"]]
        lbl = f"{row['Variant']}\n(ΔΔG={row['ddG']:+.2f}, LLR={row['ESM2_LLR']:+.2f})"
        ax1.annotate(
            lbl, xy=(row["ddG"], row["ESM2_LLR"]), xytext=(lx, ly),
            fontsize=8.0, fontweight="bold", color=colors[d],
            arrowprops=dict(arrowstyle="-", color=colors[d], lw=0.85, alpha=0.75),
            zorder=7,
        )

    ax1.scatter([0.587], [-1.301], s=165, color="#15803d", marker="*", edgecolor="#0f172a", lw=0.8, zorder=8,
                label="AI-Safe TM7 Alternative (V368T, LLR=-1.30)")
    ax1.annotate("", xy=(0.587, -1.62), xytext=(0.587, -9.45),
                 arrowprops=dict(arrowstyle="->", color="#15803d", lw=2.1, ls="--"), zorder=7)
    ax1.text(0.625, -5.3, "+8.52 nats\n(~5,000x\nfolding gain)\nvia V368T",
             fontsize=8.2, fontweight="bold", color="#15803d", va="center")

    ax1.set_xlim(-0.92, 1.02)
    ax1.set_ylim(-11.2, 1.75)
    ax1.set_xlabel("NKU-China 2026 AutoDock Vina ΔΔG (kcal/mol)\n← Shifts toward ascr#18 (Ch-18)   |   Shifts toward ascr#3 (Ch-3) →")
    ax1.set_ylabel("ESM-2 (650M) Zero-Shot Folding Fitness (LLR)")
    ax1.set_title("A. 2026 Vina Selectivity vs. AI Evolutionary Fitness Pareto Audit", loc="left", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94)

    # --- Panel B: Cross-Receptor TM6 Conservation (GPR2 W338 vs GPR3 W306) ---
    sub_cr = cr[cr["Rel_Offset"].between(-5, 7)].copy()
    x = np.arange(len(sub_cr))
    w = 0.36
    ax2.bar(x - w / 2, sub_cr["GPR2_Mean_LLR"], width=w, color="#0f4c81", label="GPR2 (G1X9E2: A333–R345)")
    ax2.bar(x + w / 2, sub_cr["GPR3_Mean_LLR"], width=w, color="#0d9488", label="GPR3 (G1XJN1: A301–M313)")

    for idx, (_, r) in enumerate(sub_cr.iterrows()):
        off = int(r["Rel_Offset"])
        if off in (-4, 0, 3, 4):
            ax2.axvspan(idx - 0.45, idx + 0.45, color="#fee2e2", alpha=0.48, zorder=0)
        elif off == 2:
            ax2.axvspan(idx - 0.45, idx + 0.45, color="#dcfce7", alpha=0.65, zorder=0)
        elif off == 7:
            ax2.axvspan(idx - 0.45, idx + 0.45, color="#fef3c7", alpha=0.78, zorder=0)

    xtick_lbls = [f"{r['GPR2_AA']}{int(r['GPR2_Pos'])}\n/{r['GPR3_AA']}{int(r['GPR3_Pos'])}" for _, r in sub_cr.iterrows()]
    ax2.set_xticks(x)
    ax2.set_xticklabels(xtick_lbls, fontsize=7.6)
    ax2.axhline(0, color="#334155", lw=0.8)
    ax2.set_ylim(-13.2, 2.35)
    ax2.set_ylabel("ESM-2 Site Mean LLR (Conserved = Negative)")
    ax2.set_xlabel("Aligned TM6 Residues (GPR2 / GPR3)")
    ax2.set_title("B. Cross-Receptor TM6 Conservation: Invariant W338/W306 Switch vs. Divergent Anchor", loc="left", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.text(9.0, -12.6, "Red bands: Conserved Y-x3-W-x2-P-T\nactivation switch (Do Not Mutate W338!)",
             ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#b91c1c",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.8))
    ax2.annotate("Plastic site:\nC340V (+3.03)", xy=(7, -3.25), xytext=(4.8, 0.85),
                 fontsize=7.9, fontweight="bold", color="#15803d",
                 arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.0))
    ax2.annotate("Receptor diverger:\nGPR2 R345 vs GPR3 M313", xy=(12, 0.25), xytext=(8.2, 1.05),
                 fontsize=7.9, fontweight="bold", color="#b45309",
                 arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.0))

    ax2.text(
        0.02, 0.03,
        f"21-aa TM6 Correlation\nSpearman ρ = {rho_cr:.3f}\n(p = {p_cr:.2e})",
        transform=ax2.transAxes, fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#94a3b8", lw=0.8),
    )
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.8, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")
    ax2.set_title("B. Cross-Receptor TM6 Conservation: Invariant W338/W306 Switch vs. Divergent Anchor", loc="left", pad=26)
    ax1.set_title("A. 2026 Vina Selectivity vs. AI Evolutionary Fitness Pareto Audit", loc="left", pad=26)

    fig.savefig(FIG_DIR / "Fig2_2026_Benchmark_and_TM6_Conservation.png")
    plt.close(fig)
    print("[OK] Saved Fig2_2026_Benchmark_and_TM6_Conservation.png")


def make_fig3():
    site_df = pd.read_csv(RES / "gpr2_site_summary.csv")
    geom_df = pd.read_csv(RES / "gpr2_3d_geometry.csv")
    merged = site_df.merge(geom_df, on="Position")
    apc = np.load(RES / "gpr2_attention_coupling.npy")
    dist = np.load(RES / "gpr2_3d_ca_dist.npy")
    epi = pd.read_csv(RES / "gpr2_epistasis_pairs.csv")

    rho_cn, p_cn = spearmanr(-merged["Mean_LLR"], merged["ContactNum_10A"])
    L = dist.shape[0]
    iu, ju = np.triu_indices(L, k=12)
    auroc = roc_auc_score((dist[iu, ju] < 8.0).astype(int), apc[iu, ju])

    fig = plt.figure(figsize=(15.6, 5.2))
    gs = GridSpec(1, 3, width_ratios=[1.02, 1.0, 1.24], wspace=0.40)

    # --- Panel A: 3D Burial vs ESM-2 Conservation ---
    ax1 = fig.add_subplot(gs[0])
    dom_class = np.where(merged["Is_TM"], "Transmembrane (TM1–TM7)",
                np.where(merged["Region"].str.startswith("ECL") | (merged["Region"] == "N-term"),
                         "Extracellular (ECL / N-term)", "Intracellular (ICL / C-term)"))
    merged["DomClass"] = dom_class
    pal = {
        "Transmembrane (TM1–TM7)": "#1d4ed8",
        "Extracellular (ECL / N-term)": "#0d9488",
        "Intracellular (ICL / C-term)": "#94a3b8",
    }
    for dc in ["Intracellular (ICL / C-term)", "Extracellular (ECL / N-term)", "Transmembrane (TM1–TM7)"]:
        grp = merged[merged["DomClass"] == dc]
        ax1.scatter(grp["ContactNum_10A"], -grp["Mean_LLR"], s=24, alpha=0.65, color=pal[dc], label=dc, edgecolor="none")

    key_ann = {
        70:  ("D70 (TM2, 25)",   (14.0, 13.0), "#dc2626"),
        338: ("W338 (TM6)",      (2.0, 11.4),  "#dc2626"),
        189: ("R189 (TM5)",      (20.5, 10.6), "#dc2626"),
        110: ("V110 (TM3)",      (5.0, 8.6),   "#7c3aed"),
        368: ("V368 (TM7, 24)",  (14.5, 4.3),  "#ea580c"),
        84:  ("N84 (ECL1 gate)", (17.5, -1.1), "#15803d"),
    }
    for p, (txt, xytext, col) in key_ann.items():
        r = merged.loc[merged["Position"] == p].iloc[0]
        ax1.scatter([r["ContactNum_10A"]], [-r["Mean_LLR"]], s=72, color=col, edgecolor="white", lw=1.0, zorder=6)
        ax1.annotate(txt, xy=(r["ContactNum_10A"], -r["Mean_LLR"]), xytext=xytext,
                     fontsize=7.9, fontweight="bold", color=col,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.9), zorder=7)

    ax1.set_ylim(-2.4, 14.0)
    ax1.set_xlabel("AlphaFold 3D Packing Burial (Cα Neighbors < 10 Å)")
    ax1.set_ylabel("ESM-2 Evolutionary Constraint (-Mean LLR)")
    ax1.set_title(f"A. 3D Burial vs. Evolutionary Constraint\n(Spearman ρ = {rho_cn:.3f}, p = {p_cn:.1e})", loc="left", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.94)

    # --- Panel B: Dual Contact Map ---
    ax2 = fig.add_subplot(gs[1])
    comb = np.zeros((L, L))
    upper_mask = np.triu(np.ones((L, L), dtype=bool), k=6)
    comb[upper_mask] = np.clip((12.0 - dist[upper_mask]) / 8.0, 0, 1)
    lower_mask = np.tril(np.ones((L, L), dtype=bool), k=-6)
    scale = np.percentile(apc[lower_mask], 99.5) + 1e-9
    comb[lower_mask] = np.clip(apc[lower_mask] / scale, 0, 1)

    ax2.imshow(comb, cmap="Blues", origin="upper", aspect="equal", interpolation="nearest")
    ax2.plot([0, L - 1], [0, L - 1], color="#475569", lw=0.8, ls="--")

    ax2.scatter([367], [69], s=60, facecolors="none", edgecolors="#dc2626", lw=1.7, zorder=6)
    ax2.annotate("D70–V368\n(6.3 Å)", xy=(367, 74), xytext=(298, 122),
                 fontsize=7.6, fontweight="bold", color="#dc2626", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9))

    ax2.scatter([337, 188], [188, 109], s=55, facecolors="none", edgecolors="#7c3aed", lw=1.6, zorder=6)
    ax2.text(285, 224, "V110–R189–W338\n(2.8–4.3 Å triad)", fontsize=7.5, fontweight="bold", color="#7c3aed", ha="center")

    ax2.text(0.97, 0.96, "Upper: AlphaFold 3D (<10 Å)", transform=ax2.transAxes, ha="right", va="top",
             fontsize=7.6, fontweight="bold", color="#0f4c81", bbox=dict(facecolor="white", alpha=0.9, edgecolor="#cbd5e1", pad=2.0))
    ax2.text(0.03, 0.04, f"Lower: ESM-2 Attention\nLong-range AUROC = {auroc:.3f}", transform=ax2.transAxes, ha="left", va="bottom",
             fontsize=7.6, fontweight="bold", color="#0f4c81", bbox=dict(facecolor="white", alpha=0.9, edgecolor="#cbd5e1", pad=2.0))

    ax2.set_xlabel("GPR2 Residue Position")
    ax2.set_ylabel("GPR2 Residue Position")
    ax2.set_title("B. ESM-2 Attention vs. 3D Contacts\n(Independent Coupling Validation)", loc="left", pad=8)

    # --- Panel C: Pairwise Epistasis & Joint Fitness ---
    ax3 = fig.add_subplot(gs[2])
    show_pairs = [
        "N84V+I369L",
        "N84V+S365C",
        "N84V+V368T",
        "N84V+V110I",
        "N84V+V110M",
        "N84V+V110C",
        "N84V+V368R",
        "V110M+V368R",
        "D70E+V368R",
    ]
    sub_epi = epi[epi["Pair"].isin(show_pairs)].copy()
    sub_epi["order"] = sub_epi["Pair"].apply(lambda x: show_pairs.index(x))
    sub_epi = sub_epi.sort_values("order", ascending=False)

    y_pos = np.arange(len(sub_epi))
    bar_cols = [
        "#15803d" if r["LLR_Joint"] > -2.8 else ("#dc2626" if "D70E" in r["Pair"] or "V368R" in r["Pair"] else "#7c3aed")
        for _, r in sub_epi.iterrows()
    ]
    ax3.barh(y_pos, sub_epi["LLR_Joint"], color=bar_cols, alpha=0.88, height=0.64, edgecolor="#1e293b", lw=0.6)
    ax3.axvline(-2.5, color="#16a34a", ls="--", lw=1.0)
    ax3.axvline(0, color="#334155", lw=0.8)

    for idx, (_, r) in enumerate(sub_epi.iterrows()):
        val = r["LLR_Joint"]
        ep = r["Epistasis_ddLLR"]
        txt = f"LLR={val:+.2f} | Epi={ep:+.2f}"
        if val >= 0:
            ax3.text(val + 0.3, idx, txt, va="center", ha="left", fontsize=7.6, fontweight="bold", color="#15803d")
        elif val <= -12.0:
            ax3.text(val + 0.4, idx, txt, va="center", ha="left", fontsize=7.5, fontweight="bold", color="white")
        else:
            ax3.text(0.35, idx, txt, va="center", ha="left", fontsize=7.5, fontweight="bold", color="#1e293b")

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(sub_epi["Pair"], fontsize=8.3, fontweight="bold")
    ax3.set_xlim(-17.8, 10.2)
    ax3.set_xlabel("ESM-2 Joint Double-Mutant LLR (Higher = Safer Folding)")
    ax3.set_title("C. Conditional Pairwise Epistasis & Safe Pairs\n(Peak TM2–TM7 Coupling at D70E+V368R = +0.33)", loc="left", pad=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "Fig3_3D_Geometry_Attention_and_Epistasis.png")
    plt.close(fig)
    print("[OK] Saved Fig3_3D_Geometry_Attention_and_Epistasis.png")


def make_fig4():
    full_llr = pd.read_csv(RES / "gpr2_full_llr_406x20.csv", index_col=0)
    epi = pd.read_csv(RES / "gpr2_epistasis_pairs.csv")

    fig = plt.figure(figsize=(13.8, 6.4))
    gs = GridSpec(2, 1, height_ratios=[0.95, 1.18], hspace=0.30)

    # --- Panel A: Clean Schematic ---
    ax = fig.add_subplot(gs[0])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)

    stages = [
        (0.8,  "1. Evolutionary Filter\n(ESM-2 650M)", "Full-length 8,120-variant\nzero-shot LLR scan;\neliminate folding-lethal\nTM core mutations", "#eff6ff", "#1d4ed8"),
        (20.8, "2. 3D & Allosteric Audit\n(AlphaFold + Attention)", "Cross-check burial (CN10Å),\nattention contacts (AUROC=0.75)\n& TM6 Y-W-P-T hinge\nconservation across orthologs", "#f0fdfa", "#0f766e"),
        (40.8, "3. Epistasis Screen\n(Conditional PLM)", "Symmetrized double-mutant\nLLR & epistasis filtering;\ndetect TM2–TM7 conflicts\n(D70–V368 = +0.33)", "#faf5ff", "#7e22ce"),
        (60.8, "4. Dual Co-Folding Audit\n(AF3 35 + Chai-1 50)", "85 models verified!\nAF3 vs Chai-1 r = 0.981;\naudit ipTM, TM7 rescue &\nR189 ligand proximity", "#fff7ed", "#c2410c"),
        (80.8, "5. Wet-Lab DBTL\n(CEN.PK2-1C Yeast)", "Prioritize Top-5 safe\nvariants for CRISPR knock-in\n(BBa_26P7J5V3); cut\nscreening burden >70%", "#f0fdf4", "#15803d"),
    ]
    bw = 16.8
    for x0, title, body, fc, ec in stages:
        box = patches.FancyBboxPatch((x0, 2.8), bw, 23.0, boxstyle="round,pad=0.5,rounding_size=1.2",
                                     facecolor=fc, edgecolor=ec, lw=1.6)
        ax.add_patch(box)
        ax.text(x0 + bw / 2, 23.8, title, ha="center", va="top", fontsize=8.5, fontweight="bold", color=ec)
        ax.text(x0 + bw / 2, 12.6, body, ha="center", va="center", fontsize=7.7, color="#1e293b", linespacing=1.35)
        if x0 < 80:
            ax.annotate("", xy=(x0 + 19.6, 14.3), xytext=(x0 + bw + 0.6, 14.3),
                        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.8))

    ax.set_title("A. Generalizable AI4Bio GPCR Activation-State Rational Engineering Pipeline (2026 NemaKlear Audit → 2027 Transferable Workflow)",
                 loc="left", pad=6, fontsize=10.8, fontweight="bold")

    # --- Panel B: Actionable Ranked Wet-Lab Priority Table ---
    ax_t = fig.add_subplot(gs[1])
    ax_t.axis("off")

    llr_c340v = float(full_llr.loc[340, "V"])
    llr_n84v = float(full_llr.loc[84, "V"])
    llr_v368t = float(full_llr.loc[368, "T"])
    llr_v368r = float(full_llr.loc[368, "R"])
    llr_v110i = float(full_llr.loc[110, "I"])
    epi_n84v_i369l = float(epi.loc[epi["Pair"] == "N84V+I369L", "LLR_Joint"].iloc[0])
    epi_n84v_v368t = float(epi.loc[epi["Pair"] == "N84V+V368T", "LLR_Joint"].iloc[0])

    table_data = [
        ["N84V (2026 Ch-18)", "ECL1 gate", f"{llr_n84v:+.2f}", "SAFE (Keep)", "Pareto winner (ΔΔG=-0.73); AF3 83.9 & Chai-1 90.6/87.8; 3/5 IC-dock"],
        ["V368T (AI Ch-3 Rescue)", "TM7 core", f"{llr_v368t:+.2f}", "PRIORITY TEST", "3-model rescue: AF3 +12.5 & Chai-1 +8.4 (90.8); ascr#3->R189 4.8Å"],
        ["N84V + I369L (AI Ch-18)", "ECL1 + TM7", f"{epi_n84v_i369l:+.2f}", "PRIORITY TEST", "AF3 #1 (ipTM 0.24, TM 86.1) + Chai-1 pTM 0.731 & ascr#18->R189 3.9Å"],
        ["N84V + S365C (AI Dual)", "ECL1 + TM7", "+0.61", "PRIORITY TEST", "Rescues N84V+V110C collapse: AF3 TM 83.6, ipTM 0.17, TM3–TM6 11.7Å"],
        ["C340V (AI TM6 Modulator)", "TM6 W-A-C-P", f"{llr_c340v:+.2f}", "EXPLORATORY", "Hyper-tolerant (+3.03) neighbor inside conserved W338-P341 hinge"],
        ["N84V + V110C (2026 Audit)", "ECL1 + TM3", "-6.97", "HIGH RISK", "Lowest AF3 fold confidence (TM 79.9, pTM 0.58, ipTM 0.13); avoid V110C"],
        ["V368R (2026 Ch-3 Audit)", "TM7 core", f"{llr_v368r:+.2f}", "HIGH RISK", "3-model collapse: AF3 74.4 (pocket 11.4Å) & Chai-1 82.4 (ascr#3 >13Å)"],
    ]
    col_labels = ["Candidate Variant", "Region", "ESM-2 LLR", "AI Decision", "Mechanistic & Wet-Lab Rationale (Part: BBa_26P7J5V3)"]

    tbl = ax_t.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=[0.20, 0.10, 0.08, 0.11, 0.51],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1.0, 1.58)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            decision = table_data[r - 1][3]
            if decision == "HIGH RISK":
                bg = "#fef2f2"
            elif decision == "SAFE (Keep)":
                bg = "#eff6ff"
            elif decision == "PRIORITY TEST":
                bg = "#f0fdf4"
            else:
                bg = "#f8fafc"
            cell.set_facecolor(bg)
            if c == 3:
                col_txt = "#dc2626" if decision == "HIGH RISK" else ("#15803d" if "PRIORITY" in decision else "#1d4ed8")
                cell.set_text_props(color=col_txt, fontweight="bold")
            elif c == 0:
                cell.set_text_props(fontweight="bold")

    ax_t.set_title("B. Quantitative Wet-Lab Prioritization Table (Integrated ESM-2 + AlphaFold 3 + Chai-1 3-Model Verification)",
                   loc="left", pad=6, fontsize=10.8, fontweight="bold")

    fig.savefig(FIG_DIR / "Fig4_Pipeline_and_WetLab_Prioritization.png")
    plt.close(fig)
    print("[OK] Saved Fig4_Pipeline_and_WetLab_Prioritization.png")


def make_fig5():
    """Fig 5: Independent AlphaFold Server (AF3) 7-variant x 5-model Co-Folding Validation (35 structures)."""
    all_df = pd.read_csv(RES / "cofold_structure_metrics.csv")
    sum_df = pd.read_csv(RES / "cofold_variant_summary.csv")

    fig = plt.figure(figsize=(15.4, 5.35))
    gs = GridSpec(1, 3, width_ratios=[1.02, 1.15, 1.12], wspace=0.46)

    col_map = {
        "WT": "#475569",
        "N84V": "#2563eb",
        "V368R": "#dc2626",
        "N84V+V110C": "#9333ea",
        "AI_V368T": "#15803d",
        "AI_N84V+I369L": "#059669",
        "AI_N84V+S365C": "#0d9488",
    }

    # --- Panel A: Cross-Model Correlation (ESM-2 LLR vs AF3 7TM Core pLDDT) ---
    ax1 = fig.add_subplot(gs[0])
    x = sum_df["ESM2_LLR"].values
    y = sum_df["TM_Core_pLDDT_Mean"].values
    yerr = sum_df["TM_Core_pLDDT_SD"].values
    r_tm, p_tm = pearsonr(x, y)
    r_368, p_368 = pearsonr(x, sum_df["Pos368_pLDDT_Mean"].values)

    # Linear trendline
    m_slope, b_int = np.polyfit(x, y, 1)
    x_line = np.linspace(-10.8, 3.2, 100)
    ax1.plot(x_line, m_slope * x_line + b_int, color="#94a3b8", ls="--", lw=1.3, zorder=1)
    ax1.axvspan(-11.2, -5.0, color="#fee2e2", alpha=0.45, zorder=0)
    ax1.axvspan(-2.5, 3.5, color="#dcfce7", alpha=0.38, zorder=0)

    for _, row in sum_df.iterrows():
        v = row["Variant"]
        c = col_map[v]
        ax1.errorbar(
            row["ESM2_LLR"], row["TM_Core_pLDDT_Mean"], yerr=row["TM_Core_pLDDT_SD"],
            fmt="o", color=c, ecolor=c, elinewidth=1.2, capsize=3.5, markersize=8.5,
            markeredgecolor="white", markeredgewidth=0.9, zorder=5,
        )

    label_offsets = {
        "V368R": (-9.5, 82.2, "left"),
        "N84V+V110C": (-5.1, 80.2, "left"),
        "AI_V368T": (-1.9, 85.9, "right"),
        "WT": (-0.2, 86.3, "center"),
        "N84V": (-0.7, 82.4, "right"),
        "AI_N84V+S365C": (0.75, 81.9, "center"),
        "AI_N84V+I369L": (2.15, 87.6, "right"),
    }
    for _, row in sum_df.iterrows():
        v = row["Variant"]
        tx, ty, ha = label_offsets[v]
        ax1.annotate(
            v.replace("AI_", "AI "), xy=(row["ESM2_LLR"], row["TM_Core_pLDDT_Mean"]),
            xytext=(tx, ty), ha=ha, va="center", fontsize=7.8, fontweight="bold", color=col_map[v],
            arrowprops=dict(arrowstyle="-", color=col_map[v], lw=0.75, alpha=0.75),
        )

    ax1.text(
        0.03, 0.04,
        f"7TM pLDDT: r = {r_tm:.3f} (p = {p_tm:.4f})\nPos368 pLDDT: r = {r_368:.3f} (p = {p_368:.4f})\nN = 7 variants × 5 AF3 models",
        transform=ax1.transAxes, fontsize=7.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
    )
    ax1.set_xlim(-11.2, 3.3)
    ax1.set_ylim(77.0, 88.6)
    ax1.set_xlabel("ESM-2 (650M) Evolutionary Fitness LLR (nats)")
    ax1.set_ylabel("AlphaFold 3 7TM Core Mean pLDDT (± SD)")
    ax1.set_title("A. Cross-Model Validation: ESM-2 vs. AF3\n(Independent 7TM Folding Stability)", loc="left", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Local Pos368 pLDDT Rescue & R189-W338 Orthosteric Pocket Integrity ---
    ax2 = fig.add_subplot(gs[1])
    order_labels = ["WT", "N84V", "V368R", "AI_V368T", "N84V+V110C", "AI_N84V+I369L", "AI_N84V+S365C"]
    short_labels = ["WT", "N84V", "V368R\n(2026)", "AI\nV368T", "N84V+\nV110C", "AI Dbl1\n+I369L", "AI Dbl2\n+S365C"]
    sub_ord = sum_df.set_index("Variant").loc[order_labels].reset_index()
    xpos = np.arange(len(order_labels))
    bar_colors = [col_map[v] for v in order_labels]

    bars = ax2.bar(xpos, sub_ord["Pos368_pLDDT_Mean"], width=0.56, color=bar_colors, alpha=0.80, edgecolor="#1e293b", lw=0.7, zorder=2)
    # Overlay individual 5 model dots
    for i, v in enumerate(order_labels):
        vals = all_df.loc[all_df["Variant"] == v, "Pos368_pLDDT"].values
        jitter = np.linspace(-0.14, 0.14, len(vals))
        ax2.scatter(np.full_like(vals, i, dtype=float) + jitter, vals, color="#0f172a", s=14, alpha=0.75, zorder=4)

    ax2.set_ylim(66, 97)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(short_labels, fontsize=7.6, fontweight="bold")
    ax2.set_ylabel("AF3 Pos368 Local pLDDT (5-Model Bar + Dots)", color="#0f172a")
    ax2.spines["top"].set_visible(False)

    # Highlight rescue arrow V368R -> AI_V368T
    ax2.annotate(
        "+12.5\nrescue", xy=(3, 87.6), xytext=(2.05, 92.8),
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#15803d",
        arrowprops=dict(arrowstyle="-|>", color="#15803d", lw=1.3, connectionstyle="arc3,rad=-0.18"),
    )

    # Secondary axis: Top-1 R189-W338 Orthosteric Pocket C-alpha distance
    ax2b = ax2.twinx()
    ax2b.plot(xpos, sub_ord["R189_W338_Top1"], color="#ea580c", marker="D", markersize=6.2,
              lw=1.7, ls="-", markeredgecolor="white", markeredgewidth=0.7, label="Top-1 R189–W338 Dist (Å)", zorder=6)
    ax2b.axhline(8.76, color="#ea580c", ls=":", lw=1.0, alpha=0.65)
    ax2b.annotate(
        "Pocket torn\n11.38 Å!", xy=(2, 11.38), xytext=(3.35, 11.65),
        ha="left", va="center", fontsize=7.6, fontweight="bold", color="#c2410c",
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.1),
    )
    ax2b.set_ylim(7.5, 12.6)
    ax2b.set_ylabel("R189–W338 Pocket Cα Dist (Å)", color="#c2410c")
    ax2b.tick_params(axis="y", colors="#c2410c")
    ax2b.spines["top"].set_visible(False)
    ax2.set_title("B. TM7 Structural Rescue & Pocket Distortion\n(V368R Collapse vs. AI_V368T Restoration)", loc="left", pad=8)

    # --- Panel C: Apo GPR2-Gpa1 ipTM vs TM3-TM6 Intracellular Opening ---
    ax3 = fig.add_subplot(gs[2])
    ax3.axvspan(10.0, 10.75, color="#fee2e2", alpha=0.45, zorder=0)
    ax3.axvspan(11.4, 12.75, color="#dcfce7", alpha=0.38, zorder=0)

    for _, row in sum_df.iterrows():
        v = row["Variant"]
        c = col_map[v]
        sub_v = all_df[all_df["Variant"] == v]
        ax3.scatter(sub_v["TM3_TM6_IC_Dist_A"], sub_v["ipTM"], color=c, s=20, alpha=0.35, zorder=3)
        ax3.scatter(
            [row["TM3_TM6_IC_Mean"]], [row["ipTM_Top1"]], color=c, s=95,
            marker="*" if v.startswith("AI_") else "o",
            edgecolor="white", linewidth=0.9, zorder=6,
        )

    c_labels = {
        "AI_N84V+I369L": (12.19, 0.24, (11.35, 0.244), "right", "AI N84V+I369L\n(ipTM=0.24, IC-docked)"),
        "AI_N84V+S365C": (11.65, 0.17, (11.82, 0.198), "center", "AI N84V+S365C\n(0.17)"),
        "AI_V368T": (11.66, 0.15, (11.98, 0.146), "left", "AI V368T\n(0.15, max 0.19)"),
        "N84V": (11.28, 0.16, (11.22, 0.180), "center", "N84V (0.16)"),
        "WT": (10.98, 0.14, (10.78, 0.158), "right", "WT (0.14)"),
        "N84V+V110C": (10.99, 0.13, (10.06, 0.125), "left", "N84V+V110C\n(0.13, low fold)"),
        "V368R": (10.49, 0.19, (10.52, 0.219), "left", "V368R (0.19*)\nEC pocket artifact!"),
    }
    for v, (px, py, (tx, ty), ha, txt) in c_labels.items():
        ax3.annotate(
            txt, xy=(px, py), xytext=(tx, ty), ha=ha, va="center",
            fontsize=7.3, fontweight="bold", color=col_map[v],
            arrowprops=dict(arrowstyle="-", color=col_map[v], lw=0.75, alpha=0.8),
        )

    ax3.text(
        0.03, 0.03,
        "Apo (ligand-free) basal ipTM = 0.13–0.24\n*V368R Gpa1 mis-docks to EC W338 (13.3 Å)",
        transform=ax3.transAxes, fontsize=7.3, style="italic", color="#334155",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fffbeb", edgecolor="#fde68a", alpha=0.95),
    )
    ax3.set_xlim(10.0, 12.88)
    ax3.set_ylim(0.072, 0.265)
    ax3.set_xlabel("AF3 TM3(128)–TM6(327) IC Opening Dist (Å)")
    ax3.set_ylabel("AF3 GPR2–Gpa1 α5 Complex ipTM")
    ax3.set_title("C. Apo-State ipTM vs. TM3–TM6 Opening\n(Separating True IC Docking from Artifacts)", loc="left", pad=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "Fig5_AlphaFold3_Cofold_Validation.png")
    plt.close(fig)
    print("[OK] Saved Fig5_AlphaFold3_Cofold_Validation.png")


def make_fig6():
    """Fig 6: Chai-1 Ternary Co-Folding (50 models) & 3-Model Convergence (ESM-2 + AF3 + Chai-1)."""
    conv = pd.read_csv(RES / "three_model_convergence.csv")
    jdf = pd.read_csv(RES / "chai1_job_summary.csv")

    fig = plt.figure(figsize=(16.2, 5.25))
    gs = GridSpec(1, 3, width_ratios=[1.00, 1.15, 1.12], wspace=0.58)

    col_map = {
        "WT": "#475569",
        "N84V": "#2563eb",
        "V368R": "#dc2626",
        "AI_V368T": "#15803d",
        "AI_N84V+I369L": "#059669",
    }

    # --- Panel A: 3-Model Convergence (AF3 vs Chai-1 Pos368 pLDDT) ---
    ax1 = fig.add_subplot(gs[0])
    x = conv["Pos368_pLDDT_Mean"].values
    y = conv["Chai_Pos368_pLDDT_Mean"].values
    r_368, p_368 = pearsonr(x, y)
    r_tm, p_tm = pearsonr(conv["TM_Core_pLDDT_Mean"], conv["Chai_TM_pLDDT_Mean"])
    r_esm, p_esm = pearsonr(conv["ESM2_LLR"], y)

    m_s, b_i = np.polyfit(x, y, 1)
    xl = np.linspace(72.5, 91.5, 100)
    ax1.plot(xl, m_s * xl + b_i, color="#94a3b8", ls="--", lw=1.3, zorder=1)
    ax1.axvspan(71.5, 81.0, color="#fee2e2", alpha=0.45, zorder=0)
    ax1.axvspan(85.0, 92.0, color="#dcfce7", alpha=0.40, zorder=0)

    for _, row in conv.iterrows():
        v = row["Variant"]
        c = col_map[v]
        ax1.errorbar(
            row["Pos368_pLDDT_Mean"], row["Chai_Pos368_pLDDT_Mean"],
            xerr=row["Pos368_pLDDT_SD"], yerr=row["Chai_Pos368_pLDDT_SD"],
            fmt="o", color=c, ecolor=c, elinewidth=1.2, capsize=3.2, markersize=8.5,
            markeredgecolor="white", markeredgewidth=0.9, zorder=5,
        )

    lbl_a = {
        "V368R": (76.2, 83.6, "left"),
        "AI_V368T": (83.2, 92.2, "right"),
        "N84V": (83.2, 89.2, "right"),
        "WT": (87.8, 92.5, "center"),
        "AI_N84V+I369L": (88.4, 88.4, "center"),
    }
    for _, row in conv.iterrows():
        v = row["Variant"]
        tx, ty, ha = lbl_a[v]
        ax1.annotate(
            v.replace("AI_", "AI "), xy=(row["Pos368_pLDDT_Mean"], row["Chai_Pos368_pLDDT_Mean"]),
            xytext=(tx, ty), ha=ha, va="center", fontsize=8.0, fontweight="bold", color=col_map[v],
            arrowprops=dict(arrowstyle="-", color=col_map[v], lw=0.8, alpha=0.8),
        )

    ax1.text(
        0.04, 0.04,
        f"AF3 vs Chai-1 Pos368: r = {r_368:.3f} (p = {p_368:.4f})\n"
        f"AF3 vs Chai-1 7TM:    r = {r_tm:.3f} (p = {p_tm:.4f})\n"
        f"ESM-2 vs Chai-1 368:  r = {r_esm:.3f} (p = {p_esm:.4f})",
        transform=ax1.transAxes, fontsize=7.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
    )
    ax1.set_xlim(71.5, 92.0)
    ax1.set_ylim(79.5, 93.8)
    ax1.set_xlabel("AlphaFold 3 Pos368 Mean pLDDT (± SD)")
    ax1.set_ylabel("Chai-1 (MMseqs2) Pos368 Mean pLDDT (± SD)")
    ax1.set_title("A. 3-Model Convergence (ESM-2 / AF3 / Chai-1)\n(Independent Validation of V368R vs. V368T)", loc="left", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Chai-1 Ternary Pos368 pLDDT & Closest Ligand-R189 Distance ---
    ax2 = fig.add_subplot(gs[1])
    v_order = ["WT", "N84V", "V368R", "AI_V368T", "AI_N84V+I369L"]
    v_short = ["WT", "N84V", "V368R\n(2026)", "AI\nV368T", "AI Dbl1\n+I369L"]
    x_idx = np.arange(len(v_order))
    w = 0.36

    p18 = [float(jdf[(jdf["Variant"] == v) & (jdf["Ligand"] == "ascr18")]["Pos368_pLDDT_Mean"].iloc[0]) for v in v_order]
    p3  = [float(jdf[(jdf["Variant"] == v) & (jdf["Ligand"] == "ascr3")]["Pos368_pLDDT_Mean"].iloc[0]) for v in v_order]
    r18 = [float(jdf[(jdf["Variant"] == v) & (jdf["Ligand"] == "ascr18")]["Lig_R189_Min_A"].iloc[0]) for v in v_order]
    r3  = [float(jdf[(jdf["Variant"] == v) & (jdf["Ligand"] == "ascr3")]["Lig_R189_Min_A"].iloc[0]) for v in v_order]

    b18 = ax2.bar(x_idx - w/2, p18, width=w, color="#2563eb", alpha=0.80, edgecolor="#1e293b", lw=0.7, label="Pos368 pLDDT (+ascr#18)")
    b3  = ax2.bar(x_idx + w/2, p3,  width=w, color="#0d9488", alpha=0.82, edgecolor="#1e293b", lw=0.7, label="Pos368 pLDDT (+ascr#3)")
    # Hatch WT_ascr18 explicitly to mark ESM-only (no MSA) confounder!
    b18[0].set_hatch("//")
    b18[0].set_facecolor("#cbd5e1")
    b18[2].set_facecolor("#dc2626")
    b3[2].set_facecolor("#ef4444")

    ax2.text(x_idx[0] - w/2, p18[0] + 0.35, "ESM*", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#475569")
    ax2.annotate(
        "+8.7 rescue\n(90.9)", xy=(x_idx[3] + w/2, p3[3] + 0.3), xytext=(x_idx[3] + 0.42, 95.2),
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#15803d",
        arrowprops=dict(arrowstyle="-|>", color="#15803d", lw=1.2, connectionstyle="arc3,rad=0.15"),
    )

    ax2.set_ylim(76, 99.8)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(v_short, fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Chai-1 Pos368 Local pLDDT (5-Model Mean)")
    ax2.spines["top"].set_visible(False)

    # Secondary axis: Closest Ligand-R189 distance (excluding ESM-only WT_ascr18)
    ax2b = ax2.twinx()
    ax2b.scatter(x_idx[1:] - w/2, r18[1:], color="#ea580c", marker="D", s=46, edgecolor="white", lw=0.8, zorder=6, label="Min Lig–R189 (+ascr#18)")
    ax2b.scatter(x_idx + w/2, r3, color="#f59e0b", marker="s", s=46, edgecolor="#7c2d12", lw=0.8, zorder=6, label="Min Lig–R189 (+ascr#3)")
    ax2b.axhline(5.0, color="#ea580c", ls=":", lw=1.0, alpha=0.65)

    ax2b.annotate("13.2 Å\nexcluded!", xy=(x_idx[2] + w/2, r3[2]), xytext=(x_idx[2] - 0.55, 14.3),
                  ha="center", va="center", fontsize=7.2, fontweight="bold", color="#b91c1c",
                  bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#fecaca", alpha=0.92),
                  arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0))
    ax2b.annotate("4.79 Å", xy=(x_idx[3] + w/2, r3[3]), xytext=(x_idx[3] - 0.12, 2.3),
                  ha="center", va="center", fontsize=7.2, fontweight="bold", color="#15803d",
                  bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#bbf7d0", alpha=0.92),
                  arrowprops=dict(arrowstyle="->", color="#15803d", lw=0.9))
    ax2b.annotate("3.94 Å!", xy=(x_idx[4] - w/2, r18[4]), xytext=(x_idx[4] + 0.18, 2.3),
                  ha="center", va="center", fontsize=7.3, fontweight="bold", color="#059669",
                  bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#a7f3d0", alpha=0.92),
                  arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))

    ax2b.set_ylim(1.0, 19.2)
    ax2b.set_ylabel("Min Lig–R189 Dist (Å)", color="#c2410c")
    ax2b.tick_params(axis="y", colors="#c2410c")
    ax2b.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 0.995), fontsize=6.4, frameon=True, framealpha=0.95, ncol=2)
    ax2.set_title("B. Chai-1 Ternary Stability & R189 Proximity\n(V368R Collapse vs. AI V368T / Dbl1 Pocket Entry)", loc="left", pad=8)

    # --- Panel C: MSA vs ESM-Only Audit & Ternary Interface ipTM Breakdown ---
    ax3 = fig.add_subplot(gs[2])
    short_jobs = [
        "WT +18 (ESM*)", "WT +3 (MSA)",
        "N84V +18", "N84V +3",
        "V368R +18", "V368R +3",
        "AI V368T +18", "AI V368T +3",
        "AI Dbl1 +18", "AI Dbl1 +3",
    ]
    y_pos = np.arange(len(jdf))[::-1]
    h = 0.37

    g_vals = jdf["Gpa1_ipTM_Top"].values
    l_vals = jdf["Lig_ipTM_Top"].values

    bg_bars = ax3.barh(y_pos + h/2, g_vals, height=h, color="#1d4ed8", alpha=0.82, edgecolor="#1e293b", lw=0.6)
    bl_bars = ax3.barh(y_pos - h/2, l_vals, height=h, color="#f59e0b", alpha=0.88, edgecolor="#78350f", lw=0.6)
    bg_bars[0].set_hatch("//")
    bg_bars[0].set_facecolor("#94a3b8")

    # Shade AF3 Apo Gpa1 ipTM band (0.13-0.24)
    ax3.axvspan(0.13, 0.24, color="#dbeafe", alpha=0.50, zorder=0)

    for i, (gv, lv) in enumerate(zip(g_vals, l_vals)):
        yp = y_pos[i]
        ax3.text(gv + 0.010, yp + h/2, f"{gv:.2f}" + (" (5/5 IC, no MSA)" if i == 0 else ""),
                 va="center", ha="left", fontsize=7.0, fontweight="bold", color="#1e3a8a" if i > 0 else "#475569")
        ax3.text(lv + 0.010, yp - h/2, f"{lv:.2f}", va="center", ha="left", fontsize=6.8, color="#92400e")

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(short_jobs, fontsize=7.6, fontweight="bold")
    ax3.set_xlim(0.0, 0.86)
    ax3.set_xlabel("Chai-1 Interface Confidence (Chain-Pair ipTM)")
    leg_handles = [
        patches.Patch(facecolor="#1d4ed8", edgecolor="#1e293b", alpha=0.82, label="Top GPR2–Gpa1 ipTM (MSA)"),
        patches.Patch(facecolor="#f59e0b", edgecolor="#78350f", alpha=0.88, label="Top GPR2–Ligand ipTM"),
        patches.Patch(facecolor="#dbeafe", edgecolor="none", alpha=0.7, label="AF3 Apo ipTM band (0.13–0.24)"),
    ]
    ax3.legend(handles=leg_handles, loc="lower right", fontsize=6.8, frameon=True, framealpha=0.95)
    ax3.text(
        0.98, 0.43,
        "Data-Integrity Audit:\n• *WT+18 fell back to ESM-only\n  (0 MSA -> generic GPCR prior 0.57)\n• 9 MMseqs2 runs match AF3 (0.16–0.22)\n• Unrestrained glycolipid Lig ipTM\n  0.12–0.13 -> needs pocket restraints",
        transform=ax3.transAxes, ha="right", va="center", fontsize=6.8, style="italic", color="#334155",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fffbeb", edgecolor="#fde68a", alpha=0.96),
    )
    ax3.set_title("C. Ternary ipTM & Cross-Kingdom MSA Audit\n(Unbiased Audit of ESM-Only vs. MMseqs2 Runs)", loc="left", pad=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "Fig6_Chai1_Ternary_and_3Model_Convergence.png")
    plt.close(fig)
    print("[OK] Saved Fig6_Chai1_Ternary_and_3Model_Convergence.png")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("[DONE] Visually polished 6 publication-grade figures saved to:", FIG_DIR)
