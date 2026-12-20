"""
NemaKlear-AI4Bio | Step 1: Full-Length ESM-2 Zero-Shot Evolutionary Landscape,
Allosteric Attention Coupling, Pairwise Epistasis & Cross-Receptor Analysis
for Arthrobotrys oligospora Ascaroside Receptor GPR2 (UniProt: G1X9E2).

Directly benchmarks and extends NKU-China 2026 iGEM (Team #6303) dry-lab docking & MD findings.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

# Exact NKU-China 2026 iGEM AutoDock Vina benchmark (from content/wiki/model-docking.json)
# WT reference: G18 = -6.492 kcal/mol, G3 = -6.625 kcal/mol
NKU26_VINA_BENCHMARK = [
    {"Variant": "WT", "Mutations": [], "G18": -6.492, "G3": -6.625, "dG18": 0.000, "dG3": 0.000, "ddG": 0.000, "Direction": "Reference"},
    {"Variant": "N84V", "Mutations": ["N84V"], "G18": -6.856, "G3": -6.264, "dG18": -0.364, "dG3": 0.361, "ddG": -0.725, "Direction": "ascr#18"},
    {"Variant": "V110C", "Mutations": ["V110C"], "G18": -7.053, "G3": -6.719, "dG18": -0.561, "dG3": -0.094, "ddG": -0.467, "Direction": "ascr#18"},
    {"Variant": "V110M", "Mutations": ["V110M"], "G18": -6.066, "G3": -6.629, "dG18": 0.426, "dG3": -0.004, "ddG": 0.430, "Direction": "ascr#3"},
    {"Variant": "V368R", "Mutations": ["V368R"], "G18": -6.293, "G3": -7.013, "dG18": 0.199, "dG3": -0.388, "ddG": 0.587, "Direction": "ascr#3"},
    {"Variant": "N84V+V110C", "Mutations": ["N84V", "V110C"], "G18": -6.573, "G3": -7.036, "dG18": -0.081, "dG3": -0.411, "ddG": 0.330, "Direction": "Reversed (ascr#3)"},
]

# Key functional & structural sites highlighted in NKU-China 2026 docking & MD
KEY_SITES = {
    11: ("R11", "N-term ECL", "WT ascr#18 carboxylate contact"),
    70: ("D70", "TM2", "Intra-helical electrostatic partner of V368R"),
    84: ("N84", "ECL1 (TM2 exit)", "2026 Saturation Site #1 (N84V -> ascr#18)"),
    89: ("D89", "ECL1", "Transient V368R-ascr#3 sugar H-bond"),
    110: ("V110", "TM3 (ECL entry)", "2026 Saturation Site #2 (V110C / V110M)"),
    181: ("R181", "ECL2", "WT/N84V ascr#3 carboxylate contact"),
    189: ("R189", "TM5 (ECL entry)", "Persistent N84V-ascr#18 salt-bridge anchor (100% MD)"),
    338: ("W338", "TM6 core", "2026 Saturation Site #3; conserved TM6 Trp (toggle-switch region)"),
    345: ("R345", "TM6 (ECL exit)", "Shared carboxylate anchor across WT & V368R"),
    364: ("K364", "TM7", "Shared carboxylate/sugar contact"),
    368: ("V368", "TM7 core", "2026 Saturation Site #4 (V368R -> ascr#3; unresolved MD)"),
}


def fetch_uniprot_entry(acc: str) -> dict:
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.json"
    with urllib.request.urlopen(url, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    seq = data["sequence"]["value"]
    domains = []
    for feat in data.get("features", []):
        ft = feat.get("type", "")
        if ft in ("Transmembrane", "Topological domain"):
            loc = feat.get("location", {})
            domains.append({
                "type": ft,
                "start": int(loc["start"]["value"]),
                "end": int(loc["end"]["value"]),
                "description": feat.get("description", ""),
            })
    return {
        "accession": acc,
        "organism": data.get("organism", {}).get("scientificName", ""),
        "length": len(seq),
        "sequence": seq,
        "domains": domains,
    }


def load_or_fetch_sequences() -> dict:
    cache_path = DATA_DIR / "sequences.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    print("[1/6] Fetching official UniProt sequences & TM topology (G1X9E2, G1XJN1, P08539)...")
    seqs = {
        "GPR2": fetch_uniprot_entry("G1X9E2"),
        "GPR3": fetch_uniprot_entry("G1XJN1"),
        "GPA1": fetch_uniprot_entry("P08539"),
    }
    cache_path.write_text(json.dumps(seqs, indent=2), encoding="utf-8")
    return seqs


def assign_region_labels(length: int, domains: list[dict]) -> list[str]:
    labels = ["Other"] * length
    tm_idx = 0
    ecl_idx = 0
    icl_idx = 0
    for d in sorted(domains, key=lambda x: x["start"]):
        s, e = d["start"], d["end"]
        if d["type"] == "Transmembrane":
            tm_idx += 1
            tag = f"TM{tm_idx}"
        else:
            desc = d["description"].lower()
            if "extracellular" in desc:
                tag = "N-term" if s == 1 else f"ECL{ecl_idx}"
                ecl_idx += 1
            elif "cytoplasmic" in desc:
                icl_idx += 1
                tag = "C-term" if e == length else f"ICL{icl_idx}"
            else:
                tag = d["description"]
        for pos in range(s - 1, min(e, length)):
            labels[pos] = tag
    return labels


@torch.no_grad()
def run_masked_marginal_scan(
    seq: str,
    positions_1idx: list[int],
    tokenizer,
    model,
    device: str,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact ESM-2 masked marginal LLR matrix (len(positions) x 20) and Shannon entropy."""
    aa_ids = [tokenizer.convert_tokens_to_ids(aa) for aa in AA_LIST]
    n_pos = len(positions_1idx)
    llr_mat = np.zeros((n_pos, 20), dtype=np.float32)
    entropies = np.zeros(n_pos, dtype=np.float32)

    for start in range(0, n_pos, batch_size):
        batch_pos = positions_1idx[start : start + batch_size]
        masked_seqs = [
            seq[: p - 1] + tokenizer.mask_token + seq[p:]
            for p in batch_pos
        ]
        inputs = tokenizer(masked_seqs, return_tensors="pt", padding=False).to(device)
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            logits = model(**inputs).logits  # (B, L+2, V)

        for bi, pos in enumerate(batch_pos):
            pos_logits = logits[bi, pos].float()  # index pos corresponds to 1-indexed residue (+1 for <cls>)
            aa_logits = pos_logits[aa_ids]
            log_probs = torch.log_softmax(aa_logits, dim=-1)
            probs = torch.exp(log_probs)
            wt_idx = AA_LIST.index(seq[pos - 1])
            wt_lp = log_probs[wt_idx].item()
            llr_mat[start + bi] = (log_probs - wt_lp).cpu().numpy()
            entropies[start + bi] = float(-(probs * log_probs).sum().item())

    return llr_mat, entropies


@torch.no_grad()
def compute_attention_coupling(seq: str, tokenizer, model, device: str) -> np.ndarray:
    """
    Extract APC-corrected ESM-2 self-attention contact/coupling matrix across final 6 transformer layers.
    High values capture structural proximity and long-range evolutionary/allosteric residue coupling.
    """
    inputs = tokenizer(seq, return_tensors="pt").to(device)
    outputs = model(**inputs, output_attentions=True)
    # outputs.attentions: tuple of num_layers tensors each (1, num_heads, L+2, L+2)
    last_layers = torch.stack(outputs.attentions[-6:], dim=0)[:, 0, :, 1:-1, 1:-1].float()  # (6, H, L, L)
    att_mean = last_layers.mean(dim=(0, 1)).cpu().numpy()  # (L, L)
    # Symmetrize & apply Average Product Correction (APC)
    sym = 0.5 * (att_mean + att_mean.T)
    np.fill_diagonal(sym, 0.0)
    row_mean = sym.mean(axis=1, keepdims=True)
    col_mean = sym.mean(axis=0, keepdims=True)
    global_mean = sym.mean() + 1e-12
    apc = sym - (row_mean @ col_mean) / global_mean
    apc = np.maximum(apc, 0.0)
    np.fill_diagonal(apc, 0.0)
    return apc


def apply_mutations(seq: str, muts: list[str]) -> str:
    chars = list(seq)
    for m in muts:
        wt, pos, new_aa = m[0], int(m[1:-1]), m[-1]
        assert chars[pos - 1] == wt, f"Sequence mismatch for {m}: found {chars[pos-1]}"
        chars[pos - 1] = new_aa
    return "".join(chars)


@torch.no_grad()
def single_site_llr(seq: str, pos_1idx: int, mut_aa: str, wt_aa: str, tokenizer, model, device: str) -> float:
    aa_ids = [tokenizer.convert_tokens_to_ids(aa) for aa in AA_LIST]
    masked = seq[: pos_1idx - 1] + tokenizer.mask_token + seq[pos_1idx:]
    inputs = tokenizer(masked, return_tensors="pt").to(device)
    with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
        logits = model(**inputs).logits[0, pos_1idx].float()
    log_probs = torch.log_softmax(logits[aa_ids], dim=-1)
    return float((log_probs[AA_LIST.index(mut_aa)] - log_probs[AA_LIST.index(wt_aa)]).item())


def compute_pairwise_epistasis(
    wt_seq: str,
    pairs: list[tuple[str, str, str]],
    full_llr_df: pd.DataFrame,
    tokenizer,
    model,
    device: str,
) -> pd.DataFrame:
    """
    Symmetrized conditional PLM epistasis:
      E(m1, m2) = 0.5 * [(LLR(m2 | m1) - LLR(m2)) + (LLR(m1 | m2) - LLR(m1))]
      LLR_joint(m1, m2) = LLR(m1) + LLR(m2) + E(m1, m2)
    """
    rows = []
    for m1, m2, category in pairs:
        wt1, p1, a1 = m1[0], int(m1[1:-1]), m1[-1]
        wt2, p2, a2 = m2[0], int(m2[1:-1]), m2[-1]
        llr1 = float(full_llr_df.loc[p1, a1])
        llr2 = float(full_llr_df.loc[p2, a2])

        seq_m1 = apply_mutations(wt_seq, [m1])
        seq_m2 = apply_mutations(wt_seq, [m2])

        llr2_given_1 = single_site_llr(seq_m1, p2, a2, wt2, tokenizer, model, device)
        llr1_given_2 = single_site_llr(seq_m2, p1, a1, wt1, tokenizer, model, device)

        epi_1to2 = llr2_given_1 - llr2
        epi_2to1 = llr1_given_2 - llr1
        epistasis = 0.5 * (epi_1to2 + epi_2to1)
        llr_additive = llr1 + llr2
        llr_joint = llr_additive + epistasis

        rows.append({
            "Pair": f"{m1}+{m2}",
            "Mut1": m1,
            "Mut2": m2,
            "Category": category,
            "LLR_Mut1": round(llr1, 4),
            "LLR_Mut2": round(llr2, 4),
            "LLR_Additive": round(llr_additive, 4),
            "Epistasis_ddLLR": round(epistasis, 4),
            "LLR_Joint": round(llr_joint, 4),
            "LLR_m2_given_m1": round(llr2_given_1, 4),
            "LLR_m1_given_m2": round(llr1_given_2, 4),
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    seqs = load_or_fetch_sequences()
    gpr2 = seqs["GPR2"]
    gpr3 = seqs["GPR3"]
    gpr2_seq = gpr2["sequence"]
    gpr3_seq = gpr3["sequence"]

    # Sanity-check exact NKU-China 2026 residue positions
    for pos, (lbl, _, _) in KEY_SITES.items():
        assert gpr2_seq[pos - 1] == lbl[0], f"Residue mismatch at {pos}: {gpr2_seq[pos-1]} vs {lbl}"
    assert gpr3_seq[306 - 1] == "W", f"Expected GPR3 W306, got {gpr3_seq[305]}"
    print(f"[OK] Verified GPR2 ({len(gpr2_seq)} aa) & GPR3 ({len(gpr3_seq)} aa) exact NKU-China 2026 positions.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[2/6] Loading {MODEL_NAME} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, attn_implementation="eager")
    if device == "cuda":
        model = model.half()
    model = model.to(device).eval()

    # Step 3: FULL-LENGTH 406 x 20 = 8,120 mutation zero-shot scan
    print(f"[3/6] Running FULL-LENGTH ESM-2 scan on GPR2 ({len(gpr2_seq)} positions x 20 AA = {len(gpr2_seq)*20} variants)...")
    t_scan = time.time()
    all_positions = list(range(1, len(gpr2_seq) + 1))
    llr_mat, entropies = run_masked_marginal_scan(gpr2_seq, all_positions, tokenizer, model, device, batch_size=16)
    print(f"      Full-length scan finished in {time.time() - t_scan:.1f}s!")

    full_llr_df = pd.DataFrame(llr_mat, index=all_positions, columns=AA_LIST)
    full_llr_df.index.name = "Position"
    full_llr_df.to_csv(RES_DIR / "gpr2_full_llr_406x20.csv")

    # Build site-level conservation & domain summary
    regions = assign_region_labels(len(gpr2_seq), gpr2["domains"])
    site_rows = []
    for i, pos in enumerate(all_positions):
        wt_aa = gpr2_seq[i]
        non_wt_scores = [llr_mat[i, j] for j, aa in enumerate(AA_LIST) if aa != wt_aa]
        best_mut_idx = int(np.argmax([llr_mat[i, j] if aa != wt_aa else -999.0 for j, aa in enumerate(AA_LIST)]))
        site_rows.append({
            "Position": pos,
            "WT": wt_aa,
            "Label": f"{wt_aa}{pos}",
            "Region": regions[i],
            "Is_TM": regions[i].startswith("TM"),
            "Mean_LLR": float(np.mean(non_wt_scores)),
            "Min_LLR": float(np.min(non_wt_scores)),
            "Max_NonWT_LLR": float(np.max(non_wt_scores)),
            "Best_Mut": f"{wt_aa}{pos}{AA_LIST[best_mut_idx]}",
            "N_Tolerated_gt_neg2": int(sum(s > -2.0 for s in non_wt_scores)),
            "Entropy": float(entropies[i]),
            "Key_Site_Note": KEY_SITES[pos][2] if pos in KEY_SITES else "",
        })
    site_df = pd.DataFrame(site_rows)
    site_df.to_csv(RES_DIR / "gpr2_site_summary.csv", index=False)

    # Print key site diagnostics
    print("\n--- Key NKU-China 2026 Site Evolutionary Diagnostics (ESM-2 650M) ---")
    for pos in [70, 84, 89, 110, 181, 189, 338, 345, 364, 368]:
        r = site_df[site_df["Position"] == pos].iloc[0]
        print(f"  {r['Label']:>5s} ({r['Region']:<7s}) | Mean LLR={r['Mean_LLR']:6.2f} | Entropy={r['Entropy']:.2f} | Best={r['Best_Mut']} ({r['Max_NonWT_LLR']:+.2f})")

    # Step 4: Attention coupling matrix (allosteric network)
    print("\n[4/6] Computing ESM-2 APC-corrected multi-head attention coupling matrix...")
    # Need float32 attention extraction cleanly
    apc_mat = compute_attention_coupling(gpr2_seq, tokenizer, model, device)
    np.save(RES_DIR / "gpr2_attention_coupling.npy", apc_mat)

    # Extract top coupled residues for N84, V110, W338, V368, R189
    coupling_rows = []
    for focus_pos in [84, 110, 189, 338, 345, 368]:
        scores = apc_mat[focus_pos - 1]
        # exclude local sequence neighbors |i-j| < 6 to isolate true 3D / long-range contacts
        order = np.argsort(scores)[::-1]
        rank = 0
        for idx in order:
            p2 = int(idx + 1)
            if abs(p2 - focus_pos) < 6:
                continue
            rank += 1
            coupling_rows.append({
                "Source_Pos": focus_pos,
                "Source_Label": f"{gpr2_seq[focus_pos-1]}{focus_pos}",
                "Target_Pos": p2,
                "Target_Label": f"{gpr2_seq[p2-1]}{p2}",
                "Target_Region": regions[p2 - 1],
                "Rank": rank,
                "APC_Coupling": float(scores[idx]),
                "Is_Key_Site": p2 in KEY_SITES,
            })
            if rank >= 15:
                break
    coupling_df = pd.DataFrame(coupling_rows)
    coupling_df.to_csv(RES_DIR / "gpr2_longrange_coupling.csv", index=False)

    # Step 5: Benchmark NKU-China 2026 variants + compute pairwise epistasis
    print("[5/6] Evaluating NKU-China 2026 Vina candidates & ESM-2 pairwise epistasis...")
    # Select best folding-safe substitutions at the 4 saturation sites (N84, V110, W338, V368) and first-shell neighbors
    shell_positions = sorted(set(
        list(range(81, 88)) + list(range(107, 114)) + list(range(186, 193)) +
        list(range(335, 349)) + list(range(362, 372))
    ))
    cand_rows = []
    for pos in shell_positions:
        wt_aa = gpr2_seq[pos - 1]
        reg = regions[pos - 1]
        for aa in AA_LIST:
            if aa == wt_aa:
                continue
            llr = float(full_llr_df.loc[pos, aa])
            cand_rows.append({
                "Mutation": f"{wt_aa}{pos}{aa}",
                "Position": pos,
                "WT": wt_aa,
                "Mut": aa,
                "Region": reg,
                "ESM2_LLR": round(llr, 4),
                "Site_Mean_LLR": round(float(site_df.loc[site_df["Position"] == pos, "Mean_LLR"].iloc[0]), 4),
                "Coupling_to_R189": round(float(apc_mat[pos - 1, 188]), 6),
                "Coupling_to_W338": round(float(apc_mat[pos - 1, 337]), 6),
                "Coupling_to_R345": round(float(apc_mat[pos - 1, 344]), 6),
                "Is_2026_Sat_Site": pos in (84, 110, 338, 368),
            })
    cand_df = pd.DataFrame(cand_rows).sort_values("ESM2_LLR", ascending=False)
    cand_df.to_csv(RES_DIR / "gpr2_pocket_shell_candidates.csv", index=False)

    # Top folding-safe alternatives at V368 (for Ch-3) and V110 / N84 / ECL1-TM3-TM7 (for Ch-18 / Ch-3)
    v368_best = cand_df[(cand_df["Position"] == 368) & (cand_df["Mut"] != "R")].head(3)["Mutation"].tolist()
    v110_best = cand_df[(cand_df["Position"] == 110) & (~cand_df["Mut"].isin(["C", "M"]))].head(2)["Mutation"].tolist()
    n84_best = cand_df[(cand_df["Position"] == 84) & (cand_df["Mut"] != "V")].head(2)["Mutation"].tolist()
    # Top tolerated polar/charged or hydrophobic modulators in ECL1 / TM3 / TM7 (excluding invariant R189/W338/D70)
    shell_top_tm7 = cand_df[(cand_df["Position"].between(365, 371)) & (cand_df["Position"] != 368)].head(2)["Mutation"].tolist()
    shell_top_ecl1 = cand_df[(cand_df["Position"].between(82, 87)) & (cand_df["Position"] != 84)].head(2)["Mutation"].tolist()

    epistasis_pairs = [
        # 2026 experimental / docking combinations
        ("N84V", "V110C", "2026_Failed_Double (Vina Reversed)"),
        ("N84V", "V110M", "2026_Cross_Pair"),
        ("N84V", "V368R", "2026_Opposite_Pair"),
        ("V110C", "V368R", "2026_Opposite_Pair"),
        ("V110M", "V368R", "2026_SameDir_ascr3"),
        # Electrostatic rescue hypothesis around V368R + D70
        ("D70E", "V368R", "TM2-TM7_Electrostatic_Probe"),
        ("D70N", "V368R", "TM2-TM7_Electrostatic_Probe"),
    ]
    # Add AI-nominated double mutants pairing N84V with folding-safe V110 / TM7 / ECL1 hits
    for m2 in v110_best:
        epistasis_pairs.append(("N84V", m2, "AI_Safe_ascr18_Pair (N84V+V110x)"))
    for m2 in v368_best[:2]:
        epistasis_pairs.append(("N84V", m2, "AI_Safe_TM7_Pair (N84V+V368x)"))
    for m2 in shell_top_tm7:
        epistasis_pairs.append(("N84V", m2, "AI_Safe_Shell_Pair (N84V+TM7)"))
    for m2 in shell_top_ecl1:
        epistasis_pairs.append(("V110C", m2, "AI_Safe_Shell_Pair (V110C+ECL1)"))
    for m2 in v368_best[:2]:
        epistasis_pairs.append(("V110M", m2, "AI_Safe_ascr3_Pair (V110M+V368x)"))

    epi_df = compute_pairwise_epistasis(gpr2_seq, epistasis_pairs, full_llr_df, tokenizer, model, device)
    epi_df.to_csv(RES_DIR / "gpr2_epistasis_pairs.csv", index=False)

    # Merge NKU-China 2026 benchmark table with ESM-2 single/joint LLR
    bench_rows = []
    for item in NKU26_VINA_BENCHMARK:
        muts = item["Mutations"]
        if len(muts) == 0:
            esm_llr = 0.0
            epi_val = 0.0
        elif len(muts) == 1:
            m = muts[0]
            esm_llr = float(full_llr_df.loc[int(m[1:-1]), m[-1]])
            epi_val = 0.0
        else:
            row_e = epi_df[epi_df["Pair"] == "+".join(muts)].iloc[0]
            esm_llr = float(row_e["LLR_Joint"])
            epi_val = float(row_e["Epistasis_ddLLR"])
        bench_rows.append({
            **item,
            "ESM2_LLR": round(esm_llr, 4),
            "Epistasis_ddLLR": round(epi_val, 4),
            "Region": "WT" if not muts else "+".join(regions[int(m[1:-1]) - 1] for m in muts),
        })
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(RES_DIR / "nku26_benchmark_comparison.csv", index=False)
    print("\n--- NKU-China 2026 Vina vs. ESM-2 Evolutionary Fitness Benchmark ---")
    print(bench_df[["Variant", "Region", "dG18", "dG3", "ddG", "ESM2_LLR", "Epistasis_ddLLR"]].to_string(index=False))

    # Step 6: Cross-receptor conservation check on GPR3 TM6 W306 window vs GPR2 TM6 W338 window
    print("\n[6/6] Running cross-receptor ESM-2 scan on GPR3 (G1XJN1) TM6 W306 window...")
    gpr3_window = list(range(296, 317))  # W306 +/- 10
    gpr2_window = list(range(328, 349))  # W338 +/- 10
    gpr3_llr, gpr3_ent = run_masked_marginal_scan(gpr3_seq, gpr3_window, tokenizer, model, device, batch_size=21)

    cross_rows = []
    for offset in range(-10, 11):
        p2 = 338 + offset
        p3 = 306 + offset
        r2 = site_df[site_df["Position"] == p2].iloc[0]
        w3_aa = gpr3_seq[p3 - 1]
        g3_scores = [gpr3_llr[offset + 10, j] for j, aa in enumerate(AA_LIST) if aa != w3_aa]
        cross_rows.append({
            "Rel_Offset": offset,
            "GPR2_Pos": p2,
            "GPR2_AA": gpr2_seq[p2 - 1],
            "GPR2_Mean_LLR": float(r2["Mean_LLR"]),
            "GPR2_Entropy": float(r2["Entropy"]),
            "GPR3_Pos": p3,
            "GPR3_AA": w3_aa,
            "GPR3_Mean_LLR": float(np.mean(g3_scores)),
            "GPR3_Entropy": float(gpr3_ent[offset + 10]),
            "Identical": gpr2_seq[p2 - 1] == w3_aa,
        })
    cross_df = pd.DataFrame(cross_rows)
    cross_df.to_csv(RES_DIR / "cross_receptor_tm6_conservation.csv", index=False)

    print(f"\n[DONE] All ESM-2 analyses saved to {RES_DIR} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
