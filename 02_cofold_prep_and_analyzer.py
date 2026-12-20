"""
NemaKlear-AI4Bio | Step 2: Activation-State Ternary Co-Folding Input Generator
(AlphaFold Server JSON + Chai-1 FASTA + Boltz-1 YAML) & Automated mmCIF Structure Analyzer.

Evaluates GPR2 variants in complex with:
  - Chain A: Arthrobotrys oligospora GPR2 (WT / 2026 mutants / AI-nominated folding-safe variants)
  - Chain B: Saccharomyces cerevisiae Gpa1 C-terminal alpha-5 activation helix (P08539)
  - Ligand C (Boltz-1 / Chai-1): ascr#18 (PPN-enriched) or ascr#3 (free-living enriched)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
COFOLD_IN = ROOT / "cofold_inputs"
COFOLD_OUT = ROOT / "cofold_outputs"

# Verified canonical SMILES for nematode ascarosides (PubChem / NP-MRD)
SMILES_ASCR18 = "C[C@@H](O[C@H](O[C@@H](C)[C@@H](C1)O)[C@@H]1O)CCCCCCCCC(O)=O"
SMILES_ASCR3 = "C[C@H](CCCC\\C=C\\C(O)=O)O[C@@H]1O[C@@H](C)[C@H](O)C[C@H]1O"


def apply_mutations(seq: str, muts: list[str]) -> str:
    chars = list(seq)
    for m in muts:
        wt, pos, new_aa = m[0], int(m[1:-1]), m[-1]
        assert chars[pos - 1] == wt, f"Mismatch at {pos}: expected {wt}, got {chars[pos-1]}"
        chars[pos - 1] = new_aa
    return "".join(chars)


def select_variants_for_cofold(gpr2_seq: str) -> dict[str, dict]:
    """Select 2026 benchmarks + top AI-nominated folding-safe / low-epistasis-conflict variants."""
    variants = {
        "WT": {"muts": [], "role": "2026 Wild-Type Reference"},
        "N84V": {"muts": ["N84V"], "role": "2026 Ch-18 Candidate (MD-supported R189 anchor)"},
        "V368R": {"muts": ["V368R"], "role": "2026 Ch-3 Candidate (TM7 charge burden, unresolved MD)"},
        "N84V_V110C": {"muts": ["N84V", "V110C"], "role": "2026 Reversed Double Mutant (Negative Vina Synergy)"},
    }

    cand_path = RES_DIR / "gpr2_pocket_shell_candidates.csv"
    epi_path = RES_DIR / "gpr2_epistasis_pairs.csv"

    if cand_path.exists():
        cand_df = pd.read_csv(cand_path)
        # AI-nominated folding-safe replacement at V368 (avoiding positive charge in TM7 core)
        v368_safe = cand_df[(cand_df["Position"] == 368) & (cand_df["Mut"] != "R")].head(1)
        if len(v368_safe) > 0:
            m = v368_safe.iloc[0]["Mutation"]
            variants[f"AI_{m}"] = {
                "muts": [m],
                "role": f"AI-Nominated Folding-Safe TM7 Substitution (LLR={v368_safe.iloc[0]['ESM2_LLR']:+.2f})",
            }

    if epi_path.exists():
        epi_df = pd.read_csv(epi_path)
        ai_pairs = epi_df[epi_df["Category"].str.startswith("AI_Safe")].sort_values("LLR_Joint", ascending=False)
        for idx, (_, row) in enumerate(ai_pairs.head(2).iterrows(), start=1):
            m1, m2 = row["Mut1"], row["Mut2"]
            variants[f"AI_Double{idx}_{m1}_{m2}"] = {
                "muts": [m1, m2],
                "role": f"AI Epistasis-Screened Double Mutant (Joint LLR={row['LLR_Joint']:+.2f}, Epi={row['Epistasis_ddLLR']:+.2f})",
            }

    for vname, info in variants.items():
        info["sequence"] = apply_mutations(gpr2_seq, info["muts"])
    return variants


def generate_cofold_inputs():
    seqs = json.loads((DATA_DIR / "sequences.json").read_text(encoding="utf-8"))
    gpr2_seq = seqs["GPR2"]["sequence"]
    gpa1_seq = seqs["GPA1"]["sequence"]
    gpa1_alpha5 = gpa1_seq[-25:]  # C-terminal alpha-5 activation helix (engages GPCR TM3/TM5/TM6 intracellular cavity)

    variants = select_variants_for_cofold(gpr2_seq)

    boltz_dir = COFOLD_IN / "boltz_yaml"
    chai_dir = COFOLD_IN / "chai_fasta"
    boltz_dir.mkdir(parents=True, exist_ok=True)
    chai_dir.mkdir(parents=True, exist_ok=True)

    # 1. AlphaFold Server JSON (protein-protein binary activation complex: GPR2 + Gpa1 alpha-5)
    af_jobs = []
    for vname, info in variants.items():
        af_jobs.append({
            "name": f"NKU_AI4Bio_{vname}_Gpa1_alpha5",
            "modelSeeds": [],
            "sequences": [
                {"proteinChain": {"sequence": info["sequence"], "count": 1}},
                {"proteinChain": {"sequence": gpa1_alpha5, "count": 1}},
            ],
        })
    (COFOLD_IN / "alphafoldserver_gpr2_gpa1.json").write_text(
        json.dumps(af_jobs, indent=2), encoding="utf-8"
    )

    # 2. Boltz-1 YAML + Chai-1 FASTA (ternary activation complex: GPR2 + Gpa1 alpha-5 + ascr#18 / ascr#3)
    ligands = {"ascr18": SMILES_ASCR18, "ascr3": SMILES_ASCR3}
    summary_rows = []
    for vname, info in variants.items():
        for lname, smi in ligands.items():
            # Boltz-1 YAML
            yaml_str = (
                "version: 1\n"
                "sequences:\n"
                "  - protein:\n"
                "      id: A\n"
                f"      sequence: {info['sequence']}\n"
                "  - protein:\n"
                "      id: B\n"
                f"      sequence: {gpa1_alpha5}\n"
                "  - ligand:\n"
                "      id: C\n"
                f"      smiles: '{smi}'\n"
            )
            (boltz_dir / f"{vname}_{lname}.yaml").write_text(yaml_str, encoding="utf-8")

            # Chai-1 FASTA format (upload directly to lab.chaidiscovery.com)
            chai_fasta = (
                f">protein|name=GPR2_{vname}\n{info['sequence']}\n"
                f">protein|name=Gpa1_alpha5\n{gpa1_alpha5}\n"
                f">ligand|name={lname}\n{smi}\n"
            )
            (chai_dir / f"{vname}_{lname}.fasta").write_text(chai_fasta, encoding="utf-8")

        summary_rows.append({
            "Variant": vname,
            "Mutations": "+".join(info["muts"]) if info["muts"] else "WT",
            "Role": info["role"],
            "Length": len(info["sequence"]),
        })

    pd.DataFrame(summary_rows).to_csv(RES_DIR / "cofold_variant_manifest.csv", index=False)
    print(f"[OK] Generated {len(af_jobs)} AlphaFold Server jobs -> {COFOLD_IN / 'alphafoldserver_gpr2_gpa1.json'}")
    print(f"[OK] Generated {len(variants)*2} Chai-1 FASTA files -> {chai_dir}")
    print(f"[OK] Generated {len(variants)*2} Boltz-1 YAML files -> {boltz_dir}")


def _get_ca(chain, res_id: int):
    if res_id in chain and "CA" in chain[res_id]:
        return chain[res_id]["CA"].get_coord()
    return None


TM_RANGES = [(30, 50), (62, 82), (108, 128), (144, 164), (186, 206), (327, 347), (357, 377)]
TM_RES_SET = {i for s, e in TM_RANGES for i in range(s, e + 1)}

VARIANT_DISPLAY = {
    "wt": ("WT", "2026 Wild-Type Reference", 0.00),
    "n84v": ("N84V", "2026 Ch-18 Candidate", +0.09),
    "v368r": ("V368R", "2026 Ch-3 Candidate", -9.82),
    "n84v_v110c": ("N84V+V110C", "2026 Reversed Double", -6.97),
    "ai_v368t": ("AI_V368T", "AI TM7 Folding-Safe Rescue", -1.30),
    "ai_double1_n84v_i369l": ("AI_N84V+I369L", "AI Epistasis-Safe Double #1", +2.07),
    "ai_double2_n84v_s365c": ("AI_N84V+S365C", "AI Epistasis-Safe Double #2", +0.61),
}


def _min_heavy_dist(res1, res2) -> float:
    c1 = np.array([a.get_coord() for a in res1 if a.element != "H"])
    c2 = np.array([a.get_coord() for a in res2 if a.element != "H"])
    if len(c1) == 0 or len(c2) == 0:
        return np.nan
    return float(np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=-1).min())


def analyze_cofold_outputs():
    """Parse downloaded AlphaFold Server / Chai / Boltz model .cif structures + confidence JSONs in cofold_outputs/."""
    from Bio.PDB import MMCIFParser

    COFOLD_OUT.mkdir(parents=True, exist_ok=True)
    # Exclude template .cif files inside templates/ subdirectories
    cif_files = sorted(
        p for p in COFOLD_OUT.rglob("*.cif")
        if "templates" not in p.parts and ("_model_" in p.stem or p.parent == COFOLD_OUT)
    )
    if not cif_files:
        print(f"[INFO] No model .cif files found in {COFOLD_OUT} yet. Upload files from {COFOLD_IN} to Chai-1 Web / AlphaFold Server and place results here.")
        return

    parser = MMCIFParser(QUIET=True)
    rows = []
    for cif_path in cif_files:
        struct = parser.get_structure(cif_path.stem, str(cif_path))
        model = next(struct.get_models())
        chains = list(model.get_chains())
        chain_a = chains[0]  # GPR2
        chain_b = chains[1] if len(chains) > 1 else None  # Gpa1 alpha-5

        # Parse variant key & model index
        stem_low = cif_path.stem.lower()
        model_idx = int(stem_low.split("_model_")[-1]) if "_model_" in stem_low else 0
        vkey = cif_path.parent.name.lower().replace("fold_nku_ai4bio_", "").replace("_gpa1_alpha5", "")
        vlabel, vrole, esm_llr = VARIANT_DISPLAY.get(vkey, (vkey, "Custom", np.nan))

        # Extract pLDDT from B-factor field (C-alpha)
        plddts_a = [res["CA"].get_bfactor() for res in chain_a if "CA" in res]
        plddts_tm = [res["CA"].get_bfactor() for res in chain_a if res.id[1] in TM_RES_SET and "CA" in res]
        plddts_tm7 = [res["CA"].get_bfactor() for res in chain_a if 357 <= res.id[1] <= 377 and "CA" in res]
        plddts_b = [res["CA"].get_bfactor() for res in chain_b if "CA" in res] if chain_b is not None else []
        mean_plddt_a = float(np.mean(plddts_a)) if plddts_a else np.nan
        mean_plddt_tm = float(np.mean(plddts_tm)) if plddts_tm else np.nan
        mean_plddt_tm7 = float(np.mean(plddts_tm7)) if plddts_tm7 else np.nan
        mean_plddt_b = float(np.mean(plddts_b)) if plddts_b else np.nan
        plddt_368 = float(chain_a[368]["CA"].get_bfactor()) if 368 in chain_a and "CA" in chain_a[368] else np.nan

        # Key GPCR structural metrics (Angstroms)
        ca_tm3_ic = _get_ca(chain_a, 128)
        ca_tm6_ic = _get_ca(chain_a, 327)
        tm3_tm6_dist = float(np.linalg.norm(ca_tm3_ic - ca_tm6_ic)) if (ca_tm3_ic is not None and ca_tm6_ic is not None) else np.nan

        ca_d70 = _get_ca(chain_a, 70)
        ca_368 = _get_ca(chain_a, 368)
        d70_368_ca = float(np.linalg.norm(ca_d70 - ca_368)) if (ca_d70 is not None and ca_368 is not None) else np.nan
        d70_368_min = _min_heavy_dist(chain_a[70], chain_a[368]) if (70 in chain_a and 368 in chain_a) else np.nan
        k364_368_min = _min_heavy_dist(chain_a[364], chain_a[368]) if (364 in chain_a and 368 in chain_a) else np.nan

        ca_r189 = _get_ca(chain_a, 189)
        ca_w338 = _get_ca(chain_a, 338)
        r189_w338_ca = float(np.linalg.norm(ca_r189 - ca_w338)) if (ca_r189 is not None and ca_w338 is not None) else np.nan

        # Check Gpa1 alpha5 center-of-mass distance to intracellular cavity vs extracellular pocket
        gpa1_ic_dist = np.nan
        gpa1_ec_dist = np.nan
        if chain_b is not None:
            b_coords = np.array([res["CA"].get_coord() for res in chain_b if "CA" in res])
            if len(b_coords) > 0:
                b_com = b_coords.mean(axis=0)
                ic_com = np.mean([_get_ca(chain_a, i) for i in (62, 128, 206, 327)], axis=0)
                ec_com = np.mean([_get_ca(chain_a, i) for i in (84, 110, 189, 338)], axis=0)
                gpa1_ic_dist = float(np.linalg.norm(b_com - ic_com))
                gpa1_ec_dist = float(np.linalg.norm(b_com - ec_com))

        # Check matching confidence JSON (AlphaFold Server / Chai / Boltz)
        iptm = ptm = ptm_a = ptm_b = rank_score = pae_ab_min = frac_dis = np.nan
        for conf_cand in [
            cif_path.parent / (cif_path.stem.replace("model_", "summary_confidences_") + ".json"),
            cif_path.with_suffix(".json"),
        ]:
            if conf_cand.exists():
                cdata = json.loads(conf_cand.read_text(encoding="utf-8"))
                iptm = cdata.get("iptm", cdata.get("aggregate_score", np.nan))
                ptm = cdata.get("ptm", np.nan)
                rank_score = cdata.get("ranking_score", np.nan)
                frac_dis = cdata.get("fraction_disordered", np.nan)
                cptm = cdata.get("chain_ptm", [])
                if len(cptm) >= 2:
                    ptm_a, ptm_b = cptm[0], cptm[1]
                pae_mat = cdata.get("chain_pair_pae_min", [])
                if len(pae_mat) >= 2:
                    pae_ab_min = min(pae_mat[0][1], pae_mat[1][0])
                break

        rows.append({
            "Variant_Key": vkey,
            "Variant": vlabel,
            "Role": vrole,
            "ESM2_LLR": esm_llr,
            "Model": model_idx,
            "Structure": cif_path.stem,
            "ipTM": round(float(iptm), 4) if not pd.isna(iptm) else np.nan,
            "pTM": round(float(ptm), 4) if not pd.isna(ptm) else np.nan,
            "pTM_GPR2": round(float(ptm_a), 4) if not pd.isna(ptm_a) else np.nan,
            "pTM_Gpa1": round(float(ptm_b), 4) if not pd.isna(ptm_b) else np.nan,
            "Ranking_Score": round(float(rank_score), 4) if not pd.isna(rank_score) else np.nan,
            "PAE_AB_Min_A": round(float(pae_ab_min), 2) if not pd.isna(pae_ab_min) else np.nan,
            "GPR2_Mean_pLDDT": round(mean_plddt_a, 2),
            "TM_Core_pLDDT": round(mean_plddt_tm, 2),
            "TM7_pLDDT": round(mean_plddt_tm7, 2),
            "Pos368_pLDDT": round(plddt_368, 2),
            "Gpa1_Mean_pLDDT": round(mean_plddt_b, 2),
            "TM3_TM6_IC_Dist_A": round(tm3_tm6_dist, 2),
            "D70_Pos368_CA_A": round(d70_368_ca, 2),
            "D70_Pos368_MinHeavy_A": round(d70_368_min, 2),
            "K364_Pos368_MinHeavy_A": round(k364_368_min, 2),
            "R189_W338_CA_A": round(r189_w338_ca, 2),
            "Gpa1_IC_Dist_A": round(gpa1_ic_dist, 2),
            "Gpa1_EC_Dist_A": round(gpa1_ec_dist, 2),
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RES_DIR / "cofold_structure_metrics.csv", index=False)

    # Variant-level summary across the 5 AF3 models (preserving canonical order)
    order = ["wt", "n84v", "v368r", "n84v_v110c", "ai_v368t", "ai_double1_n84v_i369l", "ai_double2_n84v_s365c"]
    summ_rows = []
    for vk in order:
        sub = df_out[df_out["Variant_Key"] == vk].sort_values("Model")
        if sub.empty:
            continue
        top = sub.iloc[0]
        summ_rows.append({
            "Variant": top["Variant"],
            "Role": top["Role"],
            "ESM2_LLR": top["ESM2_LLR"],
            "ipTM_Top1": top["ipTM"],
            "ipTM_Max": round(float(sub["ipTM"].max()), 3),
            "ipTM_Mean": round(float(sub["ipTM"].mean()), 3),
            "ipTM_SD": round(float(sub["ipTM"].std()), 3),
            "pTM_Top1": top["pTM"],
            "pTM_Mean": round(float(sub["pTM"].mean()), 3),
            "pTM_GPR2_Mean": round(float(sub["pTM_GPR2"].mean()), 3),
            "Rank_Top1": top["Ranking_Score"],
            "PAE_AB_Min_Top1": top["PAE_AB_Min_A"],
            "TM_Core_pLDDT_Mean": round(float(sub["TM_Core_pLDDT"].mean()), 2),
            "TM_Core_pLDDT_SD": round(float(sub["TM_Core_pLDDT"].std()), 2),
            "TM7_pLDDT_Mean": round(float(sub["TM7_pLDDT"].mean()), 2),
            "Pos368_pLDDT_Mean": round(float(sub["Pos368_pLDDT"].mean()), 2),
            "Pos368_pLDDT_SD": round(float(sub["Pos368_pLDDT"].std()), 2),
            "TM3_TM6_IC_Mean": round(float(sub["TM3_TM6_IC_Dist_A"].mean()), 2),
            "TM3_TM6_IC_SD": round(float(sub["TM3_TM6_IC_Dist_A"].std()), 2),
            "R189_W338_Top1": top["R189_W338_CA_A"],
            "R189_W338_Mean": round(float(sub["R189_W338_CA_A"].mean()), 2),
            "K364_368_MinHeavy_Mean": round(float(sub["K364_Pos368_MinHeavy_A"].mean()), 2),
            "D70_368_MinHeavy_Mean": round(float(sub["D70_Pos368_MinHeavy_A"].mean()), 2),
        })

    df_sum = pd.DataFrame(summ_rows)
    df_sum.to_csv(RES_DIR / "cofold_variant_summary.csv", index=False)
    print(f"[OK] Saved {len(df_out)} model rows -> {RES_DIR / 'cofold_structure_metrics.csv'}")
    print(f"[OK] Saved {len(df_sum)} variant summary rows -> {RES_DIR / 'cofold_variant_summary.csv'}\n")
    print(df_sum[["Variant", "ESM2_LLR", "ipTM_Top1", "ipTM_Mean", "pTM_Mean", "TM_Core_pLDDT_Mean", "Pos368_pLDDT_Mean", "TM3_TM6_IC_Mean", "R189_W338_Top1"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true", help="Analyze downloaded .cif structures in cofold_outputs/")
    args = ap.parse_args()
    if args.analyze:
        analyze_cofold_outputs()
    else:
        generate_cofold_inputs()


if __name__ == "__main__":
    main()
