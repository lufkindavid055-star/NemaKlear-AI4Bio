"""
NemaKlear-AI4Bio | Step 2b: Chai-1 Ternary Co-Folding Analyzer & 3-Model Convergence Auditor
Parses all 50 Chai-1 ternary models (5 core variants x 2 ascaroside ligands x 5 models)
in cofold_outputs_chai1/ and cross-validates against ESM-2 (650M) and AlphaFold 3 (35 models).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
CHAI_OUT = ROOT / "cofold_outputs_chai1"

TM_RANGES = [(30, 50), (62, 82), (108, 128), (144, 164), (186, 206), (327, 347), (357, 377)]
TM_RES_SET = {i for s, e in TM_RANGES for i in range(s, e + 1)}

JOBS = [
    ("WT_ascr18", "WT", "ascr18"),
    ("WT_ascr3", "WT", "ascr3"),
    ("N84V_ascr18", "N84V", "ascr18"),
    ("N84V_ascr3", "N84V", "ascr3"),
    ("V368R_ascr18", "V368R", "ascr18"),
    ("V368R_ascr3", "V368R", "ascr3"),
    ("AI_V368T_ascr18", "AI_V368T", "ascr18"),
    ("AI_V368T_ascr3", "AI_V368T", "ascr3"),
    ("AI_Double1_N84V_I369L_ascr18", "AI_N84V+I369L", "ascr18"),
    ("AI_Double1_N84V_I369L_ascr3", "AI_N84V+I369L", "ascr3"),
]


def _heavy_coords(res) -> np.ndarray:
    return np.array([a.get_coord() for a in res if a.element != "H"])


def _min_heavy_dist(r1, r2) -> float:
    c1, c2 = _heavy_coords(r1), _heavy_coords(r2)
    return float(np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=-1).min())


def _min_heavy_to_coords(res, coords: np.ndarray) -> float:
    c1 = _heavy_coords(res)
    return float(np.linalg.norm(c1[:, None, :] - coords[None, :, :], axis=-1).min())


def main():
    parser = MMCIFParser(QUIET=True)
    rows = []

    for jname, vlabel, lig in JOBS:
        jdir = CHAI_OUT / jname
        if not jdir.exists():
            continue
        has_msa = (jdir / "msa_depth.pdf").exists()
        msa_mode = "MMseqs2" if has_msa else "ESM_Only"

        for m_idx in range(5):
            cif = jdir / f"pred.model_idx_{m_idx}.cif"
            npz = jdir / f"scores.model_idx_{m_idx}.npz"
            if not cif.exists() or not npz.exists():
                continue

            d = np.load(npz)
            agg = float(np.squeeze(d["aggregate_score"]))
            iptm = float(np.squeeze(d["iptm"]))
            ptm = float(np.squeeze(d["ptm"]))
            pc_ptm = np.squeeze(d["per_chain_ptm"])
            mat = d["per_chain_pair_iptm"]
            if mat.ndim == 3:
                mat = mat[0]
            gpa1_iptm = float(max(mat[0, 1], mat[1, 0]))
            lig_iptm = float(max(mat[0, 2], mat[2, 0]))
            clash = bool(np.squeeze(d["has_inter_chain_clashes"])) if "has_inter_chain_clashes" in d else False

            struct = parser.get_structure(f"{jname}_{m_idx}", str(cif))
            ca_chain, cb_chain, cc_chain = list(next(struct.get_models()).get_chains())[:3]
            a_res = {r.id[1]: r for r in ca_chain if r.id[0] == " "}

            tm_plddt = float(np.mean([a_res[i]["CA"].get_bfactor() for i in TM_RES_SET if i in a_res]))
            p368_plddt = float(a_res[368]["CA"].get_bfactor())
            lig_atoms = [a for r in cc_chain for a in r if a.element != "H"]
            lig_coords = np.array([a.get_coord() for a in lig_atoms])
            lig_plddt = float(np.mean([a.get_bfactor() for a in lig_atoms]))
            lig_com = lig_coords.mean(axis=0)

            pocket_com = np.mean([a_res[i]["CA"].get_coord() for i in (110, 189, 338, 368)], axis=0)
            lig_pocket_com = float(np.linalg.norm(lig_com - pocket_com))
            tm3_tm6 = float(np.linalg.norm(a_res[128]["CA"].get_coord() - a_res[327]["CA"].get_coord()))
            r189_w338 = float(np.linalg.norm(a_res[189]["CA"].get_coord() - a_res[338]["CA"].get_coord()))
            k364_368 = _min_heavy_dist(a_res[364], a_res[368])
            d70_368 = _min_heavy_dist(a_res[70], a_res[368])

            lig_r189 = _min_heavy_to_coords(a_res[189], lig_coords)
            lig_w338 = _min_heavy_to_coords(a_res[338], lig_coords)
            lig_368 = _min_heavy_to_coords(a_res[368], lig_coords)

            b_com = np.mean([r["CA"].get_coord() for r in cb_chain if "CA" in r], axis=0)
            ic_com = np.mean([a_res[i]["CA"].get_coord() for i in (62, 128, 206, 327)], axis=0)
            gpa1_ic = float(np.linalg.norm(b_com - ic_com))

            rows.append({
                "Job": jname,
                "Variant": vlabel,
                "Ligand": lig,
                "Model": m_idx,
                "MSA_Mode": msa_mode,
                "Aggregate": round(agg, 4),
                "ipTM": round(iptm, 4),
                "pTM": round(ptm, 4),
                "pTM_GPR2": round(float(pc_ptm[0]), 4),
                "Lig_ipTM": round(lig_iptm, 4),
                "Gpa1_ipTM": round(gpa1_iptm, 4),
                "Has_Clash": clash,
                "TM_Core_pLDDT": round(tm_plddt, 2),
                "Pos368_pLDDT": round(p368_plddt, 2),
                "Lig_pLDDT": round(lig_plddt, 2),
                "TM3_TM6_IC_A": round(tm3_tm6, 2),
                "R189_W338_CA_A": round(r189_w338, 2),
                "K364_Pos368_MinH_A": round(k364_368, 2),
                "D70_Pos368_MinH_A": round(d70_368, 2),
                "Lig_Pocket_COM_A": round(lig_pocket_com, 2),
                "Lig_R189_MinH_A": round(lig_r189, 2),
                "Lig_W338_MinH_A": round(lig_w338, 2),
                "Lig_Pos368_MinH_A": round(lig_368, 2),
                "Gpa1_IC_Dist_A": round(gpa1_ic, 2),
            })

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "chai1_all_50_models.csv", index=False)

    # Job-level summary (canonical 10-job order)
    job_order = [j[0] for j in JOBS]
    jrows = []
    for jname in job_order:
        sub = df[df["Job"] == jname]
        if sub.empty:
            continue
        best = sub.sort_values("Aggregate", ascending=False).iloc[0]
        jrows.append({
            "Job": jname,
            "Variant": best["Variant"],
            "Ligand": best["Ligand"],
            "MSA_Mode": best["MSA_Mode"],
            "Agg_Top": round(float(sub["Aggregate"].max()), 3),
            "ipTM_Top": round(float(sub["ipTM"].max()), 3),
            "ipTM_Mean": round(float(sub["ipTM"].mean()), 3),
            "Gpa1_ipTM_Top": round(float(sub["Gpa1_ipTM"].max()), 3),
            "Gpa1_ipTM_Mean": round(float(sub["Gpa1_ipTM"].mean()), 3),
            "Lig_ipTM_Top": round(float(sub["Lig_ipTM"].max()), 3),
            "Lig_ipTM_Mean": round(float(sub["Lig_ipTM"].mean()), 3),
            "pTM_GPR2_Mean": round(float(sub["pTM_GPR2"].mean()), 3),
            "TM_Core_pLDDT_Mean": round(float(sub["TM_Core_pLDDT"].mean()), 2),
            "TM_Core_pLDDT_SD": round(float(sub["TM_Core_pLDDT"].std()), 2),
            "Pos368_pLDDT_Mean": round(float(sub["Pos368_pLDDT"].mean()), 2),
            "Pos368_pLDDT_SD": round(float(sub["Pos368_pLDDT"].std()), 2),
            "TM3_TM6_IC_Mean": round(float(sub["TM3_TM6_IC_A"].mean()), 2),
            "K364_Pos368_Mean": round(float(sub["K364_Pos368_MinH_A"].mean()), 2),
            "Lig_R189_Min_A": round(float(sub["Lig_R189_MinH_A"].min()), 2),
            "Lig_W338_Min_A": round(float(sub["Lig_W338_MinH_A"].min()), 2),
            "IC_Docked_Models": int((sub["Gpa1_IC_Dist_A"] < 18.0).sum()),
        })
    df_job = pd.DataFrame(jrows)
    df_job.to_csv(RES_DIR / "chai1_job_summary.csv", index=False)

    # 3-Model convergence table (ESM-2 + AF3 + Chai-1 MMseqs2-matched)
    af3_sum = pd.read_csv(RES_DIR / "cofold_variant_summary.csv")
    msa_df = df[df["MSA_Mode"] == "MMseqs2"]
    chai_var = msa_df.groupby("Variant", as_index=False).agg(
        Chai_N_Models=("Model", "count"),
        Chai_TM_pLDDT_Mean=("TM_Core_pLDDT", "mean"),
        Chai_TM_pLDDT_SD=("TM_Core_pLDDT", "std"),
        Chai_Pos368_pLDDT_Mean=("Pos368_pLDDT", "mean"),
        Chai_Pos368_pLDDT_SD=("Pos368_pLDDT", "std"),
        Chai_pTM_GPR2_Mean=("pTM_GPR2", "mean"),
        Chai_K364_368_Mean=("K364_Pos368_MinH_A", "mean"),
        Chai_Gpa1_ipTM_Max=("Gpa1_ipTM", "max"),
        Chai_Lig_ipTM_Max=("Lig_ipTM", "max"),
    )
    conv = af3_sum.merge(chai_var, on="Variant")
    conv.to_csv(RES_DIR / "three_model_convergence.csv", index=False)

    r_af3_chai_368, p_af3_chai_368 = pearsonr(conv["Pos368_pLDDT_Mean"], conv["Chai_Pos368_pLDDT_Mean"])
    r_af3_chai_tm, p_af3_chai_tm = pearsonr(conv["TM_Core_pLDDT_Mean"], conv["Chai_TM_pLDDT_Mean"])
    r_esm_chai_368, p_esm_chai_368 = pearsonr(conv["ESM2_LLR"], conv["Chai_Pos368_pLDDT_Mean"])
    r_esm_chai_tm, p_esm_chai_tm = pearsonr(conv["ESM2_LLR"], conv["Chai_TM_pLDDT_Mean"])

    print(f"[OK] Saved {len(df)} rows -> {RES_DIR / 'chai1_all_50_models.csv'}")
    print(f"[OK] Saved {len(df_job)} rows -> {RES_DIR / 'chai1_job_summary.csv'}")
    print(f"[OK] Saved {len(conv)} rows -> {RES_DIR / 'three_model_convergence.csv'}\n")
    print(df_job[["Job", "MSA_Mode", "Gpa1_ipTM_Top", "Lig_ipTM_Top", "TM_Core_pLDDT_Mean", "Pos368_pLDDT_Mean", "Lig_R189_Min_A", "IC_Docked_Models"]].to_string(index=False))
    print("\n=== 3-Model Convergence Statistics (N=5 core variants, MSA-matched) ===")
    print(f"  AF3 vs Chai-1 Pos368 pLDDT : r = {r_af3_chai_368:.4f} (p = {p_af3_chai_368:.4f})")
    print(f"  AF3 vs Chai-1 7TM pLDDT    : r = {r_af3_chai_tm:.4f} (p = {p_af3_chai_tm:.4f})")
    print(f"  ESM-2 vs Chai-1 Pos368     : r = {r_esm_chai_368:.4f} (p = {p_esm_chai_368:.4f})")
    print(f"  ESM-2 vs Chai-1 7TM pLDDT  : r = {r_esm_chai_tm:.4f} (p = {p_esm_chai_tm:.4f})")


if __name__ == "__main__":
    main()
