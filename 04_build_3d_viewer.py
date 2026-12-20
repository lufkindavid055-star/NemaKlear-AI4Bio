"""
NemaKlear-AI4Bio | Step 4: Self-Contained Interactive 3D Molecular Structure Viewer Builder
=========================================================================================
Reads 6 real AlphaFold 3 & Chai-1 mmCIF structures plus quantitative metrics from
`results/cofold_structure_metrics.csv` and `results/chai1_all_50_models.csv`, computes
exact 3D inter-atomic distance vectors and key residue annotations, and compiles a
single standalone HTML app (`report/NemaKlear_3D_Structure_Viewer.html`) that embeds
all mmCIF coordinates directly in JavaScript (zero CORS issues via `file:///`).

Embedded Showcase Structures (6):
  1. AF3 WT (Baseline)                        - model_0
  2. AF3 V368R (2026 Collapse & EC Artifact)  - model_0
  3. AF3 AI V368T (TM7 Folding-Safe Rescue)   - model_0
  4. AF3 AI N84V+I369L (Physiological IC)     - model_1
  5. Chai-1 AI N84V+I369L + ascr#18 (Ternary) - model_idx_4 (Lig-R189 = 3.94 A)
  6. Chai-1 AI V368T + ascr#3 (Ternary)       - model_idx_0 (Lig-R189 = 4.79 A)
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"
OUT_HTML = REPORT_DIR / "NemaKlear_3D_Structure_Viewer.html"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

TM_RANGES = [(30, 50), (62, 82), (108, 128), (144, 164), (186, 206), (327, 347), (357, 377)]

KEY_RESIDUE_ROLES = {
    70:  ("TM2 Core Anchor", "TM2 埋藏极性锚点", "core"),
    84:  ("Ch-18 Shell Site", "ascr#18 口袋外壳位点", "pocket"),
    110: ("TM3 Pocket Wall", "TM3 结合口袋壁", "pocket"),
    128: ("TM3 IC Activation", "TM3 胞内激活位点", "ic"),
    189: ("Orthosteric Anchor", "正构配体核心锚点 R189", "pocket"),
    327: ("TM6 IC Activation", "TM6 胞内激活位点", "ic"),
    338: ("TM6 Toggle Switch", "TM6 门控开关 W338", "pocket"),
    364: ("TM7 Charge Partner", "TM7 核心电荷伙伴 K364", "core"),
    368: ("TM7 Core Switch", "TM7 核心热点 368 位", "core"),
    369: ("TM7 Epistasis Site", "TM7 上位性协同位点 369", "core"),
}

SHOWCASE_SPECS = [
    {
        "id": "af3_wt",
        "engine": "AlphaFold 3",
        "title_en": "AF3 · WT (Baseline)",
        "title_zh": "AF3 · 野生型基线对照",
        "short_label": "WT · Model 0",
        "badge_en": "Baseline",
        "badge_zh": "基线对照",
        "badge_type": "baseline",
        "source": "af3",
        "csv_key": ("wt", 0),
        "cif_rel": "cofold_outputs/fold_nku_ai4bio_wt_gpa1_alpha5/fold_nku_ai4bio_wt_gpa1_alpha5_model_0.cif",
        "mutated_positions": [],
        "esm2_llr": 0.00,
        "ligand_name": None,
        "takeaway_en": (
            "Intact 7TM scaffold (7TM pLDDT 85.25, Pos368 pLDDT 88.63) with a tight orthosteric "
            "gate (R189–W338 = 8.76 Å) and compact basal TM3–TM6 cavity (11.20 Å)."
        ),
        "takeaway_zh": (
            "野生型 GPR2 保持完整七次跨膜骨架（7TM pLDDT 85.25，V368 pLDDT 88.63），"
            "正构门控 R189–W338 间距 8.76 Å 紧凑稳定，作为所有突变的基准参照。"
        ),
    },
    {
        "id": "af3_v368r",
        "engine": "AlphaFold 3",
        "title_en": "AF3 · V368R (2026 Collapse)",
        "title_zh": "AF3 · V368R (2026 折叠塌陷与假象)",
        "short_label": "V368R · Model 0",
        "badge_en": "2026 Risk",
        "badge_zh": "2026 高危预警",
        "badge_type": "risk",
        "source": "af3",
        "csv_key": ("v368r", 0),
        "cif_rel": "cofold_outputs/fold_nku_ai4bio_v368r_gpa1_alpha5/fold_nku_ai4bio_v368r_gpa1_alpha5_model_0.cif",
        "mutated_positions": [368],
        "esm2_llr": -9.82,
        "ligand_name": None,
        "takeaway_en": (
            "Introducing Arg368 adjacent to K364 collapses TM7 confidence (Pos368 pLDDT drops to 75.87), "
            "tears the R189–W338 pocket gate open to 11.38 Å, shrinks TM3–TM6 to 10.08 Å, and causes "
            "Gpa1 α5 to mis-dock onto the extracellular W338 rim (13.33 Å EC artifact)!"
        ),
        "takeaway_zh": (
            "在 TM7 埋藏核心 K364 旁引入带正电 R368 导致静电排斥：Pos368 pLDDT 暴跌至 75.87（切至 pLDDT 视图立见），"
            "正构门控 R189–W338 被撕裂至 11.38 Å，且 Gpa1 α5 错位吸附于胞外 W338 侧（13.33 Å 假阳性结合）！"
        ),
    },
    {
        "id": "af3_v368t",
        "engine": "AlphaFold 3",
        "title_en": "AF3 · AI V368T (TM7 Rescue)",
        "title_zh": "AF3 · AI V368T (TM7 氢键挽救)",
        "short_label": "AI V368T · Model 0",
        "badge_en": "AI Rescue",
        "badge_zh": "AI 折叠挽救",
        "badge_type": "rescue",
        "source": "af3",
        "csv_key": ("ai_v368t", 0),
        "cif_rel": "cofold_outputs/fold_nku_ai4bio_ai_v368t_gpa1_alpha5/fold_nku_ai4bio_ai_v368t_gpa1_alpha5_model_0.cif",
        "mutated_positions": [368],
        "esm2_llr": -1.30,
        "ligand_name": None,
        "takeaway_en": (
            "AI-nominated Thr368 replaces the electrostatic clash with a compact 2.82 Å hydrogen bond "
            "to K364, restoring Pos368 pLDDT to 87.07 (+11.20 vs V368R) and keeping R189–W338 intact at 8.90 Å."
        ),
        "takeaway_zh": (
            "AI 设计的无电荷极性替换 V368T 与 K364 形成 2.82 Å 稳定氢键，使 Pos368 pLDDT 回升至 87.07"
            "（较 V368R +11.20），正构口袋 R189–W338 恢复完整（8.90 Å），彻底消除 TM7 塌陷风险。"
        ),
    },
    {
        "id": "af3_double1",
        "engine": "AlphaFold 3",
        "title_en": "AF3 · AI N84V+I369L (IC Docking)",
        "title_zh": "AF3 · AI N84V+I369L (生理胞内对接)",
        "short_label": "AI N84V+I369L · Model 1",
        "badge_en": "AI Rescue",
        "badge_zh": "AI 胞内激活",
        "badge_type": "rescue",
        "source": "af3",
        "csv_key": ("ai_double1_n84v_i369l", 1),
        "cif_rel": "cofold_outputs/fold_nku_ai4bio_ai_double1_n84v_i369l_gpa1_alpha5/fold_nku_ai4bio_ai_double1_n84v_i369l_gpa1_alpha5_model_1.cif",
        "mutated_positions": [84, 369],
        "esm2_llr": 2.07,
        "ligand_name": None,
        "takeaway_en": (
            "Top epistasis-safe double mutant (ESM-2 LLR +2.07, Pos368 pLDDT 90.09) widens the intracellular "
            "TM3–TM6 cavity to 12.05 Å and achieves physiological Gpa1 α5 intracellular docking (13.23 Å to IC core)."
        ),
        "takeaway_zh": (
            "AI 上位性安全双突变（ESM-2 LLR +2.07，Pos368 pLDDT 高达 90.09）将胞内 TM3–TM6 空腔扩张至 12.05 Å，"
            "成功捕获 Gpa1 α5 螺旋精准嵌入胞内激活腔（距胞内核心仅 13.23 Å）的生理激活构象！"
        ),
    },
    {
        "id": "chai_double1_ascr18",
        "engine": "Chai-1",
        "title_en": "Chai-1 · AI N84V+I369L + ascr#18",
        "title_zh": "Chai-1 · AI 双突变 + ascr#18 三元体",
        "short_label": "Ternary ascr#18 · Model 4",
        "badge_en": "Ternary Ligand",
        "badge_zh": "三元配体入腔",
        "badge_type": "ternary",
        "source": "chai1",
        "csv_key": ("AI_Double1_N84V_I369L_ascr18", 4),
        "cif_rel": "cofold_outputs_chai1/AI_Double1_N84V_I369L_ascr18/pred.model_idx_4.cif",
        "mutated_positions": [84, 369],
        "esm2_llr": 2.07,
        "ligand_name": "ascr#18",
        "takeaway_en": (
            "Full ternary co-fold (GPR2 + Gpa1 α5 + plant-parasitic ascr#18): ascr#18 enters the orthosteric "
            "pocket and directly engages anchor R189 at 3.94 Å (W338 at 7.95 Å) while TM7 stays rock-solid (90.47 pLDDT)."
        ),
        "takeaway_zh": (
            "Chai-1 三元复合物共折叠直接捕捉到植物寄生线虫特异性信号分子 ascr#18 深入正构口袋，"
            "与关键锚点 R189 形成 3.94 Å 紧密接触（距 W338 7.95 Å），且 Pos368 pLDDT 保持 90.47 高置信度。"
        ),
    },
    {
        "id": "chai_v368t_ascr3",
        "engine": "Chai-1",
        "title_en": "Chai-1 · AI V368T + ascr#3",
        "title_zh": "Chai-1 · AI V368T + ascr#3 三元体",
        "short_label": "Ternary ascr#3 · Model 0",
        "badge_en": "Ternary Ligand",
        "badge_zh": "三元配体入腔",
        "badge_type": "ternary",
        "source": "chai1",
        "csv_key": ("AI_V368T_ascr3", 0),
        "cif_rel": "cofold_outputs_chai1/AI_V368T_ascr3/pred.model_idx_0.cif",
        "mutated_positions": [368],
        "esm2_llr": -1.30,
        "ligand_name": "ascr#3",
        "takeaway_en": (
            "Ternary validation of AI V368T with ascr#3: ligand enters within 4.79 Å of R189, K364–T368 "
            "retains a 2.97 Å H-bond, Pos368 pLDDT reaches 90.86, and Gpa1 α5 docks near IC cavity (17.41 Å)."
        ),
        "takeaway_zh": (
            "AI V368T 与 ascr#3 的三元体验证：配体以 4.79 Å 接近正构锚点 R189，TM7 内部 K364–T368 氢键"
            "保持 2.97 Å（Pos368 pLDDT 90.86），同时 Gpa1 α5 稳定定位于胞内腔附近（17.41 Å）。"
        ),
    },
]


def compact_mmcif(cif_path: Path, data_id: str) -> str:
    """
    Strip non-coordinate metadata loops from an AF3 or Chai-1 mmCIF file while
    preserving 100% valid mmCIF syntax (`data_`, `_struct_asym`, and full `_atom_site`
    ATOM/HETATM records with exact XYZ coordinates and B-factor/pLDDT values).
    """
    lines = cif_path.read_text(encoding="utf-8").splitlines()
    out = [f"data_{data_id}", "#"]

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line == "loop_":
            # Peek next line to identify loop category
            j = i + 1
            while j < n and lines[j].strip() == "":
                j += 1
            if j < n and (
                lines[j].strip().startswith("_struct_asym.")
                or lines[j].strip().startswith("_atom_site.")
            ):
                is_atom_site = lines[j].strip().startswith("_atom_site.")
                out.append("loop_")
                k = j
                while k < n:
                    raw = lines[k].strip()
                    if raw == "#" or raw.startswith("loop_") or raw.startswith("data_"):
                        break
                    if raw == "":
                        k += 1
                        continue
                    if raw.startswith("_"):
                        out.append(raw)
                    else:
                        # Normalize whitespace between tokens to keep compact & valid
                        if is_atom_site:
                            out.append(" ".join(raw.split()))
                        else:
                            out.append(" ".join(raw.split()))
                    k += 1
                out.append("#")
                i = k
                continue
        i += 1

    return "\n".join(out) + "\n"


def _heavy_atoms(res):
    return [a for a in res if a.element != "H"]


def _min_heavy_pair(res1, res2):
    a1 = _heavy_atoms(res1)
    a2 = _heavy_atoms(res2)
    best_d = float("inf")
    best_pair = (None, None)
    for x in a1:
        cx = x.get_coord()
        for y in a2:
            d = float(np.linalg.norm(cx - y.get_coord()))
            if d < best_d:
                best_d = d
                best_pair = (x, y)
    return best_d, best_pair[0], best_pair[1]


def _min_heavy_to_atoms(res, atoms):
    a1 = _heavy_atoms(res)
    best_d = float("inf")
    best_pair = (None, None)
    for x in a1:
        cx = x.get_coord()
        for y in atoms:
            d = float(np.linalg.norm(cx - y.get_coord()))
            if d < best_d:
                best_d = d
                best_pair = (x, y)
    return best_d, best_pair[0], best_pair[1]


def _xyz(coord) -> list[float]:
    return [round(float(coord[0]), 3), round(float(coord[1]), 3), round(float(coord[2]), 3)]


def extract_structure_bundle(spec: dict, af3_df: pd.DataFrame, chai_df: pd.DataFrame) -> dict:
    cif_path = ROOT / spec["cif_rel"]
    if not cif_path.exists():
        raise FileNotFoundError(f"Missing required CIF file: {cif_path}")

    compact_cif = compact_mmcif(cif_path, spec["id"])

    # Parse the compacted mmCIF directly to verify 100% fidelity
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure(spec["id"], io.StringIO(compact_cif))
    model = next(struct.get_models())
    chains = {c.id: c for c in model.get_chains()}

    if "A" not in chains or "B" not in chains:
        raise ValueError(f"{spec['id']}: expected chains A and B, found {list(chains.keys())}")

    chain_a = chains["A"]
    chain_b = chains["B"]
    chain_c = chains.get("C")
    a_res = {r.id[1]: r for r in chain_a if r.id[0] == " "}

    # Key residues metadata from real coordinates
    key_residues = []
    for pos, (role_en, role_zh, group) in KEY_RESIDUE_ROLES.items():
        res = a_res[pos]
        aa1 = AA3_TO_1.get(res.resname, "X")
        ca = res["CA"]
        key_residues.append({
            "resi": pos,
            "resname": res.resname,
            "label": f"{aa1}{pos}",
            "plddt": round(float(ca.get_bfactor()), 2),
            "xyz": _xyz(ca.get_coord()),
            "role_en": role_en,
            "role_zh": role_zh,
            "group": group,
            "is_mutated": pos in spec["mutated_positions"],
        })

    # Compute exact 3D distance vectors for cylinder + label overlays
    distances = []

    # 1. R189 - W338 (CA-CA) orthosteric gate
    c189 = a_res[189]["CA"].get_coord()
    c338 = a_res[338]["CA"].get_coord()
    d_189_338 = float(np.linalg.norm(c189 - c338))
    distances.append({
        "id": "r189_w338",
        "label_en": f"R189–W338 (Cα): {d_189_338:.2f} Å",
        "label_zh": f"R189–W338 门控: {d_189_338:.2f} Å",
        "short": f"R189–W338 {d_189_338:.2f} Å",
        "dist_A": round(d_189_338, 2),
        "start": _xyz(c189),
        "end": _xyz(c338),
        "color": "#ef4444" if d_189_338 > 10.0 else "#38bdf8",
        "group": "pocket",
    })

    # 2. K364 - Pos368 (min heavy atom)
    d_k_368, ak, a368 = _min_heavy_pair(a_res[364], a_res[368])
    aa368 = AA3_TO_1.get(a_res[368].resname, "X")
    distances.append({
        "id": "k364_368",
        "label_en": f"K364–{aa368}368 (min heavy): {d_k_368:.2f} Å",
        "label_zh": f"K364–{aa368}368 间距: {d_k_368:.2f} Å",
        "short": f"K364–{aa368}368 {d_k_368:.2f} Å",
        "dist_A": round(d_k_368, 2),
        "start": _xyz(ak.get_coord()),
        "end": _xyz(a368.get_coord()),
        "color": "#10b981" if d_k_368 <= 3.0 else ("#f97316" if d_k_368 >= 3.3 else "#a3e635"),
        "group": "core",
    })

    # 3. D70 - Pos368 (min heavy atom)
    d_d70_368, ad70, a368b = _min_heavy_pair(a_res[70], a_res[368])
    distances.append({
        "id": "d70_368",
        "label_en": f"D70–{aa368}368 (min heavy): {d_d70_368:.2f} Å",
        "label_zh": f"D70–{aa368}368 核心距: {d_d70_368:.2f} Å",
        "short": f"D70–{aa368}368 {d_d70_368:.2f} Å",
        "dist_A": round(d_d70_368, 2),
        "start": _xyz(ad70.get_coord()),
        "end": _xyz(a368b.get_coord()),
        "color": "#94a3b8",
        "group": "core",
    })

    # 4. TM3-L128 - TM6-M327 (IC activation cavity CA-CA)
    c128 = a_res[128]["CA"].get_coord()
    c327 = a_res[327]["CA"].get_coord()
    d_tm3_tm6 = float(np.linalg.norm(c128 - c327))
    distances.append({
        "id": "tm3_tm6",
        "label_en": f"TM3(L128)–TM6(M327) IC: {d_tm3_tm6:.2f} Å",
        "label_zh": f"TM3–TM6 胞内腔: {d_tm3_tm6:.2f} Å",
        "short": f"TM3–TM6 {d_tm3_tm6:.2f} Å",
        "dist_A": round(d_tm3_tm6, 2),
        "start": _xyz(c128),
        "end": _xyz(c327),
        "color": "#14b8a6" if d_tm3_tm6 >= 11.8 else ("#ef4444" if d_tm3_tm6 <= 10.4 else "#60a5fa"),
        "group": "ic",
    })

    # 5. Gpa1 alpha5 COM to IC cavity (or EC pocket if mis-docked in V368R)
    b_ca = np.array([r["CA"].get_coord() for r in chain_b if "CA" in r])
    b_com = b_ca.mean(axis=0)
    ic_com = np.mean([a_res[i]["CA"].get_coord() for i in (62, 128, 206, 327)], axis=0)
    ec_com = np.mean([a_res[i]["CA"].get_coord() for i in (84, 110, 189, 338)], axis=0)
    d_gpa1_ic = float(np.linalg.norm(b_com - ic_com))
    d_gpa1_ec = float(np.linalg.norm(b_com - ec_com))

    if spec["id"] == "af3_v368r":
        distances.append({
            "id": "gpa1_ec_artifact",
            "label_en": f"Gpa1 α5 → EC Pocket (Artifact): {d_gpa1_ec:.2f} Å",
            "label_zh": f"Gpa1 α5 → 胞外错位假象: {d_gpa1_ec:.2f} Å",
            "short": f"EC Artifact {d_gpa1_ec:.1f} Å",
            "dist_A": round(d_gpa1_ec, 2),
            "start": _xyz(b_com),
            "end": _xyz(ec_com),
            "color": "#f43f5e",
            "group": "pocket",
        })
    elif d_gpa1_ic <= 20.0:
        distances.append({
            "id": "gpa1_ic_dock",
            "label_en": f"Gpa1 α5 → IC Cavity: {d_gpa1_ic:.2f} Å",
            "label_zh": f"Gpa1 α5 → 胞内激活腔: {d_gpa1_ic:.2f} Å",
            "short": f"Gpa1–IC {d_gpa1_ic:.1f} Å",
            "dist_A": round(d_gpa1_ic, 2),
            "start": _xyz(b_com),
            "end": _xyz(ic_com),
            "color": "#f59e0b",
            "group": "ic",
        })

    # 6. Ligand - R189 contact (for Chai-1 ternary complexes)
    lig_r189_dist = None
    lig_w338_dist = None
    if chain_c is not None:
        lig_atoms = [a for r in chain_c for a in r if a.element != "H"]
        d_lig_189, a189, alig = _min_heavy_to_atoms(a_res[189], lig_atoms)
        d_lig_338, _, _ = _min_heavy_to_atoms(a_res[338], lig_atoms)
        lig_r189_dist = round(d_lig_189, 2)
        lig_w338_dist = round(d_lig_338, 2)
        distances.append({
            "id": "lig_r189",
            "label_en": f"{spec['ligand_name']}–R189 (min heavy): {d_lig_189:.2f} Å",
            "label_zh": f"{spec['ligand_name']}–R189 接触: {d_lig_189:.2f} Å",
            "short": f"{spec['ligand_name']}–R189 {d_lig_189:.2f} Å",
            "dist_A": round(d_lig_189, 2),
            "start": _xyz(a189.get_coord()),
            "end": _xyz(alig.get_coord()),
            "color": "#e879f9",
            "group": "pocket",
        })

    # Pull verified metrics from CSV
    if spec["source"] == "af3":
        vkey, midx = spec["csv_key"]
        row = af3_df[(af3_df["Variant_Key"] == vkey) & (af3_df["Model"] == midx)].iloc[0]
        metrics = {
            "esm2_llr": round(float(row["ESM2_LLR"]), 2),
            "iptm": round(float(row["ipTM"]), 3),
            "ptm": round(float(row["pTM"]), 3),
            "tm_core_plddt": round(float(row["TM_Core_pLDDT"]), 2),
            "tm7_plddt": round(float(row["TM7_pLDDT"]), 2),
            "pos368_plddt": round(float(row["Pos368_pLDDT"]), 2),
            "r189_w338": round(float(row["R189_W338_CA_A"]), 2),
            "tm3_tm6": round(float(row["TM3_TM6_IC_Dist_A"]), 2),
            "k364_368": round(float(row["K364_Pos368_MinHeavy_A"]), 2),
            "gpa1_ic": round(float(row["Gpa1_IC_Dist_A"]), 2),
            "gpa1_ec": round(float(row["Gpa1_EC_Dist_A"]), 2),
            "lig_r189": None,
            "lig_w338": None,
            "lig_iptm": None,
            "gpa1_iptm": None,
        }
    else:
        job, midx = spec["csv_key"]
        row = chai_df[(chai_df["Job"] == job) & (chai_df["Model"] == midx)].iloc[0]
        metrics = {
            "esm2_llr": spec["esm2_llr"],
            "iptm": round(float(row["ipTM"]), 4),
            "ptm": round(float(row["pTM"]), 4),
            "tm_core_plddt": round(float(row["TM_Core_pLDDT"]), 2),
            "tm7_plddt": None,
            "pos368_plddt": round(float(row["Pos368_pLDDT"]), 2),
            "r189_w338": round(float(row["R189_W338_CA_A"]), 2),
            "tm3_tm6": round(float(row["TM3_TM6_IC_A"]), 2),
            "k364_368": round(float(row["K364_Pos368_MinH_A"]), 2),
            "gpa1_ic": round(float(row["Gpa1_IC_Dist_A"]), 2),
            "gpa1_ec": round(d_gpa1_ec, 2),
            "lig_r189": round(float(row["Lig_R189_MinH_A"]), 2),
            "lig_w338": round(float(row["Lig_W338_MinH_A"]), 2),
            "lig_iptm": round(float(row["Lig_ipTM"]), 4),
            "gpa1_iptm": round(float(row["Gpa1_ipTM"]), 4),
        }

    # Count atoms for audit
    atom_count = sum(1 for c in model.get_chains() for r in c for _ in r)
    het_count = sum(1 for a in (chain_c.get_atoms() if chain_c is not None else []))

    return {
        "id": spec["id"],
        "engine": spec["engine"],
        "title_en": spec["title_en"],
        "title_zh": spec["title_zh"],
        "short_label": spec["short_label"],
        "badge_en": spec["badge_en"],
        "badge_zh": spec["badge_zh"],
        "badge_type": spec["badge_type"],
        "has_ligand": chain_c is not None,
        "ligand_name": spec["ligand_name"],
        "chains": list(chains.keys()),
        "atom_count": atom_count,
        "het_count": het_count,
        "mutated_positions": spec["mutated_positions"],
        "metrics": metrics,
        "key_residues": key_residues,
        "distances": distances,
        "takeaway_en": spec["takeaway_en"],
        "takeaway_zh": spec["takeaway_zh"],
        "cif_file": spec["cif_rel"],
        "cif": compact_cif,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NemaKlear-AI4Bio · 3D Molecular Structure Viewer | NKU-China iGEM 2027</title>
  <style>
    :root {
      --bg-deep: #060a14;
      --bg-main: #0b1120;
      --bg-panel: #0f172a;
      --bg-card: #131f38;
      --bg-card-hover: #182746;
      --border: rgba(148, 163, 184, 0.16);
      --border-strong: rgba(56, 189, 248, 0.45);
      --teal: #14b8a6;
      --teal-glow: rgba(20, 184, 166, 0.22);
      --blue: #3b82f6;
      --sky: #38bdf8;
      --amber: #f59e0b;
      --magenta: #e879f9;
      --rose: #f43f5e;
      --emerald: #10b981;
      --text-primary: #f1f5f9;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;
      --font-sans: "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", "Cascadia Code", "Fira Code", Consolas, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    html, body {
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: var(--bg-main);
      color: var(--text-primary);
      font-family: var(--font-sans);
      -webkit-font-smoothing: antialiased;
    }

    /* Top Header */
    .topbar {
      height: 56px;
      background: linear-gradient(90deg, #0b1120 0%, #0f172a 55%, #0b1528 100%);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 18px;
      gap: 14px;
      z-index: 20;
      position: relative;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }

    .brand-logo {
      width: 34px;
      height: 34px;
      border-radius: 9px;
      background: linear-gradient(135deg, var(--teal) 0%, var(--blue) 100%);
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 800;
      font-size: 14px;
      color: #06101f;
      box-shadow: 0 0 18px rgba(20, 184, 166, 0.35);
      flex-shrink: 0;
    }

    .brand-text h1 {
      font-size: 15px;
      font-weight: 700;
      letter-spacing: 0.01em;
      color: var(--text-primary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .brand-text .subtitle {
      font-size: 11px;
      color: var(--text-secondary);
      white-space: nowrap;
    }

    .topbar-right {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-shrink: 0;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 10px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 600;
      background: rgba(15, 23, 42, 0.9);
      border: 1px solid var(--border);
      color: var(--text-secondary);
    }

    .pill-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--teal);
      box-shadow: 0 0 8px var(--teal);
    }

    .btn-primary {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 13px;
      border-radius: 8px;
      border: 1px solid rgba(20, 184, 166, 0.45);
      background: linear-gradient(135deg, rgba(20, 184, 166, 0.2), rgba(59, 130, 246, 0.22));
      color: #e2f8f5;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.16s ease;
    }
    .btn-primary:hover {
      background: linear-gradient(135deg, rgba(20, 184, 166, 0.34), rgba(59, 130, 246, 0.36));
      border-color: var(--teal);
      transform: translateY(-1px);
    }

    /* Workspace Layout */
    .workspace {
      display: flex;
      width: 100%;
      height: calc(100vh - 56px);
      overflow: hidden;
    }

    /* Left Sidebar */
    .sidebar {
      width: 368px;
      min-width: 330px;
      max-width: 400px;
      background: var(--bg-panel);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      overflow-y: auto;
      scrollbar-width: thin;
      scrollbar-color: #334155 transparent;
    }

    .sidebar::-webkit-scrollbar { width: 6px; }
    .sidebar::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }

    .section {
      padding: 13px 14px;
      border-bottom: 1px solid var(--border);
    }

    .section-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 10px;
    }

    .section-title {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--sky);
    }

    .section-hint {
      font-size: 10.5px;
      color: var(--text-muted);
      font-family: var(--font-mono);
    }

    /* Structure Selector Cards */
    .card-list {
      display: flex;
      flex-direction: column;
      gap: 7px;
    }

    .struct-card {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 9px 11px;
      cursor: pointer;
      transition: all 0.16s ease;
      position: relative;
      text-align: left;
      width: 100%;
      color: inherit;
      font-family: inherit;
    }

    .struct-card:hover {
      background: var(--bg-card-hover);
      border-color: rgba(148, 163, 184, 0.35);
    }

    .struct-card.active {
      background: linear-gradient(135deg, rgba(20, 184, 166, 0.14), rgba(59, 130, 246, 0.12));
      border-color: var(--teal);
      box-shadow: 0 0 0 1px rgba(20, 184, 166, 0.25), 0 6px 18px rgba(0, 0, 0, 0.32);
    }

    .card-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 4px;
    }

    .card-title {
      font-size: 12.8px;
      font-weight: 700;
      color: var(--text-primary);
      line-height: 1.25;
    }

    .card-sub {
      font-size: 11px;
      color: var(--text-secondary);
      margin-bottom: 6px;
    }

    .card-mini-stats {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      font-family: var(--font-mono);
      font-size: 10.5px;
      color: #cbd5e1;
    }

    .mini-chip {
      padding: 2px 6px;
      border-radius: 5px;
      background: rgba(6, 10, 20, 0.55);
      border: 1px solid rgba(148, 163, 184, 0.14);
    }

    .badge {
      font-size: 10px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 999px;
      white-space: nowrap;
      flex-shrink: 0;
    }

    .badge-baseline {
      background: rgba(59, 130, 246, 0.18);
      color: #93c5fd;
      border: 1px solid rgba(59, 130, 246, 0.4);
    }

    .badge-risk {
      background: rgba(244, 63, 94, 0.18);
      color: #fda4af;
      border: 1px solid rgba(244, 63, 94, 0.48);
    }

    .badge-rescue {
      background: rgba(20, 184, 166, 0.18);
      color: #5eead4;
      border: 1px solid rgba(20, 184, 166, 0.48);
    }

    .badge-ternary {
      background: rgba(232, 121, 249, 0.18);
      color: #f0abfc;
      border: 1px solid rgba(232, 121, 249, 0.45);
    }

    /* Quantitative Metrics Grid */
    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 7px;
    }

    .metric-box {
      background: rgba(6, 10, 20, 0.52);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 9px;
    }

    .metric-label {
      font-size: 10.2px;
      color: var(--text-secondary);
      margin-bottom: 3px;
    }

    .metric-val {
      font-family: var(--font-mono);
      font-size: 14px;
      font-weight: 700;
      color: var(--text-primary);
    }

    .metric-val.good { color: #34d399; }
    .metric-val.warn { color: #fbbf24; }
    .metric-val.bad  { color: #fb7185; }
    .metric-val.accent { color: #f0abfc; }

    .metric-note {
      font-size: 9.8px;
      color: var(--text-muted);
      margin-top: 2px;
    }

    /* Insight Box */
    .insight-box {
      background: linear-gradient(180deg, rgba(19, 31, 56, 0.9), rgba(11, 17, 32, 0.92));
      border: 1px solid rgba(56, 189, 248, 0.22);
      border-left: 3px solid var(--teal);
      border-radius: 8px;
      padding: 10px 11px;
      font-size: 11.8px;
      line-height: 1.55;
      color: #e2e8f0;
    }

    .insight-box.risk {
      border-left-color: var(--rose);
      border-color: rgba(244, 63, 94, 0.35);
    }

    .insight-box.ternary {
      border-left-color: var(--magenta);
      border-color: rgba(232, 121, 249, 0.32);
    }

    .insight-en {
      margin-top: 6px;
      font-size: 11px;
      color: var(--text-secondary);
      line-height: 1.45;
    }

    /* Distance Readout Pills in Sidebar */
    .dist-list {
      display: flex;
      flex-direction: column;
      gap: 5px;
      margin-top: 8px;
    }

    .dist-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 11px;
      padding: 4px 8px;
      border-radius: 6px;
      background: rgba(6, 10, 20, 0.48);
      border: 1px solid rgba(148, 163, 184, 0.12);
    }

    .dist-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      margin-right: 7px;
      flex-shrink: 0;
    }

    .dist-left {
      display: flex;
      align-items: center;
      color: #cbd5e1;
    }

    .dist-val {
      font-family: var(--font-mono);
      font-weight: 700;
      color: #f8fafc;
    }

    /* Main 3D Stage */
    .stage {
      flex: 1;
      position: relative;
      background: radial-gradient(circle at 50% 45%, #101c35 0%, #060a14 75%);
      overflow: hidden;
      min-width: 0;
    }

    #viewer-canvas {
      width: 100%;
      height: 100%;
      position: relative;
    }

    /* Floating Top Toolbar */
    .toolbar-top {
      position: absolute;
      top: 14px;
      left: 16px;
      right: 16px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      pointer-events: none;
      z-index: 10;
    }

    .glass-group {
      pointer-events: auto;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 5px 7px;
      border-radius: 11px;
      background: rgba(15, 23, 42, 0.84);
      backdrop-filter: blur(10px);
      border: 1px solid rgba(148, 163, 184, 0.22);
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.42);
    }

    .seg-btn, .toggle-btn, .cam-btn {
      border: 1px solid transparent;
      background: transparent;
      color: #cbd5e1;
      font-size: 11.8px;
      font-weight: 600;
      padding: 6px 10px;
      border-radius: 7px;
      cursor: pointer;
      transition: all 0.15s ease;
      white-space: nowrap;
      font-family: inherit;
    }

    .seg-btn:hover, .toggle-btn:hover, .cam-btn:hover {
      background: rgba(148, 163, 184, 0.14);
      color: #ffffff;
    }

    .seg-btn.active {
      background: linear-gradient(135deg, rgba(20, 184, 166, 0.28), rgba(59, 130, 246, 0.3));
      border-color: rgba(56, 189, 248, 0.55);
      color: #ffffff;
      box-shadow: 0 0 12px rgba(20, 184, 166, 0.2);
    }

    .toggle-btn.active {
      background: rgba(20, 184, 166, 0.22);
      border-color: rgba(20, 184, 166, 0.5);
      color: #5eead4;
    }

    .cam-btn {
      background: rgba(15, 23, 42, 0.65);
      border-color: rgba(148, 163, 184, 0.18);
    }

    .cam-btn.active {
      background: rgba(59, 130, 246, 0.28);
      border-color: rgba(96, 165, 250, 0.65);
      color: #e0f2fe;
    }

    /* Floating Bottom Focus Bar */
    .toolbar-bottom {
      position: absolute;
      bottom: 16px;
      left: 16px;
      right: 16px;
      display: flex;
      flex-wrap: wrap;
      align-items: flex-end;
      justify-content: space-between;
      gap: 10px;
      pointer-events: none;
      z-index: 10;
    }

    /* Legend & Hover HUD */
    .hud-stack {
      pointer-events: auto;
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 8px;
    }

    .legend-card {
      background: rgba(15, 23, 42, 0.84);
      backdrop-filter: blur(10px);
      border: 1px solid rgba(148, 163, 184, 0.22);
      border-radius: 10px;
      padding: 8px 11px;
      font-size: 11px;
      color: #cbd5e1;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.42);
    }

    .legend-title {
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--text-secondary);
      margin-bottom: 5px;
      font-weight: 700;
    }

    .legend-row {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }

    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }

    .swatch {
      width: 10px;
      height: 10px;
      border-radius: 3px;
      display: inline-block;
    }

    .hover-pill {
      background: rgba(6, 10, 20, 0.88);
      border: 1px solid rgba(56, 189, 248, 0.4);
      border-radius: 8px;
      padding: 5px 10px;
      font-family: var(--font-mono);
      font-size: 11px;
      color: #e2e8f0;
      min-height: 27px;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    /* Loading Overlay */
    .loading-overlay {
      position: absolute;
      inset: 0;
      background: rgba(6, 10, 20, 0.88);
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 12px;
      z-index: 30;
      transition: opacity 0.25s ease;
    }

    .loading-overlay.hidden {
      opacity: 0;
      pointer-events: none;
    }

    .spinner {
      width: 38px;
      height: 38px;
      border-radius: 50%;
      border: 3px solid rgba(56, 189, 248, 0.2);
      border-top-color: var(--teal);
      animation: spin 0.85s linear infinite;
    }

    @keyframes spin {
      to { transform: rotate(360deg); }
    }

    .loading-msg {
      font-size: 13px;
      color: var(--text-secondary);
      text-align: center;
      max-width: 440px;
      line-height: 1.5;
    }

    @media (max-width: 960px) {
      .workspace { flex-direction: column; }
      .sidebar {
        width: 100%;
        max-width: none;
        height: 40vh;
        border-right: none;
        border-bottom: 1px solid var(--border);
      }
      .stage { height: 60vh; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-logo">NK</div>
      <div class="brand-text">
        <h1>NemaKlear-AI4Bio · 3D 分子结构交互式检视器 | Interactive 3D Structure Viewer</h1>
        <div class="subtitle">NKU-China iGEM 2027 DryLab · GPR2–Gpa1 α5–Ascaroside Co-Folding Structural Verification</div>
      </div>
    </div>
    <div class="topbar-right">
      <span class="pill" id="active-engine-pill"><span class="pill-dot"></span><span id="active-engine-text">Loading...</span></span>
      <button class="btn-primary" id="btn-export-png" title="导出当前 3D 视图为高清 PNG 图片">
        📷 导出 PNG | Export PNG
      </button>
    </div>
  </header>

  <main class="workspace">
    <!-- Left Sidebar -->
    <aside class="sidebar">
      <div class="section">
        <div class="section-header">
          <span class="section-title">模型结构选择 | Structures (6)</span>
          <span class="section-hint">Keys 1–6</span>
        </div>
        <div class="card-list" id="structure-list"></div>
      </div>

      <div class="section">
        <div class="section-header">
          <span class="section-title">定量结构指标 | Quantitative Metrics</span>
          <span class="section-hint" id="metric-model-tag">Model</span>
        </div>
        <div class="metrics-grid" id="metrics-grid"></div>
      </div>

      <div class="section">
        <div class="section-header">
          <span class="section-title">关键机制解读 | Mechanistic Insight</span>
          <span class="section-hint" id="chain-count-tag">Chains</span>
        </div>
        <div class="insight-box" id="insight-box"></div>
        <div class="dist-list" id="dist-list"></div>
      </div>
    </aside>

    <!-- 3D Viewport Stage -->
    <section class="stage">
      <div id="viewer-canvas"></div>

      <!-- Top Floating Controls -->
      <div class="toolbar-top">
        <div class="glass-group" role="group" aria-label="Color Mode">
          <button class="seg-btn active" id="mode-domain" data-mode="domain">🎨 功能域着色 | Domains</button>
          <button class="seg-btn" id="mode-plddt" data-mode="plddt">📊 pLDDT 置信度 | pLDDT</button>
        </div>

        <div class="glass-group" role="group" aria-label="Display Toggles">
          <button class="toggle-btn active" id="toggle-residues">🧪 关键残基 | Key Residues</button>
          <button class="toggle-btn active" id="toggle-distances">📏 距离标尺 | Distances</button>
          <button class="toggle-btn" id="toggle-surface">🫧 半透明表面 | Surface</button>
          <button class="toggle-btn" id="toggle-spin">🔄 自动旋转 | Spin</button>
        </div>
      </div>

      <!-- Bottom Floating Focus & Legend -->
      <div class="toolbar-bottom">
        <div class="glass-group" role="group" aria-label="Camera Focus">
          <button class="cam-btn active" data-focus="full">🔭 全复合物 | Full Complex</button>
          <button class="cam-btn" data-focus="tm7">🧬 TM7 核心 | TM7 Core (D70/K364/368)</button>
          <button class="cam-btn" data-focus="pocket">🎯 结合口袋 | Pocket (R189/W338/Lig)</button>
          <button class="cam-btn" data-focus="ic">⚡ 胞内空腔 | IC Cavity (L128/M327)</button>
        </div>

        <div class="hud-stack">
          <div class="hover-pill" id="hover-readout">鼠标悬停原子查看残基与 pLDDT · Hover atom to inspect</div>
          <div class="legend-card" id="color-legend"></div>
        </div>
      </div>

      <!-- Loading Overlay -->
      <div class="loading-overlay" id="loading-overlay">
        <div class="spinner"></div>
        <div class="loading-msg" id="loading-msg">正在加载 3Dmol.js 渲染引擎与嵌入式 mmCIF 坐标…<br/>Loading 3Dmol.js WebGL engine & embedded mmCIF structures…</div>
      </div>
    </section>
  </main>

  <!-- Embedded Real mmCIF Structures & Verified Metrics (Zero-CORS Standalone Payload) -->
  <script id="nemaklear-data" type="application/json">__EMBEDDED_JSON__</script>

  <script>
    (function () {
      const PRIMARY_CDN = "https://3Dmol.org/build/3Dmol-min.js";
      const FALLBACK_CDN = "https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js";

      function loadScript(src) {
        return new Promise((resolve, reject) => {
          const s = document.createElement("script");
          s.src = src;
          s.async = true;
          s.onload = () => resolve(src);
          s.onerror = () => reject(new Error("Failed to load " + src));
          document.head.appendChild(s);
        });
      }

      async function ensure3Dmol() {
        if (window.$3Dmol) return;
        try {
          await loadScript(PRIMARY_CDN);
          if (window.$3Dmol) return;
        } catch (e) {
          console.warn("[NemaKlear] Primary 3Dmol CDN failed, trying jsDelivr fallback...", e);
        }
        await loadScript(FALLBACK_CDN);
        if (!window.$3Dmol) throw new Error("3Dmol.js failed to initialize.");
      }

      // Parse embedded data
      const PAYLOAD = JSON.parse(document.getElementById("nemaklear-data").textContent);
      const STRUCTURES = PAYLOAD.structures;
      const TM_RANGES = PAYLOAD.tm_ranges;

      const state = {
        activeId: STRUCTURES[0].id,
        colorMode: "domain",   // "domain" | "plddt"
        showResidues: true,
        showDistances: true,
        showSurface: false,
        spinning: false,
        activeFocus: "full",
      };

      let viewer = null;
      let currentStruct = null;

      function isInTM(resi) {
        for (let i = 0; i < TM_RANGES.length; i++) {
          if (resi >= TM_RANGES[i][0] && resi <= TM_RANGES[i][1]) return true;
        }
        return false;
      }

      // Official AlphaFold pLDDT color bands
      function plddtColor(atom) {
        const b = atom.b || 0;
        if (b >= 90) return 0x0053d6; // Very high (>90)
        if (b >= 70) return 0x65cbf3; // Confident (70-90)
        if (b >= 50) return 0xffdb13; // Low (50-70)
        return 0xff7d45;             // Very low (<50)
      }

      function domainColorGPR2(atom) {
        if (atom.resi >= 357 && atom.resi <= 377) return 0x2dd4bf; // TM7 bright teal
        if (isInTM(atom.resi)) return 0x0ea5e9;                    // 7TM core sky-blue
        return 0x475569;                                           // Loops / termini slate
      }

      function ligandColor(atom) {
        if (atom.elem === "O") return 0xef4444;
        if (atom.elem === "N") return 0x3b82f6;
        return 0xe879f9; // Vivid magenta carbons
      }

      function keyResidueColor(atom) {
        if (atom.elem === "O") return 0xf87171;
        if (atom.elem === "N") return 0x60a5fa;
        if (atom.elem === "S") return 0xfacc15;
        if (currentStruct && currentStruct.mutated_positions.includes(atom.resi)) {
          return currentStruct.badge_type === "risk" ? 0xf43f5e : 0x34d399;
        }
        return 0xe2e8f0;
      }

      function fmtLLR(v) {
        if (v === null || v === undefined) return "N/A";
        return (v > 0 ? "+" : "") + v.toFixed(2);
      }

      function renderSidebarCards() {
        const list = document.getElementById("structure-list");
        list.innerHTML = "";
        STRUCTURES.forEach((st, idx) => {
          const btn = document.createElement("button");
          btn.className = "struct-card" + (st.id === state.activeId ? " active" : "");
          btn.dataset.id = st.id;
          const m = st.metrics;
          const badgeClass = "badge-" + st.badge_type;
          const thirdStat = st.has_ligand
            ? `Lig–R189 ${m.lig_r189.toFixed(2)} Å`
            : (st.id === "af3_v368r"
                ? `EC Art. ${m.gpa1_ec.toFixed(1)} Å`
                : `Gpa1–IC ${m.gpa1_ic.toFixed(1)} Å`);

          btn.innerHTML = `
            <div class="card-top">
              <div class="card-title">${idx + 1}. ${st.title_en}</div>
              <span class="badge ${badgeClass}">${st.badge_en}</span>
            </div>
            <div class="card-sub">${st.title_zh} · ${st.short_label}</div>
            <div class="card-mini-stats">
              <span class="mini-chip">Pos368 ${m.pos368_plddt.toFixed(1)}</span>
              <span class="mini-chip">R189–W338 ${m.r189_w338.toFixed(2)} Å</span>
              <span class="mini-chip">${thirdStat}</span>
            </div>
          `;
          btn.addEventListener("click", () => selectStructure(st.id));
          list.appendChild(btn);
        });
      }

      function renderMetricsAndInsight(st) {
        const m = st.metrics;
        document.getElementById("active-engine-text").textContent = `${st.engine} · ${st.short_label}`;
        document.getElementById("metric-model-tag").textContent = st.short_label;
        document.getElementById("chain-count-tag").textContent =
          `Chains ${st.chains.join("/")} · ${st.atom_count} atoms`;

        const llrClass = m.esm2_llr > 0 ? "good" : (m.esm2_llr <= -5 ? "bad" : "");
        const p368Class = m.pos368_plddt >= 87 ? "good" : (m.pos368_plddt < 80 ? "bad" : "warn");
        const gateClass = m.r189_w338 > 10.0 ? "bad" : "good";
        const icClass = m.tm3_tm6 >= 11.8 ? "good" : (m.tm3_tm6 <= 10.4 ? "bad" : "");
        const kClass = m.k364_368 <= 3.0 ? "good" : (m.k364_368 >= 3.3 ? "bad" : "");

        const cards = [
          {
            label: "ESM-2 LLR (进化适应度)",
            val: fmtLLR(m.esm2_llr),
            cls: llrClass,
            note: m.esm2_llr > 0 ? "Evolutionarily favored" : (m.esm2_llr <= -5 ? "Severe evolutionary penalty" : "Near-neutral / rescued"),
          },
          {
            label: st.has_ligand ? "ipTM (Gpa1 / Lig)" : "ipTM / pTM (AF3)",
            val: st.has_ligand ? `${m.iptm.toFixed(3)}` : `${m.iptm.toFixed(2)} / ${m.ptm.toFixed(2)}`,
            cls: "",
            note: st.has_ligand ? `Gpa1 ${m.gpa1_iptm.toFixed(3)} · Lig ${m.lig_iptm.toFixed(3)}` : `Complex interface confidence`,
          },
          {
            label: "7TM Core pLDDT",
            val: m.tm_core_plddt.toFixed(2),
            cls: m.tm_core_plddt >= 85 ? "good" : (m.tm_core_plddt < 82 ? "warn" : ""),
            note: m.tm7_plddt !== null ? `TM7 helix pLDDT: ${m.tm7_plddt.toFixed(2)}` : "7TM scaffold confidence",
          },
          {
            label: "Pos368 pLDDT (TM7核心)",
            val: m.pos368_plddt.toFixed(2),
            cls: p368Class,
            note: m.pos368_plddt < 80 ? "TM7 local folding collapse!" : "High-confidence TM7 core",
          },
          {
            label: "R189–W338 (结合口袋门控)",
            val: `${m.r189_w338.toFixed(2)} Å`,
            cls: gateClass,
            note: m.r189_w338 > 10.0 ? "Pocket gate torn open!" : "Intact orthosteric gate",
          },
          {
            label: "TM3–TM6 (胞内激活腔)",
            val: `${m.tm3_tm6.toFixed(2)} Å`,
            cls: icClass,
            note: m.tm3_tm6 >= 11.8 ? "Activated outward opening" : (m.tm3_tm6 <= 10.4 ? "Collapsed IC cavity" : "Basal resting width"),
          },
          {
            label: "K364–Pos368 (TM7微开关)",
            val: `${m.k364_368.toFixed(2)} Å`,
            cls: kClass,
            note: m.k364_368 <= 3.0 ? "Stabilizing H-bond" : (m.k364_368 >= 3.3 ? "Electrostatic clash" : "Native packing"),
          },
          st.has_ligand
            ? {
                label: `${st.ligand_name}–R189 (配体接触)`,
                val: `${m.lig_r189.toFixed(2)} Å`,
                cls: "accent",
                note: `Lig–W338: ${m.lig_w338.toFixed(2)} Å`,
              }
            : {
                label: st.id === "af3_v368r" ? "Gpa1 α5–EC (错位假象)" : "Gpa1 α5–IC (胞内对接)",
                val: st.id === "af3_v368r" ? `${m.gpa1_ec.toFixed(2)} Å` : `${m.gpa1_ic.toFixed(2)} Å`,
                cls: st.id === "af3_v368r" ? "bad" : (m.gpa1_ic < 16 ? "good" : ""),
                note: st.id === "af3_v368r" ? `Mis-docked to EC rim (IC ${m.gpa1_ic.toFixed(1)} Å)` : (m.gpa1_ic < 16 ? "Physiological IC engagement" : "Unengaged in apo state"),
              },
        ];

        const grid = document.getElementById("metrics-grid");
        grid.innerHTML = cards.map(c => `
          <div class="metric-box">
            <div class="metric-label">${c.label}</div>
            <div class="metric-val ${c.cls}">${c.val}</div>
            <div class="metric-note">${c.note}</div>
          </div>
        `).join("");

        const box = document.getElementById("insight-box");
        box.className = "insight-box" + (st.badge_type === "risk" ? " risk" : (st.badge_type === "ternary" ? " ternary" : ""));
        box.innerHTML = `
          <div>${st.takeaway_zh}</div>
          <div class="insight-en">${st.takeaway_en}</div>
        `;

        const dlist = document.getElementById("dist-list");
        dlist.innerHTML = st.distances.map(d => `
          <div class="dist-item">
            <span class="dist-left"><span class="dist-dot" style="background:${d.color}"></span>${d.label_zh.split(":")[0]}</span>
            <span class="dist-val">${d.dist_A.toFixed(2)} Å</span>
          </div>
        `).join("");
      }

      function renderLegend() {
        const el = document.getElementById("color-legend");
        if (state.colorMode === "plddt") {
          el.innerHTML = `
            <div class="legend-title">AlphaFold / Chai-1 pLDDT Confidence Scale</div>
            <div class="legend-row">
              <span class="legend-item"><span class="swatch" style="background:#0053d6"></span>&gt;90 Very High</span>
              <span class="legend-item"><span class="swatch" style="background:#65cbf3"></span>70–90 Confident</span>
              <span class="legend-item"><span class="swatch" style="background:#ffdb13"></span>50–70 Low</span>
              <span class="legend-item"><span class="swatch" style="background:#ff7d45"></span>&lt;50 Disordered</span>
            </div>
          `;
        } else {
          const ligHtml = currentStruct && currentStruct.has_ligand
            ? `<span class="legend-item"><span class="swatch" style="background:#e879f9"></span>${currentStruct.ligand_name} (Chain C)</span>`
            : "";
          el.innerHTML = `
            <div class="legend-title">Functional Domain Coloring | 功能域图例</div>
            <div class="legend-row">
              <span class="legend-item"><span class="swatch" style="background:#0ea5e9"></span>GPR2 7TM</span>
              <span class="legend-item"><span class="swatch" style="background:#2dd4bf"></span>TM7 Core</span>
              <span class="legend-item"><span class="swatch" style="background:#475569"></span>Loops</span>
              <span class="legend-item"><span class="swatch" style="background:#f59e0b"></span>Gpa1 α5 (Chain B)</span>
              ${ligHtml}
            </div>
          `;
        }
      }

      function applyStylingAndOverlays() {
        if (!viewer || !currentStruct) return;

        viewer.removeAllShapes();
        viewer.removeAllLabels();
        viewer.removeAllSurfaces();
        viewer.setStyle({}, {});

        if (state.colorMode === "plddt") {
          viewer.setStyle({ chain: "A" }, { cartoon: { colorfunc: plddtColor, thickness: 0.35 } });
          viewer.setStyle({ chain: "B" }, { cartoon: { colorfunc: plddtColor, thickness: 0.45 } });
          if (currentStruct.has_ligand) {
            viewer.setStyle(
              { chain: "C" },
              {
                stick: { radius: 0.24, colorfunc: plddtColor },
                sphere: { scale: 0.30, colorfunc: plddtColor },
              }
            );
          }
        } else {
          viewer.setStyle({ chain: "A" }, { cartoon: { colorfunc: domainColorGPR2, thickness: 0.35 } });
          viewer.setStyle(
            { chain: "B" },
            {
              cartoon: { color: "#f59e0b", thickness: 0.50 },
              stick: { radius: 0.10, color: "#fbbf24", opacity: 0.7 },
            }
          );
          if (currentStruct.has_ligand) {
            viewer.setStyle(
              { chain: "C" },
              {
                stick: { radius: 0.26, colorfunc: ligandColor },
                sphere: { scale: 0.32, colorfunc: ligandColor },
              }
            );
          }
        }

        // Key residues sticks + crisp labels
        if (state.showResidues) {
          const keyResis = currentStruct.key_residues.map(r => r.resi);
          viewer.addStyle(
            { chain: "A", resi: keyResis },
            {
              stick: {
                radius: 0.21,
                colorfunc: state.colorMode === "plddt" ? plddtColor : keyResidueColor,
              },
            }
          );

          currentStruct.key_residues.forEach(r => {
            const isMut = r.is_mutated;
            const bg = isMut
              ? (currentStruct.badge_type === "risk" ? "#be123c" : "#0f766e")
              : "#0f172a";
            const border = isMut
              ? (currentStruct.badge_type === "risk" ? "#fda4af" : "#5eead4")
              : "#38bdf8";
            const txt = isMut ? `${r.label}* (${r.plddt.toFixed(0)})` : r.label;
            viewer.addLabel(txt, {
              position: { x: r.xyz[0], y: r.xyz[1], z: r.xyz[2] },
              backgroundColor: bg,
              backgroundOpacity: 0.86,
              fontColor: "#f8fafc",
              fontSize: isMut ? 12 : 10.5,
              borderThickness: 1,
              borderColor: border,
              inFront: true,
              showBackground: true,
            });
          });

          if (currentStruct.has_ligand) {
            // Label ligand center
            const ligAtoms = viewer.selectedAtoms({ chain: "C" });
            if (ligAtoms.length > 0) {
              let sx = 0, sy = 0, sz = 0;
              ligAtoms.forEach(a => { sx += a.x; sy += a.y; sz += a.z; });
              viewer.addLabel(currentStruct.ligand_name, {
                position: { x: sx / ligAtoms.length, y: sy / ligAtoms.length + 1.4, z: sz / ligAtoms.length },
                backgroundColor: "#86198f",
                backgroundOpacity: 0.90,
                fontColor: "#fdf4ff",
                fontSize: 12,
                borderThickness: 1,
                borderColor: "#f0abfc",
                inFront: true,
              });
            }
          }
        }

        // 3D Distance Dashed Cylinders + Midpoint Labels
        if (state.showDistances) {
          currentStruct.distances.forEach(d => {
            const s = { x: d.start[0], y: d.start[1], z: d.start[2] };
            const e = { x: d.end[0], y: d.end[1], z: d.end[2] };
            viewer.addCylinder({
              start: s,
              end: e,
              radius: 0.10,
              color: d.color,
              dashed: true,
              dashLength: 0.36,
              gapLength: 0.24,
              fromCap: 1,
              toCap: 1,
            });
            viewer.addLabel(d.short, {
              position: {
                x: (s.x + e.x) / 2,
                y: (s.y + e.y) / 2,
                z: (s.z + e.z) / 2,
              },
              backgroundColor: "#060a14",
              backgroundOpacity: 0.82,
              fontColor: d.color,
              fontSize: 10.5,
              borderThickness: 1,
              borderColor: d.color,
              inFront: true,
            });
          });
        }

        // Translucent Molecular Surface on GPR2
        if (state.showSurface) {
          const surfStyle = state.colorMode === "plddt"
            ? { opacity: 0.26, colorfunc: plddtColor }
            : { opacity: 0.24, color: "#38bdf8" };
          viewer.addSurface($3Dmol.SurfaceType.VDW, surfStyle, { chain: "A" });
        }

        // Interactive Hover Atom Readout
        const readout = document.getElementById("hover-readout");
        viewer.setHoverable(
          {},
          true,
          function (atom) {
            if (!atom) return;
            const chLabel = atom.chain === "A" ? "GPR2 (A)" : (atom.chain === "B" ? "Gpa1 α5 (B)" : `${currentStruct.ligand_name || "Ligand"} (C)`);
            const plddt = typeof atom.b === "number" ? atom.b.toFixed(2) : "N/A";
            readout.textContent = `${chLabel} · ${atom.resn} ${atom.resi} · ${atom.atom} · pLDDT ${plddt}`;
          },
          function () {
            readout.textContent = "鼠标悬停原子查看残基与 pLDDT · Hover atom to inspect";
          }
        );

        renderLegend();
        viewer.render();
      }

      function focusCamera(mode, animate = true) {
        if (!viewer || !currentStruct) return;
        state.activeFocus = mode;
        document.querySelectorAll(".cam-btn").forEach(btn => {
          btn.classList.toggle("active", btn.dataset.focus === mode);
        });
        const dur = animate ? 650 : 0;

        if (mode === "full") {
          viewer.zoomTo({}, dur);
        } else if (mode === "tm7") {
          viewer.zoomTo({ chain: "A", resi: [70, 364, 368, 369] }, dur);
        } else if (mode === "pocket") {
          if (currentStruct.has_ligand) {
            viewer.zoomTo({
              predicate: function (a) {
                return a.chain === "C" || (a.chain === "A" && (a.resi === 84 || a.resi === 110 || a.resi === 189 || a.resi === 338));
              },
            }, dur);
          } else if (currentStruct.id === "af3_v368r") {
            viewer.zoomTo({
              predicate: function (a) {
                return a.chain === "B" || (a.chain === "A" && (a.resi === 84 || a.resi === 110 || a.resi === 189 || a.resi === 338));
              },
            }, dur);
          } else {
            viewer.zoomTo({ chain: "A", resi: [84, 110, 189, 338] }, dur);
          }
        } else if (mode === "ic") {
          if (currentStruct.metrics.gpa1_ic <= 22.0) {
            viewer.zoomTo({
              predicate: function (a) {
                return a.chain === "B" || (a.chain === "A" && (a.resi === 62 || a.resi === 128 || a.resi === 206 || a.resi === 327));
              },
            }, dur);
          } else {
            viewer.zoomTo({ chain: "A", resi: [62, 128, 206, 327] }, dur);
          }
        }
        viewer.render();
      }

      function selectStructure(id) {
        const st = STRUCTURES.find(x => x.id === id);
        if (!st || !viewer) return;
        state.activeId = id;
        currentStruct = st;

        // Update card active styles
        document.querySelectorAll(".struct-card").forEach(c => {
          c.classList.toggle("active", c.dataset.id === id);
        });

        renderMetricsAndInsight(st);

        viewer.removeAllModels();
        viewer.addModel(st.cif, "cif");
        applyStylingAndOverlays();
        focusCamera("full", false);
      }

      function wireControls() {
        // Color mode segmented buttons
        document.querySelectorAll(".seg-btn").forEach(btn => {
          btn.addEventListener("click", () => {
            state.colorMode = btn.dataset.mode;
            document.querySelectorAll(".seg-btn").forEach(b => b.classList.toggle("active", b === btn));
            applyStylingAndOverlays();
          });
        });

        // Display toggles
        const tRes = document.getElementById("toggle-residues");
        tRes.addEventListener("click", () => {
          state.showResidues = !state.showResidues;
          tRes.classList.toggle("active", state.showResidues);
          applyStylingAndOverlays();
        });

        const tDist = document.getElementById("toggle-distances");
        tDist.addEventListener("click", () => {
          state.showDistances = !state.showDistances;
          tDist.classList.toggle("active", state.showDistances);
          applyStylingAndOverlays();
        });

        const tSurf = document.getElementById("toggle-surface");
        tSurf.addEventListener("click", () => {
          state.showSurface = !state.showSurface;
          tSurf.classList.toggle("active", state.showSurface);
          applyStylingAndOverlays();
        });

        const tSpin = document.getElementById("toggle-spin");
        tSpin.addEventListener("click", () => {
          state.spinning = !state.spinning;
          tSpin.classList.toggle("active", state.spinning);
          if (viewer) viewer.spin(state.spinning ? "y" : false);
        });

        // Camera focus buttons
        document.querySelectorAll(".cam-btn").forEach(btn => {
          btn.addEventListener("click", () => focusCamera(btn.dataset.focus, true));
        });

        // Screenshot PNG Export
        document.getElementById("btn-export-png").addEventListener("click", () => {
          if (!viewer || !currentStruct) return;
          viewer.render();
          const uri = viewer.pngURI();
          const a = document.createElement("a");
          a.href = uri;
          a.download = `NemaKlear_${currentStruct.id}_${state.colorMode}.png`;
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
        });

        // Keyboard shortcuts for smooth live demo
        window.addEventListener("keydown", (e) => {
          if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
          const idx = parseInt(e.key, 10);
          if (idx >= 1 && idx <= STRUCTURES.length) {
            selectStructure(STRUCTURES[idx - 1].id);
          } else if (e.key === "r" || e.key === "R") {
            focusCamera("full", true);
          } else if (e.key === " ") {
            e.preventDefault();
            tSpin.click();
          }
        });

        window.addEventListener("resize", () => {
          if (viewer) {
            viewer.resize();
            viewer.render();
          }
        });
      }

      async function boot() {
        renderSidebarCards();
        wireControls();
        try {
          await ensure3Dmol();
          const el = document.getElementById("viewer-canvas");
          viewer = $3Dmol.createViewer(el, {
            backgroundColor: "#060a14",
            antialias: true,
            cartoonQuality: 8,
          });
          selectStructure(STRUCTURES[0].id);
          document.getElementById("loading-overlay").classList.add("hidden");
        } catch (err) {
          console.error(err);
          document.getElementById("loading-msg").innerHTML =
            "⚠️ 无法加载 3Dmol.js（需网络连接以拉取 3Dmol.org 或 jsDelivr CDN）<br/>" +
            "Could not load 3Dmol.js from primary or fallback CDN.<br/>" +
            "<span style='font-family:monospace;color:#f87171'>" + err.message + "</span>";
        }
      }

      boot();
    })();
  </script>
</body>
</html>
"""


def verify_generated_html(html_path: Path) -> None:
    """Validate that the generated HTML exists, parses cleanly, and contains valid embedded mmCIFs."""
    assert html_path.exists(), f"Output HTML not found: {html_path}"
    text = html_path.read_text(encoding="utf-8")
    size_mb = html_path.stat().st_size / (1024 * 1024)

    marker_start = '<script id="nemaklear-data" type="application/json">'
    idx0 = text.find(marker_start)
    assert idx0 != -1, "Embedded JSON script tag not found!"
    idx1 = text.find("</script>", idx0)
    assert idx1 != -1, "Closing script tag not found!"

    raw_json = text[idx0 + len(marker_start):idx1]
    payload = json.loads(raw_json)
    structs = payload["structures"]
    assert len(structs) == 6, f"Expected 6 structures, found {len(structs)}"

    parser = MMCIFParser(QUIET=True)
    print(f"\n[VERIFY] {html_path} ({size_mb:.2f} MB) | {len(structs)} embedded structures:")
    for st in structs:
        cif_str = st["cif"]
        n_atom_lines = sum(1 for l in cif_str.splitlines() if l.startswith("ATOM "))
        n_het_lines = sum(1 for l in cif_str.splitlines() if l.startswith("HETATM "))
        assert n_atom_lines > 3000, f"{st['id']}: too few ATOM lines ({n_atom_lines})"

        parsed = parser.get_structure(st["id"], io.StringIO(cif_str))
        chains = [c.id for c in next(parsed.get_models()).get_chains()]
        assert "A" in chains and "B" in chains, f"{st['id']}: missing chains A/B ({chains})"
        if st["has_ligand"]:
            assert "C" in chains and n_het_lines > 15, f"{st['id']}: missing ligand Chain C / HETATM"

        coords = [a.get_coord() for a in parsed.get_atoms()]
        assert len(coords) > 3000 and all(
            not math.isnan(float(v)) for c in coords[:50] for v in c
        ), f"{st['id']}: invalid coordinates"

        print(
            f"  [OK] {st['id']:20s} | Chains={','.join(chains):5s} | "
            f"ATOM={n_atom_lines:4d} HETATM={n_het_lines:2d} | "
            f"Pos368={st['metrics']['pos368_plddt']:5.2f} | "
            f"R189-W338={st['metrics']['r189_w338']:5.2f} A | "
            f"DistVectors={len(st['distances'])}"
        )


def main() -> None:
    af3_df = pd.read_csv(RES_DIR / "cofold_structure_metrics.csv")
    chai_df = pd.read_csv(RES_DIR / "chai1_all_50_models.csv")

    bundles = [extract_structure_bundle(spec, af3_df, chai_df) for spec in SHOWCASE_SPECS]
    payload = {
        "project": "NemaKlear-AI4Bio",
        "team": "NKU-China iGEM 2027 DryLab",
        "tm_ranges": TM_RANGES,
        "structures": bundles,
    }

    # Safely escape `</` inside JSON embedded in <script>
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html_out = HTML_TEMPLATE.replace("__EMBEDDED_JSON__", json_str)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_out, encoding="utf-8")
    print(f"[OK] Built standalone 3D viewer -> {OUT_HTML}")

    verify_generated_html(OUT_HTML)


if __name__ == "__main__":
    main()
