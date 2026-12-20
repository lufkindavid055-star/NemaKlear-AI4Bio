"""
NemaKlear-AI4Bio | Step 1B: Real 3D Structural Geometry & Pocket Topology Analysis
from Official AlphaFold DB v6 Structure of Arthrobotrys oligospora GPR2 (AF-G1X9E2-F1).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PDB_PATH = ROOT / "data" / "afdb" / "GPR2_G1X9E2.pdb"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

KEY_POS = [11, 70, 84, 89, 110, 181, 189, 338, 345, 364, 368]


def parse_pdb(pdb_path: Path):
    ca_coords = {}
    ca_plddt = {}
    res_atoms = {}
    res_name = {}
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        rname = line[17:20].strip()
        res_id = int(line[22:26].strip())
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        bfac = float(line[60:66])
        coord = np.array([x, y, z], dtype=np.float64)
        res_atoms.setdefault(res_id, []).append(coord)
        res_name[res_id] = rname
        if atom_name == "CA":
            ca_coords[res_id] = coord
            ca_plddt[res_id] = bfac
    return ca_coords, ca_plddt, res_atoms, res_name


def main():
    ca_coords, ca_plddt, res_atoms, res_name = parse_pdb(PDB_PATH)
    n_res = max(ca_coords.keys())
    ca_arr = np.array([ca_coords[i] for i in range(1, n_res + 1)])  # (L, 3)

    # Full 406 x 406 C-alpha distance matrix
    diff = ca_arr[:, None, :] - ca_arr[None, :, :]
    ca_dist = np.linalg.norm(diff, axis=-1)
    np.save(RES_DIR / "gpr2_3d_ca_dist.npy", ca_dist)

    # Per-residue packing / burial (number of C-alpha neighbors within 10 A excluding |i-j|<=2)
    rows = []
    for i in range(1, n_res + 1):
        d = ca_dist[i - 1]
        mask = np.abs(np.arange(1, n_res + 1) - i) > 2
        cn10 = int(np.sum((d < 10.0) & mask))
        cn8 = int(np.sum((d < 8.0) & mask))
        rows.append({
            "Position": i,
            "Res3": res_name[i],
            "AF_pLDDT": round(ca_plddt[i], 2),
            "ContactNum_8A": cn8,
            "ContactNum_10A": cn10,
        })
    geom_df = pd.DataFrame(rows)
    geom_df.to_csv(RES_DIR / "gpr2_3d_geometry.csv", index=False)

    # Pairwise heavy-atom minimum distances & C-alpha distances among 2026 key sites
    pair_rows = []
    for idx1, p1 in enumerate(KEY_POS):
        a1 = np.array(res_atoms[p1])
        for p2 in KEY_POS[idx1 + 1 :]:
            a2 = np.array(res_atoms[p2])
            min_heavy = float(np.min(np.linalg.norm(a1[:, None, :] - a2[None, :, :], axis=-1)))
            d_ca = float(ca_dist[p1 - 1, p2 - 1])
            pair_rows.append({
                "Pos1": p1,
                "Res1": f"{res_name[p1]}{p1}",
                "Pos2": p2,
                "Res2": f"{res_name[p2]}{p2}",
                "CA_Dist_A": round(d_ca, 2),
                "Min_Heavy_Dist_A": round(min_heavy, 2),
            })
    pair_df = pd.DataFrame(pair_rows).sort_values("Min_Heavy_Dist_A")
    pair_df.to_csv(RES_DIR / "gpr2_keysite_3d_distances.csv", index=False)

    print("=== AlphaFold v6 GPR2 (G1X9E2) Key-Site 3D Burial & Confidence ===")
    print(geom_df[geom_df["Position"].isin(KEY_POS)].to_string(index=False))

    print("\n=== Closest Key-Site Pairs in 3D Space (Heavy-Atom Min Dist < 12 A) ===")
    print(pair_df[pair_df["Min_Heavy_Dist_A"] < 12.0].to_string(index=False))

    # Specific check: D70-V368, N84-V110, N84-R189, N84-W338, V110-W338
    print("\n=== Mechanistic Distance Spotlight ===")
    for p1, p2 in [(70, 368), (84, 110), (84, 189), (84, 338), (110, 189), (110, 338), (189, 338), (345, 368), (364, 368)]:
        sub = pair_df[((pair_df["Pos1"] == p1) & (pair_df["Pos2"] == p2)) | ((pair_df["Pos1"] == p2) & (pair_df["Pos2"] == p1))].iloc[0]
        print(f"  {sub['Res1']} <-> {sub['Res2']}: Cα = {sub['CA_Dist_A']:5.2f} Å | Min Heavy = {sub['Min_Heavy_Dist_A']:5.2f} Å")


if __name__ == "__main__":
    main()
