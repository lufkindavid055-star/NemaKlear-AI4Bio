# NemaKlear-AI4Bio: Evolutionary PLM × 3D Structural Prior × Dual Co-Folding GPCR Engineering Pipeline

[![Target](https://img.shields.io/badge/Target-GPR2%20(G1X9E2)%20%7C%20GPR3%20%7C%20Gpa1-1e3a8a?style=flat-square)](#)
[![ESM-2](https://img.shields.io/badge/PLM-ESM--2%20650M%20(8%2C120%20variants)-0f766e?style=flat-square)](#)
[![Co-Folding](https://img.shields.io/badge/Co--Folding-AF3%20(35)%20%2B%20Chai--1%20(50)%20%3D%2085%20models-15803d?style=flat-square)](#)
[![Convergence](https://img.shields.io/badge/3--Model%20Convergence-r%20%3D%200.981%20(p%20%3D%200.003)-d97706?style=flat-square)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B%20%7C%20PyTorch%20CUDA-3776ab?style=flat-square)](#)

> **NKU-China iGEM 2027 Dry-Lab (AI for Biology Science) Portfolio & Generalizable Rational Protein Engineering Pipeline**
>
> 以南开大学 2026 iGEM（NemaKlear · 线虫信息素受体 GPR2, Part `BBa_26P7J5V3`）干实验四大未解悬案为基准，构建了一套 **「ESM-2 650M 零样本进化扫描 → AlphaFold v6 三维几何与注意力审计 → 条件上位性解析 → AlphaFold 3 (35 模型) + Chai-1 三元含配体 (50 模型) 独立验证 → 交互式 3D 结构检视」** 的全流程可复现计算闭环，并沉淀为面向 2027 任意蛋白/酶/受体改造题目的通用 AI4Bio 管线。

---

## Key Deliverables | 核心成果直达

| Deliverable | File | Highlights |
| :--- | :--- | :--- |
| **7-Page Publication-Grade Technical Report** | [`NKU_iGEM_2027_DryLab_AI4Bio_Report.pdf`](NKU_iGEM_2027_DryLab_AI4Bio_Report.pdf) | 7-page A4 report with 6 visually audited 300-DPI figures and complete quantitative tables |
| **Interactive 3D Molecular Structure Viewer** | [`report/NemaKlear_3D_Structure_Viewer.html`](report/NemaKlear_3D_Structure_Viewer.html) | Offline-ready 3Dmol.js viewer embedding 6 real AF3 & Chai-1 `.cif` complexes (pLDDT spectrum, pocket/cavity zoom, live 3D distances) |
| **1-Click Colab Pro Ternary Notebook** | [`Chai1_GPR2_Ternary_Colab.ipynb`](Chai1_GPR2_Ternary_Colab.ipynb) | Self-contained Colab Pro (A100/L4) notebook reproducing all 50 Chai-1 ternary structures (`GPR2 + Gpa1 α5 + ascr#18/#3`) |
| **Quantitative Datasets (85 Co-Folded Models)** | [`results/`](results/) | Full 406×20 LLR matrix, 3D distances, epistasis pairs, 35 AF3 + 50 Chai-1 metrics & 3-model convergence CSV |

---

## Executive Highlights | 核心科学发现

| Metric | Quantitative Result | Biological & Engineering Significance |
| :--- | :---: | :--- |
| **Full-Length Zero-Shot Scan** | **8,120** single variants (`406 × 20`) | ESM-2 650M conservation vs. AlphaFold v6 pLDDT: **Spearman $\rho = 0.596$ ($p = 1.8 \times 10^{-40}$)**; vs. 10 Å 3D burial: **$\rho = 0.572$** |
| **Zero-Shot Attention Contacts** | **AUROC = 0.749** ($\|i-j\| \ge 12, C\alpha < 8\text{ \AA}$) | Unsupervised ESM-2 APC attention recovers real 3D TM helix contacts; cross-receptor GPR2/GPR3 TM6 conservation **$\rho = 0.716$** |
| **3-Model Independent Convergence** | **AF3 vs. Chai-1 Pos368 $r = 0.981$ ($p = 0.003$)** | **7TM core $r = 0.930$ ($p = 0.022$)**; ESM-2 vs. AF3 7TM **$r = 0.914$**; ESM-2 vs. Chai-1 Pos368 **$r = 0.957$** across **85 structures** |
| **AI Rescue (`V368T` vs. 2026 `V368R`)** | **+8.52 nats** (~5,000× likelihood) | Rescues TM7 core in **both** AF3 (**74.4 → 86.9**, +12.5) and Chai-1 (**82.2 → 90.9**, +8.7), fixes torn `R189–W338` pocket (**11.38 → 8.90 Å**), and brings `ascr#3` to **4.79 Å** of `R189` (vs. >13.2 Å excluded in `V368R`) |
| **Top AI Double Mutant (`N84V+I369L`)** | **Joint LLR = +2.07 · AF3 ipTM = 0.24** | #1 across AF3 (7TM pLDDT **86.12 > WT**, TM3–TM6 **12.19 Å**, 2/5 true IC docking) & Chai-1 (**pTM 0.731**, closest `ascr#18–R189` **3.94 Å**) |
| **Proactive Data-Integrity Audits** | **2 artifacts caught & isolated** | (1) Caught AF3 `V368R` false-positive `ipTM = 0.19` caused by Gpa1 mis-docking into torn EC `W338` (13.3 Å); (2) Caught & isolated Chai-1 `WT+ascr#18` single-sequence ESM fallback (`0 MSA → ipTM 0.57`) |

---

## Visual Summary | 核心图表预览

### 1. ESM-2 Evolutionary Landscape & 2026 Benchmark Pareto Audit
<p align="center">
  <img src="figures/Fig1_GPR2_Evolutionary_Landscape.png" width="49%" />
  <img src="figures/Fig2_2026_Benchmark_and_TM6_Conservation.png" width="49%" />
</p>

### 2. 3D Burial, Attention Contacts, Epistasis & AlphaFold 3 (35 Models) Audit
<p align="center">
  <img src="figures/Fig3_3D_Geometry_Attention_and_Epistasis.png" width="49%" />
  <img src="figures/Fig5_AlphaFold3_Cofold_Validation.png" width="49%" />
</p>

### 3. Chai-1 Ternary Co-Folding (50 Models), 3-Model Convergence & Wet-Lab Priority
<p align="center">
  <img src="figures/Fig6_Chai1_Ternary_and_3Model_Convergence.png" width="49%" />
  <img src="figures/Fig4_Pipeline_and_WetLab_Prioritization.png" width="49%" />
</p>

---

## Three-Model Quantitative Summary (ESM-2 + AF3 + Chai-1 MMseqs2)

| Variant | Role | ESM-2 LLR | AF3 Top ipTM | AF3 7TM / Pos368 pLDDT | AF3 R189–W338 | Chai-1 7TM / Pos368 pLDDT | Chai-1 Min Lig–R189 | Engineering Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **WT** | 2026 Reference | `0.00` | `0.14` | `84.85 / 87.99` | `8.76 Å` | `88.00 / 90.57` | `5.20 Å` (`#3`) | Stable baseline |
| **N84V** | 2026 Ch-18 | `+0.09` | `0.16` | `83.87 / 86.71` | `8.80 Å` | `87.75 / 90.58` | `6.22 Å` (`#18`) | **SAFE (Keep)** — Pareto winner, 3/5 IC-docked |
| **V368R** | 2026 Ch-3 | **`-9.82`** | `0.19*` | **`80.63 / 74.35`** | **`11.38 Å`** | **`86.86 / 82.37`** | **`13.19 Å`** (`#3`) | **HIGH RISK** — 3-model collapse + EC artifact |
| **N84V+V110C** | 2026 Double | **`-6.97`** | **`0.13`** | **`79.86 / 79.25`** | `8.75 Å` | — | — | **HIGH RISK** — Lowest AF3 fold & ipTM |
| **AI V368T** | AI Ch-3 Rescue | `-1.30` | `0.15` (max `0.19`) | **`84.59 / 86.87`** | `8.90 Å` | **`88.33 / 90.79`** | **`4.79 Å`** (`#3`) | **PRIORITY TEST** — Complete 3-model rescue |
| **AI N84V+I369L** | AI Ch-18 Double | **`+2.07`** | **`0.24`** | **`86.12 / 89.21`** | `8.58 Å` | `88.16 / 90.45` | **`3.94 Å`** (`#18`) | **PRIORITY TEST** — #1 across AF3 & Chai-1 |
| **AI N84V+S365C** | AI Dual Double | `+0.61` | `0.17` | `83.63 / 86.21` | `8.70 Å` | — | — | **PRIORITY TEST** — Rescues N84V+V110C |

> **Scientific Honesty Note**: In Chai-1, `WT_ascr18` automatically fell back to single-sequence ESM mode (`0 MSA`) due to a transient public MMseqs2 timeout (`Gpa1 ipTM = 0.57`, 5/5 IC-docked via generic Class-A GPCR priors) and was explicitly excluded from MSA-matched convergence statistics (`N = 45` MMseqs2 models). Unrestrained flexible glycolipid co-folding yields low `Lig_ipTM` (`0.12–0.13`), motivating pocket-restrained Chai-1 / Boltz-2 affinity modeling in the next DBTL cycle.

---

## Quickstart & Full Reproducibility | 一键复现指南

### 1. Environment Setup
```bash
pip install -r requirements.txt
```
*(ESM-2 650M full-length scan runs in ~20s on an 8 GB NVIDIA RTX 4060 GPU; all downstream analyses run on CPU in <10s.)*

### 2. Run the End-to-End Pipeline
```bash
# Step 1a: Full-length 406x20 ESM-2 (650M) zero-shot scan, APC attention, epistasis & GPR3 TM6 comparison
python 01_esm2_gpr2_evolutionary_scan.py

# Step 1b: AlphaFold DB v6 3D atomic distances & 10 A burial analysis
python 01b_afdb_3d_geometry.py

# Step 2a: Generate AlphaFold Server / Chai-1 / Boltz-1 inputs & analyze 35 AF3 .cif structures
python 02_cofold_prep_and_analyzer.py --analyze

# Step 2b: Analyze 50 Chai-1 ternary .cif + .npz models & compute 3-model convergence
python 02b_chai1_ternary_analyzer.py

# Step 3: Regenerate all 6 publication-grade 300-DPI figures
python 03_generate_publication_figures.py

# Step 4: Rebuild the offline-ready interactive 3Dmol.js molecular viewer
python 04_build_3d_viewer.py
```

---

## Repository Structure | 目录结构

```text
.
├── 01_esm2_gpr2_evolutionary_scan.py      # ESM-2 650M full scan, APC attention, epistasis, GPR3 audit
├── 01b_afdb_3d_geometry.py                # AlphaFold DB v6 3D packing burial & atomic distances
├── 02_cofold_prep_and_analyzer.py         # Co-fold input generator + AF3 (35 models) mmCIF analyzer
├── 02b_chai1_ternary_analyzer.py          # Chai-1 ternary (50 models) analyzer & 3-model convergence
├── 03_generate_publication_figures.py     # Reproduces all 6 publication-grade 300-DPI PNG figures
├── 04_build_3d_viewer.py                  # Builds offline-ready interactive 3Dmol.js HTML viewer
├── Chai1_GPR2_Ternary_Colab.ipynb         # 1-click Colab Pro (A100/L4) Chai-1 ternary notebook
├── NKU_iGEM_2027_DryLab_AI4Bio_Report.pdf # Final 7-page A4 technical report
├── APPLICATION_AND_INTERVIEW_GUIDE.md     # Dry-lab application copy & Top-8 technical Q&A
├── cofold_inputs/                         # AlphaFold Server JSON, Chai-1 FASTA (14), Boltz YAML (14)
├── cofold_outputs/                        # 35 AlphaFold 3 .cif structures + summary_confidences JSONs
├── cofold_outputs_chai1/                  # 50 Chai-1 ternary .cif + scores.npz + MMseqs2 .pqt MSAs
├── data/                                  # Verified UniProt sequences & AlphaFold DB v6 structures
├── figures/                               # 6 visually audited 300-DPI figures (Fig1–Fig6)
├── report/
│   ├── NKU_iGEM_AI4Bio_Report.html        # Printable HTML source for the 7-page PDF report
│   └── NemaKlear_3D_Structure_Viewer.html # Standalone interactive 3D molecular viewer (3Dmol.js)
└── results/                               # All quantitative CSV/NPY tables across ESM-2, AF3 & Chai-1
```

---

## License & Acknowledgments
- Built upon the open-science foundation of **NKU-China 2026 (NemaKlear, Team #6303)** (`BBa_26P7J5V3`), **Meta AI ESM-2 (`esm2_t33_650M_UR50D`)**, **Google DeepMind AlphaFold DB v6 & AlphaFold Server (AF3)**, and **Chai Discovery Chai-1**.
- Code in this repository is released under the **MIT License**; AlphaFold Server predicted outputs remain subject to the AlphaFold Server Terms of Use.
