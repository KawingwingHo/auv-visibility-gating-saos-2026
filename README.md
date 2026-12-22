# Public Provenance & Verification Bundle — *Ships and Offshore Structures* Submission

**Manuscript:** *Visibility gating, stopping-clearance limits, and failure-mode trade-offs in monocular--acoustic AUV obstacle avoidance*  
**Authors:** Jia-rong He, Pin-teng Zhang, Qing-jie Lu, and Yan-nan Gao (Corresponding author: `gyannan82@163.com`)  

---

## 1. Scope of This Public Verification Bundle

This directory is a **standalone reader-facing provenance and verification bundle** packaging verbatim read-only copies of the 17 sealed experimental receipts, analysis scripts, renderer geometry, and aggregated CSV/JSON outputs, together with a reader-facing scientific protocol extract (`protocol_specification_public.md`) and a zero-dependency verification script (`verify_bundle.py`).

- **Protocol extract vs. archived internal work order:** `protocol_specification_public.md` extracts the pre-execution scientific specification, hypotheses, experimental design, statistical rules, and audit checks from the archived internal work order, omitting workstation paths and internal editorial logistics and explicitly distinguishing the sealed expanded Holm families from the subsequent reduced-family manuscript presentation (Section 5.2). The original internal work-order prompt remains archived byte-for-byte in the authors' working repository (`01_review_claim_control/prompt_gating_channel_factorial_v1.md`, SHA-256 `FE9D97B59E048700BB5E6B08E2F942C56A0AC84276A248A95373AC22361C7725` recorded in `seal.json`).
- **What runs standalone inside this directory (Tier A):** SHA-256 verification of all 18 bundled artefacts and direct recomputation of manuscript primary/summary checks from `aggregated_outputs/` via `verify_bundle.py`.
- **What requires the full experimental archive (Tier B):** Re-aggregating raw episode files (`704` episode records and `96` offline visibility grids) or re-running `audit_factorial.py` / `finalize_summary.py` requires the full experiment directory `03_experiments/gating_channel_factorial_v1/` (including `run.py`, `diagnostics.py`, `audit_factorial.py`, `data/episodes/`, and `data/visibility/`), which is retained in the authors' working repository and available upon reasonable request.

| File | Role | Verified SHA-256 |
|---|---|---|
| `protocol_specification_public.md` | Public scientific protocol extract (derived from archived internal seal `FE9D97B5...`) | `0E6A061AA3A651B50A26C185197D8C10A70B473B23F231C445F742C287F4596C` |
| `seal.json` | 59-file source, protocol & 3-weight SHA-256 seal | `7273D91D5975FAF05E190BEBAF1DC6866D3D540331C2E1D1E9612CEED2D264A4` |
| `audit.json` | Independent zero-forward post-batch audit receipt (`PASS`, 704/704) | `76970151AEF39E461D769D1174CA7954ABB21082B34452AAACF99C4397B2C722` |
| `oracle.json` | Known-map oracle solvability receipt (64/64 PASS) | `E80ADD39AA631B73247067B683BC2BC722BB097278A86C023649163166CC0A23` |
| `preflight.json` | Frozen-parity development preflight receipt (6/6 PASS, 795 steps) | `10B5D0FF509B51C822FFCA87CF12D2A9405BE55AF22E55592E49AE8FC8912C98` |
| `analyze.py` | Original sealed analysis script (retained byte-identical; imports `run`, `diagnostics`) | `2B4459847B14E98D764B34EA23F0947BBA7DC238E7C19B91EB211E9267510B16` |
| `finalize_summary.py` | Post-run compatibility wrapper (substitutes dict assignment for `Counter.update`) | `B589D20CF5CC5119979416899F16596C5834199AF43D4807C7493C85D45AB19A` |
| `geometry.py` | Dynamically imported renderer geometry (`03_experiments/body_prefix_competing_events_v2_58/geometry.py`) | `FE48FC7E92E2A5FD2F048C3FBFC838D1622D717AE420AF2927D0DAD30F389EE5` |
| `aggregated_outputs/summary.json` | Confirmatory primary endpoint & summary JSON | `5E1B35698E9DE7A64F9391CB4A7D67E6E6DC23DAB67495D5FC3915568FFC0B56` |
| `aggregated_outputs/primary.csv` | Layout-level confirmatory primary contrasts ($N=64$) | `5974B9BA5C5951E31D4594AE8838CE6C1371E1F196AFE489E43BE475D6B09E71` |
| `aggregated_outputs/exploratory.csv` | Complete 74-contrast Holm–Bonferroni statistical ledger | `48D28AA5107DDA1A76C448B9B104F82D14B019CEDA63101764D4086734764BCD` |
| `aggregated_outputs/missions.csv` | Episode-level mission, clearance, and effort ledger (704 rows) | `855D163CA6614D35F15BFC1D96E638839C0115AE9F683C0A710CD7967AE84DAB` |
| `aggregated_outputs/propagation.csv` | Pairwise synchronous command-propagation records (256 pairs) | `D1D897A857221B7D7A1985FF3CA278D2079CDEC1286414C3488463C23786D267` |
| `aggregated_outputs/chain_counts.json` | Deterministic stage-by-stage propagation counts | `DC1A155DF87B47F990F99BE093FF48CD85B153E61B0880C717231A65D58B0B8C` |
| `aggregated_outputs/reference.csv` | Offline first-reliable-ID range summary (64 nominal + 32 grey) | `A30FCD2031FCD8DCB851EE5A8C43FACF72E8805AF237EE75E815AA20A79060D3` |
| `aggregated_outputs/curves.csv` | Offline approach optical score $q_k$ and direct-signal SNR profiles | `A9B199106B2F50710950936173AE0E0202F9CCFAE40851852118A3877F2CB28A` |
| `aggregated_outputs/grey_minus_warm.csv` | Paired near-field optical score differences (1,376 pairs) | `CE876B43A3109245C5684F1A659D0FF2EFEDED5783147B4A1458AE1EB5D2D352` |
| `aggregated_outputs/unidentified.json` | Offline identification-failure audit (`0.0%` unidentified) | `25D28D865EA2B92409AD93B6245F159CB24095D2C51D85BD72E4A6CD48844676` |

---

## 2. Verified Analysis Environment

Byte-identical reproduction of all ten aggregated analysis outputs was verified in the following reference environment:

- **Python:** `3.11.14`
- **NumPy:** `2.2.6`
- **OpenCV (`cv2`):** `4.12.0`
- **Random seeds:** `ROOT_SEED = 20261220` (10,000 stratified bootstrap draws for the 704-episode factorial & stress study); `2711` (historical 64-layout prospective replication).

> **Note on Python runtime versions:** Executing raw-episode aggregation on other Python minor versions (e.g., Python 3.14) may introduce minor floating-point string serialization differences in `missions.csv` without affecting any scientific estimate or statistical test.

---

## 3. Execution Instructions

### Tier A — Standalone Bundle Verification (Runs Directly Here; Zero External Dependencies)

From inside `reproduction_bundle/`:

```bash
python -B verify_bundle.py
```

This verifies all 18 SHA-256 digests, checks `audit.json` (`PASS`, 704/704, max clearance discrepancy `< 1e-12 m`), and independently recomputes the primary confirmatory estimand (`+50.000 pp`, `41/18/5`, exact sign-test `p = 4.405936e-08`) and table ledger sizes (`74` exploratory contrasts, `704` episodes) using only files in this directory.

### Tier B — Full Raw-Episode Audit & Re-Aggregation (Requires Full Experimental Archive)

The original frozen experiment README inside `03_experiments/gating_channel_factorial_v1/` is retained untouched for seal integrity and references `analyze.py`. Line 169 of `analyze.py` raises a Python `TypeError` when `collections.Counter.update()` attempts additive accumulation on two vector-valued sonar error summaries (`mae_peak_min` and `rmse_peak_min`).

**Do NOT modify `analyze.py` or `seal.json`.** From the root of the full experimental archive (containing `03_experiments/gating_channel_factorial_v1/` with `run.py`, `diagnostics.py`, `audit_factorial.py`, `data/episodes/`, and `data/visibility/`, plus `04_manuscript/ships_offshore_structures_2026/`):

```bash
# 1. Verify zero-forward seal, checksums, and independent swept-clearance audit (max discrepancy 1.24e-13 m)
python -B 03_experiments/gating_channel_factorial_v1/audit_factorial.py

# 2. Run the post-run compatibility wrapper (substitutes dict assignment for Counter.update)
python -B 03_experiments/gating_channel_factorial_v1/finalize_summary.py

# 3. Rebuild manuscript tables and figures from the verified JSON inputs
#    Note: preserve the archived `manuscript_metrics_verified.json` (which includes `flsea_detail`
#    used by `generate_figures_ships.py`) and `bplus_metrics_verified.json` (read-only offline
#    secondary analysis of the 704 episodes, used for Table 4/Table 5 and cleaned Holm families);
#    do not overwrite `manuscript_metrics_verified.json` with legacy `extract_verified_metrics.py`
#    without re-attaching `flsea_detail`.
python -B 04_manuscript/ships_offshore_structures_2026/build_tables_ships.py
python -B 04_manuscript/ships_offshore_structures_2026/generate_figures_ships.py
```

Independent verification confirmed that `finalize_summary.py` produces **10/10 byte-identical output files** relative to a direct one-line in-memory assignment patch to `analyze.py`.

### Note on Holm--Bonferroni Family Definitions (`exploratory.csv` vs. Manuscript Tables)

The archived `aggregated_outputs/exploratory.csv` retains the original archive's expanded Holm--Bonferroni families, which include the 20 collinear non-arrival penalty-sensitivity comparisons at $P \in \{35, 60\}~\mathrm{s}$ inside the baseline (`m = 24`) and stress (`m = 36`) family denominators. In the manuscript main text (Table 6) and Supplementary Table S1 Parts 1--2, Holm adjustment is applied to the four non-collinear exploratory families excluding those collinear sensitivity checks: divergence (`m = 2`), $2\times 2$ factorial (`m = 12`), baseline comparators (`m = 16`), and matched 32-layout stress (`m = 24`), while the 20 penalty-sensitivity checks and combined-family Holm $p$-values are tabulated separately in Supplementary Table S1 Part 3. Both calculations derive from the identical raw $p$-values in `exploratory.csv`, and excluding or including $t_{35}$ and $t_{60}$ does not alter any significance decision.

---

## 4. Historical Cohort Provenance

The manuscript contextualises the new 704-episode sealed factorial study alongside three frozen historical cohorts in the repository (retained read-only; not independent of one another where noted):

1. **State-cloned single-factor stall replays (`P166`, 19 pairs / 17 ancestors):** Git commit `dbf81794` (21 November 2026). Overlapping ancestors with `P167`; hypothesis-generation only.
2. **88-scenario multi-turbidity benchmark (`P167`, 56 ancestors × 4 arms):** Git commit `bb144e92` (22 November 2026). Hypothesis-generation only.
3. **64-layout moderate-turbidity prospective replication (256 episodes, bootstrap seed `2711`):** Git commit `cc77d06d`. Independent prospective non-replication of centred arrival advantage.
4. **Real-image open-loop optical probe (`FLSea-VI`, 720 RGB + Agisoft Metashape SfM depth frames, 6 sequences):** Public dataset from Randall, Lifschitz, and Treibitz (2026, *Journal of Field Robotics*, 43(8), 5260–5275, DOI `10.1002/rob.70291`). Open-loop cone trigger assumes `80 deg` horizontal FoV, 10th percentile depth, `5%` minimum valid coverage, `1e-3 m` plateau tolerance, and `1e-6 m` positive horizon-shift threshold (no physical SBES telemetry).

---

## 5. Sealing Scope Clarification

The protocol and source files were **prospectively specified and locally sealed** (via SHA-256 manifests recorded prior to formal GPU rollouts and verified post-run). A local seal documents internal pre-execution specification and post-run immutability; it does not claim third-party public preregistration.

---

## 6. License

All datasets, provenance receipts, protocol extracts, aggregated outputs, and verification scripts in this repository are released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license; see [`LICENSE`](LICENSE) for full terms. Third-party real-world underwater imagery (`FLSea-VI`) is governed by its original release at <https://www.kaggle.com/datasets/viseaonlab/flsea-vi> (Randall, Lifschitz, and Treibitz, 2026, *Journal of Field Robotics*, 43(8), 5260–5275, DOI `10.1002/rob.70291`).

