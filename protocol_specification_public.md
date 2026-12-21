# Public Scientific Protocol Extract: `gating_channel_factorial_v1`

- **Document Role:** Reader-facing scientific protocol extract prepared for the *Ships and Offshore Structures* Supplemental Material. It extracts the pre-execution scientific specification, hypotheses, experimental design, metrics, statistical rules, and audit checks from the locally sealed internal protocol (`01_review_claim_control/prompt_gating_channel_factorial_v1.md`, SHA-256 `FE9D97B59E048700BB5E6B08E2F942C56A0AC84276A248A95373AC22361C7725` recorded in `seal.json`), omitting workstation paths and internal editorial logistics and adding an explicit post-run presentation note on Holm--Bonferroni family denominators in Section 5.2.
- **Experiment Package Directory:** `03_experiments/gating_channel_factorial_v1/`
- **Execution Environment:** Python 3.11 (PyTorch + CUDA), using a fixed local snapshot of pretrained `Depth Anything V2 Small` weights (zero weight downloads, zero training).
- **Experimental Scope:** Controlled planar closed-loop simulations (`704` episodes total), complemented by an unchanged open-loop evaluation on `720` real underwater RGB-D images from `FLSea-VI` (no physical water-tank or field AUV trials).

---

## 1. Frozen-Asset Isolation & Upstream Seal Rules

1. **Zero modification to upstream archived assets** outside `03_experiments/gating_channel_factorial_v1/`, including immutable inputs, prior development/replication cohorts (`P162`--`P167`, prospective replication `cc77d06d`), and the archived `FLSea-VI` evaluation assets.
2. **Upstream Seal Verification:**
   - Load locked optical configurations `(moderate, heavy)` from `03_experiments/sonar_gated_three_tier_confirmation_p165_v2_58/protocol_seal.json`.
   - Verify SHA-256 of `P165/protocol_seal.json` matches `P167/protocol_seal.json["frozen_inputs_sha256"]["p165_protocol_seal_json"]`.
   - Assert `P165["locked_p165_params"] == P167["locked_p165_params"]`.
   - Record SHA-256 hashes of all local source files, upstream imported frozen modules, and pretrained Depth Anything V2 Small weights in `data/seal.json`.

---

## 2. Independent Layout Cohort, Unique Slot Keys & Disjointness Seal (`ROOT_SEED = 20261220`)

### 2.1 Main Cohort: 64 Independent Moderate-Turbidity Layouts
- Generate via `_generate_layout_scenes_p165(seed_root=20261220, split="formal", group=group, slot=slot, mod_optical=moderate, heavy_optical=heavy)`:
  - `32` centred layouts: `fac-cen-000` .. `fac-cen-031` (`condition = "centered_mod_turbid"`).
  - `32` offset layouts: `fac-off-000` .. `fac-off-031` (`condition = "offset_mod_turbid"`), distributed evenly as `8` per `(offset_side in {left, right}) x (offset_subtype in {blocked_asymmetric, grazing_offaxis})`.
- **Five Design Strata:** `centered (32)`, `offset_left_blocked (8)`, `offset_left_grazing (8)`, `offset_right_blocked (8)`, `offset_right_grazing (8)`.
- **Strict Disjointness Against All 528 Prior Layouts:**
  - Pool all `464` earlier development/evaluation layouts plus all `64` prospective replication layouts (`ROOT_SEED = 27112026`) = `528` prior layouts.
  - Assert `0` overlap in `geometry_seed`, `texture_seed`, `exposure_seed`, and obstacle `geometry_sha256`.
- **Known-Map Feasibility Gate:**
  - Run `_parallel_oracle` on all `64` layouts prior to closed-loop rollouts.
  - Assert `len(oracle["scenes"]) == 64` and `all(r["solved_true_current"] for r in oracle["scenes"])` (`64/64`). Do not re-seed to cherry-pick layouts if any layout fails solvability.

### 2.2 Pre-Selected Balanced Stress Subset (32 Layouts, Frozen at Seal)
- Deterministic pre-selection prior to formal rollouts:
  - `fac-cen-000` .. `fac-cen-015` (`16` centred)
  - `fac-off-000` .. `fac-off-015` (`16` offset: `4` per each of the four `(side, subtype)` strata).
- **Unique Episode Slot Key:** Every episode is uniquely keyed by `(ancestor_id, regime, arm)` (`episodes/{ancestor_id}__{regime}__{arm}.json`, where `regime in {"nominal", "neutral_dark", "degraded_sonar"}`).
- **Stress Regime 1 — `neutral_dark` (`32 x 3 = 96` runs):**
  - Deep-copy `scene.boxes` and replace only `central_obstacle["color"]` with neutral dark grey `[0.22, 0.22, 0.22]`. Hold all box bounds, textures, enclosure walls, water optics, currents, goal coordinates, and random seeds identical.
  - Evaluate paired offline optical diagnostics on both surfaces across the full approach grid (Section 5.3) to quantify multi-stage optical effects under veiling, noise, and 8-bit quantisation.
- **Stress Regime 2 — `degraded_sonar` (`32 x 3 = 96` runs):**
  - Controlled IID fault stress test (not a field-calibrated burst-fault distribution).
  - Parametric sonar ping generator `simulate_sonar_ping_parametric(..., dropout_prob, multipath_prob)` matching the nominal ping generator line-for-line:
    - Sample on even `step_index` (`5 Hz`); exclude `NOT_SAMPLED` steps from ping fault counts.
    - Initialise RNG identically per `(exposure_seed, step_index, 16401)` and draw `(u_drop, u_multi, multi_val, gauss_z)` in identical order under common random numbers (checking `u_drop < dropout_prob` first, then `u_multi < multipath_prob`).
  - Nominal: `dropout_prob = 0.05`, conditional `multipath_prob = 0.03` (unconditional outlier rate `2.85%`).
  - Degraded stress: `dropout_prob = 0.15`, conditional `multipath_prob = 0.08` (unconditional outlier rate `6.80%`).

---

## 3. Experimental Configurations (Main: `64 x 8 = 512`; Stress: `32 x 3 x 2 = 192`; Total = `704`)

| Configuration | `map_latch` ($M$) | `speed_latch` ($S$) | Turbid-DA Projection Cutoff ($z_{\mathrm{map},k}$) | Nominal Speed Tiers ($\mathrm{m\,s^{-1}}$) |
| :--- | :---: | :---: | :--- | :--- |
| `Full` | 1 | 1 | $\operatorname{clip}(e_{\mathrm{map},k-1} + 0.65,\, 1.35,\, 2.30)$ (latched) | $\{0.30, 0.60, 1.00\}$ |
| `Decoupled` | 0 | 1 | $\operatorname{clip}(e_{\mathrm{map},k-1} + 0.65,\, 1.35,\, 2.30)$ (unlatched) | $\{0.30, 0.60, 1.00\}$ |
| `Ungated` | 0 | 0 | $\operatorname{clip}(e_{\mathrm{map},k-1} + 0.65,\, 1.35,\, 2.30)$ (unlatched) | $\{0.30, 0.60, 1.00\}$ |
| `Reverse` | 1 | 0 | $\operatorname{clip}(e_{\mathrm{map},k-1} + 0.65,\, 1.35,\, 2.30)$ (latched) | $\{0.30, 0.60, 1.00\}$ |
| `Fixed165` | N/A | 1 | Constant `1.65 m` | $\{0.30, 0.60, 1.00\}$ |
| `Fixed195` | N/A | 1 | Constant `1.95 m` | $\{0.30, 0.60, 1.00\}$ |
| `Fixed230` | N/A | 1 | Constant `2.30 m` | $\{0.30, 0.60, 1.00\}$ |
| `Matched2Tier` | 0 | 1 | $\operatorname{clip}(e_{\mathrm{map},k-1} + 0.65,\, 1.35,\, 2.30)$ (unlatched) | $\{0.30, 1.00\}$ |

Both stress regimes evaluate `{Full, Decoupled, Ungated}` (`3 x 32 x 2 = 192` episodes).

### Implementation Requirements
1. **Explicit Dual-Channel Estimator (`FactorialSonarVisualEstimator`):**
   - Always compute the shared hold `held_gate` (`sonar_near or sonar_susp or vis_near_occ`, $\tau_{\mathrm{hold}} = 0.40~\mathrm{s}$) in every configuration, routing `map_gate_active = bool(M and held_gate)` and `speed_gate_active = bool(S and held_gate)` to separate EMAs (`ema_vis_map_m`, `ema_vis_online_m`) with identical initialisation, dropout handling, downward updates, and rounding.
2. **Fixed-Cutoff Comparators (`Fixed165`, `Fixed195`, `Fixed230`):**
   - Override only the turbid-mode axial depth limit `max_z_vis = fixed_max_z_vis_m` while preserving every other admission gate (clear-image branch, triangulation, sonar writes, non-stationary check, scale age $\le 2.5~\mathrm{s}$, scale confidence $\ge 0.45$, $d_{\mathrm{base},k} \ge 0.40$, veil/texture criteria, and 4-point minimum).
   - Log `z_map_clip_status` (`UPPER`, `INTERIOR`, `LOWER_ANOMALY`).
3. **Two-Tier Speed Comparator (`Matched2Tier`):**
   - Retain identical `Decoupled` perception, mapping, discrepancy discount, fault multiplier, and acoustic overrides; remove only the intermediate $0.60~\mathrm{m\,s^{-1}}$ nominal speed tier (`cap = 1.00 if d_eff >= req_fast else 0.30`).
   - Instrument both planner recovery layers (`P163_SHORT_S`, `P164_SHORT_ARC`) without altering planner decisions.
4. **Offline Per-Step Logging (Zero Control Feedback):**
   - Record unrounded step-start physical state, `rgb_sha256`, `da_raw_sha256`, `sonar_packet`, `sonar_diag`, channel EMAs, clipped `z_map`, hold flags, occupancy/occlusion hashes, turbid projection counts, recovery-layer flags, executed commands, `M_axial`, `C_stop`, and full-precision `physics_points`.

---

## 4. Mandatory Preflight & Unit-Test Gate (`test_factorial.py` + `preflight`)

All checks must pass before launching formal rollouts:
1. **Parity Preflight:** On development scenes `p165-dev-cen-000__centered_mod_turbid` and `p165-dev-off-000__offset_mod_turbid`, `Full`, `Decoupled`, and `Ungated` must match the frozen baseline implementation with zero scientific difference.
2. **Unit Tests (`test_factorial.py`):**
   - Dual-gate EMA freeze logic across all four factorial combinations `(M, S)`.
   - Constant `max_z_vis` enforcement and admission-gate preservation in `Fixed165/195/230`.
   - `Matched2Tier` nominal tier exclusion (`0.60 m/s` never requested) and lossless recovery-layer instrumentation.
   - `neutral_dark` deep-copy isolation (`geometry_sha256` identical; only obstacle base colour modified).
   - `degraded_sonar` bit-exact parity at `(0.05, 0.03)` and common-random-number inclusion at `(0.15, 0.08)`.
   - `M_axial` and `C_stop` stopping-envelope unit tests (`D_center(0.30/0.60/1.00) = 0.5035 / 0.9760 / 1.9560 m`, off-axis grazing detection, active turning during reaction delay, and no-hit sentinel `M_axial = None`).
   - Synchronous prefix comparator strict error handling on any observation mismatch before command divergence.

---

## 5. Statistical & Diagnostic Specification

### 5.1 Pre-Specified Confirmatory Primary Contrast
- For each layout $i \in \{1,\dots,64\}$ and pair $(A, B)$, compare step-by-step from step `0` (verifying identical `rgb_sha256`, `da_raw_sha256`, `sonar_packet`, and full step-start physical state up to the first step where $|v_{\mathrm{cmd},A}-v_{\mathrm{cmd},B}| > 10^{-9}$ or $|\omega_{\mathrm{cmd},A}-\omega_{\mathrm{cmd},B}| > 10^{-9}$). Assert identical length and terminal class when $D_i(A,B)=0$.
- Define:
  $$M_i = \frac{D_i(F,D) + D_i(R,U)}{2}, \qquad C_i = \frac{D_i(D,U) + D_i(F,R)}{2}, \qquad X_i = M_i - C_i, \qquad \Delta_{\mathrm{action}} = \frac{1}{64}\sum_{i=1}^{64} X_i.$$
- Evaluate $\Delta_{\mathrm{action}}$ using a stratified whole-layout cluster bootstrap (`10,000` draws, seed `20261220`, preserving the five strata `32+8+8+8+8`), supplemented by a two-sided exact sign test excluding ties. Decision criterion: lower bound of the two-sided 95% bootstrap CI $> 0$.

### 5.2 Exploratory Contrasts & Multiplicity Control
- All secondary comparisons are designated exploratory and evaluated using the same stratified whole-layout bootstrap (`32+8+8+8+8` for nominal; `16+4+4+4+4` for matched 32-layout stress regimes), paired exact McNemar tests (binary outcomes), and 10,000-draw Monte Carlo sign-flip tests (continuous/factorial contrasts), with Holm--Bonferroni adjustment within predefined exploratory families.
- In the sealed analysis script (`analyze.py`) and archived output (`aggregated_outputs/exploratory.csv`), the `74` exploratory comparisons are grouped into four expanded families that include the `20` collinear non-arrival penalty-sensitivity comparisons at $P \in \{35, 60\}~\mathrm{s}$ inside the baseline and stress denominators: divergence (`m = 2`), $2\times 2$ factorial (`m = 12`), baseline comparators (`m = 24`, including `8` penalty-sensitivity rows), and matched 32-layout stress (`m = 36`, including `12` penalty-sensitivity rows).
- *[Post-run manuscript presentation note: In the manuscript main text (Table 6) and Supplementary Table S1 Parts 1--2, Holm--Bonferroni adjustment is reported on the four non-collinear exploratory families excluding the `20` collinear penalty-sensitivity checks---divergence (`m = 2`), $2\times 2$ factorial (`m = 12`), baseline comparators (`m = 16`), and matched 32-layout stress (`m = 24`)---while the `20` penalty-sensitivity rows and their combined-family Holm $p$-values (`m = 24`, `m = 36`) are tabulated separately in Supplementary Table S1 Part 3. Both calculations use identical raw $p$-values and yield identical significance decisions.]*

### 5.3 Engineering & Perception Diagnostics
1. **Swept Clearance, Stopping Envelope & Mission Effort:** Minimum swept hull clearance $C_{\min}$ (`0.25 m` hull radius), centre-ray axial braking margin $M_{\mathrm{axial}}$, counterfactual emergency-stop swept clearance $C_{\mathrm{stop}}$, path length, executed speed distribution, low-speed dwell, and recovery counts.
2. **Offline Optical Reference & Decomposition:** Independent simulated identification range $d_{\mathrm{first\text{-}ID}}$ (`>= 25` obstacle pixels, direct-signal $\mathrm{SNR} \ge 3.0$, minimum-channel transmittance $\ge 0.10$, RGB contrast $\ge 0.045$) paired with raw $q_k$ and four-term sub-term decomposition across the approach grid.
3. **Propagation Chain & Sonar-Fault Counterfactuals:** Stage-by-stage deterministic propagation counts (`q_k -> EMA -> z_map -> occupancy grid -> first command -> terminal outcome`), valid-echo (`VALID_ECHO`) MAE/RMSE against modal peak and minimum cone range, and matched-state clean-ping and nominal-ping counterfactual fault comparisons.

---

## 6. Post-Run Verification Gate (`audit_factorial.py`)

1. Re-verify `seal.json` SHA-256 hashes and upstream immutability.
2. Confirm `704/704` complete episode records (`512` nominal + `96` neutral-dark + `96` degraded-sonar).
3. Independently verify swept hull clearances across all `704` trajectories against a 36-step bisection oracle (`max_clearance_discrepancy_m < 1e-12 m`).
4. Re-verify synchronous prefix identity across all factorial pairs and confirm `test_factorial.py` passes completely.
