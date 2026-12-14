# TinyML-Driven Adaptive Impedance Matching at 2.45 GHz (v4)

Reproducible nested 5-fold `GroupKFold` simulation, Broadcom HSMS-2850 `ngspice` characterization & 15-point verification, and ISO C99 UB-free / division-free Q15 ARM Cortex-M0+ firmware + Unicorn ARMv6-M emulation.

> **Aadi Narayanan K**, *Dept. of ECE, Government Engineering College (GEC) Thrissur, Kerala, India*  
> Submitted to **IEEE Congress on AI for Physical Systems (IEEE AIPS 2027)**, Austin, TX, USA.

## Key Verified Results (v4 — Leak-Free Nested 5-Fold GroupKFold)
- **Q15 Decision Tree (Proposed):** R² = `0.928 ± 0.002`, MAE = `0.011 ± 0.000 pF`, P95 DC-power regret = `6.01%`
- **Single-State 50-Ω Coupler Baseline (Theorem 1):** R² = `0.315`, P95 regret = `41.91%`
- **Proposition 1 Jacobian Check:** `min(cR - rho) = -1.76 Ω > -10 Ω`, `min|det J| = 3.03e-08`, median `cond(J) = 1.9` (P95: `4.3`)
- **Compiled ARM Cortex-M0+ (`gcc 13.2.1 -Os`) & Unicorn ARMv6-M Emulation (1,000 vectors):** `432 B` object / `486 B` linked Flash, `32 B` peak stack, `58–79` cycles (mean `67.7`; `42.1×` fewer emulated cycles than soft-float C99), `100.0%` Q15-vs-float agreement, `100.0%` boundary exactness.
- **Estimated Tuning-Event Energy:** `36.3 nJ` (`7.3 nJ` compute + `29.0 nJ` peripherals) — `1.1×` lower than 1-sample P&O, `2.4×` lower than 4-avg P&O, `6.7×` lower than 32-state sweep, `9.3×` lower than soft-float DT.
- **HSMS-2850 `ngspice` Cross-Check (15 detuned circuits):** PCE R² = `0.9921`, MAE = `0.67 pp`; `Vdc_max = 1.94 V`, peak diode `Vrev = 2.65 V < BV (3.8 V)`.

## Repository Contents
- `firmware/` — UB-free C99 Q15 Decision Tree (`tinyml_aimn_q15.c`), soft-float DT, and Q15 4D LUT.
- `spice/` — 18 characterization (`char_*.cir`) and 15 full-circuit verification (`full_*.cir`) `ngspice` netlists.
- `results/` — `v4_full_audit.json`, `model_metrics.csv`, `energy_budget.csv`, `ngspice_full_validation.csv`, `noise_robustness.csv`, `armv6m_emulation_cycles.csv`.
- `data/dataset.csv` — 5,000-sample detuned dataset across 250 hardware tolerance groups.
- `figures/` — All 8 vector PDF figures (embedded TrueType fonts).
- `paper/` — 5-page IEEE conference paper (`paper_ieee_v4_5p.pdf` + `main.tex`) and 2-page IEEE AIPS 2027 extended abstract (`aips2027_extended_abstract_v4.pdf` + `.tex`).
- `poster/` — Print-ready A0 landscape IEEE AIPS 2027 poster (`poster_aips2027_v4.pdf` + `.html`).

## Verified IEEE Reference DOIs
- Paradiso & Starner (2005): `10.1109/MPRV.2005.9`
- Visser & Vullers (2013): `10.1109/JPROC.2013.2250891`
- Hemour & Wu (2014): `10.1109/JPROC.2014.2358691`
- Shieh & Kamarei (2018): `10.1109/TCSII.2017.2693960`
- Grosinger (2025): `10.1109/MMM.2024.3524938`
- Mohan & Mondal (2021): `10.1109/TCSII.2020.3036850`
- Kim et al. (2024): `10.1109/LAWP.2023.3323355`
- Lauder & Sun (2020): `10.1109/ECCTD49232.2020.9218310`
- Huang et al. (2020): `10.1109/ACCESS.2020.2983492`
- Rezayat et al. (2019): `10.1109/TAES.2018.2849198`
- De-Oliveira et al. (2023): `10.1109/CAE56623.2023.10086983`
- Ozbek et al. (2024): `10.1109/BioCAS61083.2024.10798328`
- Palesa et al. (2022): `10.23919/MIKON54314.2022.9924970`
- Cheng et al. (2025): `10.1109/LAWP.2024.3491297`
- Romero Lopera et al. (2023): `10.1109/IMS37964.2023.10187957`
- Hasan & Cheffena (2023): `10.1109/ACCESS.2023.3296459`
- Kurokawa (1965): `10.1109/TMTT.1965.1125964`
