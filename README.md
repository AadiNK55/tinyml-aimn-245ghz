# TinyML-Driven Adaptive Impedance Matching at 2.45 GHz

Reproducible simulation, Broadcom HSMS-2850 ngspice characterization/validation,
and division-free Q15 ARM Cortex-M0+ C99 firmware artifact accompanying:

> Aadi Narayanan K, *TinyML-Driven Adaptive Impedance Matching for 2.45-GHz RF Energy Harvesting: Observability Analysis, SPICE Verification, and Division-Free Cortex-M0+ Profiling.*

## Repository Structure
- `run_study_v3.py` -- End-to-end simulation, 5-fold grouped CV, ngspice verification, and ARM Cortex-M0+ compilation script.
- `spice/` -- Transient ngspice netlists for Broadcom HSMS-2850 characterization (`char_*.cir`) and 15-point detuned validation (`full_*.cir`).
- `firmware/` -- Auto-generated C99 implementations (`tinyml_aimn_q15.c`, `tinyml_aimn_float.c`, `lut_aimn_q15.c`).
- `results/` -- Cross-validation benchmarks (`model_metrics.csv`), energy budgets (`energy_budget.csv`), SPICE validation (`ngspice_full_validation.csv`), and `summary.json`.
- `data/dataset.csv` -- 5,000-sample detuned operating-point dataset across 250 component tolerance groups.
- `paper/` -- IEEE LaTeX source (`main.tex`), vector figures, and compiled 5-page PDF (`paper_ieee_final_5p.pdf`).

## Reproduction
```bash
sudo apt-get install ngspice gcc-arm-none-eabi texlive-latex-extra texlive-publishers latexmk
pip install numpy pandas scipy matplotlib scikit-learn
python3 run_study_v3.py
```
