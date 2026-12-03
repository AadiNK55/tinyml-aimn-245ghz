
import os
import re
import json
import math
import warnings
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
from scipy.optimize import curve_fit
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")

# ============================================================
# 1. Reproducibility & Output Directories
# ============================================================

SEED = 20250308
rng = np.random.default_rng(SEED)

ROOT = Path("adaptive_rf_project_v3")
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
RESULT_DIR = ROOT / "results"
PAPER_DIR = ROOT / "paper"
FW_DIR = ROOT / "firmware"
SPICE_DIR = ROOT / "spice"

for d in [ROOT, DATA_DIR, FIG_DIR, RESULT_DIR, PAPER_DIR, FW_DIR, SPICE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 150,
    "savefig.dpi": 400
})

# ============================================================
# 2. Declared Physical & System Parameters
# ============================================================

F0_HZ = 2.45e9
W0 = 2.0 * math.pi * F0_HZ
T0 = 1.0 / F0_HZ
Z0_OHM = 50.0
RL_OHM = 10e3   # Selected so Vdc <= 2.7 V at 0 dBm (below HSMS-2850 BV=3.8 V & 3.3 V ADC)

N_SAMPLES = 5000
N_GROUPS = 250
N_FOLDS = 5
N_CAP_STATES = 32

# Tunable varactor capacitance states (commercial GaAs/Si varactor over 0-3 V)
CAP_STATES_PF = np.linspace(0.82, 1.62, N_CAP_STATES)
CAP_STATES_F = CAP_STATES_PF * 1e-12

# Standard E12 RF chip inductors + varactor Q at 2.45 GHz
LS_NOM_H = 12.0e-9
LP_NOM_H = 4.7e-9
QLS_NOM = 45.0
QLP_NOM = 45.0
QV_NOM = 55.0

# 12-bit SAR ADC directly sampling sense node (0 to 3.3 V, 1 LSB = 0.806 mV)
ADC_BITS = 12
ADC_MAX_CODE = (1 << ADC_BITS) - 1
ADC_VFS = 3.3
ADC_LSB_V = ADC_VFS / ADC_MAX_CODE
ADC_THERMAL_NOISE_V = 0.8e-3
VDC_REL_NOISE_STD = 0.02
COUPLED_POWER_NOISE_DB = 0.20
DETECTOR_FLOOR_DBM = -55.0

# Component tolerances across 250 independent hardware realizations
L_TOL_STD = 0.02
Q_TOL_STD = 0.08
CRECT_TOL_STD = 0.05

HSMS2850_MODEL = (
    ".model HSMS2850 D(IS=3e-6 N=1.06 RS=25 CJO=0.18e-12 "
    "VJ=0.35 M=0.5 BV=3.8 IBV=3e-4 EG=0.69 XTI=2)"
)

# ============================================================
# 3. Real ngspice HSMS-2850 Rectifier Characterization & Fit
# ============================================================

print("[1/7] Running ngspice Broadcom HSMS-2850 characterization at 2.45 GHz...")

vpk_char = np.geomspace(0.042, 1.85, 18)
char_rows = []
t_end_char = 800e-9
t_start_char = t_end_char - 8.0 * T0

for idx_c, vpk in enumerate(vpk_char):
    cir_path = SPICE_DIR / f"char_{idx_c:02d}.cir"
    wave_path = SPICE_DIR / f"char_{idx_c:02d}.txt"
    netlist = f"""* Broadcom HSMS-2850 Greinacher Voltage Doubler Characterization
{HSMS2850_MODEL}
Vin in 0 SIN(0 {vpk:.6f} 2.45e9)
C1 in n1 10p
D1 0 n1 HSMS2850
D2 n1 out HSMS2850
C2 out 0 10p
RL out 0 {RL_OHM:.1f}
.options reltol=1e-4 abstol=1e-12 vntol=1e-7
.control
set wr_singlescale
tran 25p {t_end_char:.12e} {t_start_char:.12e} 25p
wrdata {wave_path} v(in) i(vin) v(out)
quit
.endc
.end
"""
    cir_path.write_text(netlist)
    subprocess.run(["ngspice", "-b", str(cir_path)], capture_output=True, text=True, check=True)
    arr = np.loadtxt(wave_path)
    t, vin, ivin, vout = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    iin = -ivin

    A = np.column_stack([np.ones_like(t), np.cos(W0 * t), np.sin(W0 * t)])
    cv, _, _, _ = np.linalg.lstsq(A, vin, rcond=None)
    ci, _, _, _ = np.linalg.lstsq(A, iin, rcond=None)
    Y1 = (ci[1] - 1j * ci[2]) / (cv[1] - 1j * cv[2])

    r_rect = 1.0 / max(Y1.real, 1e-12)
    c_rect_pf = (Y1.imag / W0) * 1e12
    dt_span = t[-1] - t[0]
    p_rf = TRAPZ(vin * iin, t) / dt_span
    v_dc = TRAPZ(vout, t) / dt_span
    p_dc = (v_dc ** 2) / RL_OHM
    eta = p_dc / max(p_rf, 1e-18)
    prf_dbm = 10.0 * math.log10(max(p_rf, 1e-18) / 1e-3)

    char_rows.append({
        "vpk_v": vpk,
        "prf_dbm": prf_dbm,
        "r_rect_ohm": r_rect,
        "c_rect_pf": c_rect_pf,
        "v_dc_v": v_dc,
        "eta_rect": eta
    })

char_df = pd.DataFrame(char_rows)
char_df.to_csv(RESULT_DIR / "ngspice_hsms2850_char.csv", index=False)

# Fit exact closed-form logistic curves for reproducibility in Section II-C
def logistic_dec(p, y_min, y_max, p0, s):
    return y_min + (y_max - y_min) / (1.0 + np.exp((p - p0) / s))

def logistic_inc(p, y_max, p0, s):
    return y_max / (1.0 + np.exp(-(p - p0) / s))

p_arr = char_df["prf_dbm"].to_numpy()
popt_r, _ = curve_fit(
    logistic_dec, p_arr, char_df["r_rect_ohm"].to_numpy(),
    p0=[1140.0, 1820.0, -13.0, 6.5], maxfev=10000
)
popt_c, _ = curve_fit(
    logistic_dec, p_arr, char_df["c_rect_pf"].to_numpy(),
    p0=[0.18, 0.35, -13.0, 6.5], maxfev=10000
)
popt_e, _ = curve_fit(
    logistic_inc, p_arr, char_df["eta_rect"].to_numpy(),
    p0=[0.78, -12.5, 5.8], maxfev=10000
)

R_MIN, R_MAX, P_R0, S_R = [float(x) for x in popt_r]
C_MIN_PF, C_MAX_PF, P_C0, S_C = [float(x) for x in popt_c]
ETA_MAX, P_E0, S_E = [float(x) for x in popt_e]

fit_r_r2 = float(r2_score(char_df["r_rect_ohm"], logistic_dec(p_arr, *popt_r)))
fit_c_r2 = float(r2_score(char_df["c_rect_pf"], logistic_dec(p_arr, *popt_c)))
fit_e_r2 = float(r2_score(char_df["eta_rect"], logistic_inc(p_arr, *popt_e)))

print(f"    HSMS-2850 Fit R^2 -> R_rect: {fit_r_r2:.5f}, C_rect: {fit_c_r2:.5f}, eta_rect: {fit_e_r2:.5f}")

# ============================================================
# 4. Self-Consistent Nonlinear Circuit Solver & Full SPICE Check
# ============================================================

def watts_to_dbm(pw):
    return 10.0 * np.log10(np.maximum(np.asarray(pw, dtype=float), 1e-18) / 1e-3)

def dbm_to_watts(pdbm):
    return 1e-3 * 10.0 ** (np.asarray(pdbm, dtype=float) / 10.0)

def r_rect_model(prf_dbm):
    p = np.clip(np.asarray(prf_dbm, dtype=float), -60.0, 20.0)
    return logistic_dec(p, R_MIN, R_MAX, P_R0, S_R)

def c_rect_model_f(prf_dbm):
    p = np.clip(np.asarray(prf_dbm, dtype=float), -60.0, 20.0)
    return logistic_dec(p, C_MIN_PF, C_MAX_PF, P_C0, S_C) * 1e-12

def eta_rect_model(prf_w):
    p = np.clip(watts_to_dbm(prf_w), -60.0, 20.0)
    return np.clip(logistic_inc(p, ETA_MAX, P_E0, S_E), 0.0, 0.95)

def solve_circuit(
    freq_hz, zs, pin_w, ls_h, lp_h, qls, qlp, qv, crect_scale, cap_f, n_iter=18
):
    omega = 2.0 * np.pi * np.asarray(freq_hz, dtype=float)
    rs = np.real(zs)
    v_th = np.sqrt(4.0 * np.maximum(rs, 1e-9) * pin_w)

    q_scale = np.sqrt(np.maximum(freq_hz / F0_HZ, 0.1))
    z_ls = (omega * ls_h / (qls * q_scale)) + 1j * omega * ls_h
    z_lp = (omega * lp_h / (qlp * q_scale)) + 1j * omega * lp_h
    z_var = (1.0 / (omega * cap_f * (qv * q_scale))) + 1.0 / (1j * omega * cap_f)

    shape = np.broadcast(omega, zs, pin_w, ls_h, lp_h, qls, qlp, qv, crect_scale, cap_f).shape
    r_rect = np.full(shape, 1500.0, dtype=float)
    c_rect = np.full(shape, 0.27e-12, dtype=float) * crect_scale

    max_res = 0.0
    for _ in range(n_iter):
        y_rect = (1.0 / r_rect) + 1j * omega * c_rect
        y_shunt = y_rect + (1.0 / z_lp) + (1.0 / z_var)
        z_shunt = 1.0 / y_shunt
        z_in = z_ls + z_shunt

        i_port = v_th / (zs + z_in)
        v_shunt = i_port * z_shunt
        p_rf = (np.abs(v_shunt) ** 2) / r_rect
        p_rf_dbm = watts_to_dbm(p_rf)

        r_new = r_rect_model(p_rf_dbm)
        c_new = c_rect_model_f(p_rf_dbm) * crect_scale
        max_res = float(np.max(np.abs(r_new - r_rect) / np.maximum(r_rect, 1e-9)))
        r_rect = 0.5 * r_rect + 0.5 * r_new
        c_rect = 0.5 * c_rect + 0.5 * c_new

    y_rect = (1.0 / r_rect) + 1j * omega * c_rect
    y_shunt = y_rect + (1.0 / z_lp) + (1.0 / z_var)
    z_shunt = 1.0 / y_shunt
    z_in = z_ls + z_shunt

    i_port = v_th / (zs + z_in)
    v_port = i_port * z_in
    v_shunt = i_port * z_shunt
    p_rf = (np.abs(v_shunt) ** 2) / r_rect

    eta_r = eta_rect_model(p_rf)
    p_dc = p_rf * eta_r
    pce = np.clip(p_dc / np.maximum(pin_w, 1e-18), 0.0, 1.0)
    v_dc = np.sqrt(np.maximum(p_dc, 0.0) * RL_OHM)

    a1 = (v_port + Z0_OHM * i_port) / (2.0 * math.sqrt(Z0_OHM))
    b1 = (v_port - Z0_OHM * i_port) / (2.0 * math.sqrt(Z0_OHM))
    p_fwd_cplr = np.abs(a1) ** 2
    p_ref_cplr = np.abs(b1) ** 2

    gamma_p = (z_in - np.conj(zs)) / (z_in + zs)
    rl_conj_db = -20.0 * np.log10(np.clip(np.abs(gamma_p), 1e-9, 0.999999))
    gamma_50 = (z_in - Z0_OHM) / (z_in + Z0_OHM)

    return {
        "z_in": z_in, "p_rf": p_rf, "p_dc": p_dc, "pce": pce, "v_dc": v_dc,
        "p_fwd_cplr": p_fwd_cplr, "p_ref_cplr": p_ref_cplr,
        "rl_conj_db": rl_conj_db, "gamma_50": gamma_50, "max_res": max_res
    }

def run_full_ngspice_point(rs, xs, pin_dbm, cap_pf, tag):
    """Independent full-network transient ngspice check (source + L-tank + HSMS-2850)."""
    pin_w = float(dbm_to_watts(pin_dbm))
    vpk_th = math.sqrt(8.0 * rs * pin_w)
    r_ls = W0 * LS_NOM_H / QLS_NOM
    r_lp = W0 * LP_NOM_H / QLP_NOM
    cap_f = cap_pf * 1e-12
    r_var = 1.0 / (W0 * cap_f * QV_NOM)

    if xs > 0.5:
        src_react = f"Lsrc n_rs port {xs / W0:.9e}"
    elif xs < -0.5:
        src_react = f"Csrc n_rs port {1.0 / (W0 * abs(xs)):.9e}"
    else:
        src_react = "Rshort n_rs port 1e-3"

    t_end = 900e-9
    t_start = t_end - 8.0 * T0
    cir_path = SPICE_DIR / f"full_{tag}.cir"
    wave_path = SPICE_DIR / f"full_{tag}.txt"

    netlist = f"""* Full Detuned RF Harvester Transient Verification
{HSMS2850_MODEL}
Vth n_src 0 SIN(0 {vpk_th:.6f} 2.45e9)
Rs n_src n_rs {rs:.4f}
{src_react}
Rls port n_ls {r_ls:.4f}
Ls n_ls n_shunt {LS_NOM_H:.6e}
Rlp n_shunt n_lp {r_lp:.4f}
Lp n_lp 0 {LP_NOM_H:.6e}
Rvar n_shunt n_var {r_var:.4f}
Cvar n_var 0 {cap_f:.6e}
C1 n_shunt n_d 10p
D1 0 n_d HSMS2850
D2 n_d out HSMS2850
C2 out 0 10p
RL out 0 {RL_OHM:.1f}
.options reltol=1e-4 abstol=1e-12 vntol=1e-7
.control
set wr_singlescale
tran 25p {t_end:.12e} {t_start:.12e} 25p
wrdata {wave_path} v(out)
quit
.endc
.end
"""
    cir_path.write_text(netlist)
    subprocess.run(["ngspice", "-b", str(cir_path)], capture_output=True, text=True, check=True)
    arr = np.loadtxt(wave_path)
    t, vout = arr[:, 0], arr[:, 1]
    v_dc = float(TRAPZ(vout, t) / (t[-1] - t[0]))
    p_dc = (v_dc ** 2) / RL_OHM
    pce_pct = 100.0 * p_dc / pin_w
    return v_dc, pce_pct

# Nominal static 50-Ohm match capacitance at -15 dBm
nom_res = solve_circuit(
    F0_HZ, np.array([[50.0 + 0.0j]]), np.array([[dbm_to_watts(-15.0)]]),
    np.array([[LS_NOM_H]]), np.array([[LP_NOM_H]]),
    np.array([[QLS_NOM]]), np.array([[QLP_NOM]]), np.array([[QV_NOM]]),
    np.array([[1.0]]), CAP_STATES_F[None, :]
)
STATIC_STATE_IDX = int(np.argmax(nom_res["p_dc"][0]))
STATIC_CAP_PF = float(CAP_STATES_PF[STATIC_STATE_IDX])

# ============================================================
# 5. Generate 5,000 Detuned Operating Points (250 Device Groups)
# ============================================================

print("[2/7] Solving 5,000 x 32 nonlinear detuned operating points...")

groups = np.arange(N_SAMPLES) % N_GROUPS
rng.shuffle(groups)

g_ls = np.clip(rng.normal(1.0, L_TOL_STD, N_GROUPS), 0.94, 1.06)
g_lp = np.clip(rng.normal(1.0, L_TOL_STD, N_GROUPS), 0.94, 1.06)
g_qls = np.clip(rng.normal(1.0, Q_TOL_STD, N_GROUPS), 0.76, 1.24)
g_qlp = np.clip(rng.normal(1.0, Q_TOL_STD, N_GROUPS), 0.76, 1.24)
g_qv = np.clip(rng.normal(1.0, Q_TOL_STD, N_GROUPS), 0.76, 1.24)
g_cr = np.clip(rng.normal(1.0, CRECT_TOL_STD, N_GROUPS), 0.85, 1.15)

source_r = rng.uniform(10.0, 100.0, N_SAMPLES)
source_x = rng.uniform(-50.0, 50.0, N_SAMPLES)
source_z = source_r + 1j * source_x
pin_dbm = rng.uniform(-30.0, 0.0, N_SAMPLES)
pin_w = dbm_to_watts(pin_dbm)

ls_h = LS_NOM_H * g_ls[groups]
lp_h = LP_NOM_H * g_lp[groups]
qls = QLS_NOM * g_qls[groups]
qlp = QLP_NOM * g_qlp[groups]
qv = QV_NOM * g_qv[groups]
crect_sc = g_cr[groups]

prev_state = rng.integers(0, N_CAP_STATES, N_SAMPLES)
prev_cap_pf = CAP_STATES_PF[prev_state]

sim = solve_circuit(
    F0_HZ, source_z[:, None], pin_w[:, None],
    ls_h[:, None], lp_h[:, None], qls[:, None], qlp[:, None], qv[:, None],
    crect_sc[:, None], CAP_STATES_F[None, :], n_iter=18
)

p_dc = sim["p_dc"]
system_pce = sim["pce"]
v_dc = sim["v_dc"]
rl_conj_db = sim["rl_conj_db"]
p_fwd_cplr = sim["p_fwd_cplr"]
p_ref_cplr = sim["p_ref_cplr"]
row_idx = np.arange(N_SAMPLES)

optimal_state = np.argmax(p_dc, axis=1)
optimal_cap_pf = CAP_STATES_PF[optimal_state]
pdc_opt = p_dc[row_idx, optimal_state]
pce_opt = system_pce[row_idx, optimal_state]
rl_opt = rl_conj_db[row_idx, optimal_state]

pdc_static = p_dc[:, STATIC_STATE_IDX]
pce_static = system_pce[:, STATIC_STATE_IDX]
rl_static = rl_conj_db[:, STATIC_STATE_IDX]

# 12-bit SAR ADC quantization returning integer ADC codes 0..4095
def sample_adc_codes(v_ideal, local_rng, noise_scale=1.0):
    v = np.asarray(v_ideal, dtype=float)
    rel = local_rng.normal(0.0, VDC_REL_NOISE_STD * noise_scale, size=v.shape)
    thm = local_rng.normal(0.0, ADC_THERMAL_NOISE_V * noise_scale, size=v.shape)
    v_noisy = np.clip(v * (1.0 + rel) + thm, 0.0, ADC_VFS)
    return np.rint(v_noisy / ADC_VFS * ADC_MAX_CODE).astype(np.int32)

def features_from_adc_codes(a1, a2, a3):
    """
    Exact ratio features corresponding to cross-multiplied Q15 integer tests:
      g1 = (a2 - a1) / (a1 + a2 + 1)
      g2 = (a3 - a2) / (a2 + a3 + 1)
      g3 = (a3 - a1) / (a1 + a3 + 1)
      g4 = max(a1, a2, a3)   [12-bit ADC code]
    Note: eps = 1 LSB (= 0.806 mV) prevents divide-by-zero and keeps denominator >= 1.
    """
    f1 = a1.astype(float)
    f2 = a2.astype(float)
    f3 = a3.astype(float)
    g1 = (f2 - f1) / (f1 + f2 + 1.0)
    g2 = (f3 - f2) / (f2 + f3 + 1.0)
    g3 = (f3 - f1) / (f1 + f3 + 1.0)
    g4 = np.maximum(np.maximum(f1, f2), f3)
    return np.column_stack([g1, g2, g3, g4])

def nearest_state_indices(pred_pf):
    return np.abs(np.asarray(pred_pf)[:, None] - CAP_STATES_PF[None, :]).argmin(axis=1)

# ============================================================
# 6. Systematic Probe-State Selection (on Fold-0 Training Split ONLY)
# ============================================================

gkf = GroupKFold(n_splits=N_FOLDS)
fold_splits = list(gkf.split(np.zeros((N_SAMPLES, 1)), optimal_cap_pf, groups=groups))
for tr_i, te_i in fold_splits:
    assert set(groups[tr_i]).isdisjoint(set(groups[te_i]))

tr0_idx, te0_idx = fold_splits[0]
inner_split = int(0.8 * len(tr0_idx))
cal_tr, cal_val = tr0_idx[:inner_split], tr0_idx[inner_split:]

print("[3/7] Selecting conditioning-optimal 3-probe triple on training split...")
candidate_triples = [
    (i1, i2, i3)
    for i1 in [1, 2, 3]
    for i2 in [6, 8, 10]
    for i3 in [15, 18, 22]
]

best_triple = None
best_val_regret = 1e9
cal_rng = np.random.default_rng(SEED + 99)

for triple in candidate_triples:
    ac_tr = sample_adc_codes(v_dc[cal_tr][:, triple], cal_rng, 1.0)
    ac_va = sample_adc_codes(v_dc[cal_val][:, triple], cal_rng, 1.0)
    X_ctr = features_from_adc_codes(ac_tr[:, 0], ac_tr[:, 1], ac_tr[:, 2])
    X_cva = features_from_adc_codes(ac_va[:, 0], ac_va[:, 1], ac_va[:, 2])
    dt_tmp = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=SEED)
    dt_tmp.fit(X_ctr, optimal_cap_pf[cal_tr])
    st_va = nearest_state_indices(np.clip(dt_tmp.predict(X_cva), CAP_STATES_PF[0], CAP_STATES_PF[-1]))
    reg_va = np.percentile(
        np.maximum(pdc_opt[cal_val] - p_dc[cal_val, st_va], 0.0) / np.maximum(pdc_opt[cal_val], 1e-18),
        95
    )
    if reg_va < best_val_regret:
        best_val_regret = reg_va
        best_triple = triple

PROBE_INDICES = np.array(best_triple, dtype=int)
PROBE_CAPS_PF = CAP_STATES_PF[PROBE_INDICES]
print(f"    Selected probe states: idx={PROBE_INDICES.tolist()}, caps={np.round(PROBE_CAPS_PF, 2).tolist()} pF")

# Full noisy ADC probe matrix and single-state coupler matrix
adc_probes = sample_adc_codes(v_dc[:, PROBE_INDICES], rng, 1.0)
X_probe = features_from_adc_codes(adc_probes[:, 0], adc_probes[:, 1], adc_probes[:, 2])

pfwd_meas_dbm = np.maximum(
    watts_to_dbm(p_fwd_cplr[row_idx, prev_state]) + rng.normal(0.0, COUPLED_POWER_NOISE_DB, N_SAMPLES),
    DETECTOR_FLOOR_DBM
)
pref_meas_dbm = np.maximum(
    watts_to_dbm(p_ref_cplr[row_idx, prev_state]) + rng.normal(0.0, COUPLED_POWER_NOISE_DB, N_SAMPLES),
    DETECTOR_FLOOR_DBM
)
adc_prev = sample_adc_codes(v_dc[row_idx, prev_state], rng, 1.0)
X_coupler = np.column_stack([pfwd_meas_dbm, pref_meas_dbm, adc_prev.astype(float), prev_cap_pf])
y = optimal_cap_pf

# Save dataset
pd.DataFrame({
    "sample_id": row_idx,
    "component_group": groups,
    "source_r_ohm": source_r,
    "source_x_ohm": source_x,
    "pin_dbm": pin_dbm,
    "adc_p1": adc_probes[:, 0],
    "adc_p2": adc_probes[:, 1],
    "adc_p3": adc_probes[:, 2],
    "g1": X_probe[:, 0],
    "g2": X_probe[:, 1],
    "g3": X_probe[:, 2],
    "g4_code": X_probe[:, 3],
    "optimal_cap_pf": optimal_cap_pf,
    "static_pce": pce_static,
    "optimal_pce": pce_opt
}).to_csv(DATA_DIR / "dataset.csv", index=False)

# ============================================================
# 7. Quantized 4D LUT & Fair Documented P&O Baselines
# ============================================================

class QuantizedLUT:
    def __init__(self, bins_per_feature=6):
        self.bins_per_feature = bins_per_feature
        self.edges = []
        self.table_states = None
        self.dimensions = None

    def _indices(self, Xv):
        return np.column_stack([
            np.digitize(Xv[:, c], edges, right=False) for c, edges in enumerate(self.edges)
        ])

    def fit(self, Xv, targets_pf):
        self.edges = []
        qs = np.linspace(0.0, 1.0, self.bins_per_feature + 1)[1:-1]
        for c in range(Xv.shape[1]):
            self.edges.append(np.unique(np.quantile(Xv[:, c], qs)))
        dims = tuple(len(e) + 1 for e in self.edges)
        n_cells = int(np.prod(dims))
        sums = np.zeros(n_cells, dtype=float)
        cnts = np.zeros(n_cells, dtype=int)
        flat = np.ravel_multi_index(self._indices(Xv).T, dims)
        np.add.at(sums, flat, targets_pf)
        np.add.at(cnts, flat, 1)
        table_pf = np.full(n_cells, float(np.mean(targets_pf)), dtype=float)
        pop = cnts > 0
        table_pf[pop] = sums[pop] / cnts[pop]
        self.table_states = nearest_state_indices(table_pf).astype(np.uint8)
        self.dimensions = dims
        return self

    def predict(self, Xv):
        flat = np.ravel_multi_index(self._indices(Xv).T, self.dimensions)
        return CAP_STATES_PF[self.table_states[flat]]


def run_fair_po(sample_indices, local_rng, k_avg=1, hysteresis_lsb=2, noise_scale=1.0):
    """
    Documented Directional P&O starting from C_static:
      - Start at s = STATIC_STATE_IDX; measure mean of k_avg 12-bit ADC samples.
      - Step size = +/- 1 DAC state, hysteresis h = hysteresis_lsb (default 2 LSB).
      - Probe s + 1: if V(s+1) > V_curr + h, climb +1 while improving > h, then step back 1.
      - Else probe s - 1 from C_static: if V(s-1) > V_curr + h, climb -1 while improving > h,
        then step back 1.
      - Else stop at C_static.
    """
    final_st = np.empty(len(sample_indices), dtype=int)
    adc_reads = np.empty(len(sample_indices), dtype=int)
    dac_steps = np.empty(len(sample_indices), dtype=int)

    def read_state(sample, st):
        codes = sample_adc_codes(np.full(k_avg, v_dc[sample, st]), local_rng, noise_scale=noise_scale)
        return float(np.mean(codes))

    for i, sample in enumerate(sample_indices):
        s0 = STATIC_STATE_IDX
        v0 = read_state(sample, s0)
        reads = k_avg
        steps = 0

        # Try +1 direction first
        moved_pos = False
        if s0 + 1 < N_CAP_STATES:
            v_up = read_state(sample, s0 + 1)
            reads += k_avg
            steps += 1
            if v_up > v0 + hysteresis_lsb:
                moved_pos = True
                s = s0 + 1
                v_curr = v_up
                while s + 1 < N_CAP_STATES:
                    v_next = read_state(sample, s + 1)
                    reads += k_avg
                    steps += 1
                    if v_next > v_curr + hysteresis_lsb:
                        s += 1
                        v_curr = v_next
                    else:
                        steps += 1  # Step back to peak s
                        break
                final_st[i] = s
                adc_reads[i] = reads
                dac_steps[i] = steps

        if not moved_pos:
            # Try -1 direction from s0
            if s0 - 1 >= 0:
                v_dn = read_state(sample, s0 - 1)
                reads += k_avg
                steps += 1
                if v_dn > v0 + hysteresis_lsb:
                    s = s0 - 1
                    v_curr = v_dn
                    while s - 1 >= 0:
                        v_next = read_state(sample, s - 1)
                        reads += k_avg
                        steps += 1
                        if v_next > v_curr + hysteresis_lsb:
                            s -= 1
                            v_curr = v_next
                        else:
                            steps += 1  # Step back to peak s
                            break
                    final_st[i] = s
                else:
                    steps += 1  # Return to s0
                    final_st[i] = s0
            else:
                final_st[i] = s0
            adc_reads[i] = reads
            dac_steps[i] = steps

    return final_st, adc_reads, dac_steps

# ============================================================
# 8. Five-Fold Grouped Cross-Validation Across All Methods
# ============================================================

print("[4/7] Running 5-fold grouped cross-validation across all 7 methods...")

def make_models(seed):
    return {
        "Decision Tree (3-Probe)": (
            X_probe, DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=seed)
        ),
        "DT (Single-State Coupler)": (
            X_coupler, DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=seed)
        ),
        "Random Forest (3-Probe)": (
            X_probe, RandomForestRegressor(n_estimators=60, max_depth=8, min_samples_leaf=5, n_jobs=-1, random_state=seed)
        ),
        "RBF-SVR (3-Probe)": (
            X_probe, Pipeline([("sc", StandardScaler()), ("svr", SVR(kernel="rbf", C=25.0, epsilon=0.02, gamma="scale"))])
        ),
        "Quantized 4D LUT (3-Probe)": (
            X_probe, QuantizedLUT(bins_per_feature=6)
        )
    }

oof_states = {}
oof_caps = {}
fold0_models = {}
bench_rows = []

for name in make_models(SEED).keys():
    f_r2, f_mae, f_rmse, f_med, f_p95, f_pce = [], [], [], [], [], []
    oof_st = np.zeros(N_SAMPLES, dtype=int)
    oof_cp = np.zeros(N_SAMPLES, dtype=float)
    f_est_mem, f_est_cyc = [], []

    for fid, (tr_i, te_i) in enumerate(fold_splits):
        Xm, mdl = make_models(SEED + fid)[name]
        mdl.fit(Xm[tr_i], y[tr_i])
        if fid == 0:
            fold0_models[name] = mdl

        pc = np.clip(mdl.predict(Xm[te_i]), CAP_STATES_PF[0], CAP_STATES_PF[-1])
        ps = nearest_state_indices(pc)
        pq = CAP_STATES_PF[ps]
        oof_st[te_i] = ps
        oof_cp[te_i] = pq

        sel_pdc = p_dc[te_i, ps]
        sel_pce = system_pce[te_i, ps]
        reg = np.maximum(pdc_opt[te_i] - sel_pdc, 0.0) / np.maximum(pdc_opt[te_i], 1e-18)

        f_r2.append(r2_score(y[te_i], pq))
        f_mae.append(mean_absolute_error(y[te_i], pq))
        f_rmse.append(math.sqrt(mean_squared_error(y[te_i], pq)))
        f_med.append(100.0 * np.median(reg))
        f_p95.append(100.0 * np.percentile(reg, 95))
        f_pce.append(100.0 * np.mean(sel_pce))

        if "Random Forest" in name:
            nodes = sum(int(e.tree_.node_count) for e in mdl.estimators_)
            f_est_mem.append(nodes * 16)
            f_est_cyc.append(int(np.mean([e.get_depth() for e in mdl.estimators_]) * 14 * len(mdl.estimators_)))
        elif "SVR" in name:
            nsv = int(len(mdl.named_steps["svr"].support_))
            f_est_mem.append(nsv * (Xm.shape[1] + 2) * 4)
            f_est_cyc.append(nsv * (Xm.shape[1] * 12 + 40))
        elif "Coupler" in name:
            f_est_mem.append(int(mdl.tree_.node_count) * 16)
            f_est_cyc.append(int(mdl.get_depth() * 14 + 30))
        else:
            f_est_mem.append(0)  # Replaced with exact compiled arm-none-eabi-gcc measurements below
            f_est_cyc.append(0)

    oof_states[name] = oof_st
    oof_caps[name] = oof_cp
    bench_rows.append({
        "model": name,
        "r2_mean": float(np.mean(f_r2)), "r2_std": float(np.std(f_r2)),
        "mae_pf_mean": float(np.mean(f_mae)), "mae_pf_std": float(np.std(f_mae)),
        "rmse_pf_mean": float(np.mean(f_rmse)), "rmse_pf_std": float(np.std(f_rmse)),
        "med_regret_pct": float(np.mean(f_med)),
        "p95_regret_pct": float(np.mean(f_p95)),
        "mean_pce_pct": float(np.mean(f_pce)),
        "flash_bytes": int(round(np.mean(f_est_mem))),
        "cycles": int(round(np.mean(f_est_cyc))),
        "is_compiled": False
    })

# Fair P&O baselines: 1-sample and 4-sample averaged, starting at C_static, 2 LSB hysteresis
po_stats = {}
for po_label, k_avg in [("Directional P&O (1-Sample)", 1), ("Directional P&O (4-Sample Avg)", 4)]:
    f_r2, f_mae, f_rmse, f_med, f_p95, f_pce = [], [], [], [], [], []
    st_all = np.zeros(N_SAMPLES, dtype=int)
    rd_all = np.zeros(N_SAMPLES, dtype=int)
    sp_all = np.zeros(N_SAMPLES, dtype=int)

    for _, te_i in fold_splits:
        sf, rf, stf = run_fair_po(te_i, rng, k_avg=k_avg, hysteresis_lsb=2, noise_scale=1.0)
        st_all[te_i], rd_all[te_i], sp_all[te_i] = sf, rf, stf
        cf = CAP_STATES_PF[sf]
        reg = np.maximum(pdc_opt[te_i] - p_dc[te_i, sf], 0.0) / np.maximum(pdc_opt[te_i], 1e-18)
        f_r2.append(r2_score(y[te_i], cf))
        f_mae.append(mean_absolute_error(y[te_i], cf))
        f_rmse.append(math.sqrt(mean_squared_error(y[te_i], cf)))
        f_med.append(100.0 * np.median(reg))
        f_p95.append(100.0 * np.percentile(reg, 95))
        f_pce.append(100.0 * np.mean(system_pce[te_i, sf]))

    oof_states[po_label] = st_all
    oof_caps[po_label] = CAP_STATES_PF[st_all]
    po_stats[po_label] = {
        "mean_adc_reads": float(np.mean(rd_all)),
        "mean_dac_steps": float(np.mean(sp_all))
    }
    bench_rows.append({
        "model": po_label,
        "r2_mean": float(np.mean(f_r2)), "r2_std": float(np.std(f_r2)),
        "mae_pf_mean": float(np.mean(f_mae)), "mae_pf_std": float(np.std(f_mae)),
        "rmse_pf_mean": float(np.mean(f_rmse)), "rmse_pf_std": float(np.std(f_rmse)),
        "med_regret_pct": float(np.mean(f_med)),
        "p95_regret_pct": float(np.mean(f_p95)),
        "mean_pce_pct": float(np.mean(f_pce)),
        "flash_bytes": 180,
        "cycles": int(round(np.mean(rd_all) * 16 + np.mean(sp_all) * 12)),
        "is_compiled": False
    })

# ============================================================
# 9. REAL ARM Cortex-M0+ Compilation, Disassembly Cycle Tracing,
#    & Host Bit-Exactness Verification (Zero Divisions in Q15!)
# ============================================================

print("[5/7] Compiling C99 Q15 DT, Soft-Float DT, and Q15 4D LUT for ARM Cortex-M0+...")

dt_f0 = fold0_models["Decision Tree (3-Probe)"]
lut_f0 = fold0_models["Quantized 4D LUT (3-Probe)"]

def generate_q15_dt_c(tree_model, path_c):
    tr = tree_model.tree_
    lines = [
        "/* Auto-generated Division-Free Q15 Fixed-Point TinyML AIMN (ARM Cortex-M0+) */",
        "#include <stdint.h>",
        "",
        "uint8_t tinyml_predict_state_q15(uint16_t a1, uint16_t a2, uint16_t a3) {",
        "    int32_t d1 = ((int32_t)a2 - (int32_t)a1) << 15;",
        "    int32_t s1 = (int32_t)a1 + (int32_t)a2 + 1;",
        "    int32_t d2 = ((int32_t)a3 - (int32_t)a2) << 15;",
        "    int32_t s2 = (int32_t)a2 + (int32_t)a3 + 1;",
        "    int32_t d3 = ((int32_t)a3 - (int32_t)a1) << 15;",
        "    int32_t s3 = (int32_t)a1 + (int32_t)a3 + 1;",
        "    uint16_t amax = (a1 > a2) ? a1 : a2;",
        "    if (a3 > amax) amax = a3;",
    ]
    def rec(node, depth):
        ind = "    " * (depth + 1)
        f = int(tr.feature[node])
        if f >= 0:
            thr = float(tr.threshold[node])
            if f == 0:
                tq = int(math.floor(thr * 32768.0))
                lines.append(f"{ind}if (d1 <= ({tq}) * s1) {{")
            elif f == 1:
                tq = int(math.floor(thr * 32768.0))
                lines.append(f"{ind}if (d2 <= ({tq}) * s2) {{")
            elif f == 2:
                tq = int(math.floor(thr * 32768.0))
                lines.append(f"{ind}if (d3 <= ({tq}) * s3) {{")
            else:
                ta = int(math.floor(thr))
                lines.append(f"{ind}if ((int32_t)amax <= {ta}) {{")
            rec(int(tr.children_left[node]), depth + 1)
            lines.append(f"{ind}}} else {{")
            rec(int(tr.children_right[node]), depth + 1)
            lines.append(f"{ind}}}")
        else:
            val_pf = float(tr.value[node].ravel()[0])
            st = int(nearest_state_indices([val_pf])[0])
            lines.append(f"{ind}return {st}U;")
    rec(0, 0)
    lines.append("}")
    path_c.write_text("\n".join(lines) + "\n")

def generate_float_dt_c(tree_model, path_c):
    tr = tree_model.tree_
    lines = [
        "/* Naive IEEE-754 Float TinyML AIMN (uses software division on Cortex-M0+) */",
        "#include <stdint.h>",
        "",
        "uint8_t tinyml_predict_state_float(uint16_t a1, uint16_t a2, uint16_t a3) {",
        "    float f1 = (float)a1, f2 = (float)a2, f3 = (float)a3;",
        "    float g[4];",
        "    g[0] = (f2 - f1) / (f1 + f2 + 1.0f);",
        "    g[1] = (f3 - f2) / (f2 + f3 + 1.0f);",
        "    g[2] = (f3 - f1) / (f1 + f3 + 1.0f);",
        "    float gm = (f1 > f2) ? f1 : f2;",
        "    g[3] = (f3 > gm) ? f3 : gm;",
    ]
    def rec(node, depth):
        ind = "    " * (depth + 1)
        f = int(tr.feature[node])
        if f >= 0:
            thr = float(tr.threshold[node])
            lines.append(f"{ind}if (g[{f}] <= {thr:.7f}f) {{")
            rec(int(tr.children_left[node]), depth + 1)
            lines.append(f"{ind}}} else {{")
            rec(int(tr.children_right[node]), depth + 1)
            lines.append(f"{ind}}}")
        else:
            val_pf = float(tr.value[node].ravel()[0])
            st = int(nearest_state_indices([val_pf])[0])
            lines.append(f"{ind}return {st}U;")
    rec(0, 0)
    lines.append("}")
    path_c.write_text("\n".join(lines) + "\n")

def generate_q15_lut_c(lut_model, path_c):
    d0, d1, d2, d3 = lut_model.dimensions
    tbl_vals = ", ".join(str(int(v)) for v in lut_model.table_states)
    lines = [
        "/* Division-Free Q15 4D Quantized LUT (ARM Cortex-M0+) */",
        "#include <stdint.h>",
        "",
        f"static const uint8_t lut_states[{lut_model.table_states.size}] = {{{tbl_vals}}};",
        "",
        "uint8_t lut_predict_state_q15(uint16_t a1, uint16_t a2, uint16_t a3) {",
        "    int32_t d1 = ((int32_t)a2 - (int32_t)a1) << 15;",
        "    int32_t s1 = (int32_t)a1 + (int32_t)a2 + 1;",
        "    int32_t d2 = ((int32_t)a3 - (int32_t)a2) << 15;",
        "    int32_t s2 = (int32_t)a2 + (int32_t)a3 + 1;",
        "    int32_t d3 = ((int32_t)a3 - (int32_t)a1) << 15;",
        "    int32_t s3 = (int32_t)a1 + (int32_t)a3 + 1;",
        "    uint16_t amax = (a1 > a2) ? a1 : a2;",
        "    if (a3 > amax) amax = a3;",
        "    uint32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;",
    ]
    for e in lut_model.edges[0]:
        lines.append(f"    if (d1 >= ({int(math.ceil(e * 32768.0))}) * s1) i0++;")
    for e in lut_model.edges[1]:
        lines.append(f"    if (d2 >= ({int(math.ceil(e * 32768.0))}) * s2) i1++;")
    for e in lut_model.edges[2]:
        lines.append(f"    if (d3 >= ({int(math.ceil(e * 32768.0))}) * s3) i2++;")
    for e in lut_model.edges[3]:
        lines.append(f"    if ((int32_t)amax >= {int(math.ceil(e))}) i3++;")
    lines.append(f"    uint32_t idx = ((i0 * {d1}U + i1) * {d2}U + i2) * {d3}U + i3;")
    lines.append("    return lut_states[idx];")
    lines.append("}")
    path_c.write_text("\n".join(lines) + "\n")

c_dt_q15 = FW_DIR / "tinyml_aimn_q15.c"
c_dt_flt = FW_DIR / "tinyml_aimn_float.c"
c_lut_q15 = FW_DIR / "lut_aimn_q15.c"

generate_q15_dt_c(dt_f0, c_dt_q15)
generate_float_dt_c(dt_f0, c_dt_flt)
generate_q15_lut_c(lut_f0, c_lut_q15)

def compile_and_profile_m0plus(src_c, func_name):
    obj_o = src_c.with_suffix(".o")
    wrap_c = src_c.with_name(src_c.stem + "_wrap.c")
    elf = src_c.with_suffix(".elf")

    wrap_c.write_text(
        "#include <stdint.h>\n"
        f"uint8_t {func_name}(uint16_t a1, uint16_t a2, uint16_t a3);\n"
        "volatile uint16_t g_a1=100, g_a2=250, g_a3=180;\n"
        "volatile uint8_t g_out;\n"
        "void _start(void) { g_out = " + func_name + "(g_a1, g_a2, g_a3); while(1){} }\n"
    )

    subprocess.run([
        "arm-none-eabi-gcc", "-mcpu=cortex-m0plus", "-mthumb", "-Os",
        "-ffunction-sections", "-fdata-sections", "-c", str(src_c), "-o", str(obj_o)
    ], check=True)

    subprocess.run([
        "arm-none-eabi-gcc", "-mcpu=cortex-m0plus", "-mthumb", "-Os",
        "-ffunction-sections", "-fdata-sections", "-nostdlib",
        "-Wl,--gc-sections,-e,_start", str(src_c), str(wrap_c), "-lgcc", "-o", str(elf)
    ], check=True)

    sz_o = subprocess.run(["arm-none-eabi-size", str(obj_o)], capture_output=True, text=True, check=True).stdout.splitlines()[1].split()
    sz_e = subprocess.run(["arm-none-eabi-size", str(elf)], capture_output=True, text=True, check=True).stdout.splitlines()[1].split()

    obj_flash = int(sz_o[0]) + int(sz_o[1])
    obj_ram = int(sz_o[1]) + int(sz_o[2])
    linked_flash = int(sz_e[0]) + int(sz_e[1])

    dis = subprocess.run(["arm-none-eabi-objdump", "-d", str(obj_o)], capture_output=True, text=True, check=True).stdout

    # Exact ARMv6-M Cortex-M0+ Technical Reference Manual (Table 3-1) DAG cycle counter
    insns = []
    in_fn = False
    for line in dis.splitlines():
        if f"<{func_name}>:" in line:
            in_fn = True
            continue
        if in_fn:
            if not line.strip() or re.match(r"^[0-9a-f]+ <.*>:$", line.strip()):
                break
            m = re.match(r"^\s*([0-9a-f]+):\s+([0-9a-f ]+?)\s+([a-z][a-z0-9.]*)\s*(.*)$", line)
            if m:
                addr = int(m.group(1), 16)
                mnem = m.group(3).lower()
                ops = m.group(4).strip()
                if mnem in (".word", ".short", ".byte"):
                    continue
                insns.append((addr, mnem, ops))

    addr_to_i = {a: i for i, (a, _, _) in enumerate(insns)}
    has_bl = any(mnem.startswith("bl") for _, mnem, _ in insns)

    def instr_cycles(mnem, ops, taken=False):
        if mnem.startswith("push") or mnem.startswith("pop"):
            nreg = ops.count(",") + 1
            return 1 + nreg + (2 if (mnem.startswith("pop") and "pc" in ops) else 0)
        if mnem.startswith("ldr") or mnem.startswith("str"):
            return 2
        if mnem == "bx":
            return 2
        if mnem.startswith("bl"):
            return 3
        if mnem in ("b", "b.n", "b.w"):
            return 2
        if re.match(r"^b(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)(\.n|\.w)?$", mnem):
            return 2 if taken else 1
        return 1  # ALU, cmp, mov, shifts, single-cycle muls

    memo_min, memo_max = {}, {}
    def dfs(idx, visiting):
        if idx >= len(insns):
            return (0, 0)
        if idx in memo_max:
            return (memo_min[idx], memo_max[idx])
        if idx in visiting:
            return (0, 0)
        visiting.add(idx)
        addr, mnem, ops = insns[idx]
        if mnem == "bx" or (mnem.startswith("pop") and "pc" in ops):
            c = instr_cycles(mnem, ops)
            res = (c, c)
        elif mnem in ("b", "b.n", "b.w"):
            m_t = re.search(r"^([0-9a-f]+)", ops)
            t_i = addr_to_i.get(int(m_t.group(1), 16), len(insns)) if m_t else len(insns)
            lo, hi = dfs(t_i, visiting)
            c = instr_cycles(mnem, ops, taken=True)
            res = (c + lo, c + hi)
        elif re.match(r"^b(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)(\.n|\.w)?$", mnem):
            m_t = re.search(r"^([0-9a-f]+)", ops)
            t_i = addr_to_i.get(int(m_t.group(1), 16), len(insns)) if m_t else len(insns)
            lo_nt, hi_nt = dfs(idx + 1, visiting)
            lo_t, hi_t = dfs(t_i, visiting)
            c_nt = instr_cycles(mnem, ops, taken=False)
            c_t = instr_cycles(mnem, ops, taken=True)
            res = (min(c_nt + lo_nt, c_t + lo_t), max(c_nt + hi_nt, c_t + hi_t))
        else:
            lo, hi = dfs(idx + 1, visiting)
            c = instr_cycles(mnem, ops)
            res = (c + lo, c + hi)
        visiting.remove(idx)
        memo_min[idx], memo_max[idx] = res
        return res

    min_cyc, max_cyc = dfs(0, set())
    n_bl_div = sum(1 for _, mn, op in insns if mn.startswith("bl") and "fdiv" in op)
    n_bl_total = sum(1 for _, mn, _ in insns if mn.startswith("bl"))
    return {
        "obj_flash_bytes": obj_flash,
        "obj_static_ram_bytes": obj_ram,
        "linked_flash_bytes": linked_flash,
        "min_cycles": int(min_cyc),
        "max_cycles": int(max_cyc),
        "n_insns": len(insns),
        "has_softfloat_calls": has_bl,
        "n_fdiv_calls": n_bl_div,
        "n_bl_calls": n_bl_total
    }

prof_dt_q15 = compile_and_profile_m0plus(c_dt_q15, "tinyml_predict_state_q15")
prof_dt_flt = compile_and_profile_m0plus(c_dt_flt, "tinyml_predict_state_float")
prof_lut_q15 = compile_and_profile_m0plus(c_lut_q15, "lut_predict_state_q15")

# Soft-float lower bound: local code + conservative libgcc call costs (110 cyc/fdiv, 45 cyc/other FP)
flt_est_max_cyc = (
    prof_dt_flt["max_cycles"]
    + prof_dt_flt["n_fdiv_calls"] * 110
    + max(prof_dt_flt["n_bl_calls"] - prof_dt_flt["n_fdiv_calls"], 0) * 45
)

# Verify bit-exactness of compiled Q15 C99 firmware on all 1,000 Fold-0 test vectors using host gcc
test_c = FW_DIR / "verify_q15_host.c"
test_bin = FW_DIR / "verify_q15_host"
test_c.write_text("""
#include <stdio.h>
#include <stdint.h>
uint8_t tinyml_predict_state_q15(uint16_t a1, uint16_t a2, uint16_t a3);
int main(void) {
    unsigned int a1, a2, a3;
    while (scanf("%u %u %u", &a1, &a2, &a3) == 3) {
        printf("%u\\n", (unsigned int)tinyml_predict_state_q15((uint16_t)a1, (uint16_t)a2, (uint16_t)a3));
    }
    return 0;
}
""")
subprocess.run(["gcc", "-O2", str(c_dt_q15), str(test_c), "-o", str(test_bin)], check=True)
inp_str = "\n".join(f"{r[0]} {r[1]} {r[2]}" for r in adc_probes[te0_idx]) + "\n"
c_out = subprocess.run([str(test_bin)], input=inp_str, capture_output=True, text=True, check=True)
c_q15_states = np.array([int(x) for x in c_out.stdout.split()], dtype=int)
py_f0_states = nearest_state_indices(np.clip(dt_f0.predict(X_probe[te0_idx]), CAP_STATES_PF[0], CAP_STATES_PF[-1]))
q15_match_pct = 100.0 * float(np.mean(c_q15_states == py_f0_states))

print(f"    Cortex-M0+ Q15 DT : {prof_dt_q15['linked_flash_bytes']} B linked Flash ({prof_dt_q15['obj_flash_bytes']} B obj), "
      f"{prof_dt_q15['min_cycles']}-{prof_dt_q15['max_cycles']} cycles, bit-exact match={q15_match_pct:.2f}%")
print(f"    Cortex-M0+ Flt DT : {prof_dt_flt['linked_flash_bytes']} B linked Flash ({prof_dt_flt['obj_flash_bytes']} B obj), "
      f"~{flt_est_max_cyc} cycles ({prof_dt_flt['n_fdiv_calls']} fdiv calls)")
print(f"    Cortex-M0+ Q15 LUT: {prof_lut_q15['linked_flash_bytes']} B linked Flash ({prof_lut_q15['obj_flash_bytes']} B obj), "
      f"{prof_lut_q15['min_cycles']}-{prof_lut_q15['max_cycles']} cycles")

# Update Table I rows with exact compiled Cortex-M0+ numbers
for row in bench_rows:
    if row["model"] == "Decision Tree (3-Probe)":
        row["flash_bytes"] = prof_dt_q15["obj_flash_bytes"]
        row["cycles"] = prof_dt_q15["max_cycles"]
        row["is_compiled"] = True
    elif row["model"] == "Quantized 4D LUT (3-Probe)":
        row["flash_bytes"] = prof_lut_q15["obj_flash_bytes"]
        row["cycles"] = prof_lut_q15["max_cycles"]
        row["is_compiled"] = True

metrics_df = pd.DataFrame(bench_rows)
metrics_df.to_csv(RESULT_DIR / "model_metrics.csv", index=False)

# ============================================================
# 10. Itemized Analytical Control-Energy Budget & Break-Even
# ============================================================

SUPPLY_V = 1.8
I_ACTIVE_A = 60e-6      # 60 uA/MHz at 1.8 V (Cortex-M0+ ultra-low-power class)
F_CLK_HZ = 1.0e6
NJ_PER_CYCLE = (SUPPLY_V * I_ACTIVE_A / F_CLK_HZ) * 1e9  # 0.108 nJ/cycle

E_WAKE_NJ = 3.0         # MCU wake-up + clock stabilization
E_CP_START_NJ = 4.0     # Capacitive charge-pump startup from sleep (eta_cp = 60%)
E_ADC_NJ = 2.0          # Per 12-bit SAR ADC conversion
E_DAC_NJ = 1.5          # Per DAC code update
E_BIAS_NJ = 2.0         # Per varactor transition (0.5*Ceq*dV^2/eta_cp + switching)

dt_row = metrics_df[metrics_df["model"] == "Decision Tree (3-Probe)"].iloc[0]
cplr_row = metrics_df[metrics_df["model"] == "DT (Single-State Coupler)"].iloc[0]
rf_row = metrics_df[metrics_df["model"] == "Random Forest (3-Probe)"].iloc[0]
svr_row = metrics_df[metrics_df["model"] == "RBF-SVR (3-Probe)"].iloc[0]
lut_row = metrics_df[metrics_df["model"] == "Quantized 4D LUT (3-Probe)"].iloc[0]
po1_row = metrics_df[metrics_df["model"] == "Directional P&O (1-Sample)"].iloc[0]
po4_row = metrics_df[metrics_df["model"] == "Directional P&O (4-Sample Avg)"].iloc[0]

energy_rows = []
def add_e(method, wake_cp, adc, comp, dac, bias, verify):
    energy_rows.append({
        "method": method,
        "wake_cp_nj": wake_cp,
        "adc_nj": adc,
        "comp_nj": comp,
        "dac_nj": dac,
        "bias_nj": bias,
        "verify_nj": verify,
        "total_nj": wake_cp + adc + comp + dac + bias + verify
    })

add_e("3-Probe Q15 DT", E_WAKE_NJ + E_CP_START_NJ, 3 * E_ADC_NJ, prof_dt_q15["max_cycles"] * NJ_PER_CYCLE, 4 * E_DAC_NJ, 4 * E_BIAS_NJ, E_ADC_NJ)
add_e("3-Probe Float DT", E_WAKE_NJ + E_CP_START_NJ, 3 * E_ADC_NJ, flt_est_max_cyc * NJ_PER_CYCLE, 4 * E_DAC_NJ, 4 * E_BIAS_NJ, E_ADC_NJ)
add_e("3-Probe Q15 LUT", E_WAKE_NJ + E_CP_START_NJ, 3 * E_ADC_NJ, prof_lut_q15["max_cycles"] * NJ_PER_CYCLE, 4 * E_DAC_NJ, 4 * E_BIAS_NJ, E_ADC_NJ)

po1_rd, po1_sp = po_stats["Directional P&O (1-Sample)"]["mean_adc_reads"], po_stats["Directional P&O (1-Sample)"]["mean_dac_steps"]
po4_rd, po4_sp = po_stats["Directional P&O (4-Sample Avg)"]["mean_adc_reads"], po_stats["Directional P&O (4-Sample Avg)"]["mean_dac_steps"]

add_e("P&O (1-Sample)", E_WAKE_NJ + E_CP_START_NJ, po1_rd * E_ADC_NJ, float(po1_row["cycles"]) * NJ_PER_CYCLE, po1_sp * E_DAC_NJ, po1_sp * E_BIAS_NJ, 0.0)
add_e("P&O (4-Sample Avg)", E_WAKE_NJ + E_CP_START_NJ, po4_rd * E_ADC_NJ, float(po4_row["cycles"]) * NJ_PER_CYCLE, po4_sp * E_DAC_NJ, po4_sp * E_BIAS_NJ, 0.0)
add_e("32-State Sweep", E_WAKE_NJ + E_CP_START_NJ, 32 * E_ADC_NJ, 32 * 16 * NJ_PER_CYCLE, 33 * E_DAC_NJ, 33 * E_BIAS_NJ, 0.0)

energy_df = pd.DataFrame(energy_rows)
energy_df.to_csv(RESULT_DIR / "energy_budget.csv", index=False)

dt_e_nj = float(energy_df.loc[energy_df["method"] == "3-Probe Q15 DT", "total_nj"].iloc[0])
flt_e_nj = float(energy_df.loc[energy_df["method"] == "3-Probe Float DT", "total_nj"].iloc[0])
lut_e_nj = float(energy_df.loc[energy_df["method"] == "3-Probe Q15 LUT", "total_nj"].iloc[0])
po1_e_nj = float(energy_df.loc[energy_df["method"] == "P&O (1-Sample)", "total_nj"].iloc[0])
po4_e_nj = float(energy_df.loc[energy_df["method"] == "P&O (4-Sample Avg)", "total_nj"].iloc[0])
swp_e_nj = float(energy_df.loc[energy_df["method"] == "32-State Sweep", "total_nj"].iloc[0])

# ============================================================
# 11. 15-Point Full-Circuit ngspice Transient Verification
#     & Representative Severe-Detuning Analysis
# ============================================================

print("[6/7] Running 15-point full-network transient ngspice verification...")

ZS_REP = 25.0 - 40.0j
PIN_REP_DBM = -10.0
PIN_REP_W = float(dbm_to_watts(PIN_REP_DBM))

rep_245 = solve_circuit(
    F0_HZ, np.array([[ZS_REP]]), np.array([[PIN_REP_W]]),
    np.array([[LS_NOM_H]]), np.array([[LP_NOM_H]]),
    np.array([[QLS_NOM]]), np.array([[QLP_NOM]]), np.array([[QV_NOM]]),
    np.array([[1.0]]), CAP_STATES_F[None, :]
)
rep_opt_st = int(np.argmax(rep_245["p_dc"][0]))
rep_adc_p = np.rint(np.clip(rep_245["v_dc"][0, PROBE_INDICES], 0.0, ADC_VFS) / ADC_VFS * ADC_MAX_CODE).astype(np.int32)
rep_X = features_from_adc_codes(np.array([rep_adc_p[0]]), np.array([rep_adc_p[1]]), np.array([rep_adc_p[2]]))
rep_dt_st = int(nearest_state_indices([np.clip(dt_f0.predict(rep_X)[0], CAP_STATES_PF[0], CAP_STATES_PF[-1])])[0])

freq_grid = np.linspace(2.0e9, 2.9e9, 201)
rep_sweep = solve_circuit(
    freq_grid[:, None], np.array([[ZS_REP]]), np.array([[PIN_REP_W]]),
    np.array([[LS_NOM_H]]), np.array([[LP_NOM_H]]),
    np.array([[QLS_NOM]]), np.array([[QLP_NOM]]), np.array([[QV_NOM]]),
    np.array([[1.0]]), CAP_STATES_F[[STATIC_STATE_IDX, rep_dt_st, rep_opt_st]][None, :]
)

# Validate 15 diverse detuned operating points (including rep static & rep DT) directly in ngspice
val_points = [
    (50.0, 0.0, -25.0, STATIC_CAP_PF),
    (50.0, 0.0, -15.0, STATIC_CAP_PF),
    (50.0, 0.0, -5.0, STATIC_CAP_PF),
    (25.0, -40.0, -10.0, STATIC_CAP_PF),
    (25.0, -40.0, -10.0, float(CAP_STATES_PF[rep_dt_st])),
    (20.0, -30.0, -15.0, 1.15),
    (35.0, -20.0, -5.0, 1.08),
    (80.0, 35.0, -10.0, 0.88),
    (90.0, 45.0, -18.0, 0.86),
    (15.0, -45.0, -8.0, 1.28),
    (40.0, 25.0, -22.0, 0.92),
    (70.0, -35.0, -12.0, 1.05),
    (30.0, 15.0, -3.0, 0.96),
    (60.0, -15.0, -20.0, 1.00),
    (85.0, -10.0, -6.0, 0.94)
]

val_rows = []
for vi, (vr, vx, vp, vc) in enumerate(val_points):
    sur = solve_circuit(
        F0_HZ, np.array([[vr + 1j * vx]]), np.array([[dbm_to_watts(vp)]]),
        np.array([[LS_NOM_H]]), np.array([[LP_NOM_H]]),
        np.array([[QLS_NOM]]), np.array([[QLP_NOM]]), np.array([[QV_NOM]]),
        np.array([[1.0]]), np.array([[vc * 1e-12]])
    )
    sp_vdc, sp_pce = run_full_ngspice_point(vr, vx, vp, vc, f"v{vi:02d}")
    val_rows.append({
        "rs_ohm": vr, "xs_ohm": vx, "pin_dbm": vp, "cap_pf": vc,
        "surrogate_vdc_v": float(sur["v_dc"][0, 0]),
        "ngspice_vdc_v": sp_vdc,
        "surrogate_pce_pct": 100.0 * float(sur["pce"][0, 0]),
        "ngspice_pce_pct": sp_pce
    })

val_df = pd.DataFrame(val_rows)
val_df.to_csv(RESULT_DIR / "ngspice_full_validation.csv", index=False)
val_pce_mae = float(mean_absolute_error(val_df["ngspice_pce_pct"], val_df["surrogate_pce_pct"]))
val_pce_r2 = float(r2_score(val_df["ngspice_pce_pct"], val_df["surrogate_pce_pct"]))
rep_sp_static_pce = float(val_df.iloc[3]["ngspice_pce_pct"])
rep_sp_dt_pce = float(val_df.iloc[4]["ngspice_pce_pct"])
print(f"    15-point full ngspice vs surrogate PCE: R^2 = {val_pce_r2:.4f}, MAE = {val_pce_mae:.2f} pp")

# Noise robustness sweep on Fold-0 unseen groups (3-Probe DT vs 1-Sample P&O vs 4-Sample P&O)
noise_mults = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
rob_rows = []
for mult in noise_mults:
    ac_n = sample_adc_codes(v_dc[te0_idx][:, PROBE_INDICES], rng, noise_scale=mult)
    X_n = features_from_adc_codes(ac_n[:, 0], ac_n[:, 1], ac_n[:, 2])
    st_dt_n = nearest_state_indices(np.clip(dt_f0.predict(X_n), CAP_STATES_PF[0], CAP_STATES_PF[-1]))
    st_po1_n, _, _ = run_fair_po(te0_idx, rng, k_avg=1, hysteresis_lsb=2, noise_scale=mult)
    st_po4_n, _, _ = run_fair_po(te0_idx, rng, k_avg=4, hysteresis_lsb=2, noise_scale=mult)

    def p95_reg(sts):
        return 100.0 * float(np.percentile(
            np.maximum(pdc_opt[te0_idx] - p_dc[te0_idx, sts], 0.0) / np.maximum(pdc_opt[te0_idx], 1e-18), 95
        ))

    rob_rows.append({
        "noise_mult": mult,
        "dt_p95_reg": p95_reg(st_dt_n),
        "po1_p95_reg": p95_reg(st_po1_n),
        "po4_p95_reg": p95_reg(st_po4_n)
    })

robust_df = pd.DataFrame(rob_rows)
robust_df.to_csv(RESULT_DIR / "noise_robustness.csv", index=False)

# Out-of-fold physical metrics
dt_st_oof = oof_states["Decision Tree (3-Probe)"]
cplr_st_oof = oof_states["DT (Single-State Coupler)"]
po1_st_oof = oof_states["Directional P&O (1-Sample)"]
po4_st_oof = oof_states["Directional P&O (4-Sample Avg)"]

dt_pdc_oof = p_dc[row_idx, dt_st_oof]
dt_pce_oof = system_pce[row_idx, dt_st_oof]
dt_rl_oof = rl_conj_db[row_idx, dt_st_oof]
dt_reg_oof = np.maximum(pdc_opt - dt_pdc_oof, 0.0) / np.maximum(pdc_opt, 1e-18)

cplr_reg_oof = np.maximum(pdc_opt - p_dc[row_idx, cplr_st_oof], 0.0) / np.maximum(pdc_opt, 1e-18)
po1_reg_oof = np.maximum(pdc_opt - p_dc[row_idx, po1_st_oof], 0.0) / np.maximum(pdc_opt, 1e-18)
po4_reg_oof = np.maximum(pdc_opt - p_dc[row_idx, po4_st_oof], 0.0) / np.maximum(pdc_opt, 1e-18)
stat_reg_oof = np.maximum(pdc_opt - pdc_static, 0.0) / np.maximum(pdc_opt, 1e-18)

power_gain_static = dt_pdc_oof - pdc_static
pos_gain = power_gain_static > 0.0
be_s = np.full(N_SAMPLES, np.nan)
be_s[pos_gain] = (dt_e_nj * 1e-9) / power_gain_static[pos_gain]

# ============================================================
# 12. Generate 8 Crisp Vector PDF Figures (Zero Overlaps)
# ============================================================

print("[7/7] Rendering 8 publication-quality vector figures and compiling IEEE PDF...")

# --- Fig. 1: Spacious, Non-Clipped Coupler-Free Architecture ---
fig, ax = plt.subplots(figsize=(7.2, 2.75))
ax.set_xlim(0, 13.0)
ax.set_ylim(0, 5.1)
ax.axis("off")

blocks = [
    (0.15, 2.55, 1.85, 1.25, "Detuned\nAntenna\n$Z_s = R_s + jX_s$", "#FDEBD0", "#A04000"),
    (2.45, 2.55, 2.40, 1.25, "Tunable LC-Tank\nL-Section\n$L_s, L_p, C_{\\mathrm{var}}$", "#E8F1FA", "#184E77"),
    (5.30, 2.55, 2.25, 1.25, "HSMS-2850\nVoltage Doubler\n($R_L = 10\\,\\mathrm{k}\\Omega$)", "#E8F1FA", "#184E77"),
    (8.00, 2.55, 2.15, 1.25, "Diode-Isolated\nSense Node\n($C_{\\mathrm{sense}}$)", "#E9F7EF", "#1E8449"),
    (10.60, 2.55, 2.25, 1.25, "Energy Storage\nCapacitor &\nIoT Load", "#E8F1FA", "#184E77"),
    (8.00, 0.25, 2.15, 1.15, "12-bit SAR ADC\n(3 Probe States:\n$a_1, a_2, a_3$)", "#F4ECF7", "#6C3483"),
    (5.30, 0.25, 2.25, 1.15, "ARM Cortex-M0+\nDivision-Free Q15\nDepth-5 Tree", "#F4ECF7", "#6C3483"),
    (2.45, 0.25, 2.40, 1.15, "DAC & Charge\nPump Varactor\nBias ($0$--$3\\,\\mathrm{V}$)", "#F4ECF7", "#6C3483")
]

for x, y0, w, h, lbl, fc, ec in blocks:
    ax.add_patch(Rectangle((x, y0), w, h, facecolor=fc, edgecolor=ec, lw=1.15))
    ax.text(x + w / 2, y0 + h / 2, lbl, ha="center", va="center", fontsize=7.4, linespacing=1.15)

def arr(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=10, lw=1.1, color="#222222"))

arr(2.00, 3.17, 2.45, 3.17)
arr(4.85, 3.17, 5.30, 3.17)
arr(7.55, 3.17, 8.00, 3.17)
arr(10.15, 3.17, 10.60, 3.17)
arr(9.07, 2.55, 9.07, 1.40)
arr(8.00, 0.82, 7.55, 0.82)
arr(5.30, 0.82, 4.85, 0.82)
arr(3.65, 1.40, 3.65, 2.55)

ax.text(6.5, 4.42, "Coupler-Free Sensing Path (Zero RF Directional-Coupler Insertion Loss)",
        ha="center", va="center", fontsize=8.3, style="italic", color="#184E77")
ax.text(9.25, 1.98, "$V_{\\mathrm{DC}}(C_{p1..p3})$", ha="left", va="center", fontsize=7.5)
ax.text(3.85, 1.98, "$V_{\\mathrm{bias}} \\rightarrow \\hat{C}$", ha="left", va="center", fontsize=7.5)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_architecture.pdf", bbox_inches="tight")
plt.close(fig)

# --- Fig. 2: Real ngspice HSMS-2850 Calibration & 15-Point Full Verification ---
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
p_smooth = np.linspace(-33.0, 2.0, 200)

ax0 = axes[0]
ax0.plot(char_df["prf_dbm"], char_df["r_rect_ohm"] / 1e3, "o", ms=3.5, color="#1F77B4", label="SPICE $R_{\\mathrm{rect}}$")
ax0.plot(p_smooth, logistic_dec(p_smooth, *popt_r) / 1e3, "-", lw=1.3, color="#1F77B4")
ax0.set_xlabel("$P_{\\mathrm{rf}}$ (dBm)")
ax0.set_ylabel("$R_{\\mathrm{rect}}$ ($\\mathrm{k}\\Omega$)", color="#1F77B4")
ax0.tick_params(axis="y", labelcolor="#1F77B4")
ax0_r = ax0.twinx()
ax0_r.plot(char_df["prf_dbm"], char_df["c_rect_pf"], "s", ms=3.0, color="#D62728", label="SPICE $C_{\\mathrm{rect}}$")
ax0_r.plot(p_smooth, logistic_dec(p_smooth, *popt_c), "--", lw=1.3, color="#D62728")
ax0_r.set_ylabel("$C_{\\mathrm{rect}}$ (pF)", color="#D62728")
ax0_r.tick_params(axis="y", labelcolor="#D62728")
ax0_r.grid(False)
ax0.set_title("(a) HSMS-2850 $R_{\\mathrm{rect}}, C_{\\mathrm{rect}}$")

axes[1].plot(char_df["prf_dbm"], 100.0 * char_df["eta_rect"], "o", ms=3.5, color="#2CA02C", label="ngspice")
axes[1].plot(p_smooth, 100.0 * logistic_inc(p_smooth, *popt_e), "-", lw=1.4, color="#1B5E20", label="Logistic fit")
axes[1].set_xlabel("$P_{\\mathrm{rf}}$ (dBm)")
axes[1].set_ylabel("Core efficiency $\\eta_{\\mathrm{rect}}$ (%)")
axes[1].set_title(f"(b) Rectifier fit ($R^2={fit_e_r2:.4f}$)")
axes[1].legend(frameon=False, fontsize=6.8, loc="upper left")

axes[2].scatter(val_df["ngspice_pce_pct"], val_df["surrogate_pce_pct"], s=22, color="#6C3483", alpha=0.85, zorder=4)
lim_hi = max(val_df["ngspice_pce_pct"].max(), val_df["surrogate_pce_pct"].max()) + 4.0
axes[2].plot([0, lim_hi], [0, lim_hi], "k--", lw=1.0)
axes[2].set_xlabel("Full transient ngspice PCE (%)")
axes[2].set_ylabel("Solver surrogate PCE (%)")
axes[2].set_title(f"(c) 15-pt SPICE check (MAE={val_pce_mae:.1f} pp)")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_spice_validation.pdf", bbox_inches="tight")
plt.close(fig)

# --- Fig. 3: Dataset Coverage ---
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
sc1 = axes[0].scatter(source_r, source_x, c=optimal_cap_pf, s=6, alpha=0.55, cmap="viridis")
axes[0].set_xlabel(r"Source resistance $R_s$ ($\Omega$)")
axes[0].set_ylabel(r"Source reactance $X_s$ ($\Omega$)")
axes[0].set_title(r"(a) Impedance coverage and optimal $C^\star$")
fig.colorbar(sc1, ax=axes[0], label=r"$C^\star$ (pF)")

sc2 = axes[1].scatter(pin_dbm, optimal_cap_pf, c=source_x, s=6, alpha=0.50, cmap="coolwarm")
axes[1].set_xlabel(r"Available RF power $P_{\mathrm{av}}$ (dBm)")
axes[1].set_ylabel(r"Optimal capacitance $C^\star$ (pF)")
axes[1].set_title("(b) Nonlinear power and reactance dependence")
fig.colorbar(sc2, ax=axes[1], label=r"$X_s$ ($\Omega$)")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_dataset_coverage.pdf", bbox_inches="tight")
plt.close(fig)

# --- Fig. 4: Theorem 1 Verification + Regret CDF ---
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
lo_c, hi_c = CAP_STATES_PF[0], CAP_STATES_PF[-1]

axes[0].scatter(y, oof_caps["DT (Single-State Coupler)"], c=pin_dbm, cmap="viridis", s=5, alpha=0.35)
axes[0].plot([lo_c, hi_c], [lo_c, hi_c], "k--", lw=1)
axes[0].set_xlabel(r"Optimal $C^\star$ (pF)")
axes[0].set_ylabel(r"Predicted $\hat{C}$ (pF)")
axes[0].set_title(f"(a) Coupler ($R^2={cplr_row['r2_mean']:.2f}$)")

axes[1].scatter(y, oof_caps["Decision Tree (3-Probe)"], c=pin_dbm, cmap="viridis", s=5, alpha=0.35)
axes[1].plot([lo_c, hi_c], [lo_c, hi_c], "k--", lw=1)
axes[1].set_xlabel(r"Optimal $C^\star$ (pF)")
axes[1].set_ylabel(r"Predicted $\hat{C}$ (pF)")
axes[1].set_title(f"(b) 3-Probe DT ($R^2={dt_row['r2_mean']:.2f}$)")

for lbl, arr_r, col, ls in [
    ("3-Probe DT", 100.0 * dt_reg_oof, "#1F77B4", "-"),
    ("P&O (4-Avg)", 100.0 * po4_reg_oof, "#2CA02C", "-."),
    ("P&O (1-Smp)", 100.0 * po1_reg_oof, "#FF7F0E", "--"),
    ("Single Coupler", 100.0 * cplr_reg_oof, "#D62728", ":"),
    ("Static 50-$\\Omega$", 100.0 * stat_reg_oof, "#555555", ":")
]:
    sr = np.sort(arr_r)
    axes[2].plot(sr, np.linspace(0, 1, len(sr)), label=lbl, color=col, linestyle=ls, lw=1.35)
axes[2].set_xlim(0, 45)
axes[2].set_xlabel("Relative DC-power regret (%)")
axes[2].set_ylabel("Cumulative fraction")
axes[2].set_title("(c) Physical regret CDF")
axes[2].legend(frameon=False, fontsize=6.4, loc="lower right")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig4_theorem1_regret.pdf", bbox_inches="tight")
plt.close(fig)

# --- Fig. 5: Model Footprint Comparison & Residual Diagnostics ---
pm = metrics_df[metrics_df["model"].isin([
    "Decision Tree (3-Probe)", "Random Forest (3-Probe)",
    "RBF-SVR (3-Probe)", "Quantized 4D LUT (3-Probe)"
])].copy()
snames = ["DT", "RF", "SVR", "LUT"]
bcols = ["#1F77B4", "#2CA02C", "#D17B0F", "#7F6A93"]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
axes[0].bar(snames, pm["mae_pf_mean"], yerr=pm["mae_pf_std"], capsize=3, color=bcols, width=0.55)
axes[0].set_ylabel("MAE (pF)")
axes[0].set_title("(a) Prediction error")

axes[1].bar(snames, pm["flash_bytes"] / 1024.0, color=bcols, width=0.55)
axes[1].set_yscale("log")
axes[1].set_ylabel("Flash footprint (kB)")
axes[1].set_title("(b) Model Flash")

dt_err = oof_caps["Decision Tree (3-Probe)"] - y
axes[2].scatter(pin_dbm, dt_err, s=5, alpha=0.35, color="#1F77B4")
axes[2].axhline(0.0, color="black", linestyle="--", lw=0.9)
axes[2].set_xlabel(r"$P_{\mathrm{av}}$ (dBm)")
axes[2].set_ylabel(r"$\hat{C}-C^\star$ (pF)")
axes[2].set_title("(c) OOF residuals vs. power")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig5_models_residuals.pdf", bbox_inches="tight")
plt.close(fig)

# --- Fig. 6: Smith Chart & Frequency-Sweep Return Loss ---
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))

ax_s = axes[0]
uc = Circle((0.0, 0.0), 1.0, facecolor="white", edgecolor="black", lw=1.1, zorder=2)
ax_s.add_patch(uc)
ax_s.axhline(0.0, xmin=0.025, xmax=0.975, color="#CCCCCC", lw=0.6, zorder=1)
for rn in [0.2, 0.5, 1.0, 2.0, 5.0]:
    cp = Circle((rn / (1.0 + rn), 0.0), 1.0 / (1.0 + rn), facecolor="none", edgecolor="#CCCCCC", lw=0.55, zorder=1)
    ax_s.add_patch(cp)
    cp.set_clip_path(uc)
for xn in [0.2, 0.5, 1.0, 2.0, 5.0]:
    for sg in [-1.0, 1.0]:
        xc = sg * xn
        cp = Circle((1.0, 1.0 / xc), abs(1.0 / xc), facecolor="none", edgecolor="#CCCCCC", lw=0.55, zorder=1)
        ax_s.add_patch(cp)
        cp.set_clip_path(uc)

loc_g = rep_245["gamma_50"][0]
ax_s.plot(loc_g.real, loc_g.imag, "--", color="#555555", lw=1.1, label="1-DOF varactor arc", zorder=3)
zs_c = np.conj(ZS_REP)
g_tgt = (zs_c - Z0_OHM) / (zs_c + Z0_OHM)
g_st = loc_g[STATIC_STATE_IDX]
g_dt = loc_g[rep_dt_st]

ax_s.scatter([g_st.real], [g_st.imag], color="#D62728", s=45, zorder=5, label=r"Static $50\,\Omega$")
ax_s.scatter([g_dt.real], [g_dt.imag], color="#1F77B4", marker="s", s=45, zorder=6, label="3-Probe DT")
ax_s.scatter([g_tgt.real], [g_tgt.imag], color="#E69F00", marker="*", s=110, edgecolor="black", lw=0.5, zorder=7, label=r"Target $Z_s^*$")
ax_s.add_patch(FancyArrowPatch((g_st.real, g_st.imag), (g_dt.real, g_dt.imag),
                               connectionstyle="arc3,rad=0.22", arrowstyle="->", mutation_scale=12, lw=1.3, color="#1F77B4", zorder=6))
ax_s.set_aspect("equal", adjustable="box")
ax_s.set_xlim(-1.08, 1.08)
ax_s.set_ylim(-1.08, 1.08)
ax_s.set_xlabel(r"$\Re\{\Gamma_{50}\}$")
ax_s.set_ylabel(r"$\Im\{\Gamma_{50}\}$")
ax_s.set_title(r"(a) Smith chart ($Z_s=25-j40\,\Omega$)")
ax_s.grid(False)
ax_s.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=6.4, loc="lower left")

ax_f = axes[1]
f_ghz = freq_grid / 1e9
ax_f.plot(f_ghz, -rep_sweep["rl_conj_db"][:, 0], "--", color="#D62728", lw=1.4, label=r"Static $50\,\Omega$")
ax_f.plot(f_ghz, -rep_sweep["rl_conj_db"][:, 1], "-", color="#1F77B4", lw=1.6, label="3-Probe DT")
ax_f.plot(f_ghz, -rep_sweep["rl_conj_db"][:, 2], ":", color="#2CA02C", lw=1.5, label="Exhaustive opt.")
ax_f.axvline(2.45, color="black", linestyle=":", lw=0.9)
ax_f.set_xlabel("Frequency (GHz)")
ax_f.set_ylabel(r"Power-wave $20\log_{10}|\Gamma_p|$ (dB)")
ax_f.set_title("(b) Conjugate resonance recovery")
ax_f.set_ylim(-28, 0.5)
ax_f.legend(frameon=False, fontsize=7.0, loc="lower right")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig6_smith_resonance.pdf", bbox_inches="tight")
plt.close(fig)

# --- Fig. 7: PCE vs RF Power & Sensor-Noise Robustness ---
pbins = np.linspace(-30.0, 0.0, 11)
bctr = 0.5 * (pbins[:-1] + pbins[1:])

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65))
for lbl, arr_p, fmt, col in [
    ("Exhaustive Opt.", pce_opt, "^-", "#2CA02C"),
    ("3-Probe DT", dt_pce_oof, "s-", "#1F77B4"),
    ("P&O (4-Avg)", system_pce[row_idx, po4_st_oof], "d-.", "#FF7F0E"),
    ("P&O (1-Smp)", system_pce[row_idx, po1_st_oof], "v--", "#9467BD"),
    ("Single Coupler", system_pce[row_idx, cplr_st_oof], "x:", "#D62728"),
    (r"Static $50\,\Omega$", pce_static, "o:", "#555555")
]:
    meds = [100.0 * np.median(arr_p[(pin_dbm >= lo) & (pin_dbm < hi)]) for lo, hi in zip(pbins[:-1], pbins[1:])]
    axes[0].plot(bctr, meds, fmt, color=col, lw=1.3, ms=3.5, label=lbl)
axes[0].set_xlabel(r"Available RF power $P_{\mathrm{av}}$ (dBm)")
axes[0].set_ylabel("Median system PCE (%)")
axes[0].set_title("(a) End-to-end PCE across RF power")
axes[0].legend(frameon=False, fontsize=6.2, loc="upper left")

axes[1].plot(robust_df["noise_mult"], robust_df["dt_p95_reg"], "s-", color="#1F77B4", lw=1.5, label="3-Probe DT")
axes[1].plot(robust_df["noise_mult"], robust_df["po4_p95_reg"], "d-.", color="#2CA02C", lw=1.4, label="P&O (4-Sample Avg)")
axes[1].plot(robust_df["noise_mult"], robust_df["po1_p95_reg"], "v--", color="#FF7F0E", lw=1.4, label="P&O (1-Sample)")
axes[1].set_xlabel(r"Sensor noise multiplier ($\times$ nominal)")
axes[1].set_ylabel("95th-pct DC-power regret (%)")
axes[1].set_title("(b) Sensor-noise robustness")
axes[1].legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=6.8, loc="upper left")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig7_pce_robustness.pdf", bbox_inches="tight")
plt.close(fig)

# --- Fig. 8: Analytical Energy Budget & Break-Even Time ---
ep = energy_df[energy_df["method"].isin([
    "3-Probe Q15 DT", "3-Probe Float DT", "P&O (1-Sample)", "P&O (4-Sample Avg)", "32-State Sweep"
])].copy()
elbls = ["Q15 DT", "Float DT", "P&O\n(1-Smp)", "P&O\n(4-Avg)", "32-State\nSweep"]

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
comps = [
    ("wake_cp_nj", "Wake+CP", "#355070"),
    ("adc_nj", "ADC", "#6D597A"),
    ("comp_nj", "Compute", "#E56B6F"),
    ("dac_nj", "DAC", "#EAAC8B"),
    ("bias_nj", "Varactor bias", "#4C956C"),
    ("verify_nj", "Verify", "#2C6E49")
]
bot = np.zeros(len(ep))
for col, lbl, c in comps:
    vals = ep[col].to_numpy()
    axes[0].bar(elbls, vals, bottom=bot, label=lbl, color=c, width=0.58)
    bot += vals
axes[0].set_ylabel("Estimated tuning energy (nJ)")
axes[0].set_title("(a) Itemized control-energy budget")
axes[0].legend(frameon=False, fontsize=6.2, ncol=2, loc="upper left")

be_ms_bins = [
    1e3 * np.median(be_s[(pin_dbm >= lo) & (pin_dbm < hi) & np.isfinite(be_s)])
    for lo, hi in zip(pbins[:-1], pbins[1:])
]
axes[1].semilogy(bctr, be_ms_bins, "s-", color="#1F77B4", lw=1.5)
axes[1].set_xlabel(r"Available RF power $P_{\mathrm{av}}$ (dBm)")
axes[1].set_ylabel("Median break-even time (ms)")
axes[1].set_title(r"(b) Energy break-even vs. static $50\,\Omega$")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig8_energy_breakeven.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 13. Build Complete Submission-Ready IEEE Conference LaTeX
# ============================================================

rep_s11_stat = -float(rep_245["rl_conj_db"][0, STATIC_STATE_IDX])
rep_s11_dt = -float(rep_245["rl_conj_db"][0, rep_dt_st])
rep_pce_stat = 100.0 * float(rep_245["pce"][0, STATIC_STATE_IDX])
rep_pce_dt = 100.0 * float(rep_245["pce"][0, rep_dt_st])
rep_pce_opt = 100.0 * float(rep_245["pce"][0, rep_opt_st])

frac_imp = 100.0 * float(np.mean(dt_pdc_oof > pdc_static))
med_stat_pce = 100.0 * float(np.median(pce_static))
med_dt_pce = 100.0 * float(np.median(dt_pce_oof))
med_opt_pce = 100.0 * float(np.median(pce_opt))
med_stat_rl = float(np.median(rl_static))
med_dt_rl = float(np.median(dt_rl_oof))
med_be_ms = 1e3 * float(np.median(be_s[np.isfinite(be_s)]))

lut_flash_ratio = prof_lut_q15["obj_flash_bytes"] / max(prof_dt_q15["obj_flash_bytes"], 1)
flt_flash_ratio = prof_dt_flt["linked_flash_bytes"] / max(prof_dt_q15["linked_flash_bytes"], 1)
po1_ratio = po1_e_nj / dt_e_nj
po4_ratio = po4_e_nj / dt_e_nj
swp_ratio = swp_e_nj / dt_e_nj

summary = {
    "hsms2850_fit": {
        "R_min_ohm": R_MIN, "R_max_ohm": R_MAX, "P_R0_dbm": P_R0, "S_R_db": S_R, "r2_R": fit_r_r2,
        "C_min_pf": C_MIN_PF, "C_max_pf": C_MAX_PF, "P_C0_dbm": P_C0, "S_C_db": S_C, "r2_C": fit_c_r2,
        "eta_max": ETA_MAX, "P_E0_dbm": P_E0, "S_E_db": S_E, "r2_eta": fit_e_r2
    },
    "ngspice_15pt_validation": {"pce_r2": val_pce_r2, "pce_mae_pp": val_pce_mae},
    "probe_caps_pf": [float(c) for c in PROBE_CAPS_PF],
    "static_cap_pf": STATIC_CAP_PF,
    "compiled_m0plus": {
        "q15_dt": prof_dt_q15,
        "float_dt": {**prof_dt_flt, "est_max_cycles_with_libgcc": flt_est_max_cyc},
        "q15_lut": prof_lut_q15,
        "q15_host_bitexact_pct": q15_match_pct
    },
    "dt_3probe_r2": float(dt_row["r2_mean"]),
    "dt_3probe_mae_pf": float(dt_row["mae_pf_mean"]),
    "dt_3probe_p95_regret_pct": float(dt_row["p95_regret_pct"]),
    "coupler_r2": float(cplr_row["r2_mean"]),
    "po1_r2": float(po1_row["r2_mean"]),
    "po4_r2": float(po4_row["r2_mean"]),
    "energies_nj": {
        "q15_dt": dt_e_nj, "float_dt": flt_e_nj, "q15_lut": lut_e_nj,
        "po_1sample": po1_e_nj, "po_4avg": po4_e_nj, "sweep_32": swp_e_nj
    },
    "energy_ratios": {"po1_vs_dt": po1_ratio, "po4_vs_dt": po4_ratio, "sweep_vs_dt": swp_ratio},
    "median_break_even_ms": med_be_ms
}
(RESULT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

def fmt_t1_row(label, r, bold=False, tag=""):
    r2_s = f"${r['r2_mean']:.3f} \\pm {r['r2_std']:.3f}$"
    mae_s = f"${r['mae_pf_mean']:.3f} \\pm {r['mae_pf_std']:.3f}$"
    med_s = f"{r['med_regret_pct']:.2f}"
    p95_s = f"{r['p95_regret_pct']:.2f}"
    pce_s = f"{r['mean_pce_pct']:.2f}"
    mem_s = f"{int(r['flash_bytes']):,}{tag}"
    cyc_s = f"{int(r['cycles']):,}{tag}"
    if bold:
        return (
            f"\\textbf{{{label}}} & \\boldmath {r2_s} & \\boldmath {mae_s} & "
            f"\\textbf{{{med_s}}} & \\textbf{{{p95_s}}} & \\textbf{{{pce_s}}} & "
            f"\\textbf{{{mem_s}}} & \\textbf{{{cyc_s}}} \\\\"
        )
    return f"{label} & {r2_s} & {mae_s} & {med_s} & {p95_s} & {pce_s} & {mem_s} & {cyc_s} \\\\"

table1_rows = "\n".join([
    fmt_t1_row("Q15 Decision Tree (3-Probe, Proposed)", dt_row, bold=True, tag="$^*$"),
    fmt_t1_row("DT (Single-State Coupler Baseline)", cplr_row),
    fmt_t1_row("Random Forest (3-Probe)", rf_row),
    fmt_t1_row("RBF-SVR (3-Probe)", svr_row),
    fmt_t1_row("Q15 4D LUT (3-Probe)", lut_row, tag="$^*$"),
    fmt_t1_row("Directional P\\&O (1-Sample, $h=2$~LSB)", po1_row),
    fmt_t1_row("Directional P\\&O (4-Sample Avg., $h=2$~LSB)", po4_row)
])

latex = r"""
\documentclass[conference]{IEEEtran}

\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{url}
\usepackage{xcolor}
\usepackage{cite}

\newsavebox{\tblbox}
\setlength{\textfloatsep}{6.5pt plus 1.5pt minus 1.5pt}
\setlength{\dbltextfloatsep}{7.5pt plus 1.5pt minus 1.5pt}
\setlength{\floatsep}{5.5pt plus 1.5pt minus 1.5pt}
\setlength{\abovecaptionskip}{3pt}
\setlength{\belowcaptionskip}{0pt}

\newtheorem{theorem}{Theorem}
\newtheorem{proposition}{Proposition}

\title{TinyML-Driven Adaptive Impedance Matching for 2.45-GHz RF Energy
Harvesting: Observability Analysis, SPICE Verification, and Division-Free
Cortex-M0+ Profiling}

\author{
\IEEEauthorblockN{Aadi Narayanan K}
\IEEEauthorblockA{
Department of Electronics and Communication Engineering\\
Government Engineering College (GEC) Thrissur, Kerala, India
}
}

\begin{document}
\maketitle

\begin{abstract}
Environmental dielectric loading alters the source impedance of an RF
energy-harvesting antenna and severely degrades the power delivered to a
nonlinear Schottky rectifier. This paper presents a rigorous observability
analysis, SPICE-verified nonlinear circuit study, and compiled ARM Cortex-M0+
evaluation of a TinyML-driven Adaptive Impedance Matching Network (AIMN) at
2.45~GHz. First, we prove analytically that single-state passive
measurements---including those from a $50\,\Omega$ directional
coupler---cannot uniquely identify receiver-side source detuning under
unknown incident RF power. To restore observability while eliminating RF
coupler insertion loss, we introduce a 3-state diagnostic probing scheme
using scale-invariant normalized DC-voltage ratios sampled at a
diode-isolated sense node. Calibrated directly against transient
\texttt{ngspice} simulations of a Broadcom HSMS-2850 voltage doubler
($R_L = 10~\mathrm{k}\Omega$) and cross-checked over 15 independent
full-circuit SPICE points (PCE MAE $= @@VAL_MAE@@$~percentage points), a
self-consistent matching model was swept across 5,000 detuned operating
conditions ($R_s \in [10, 100]\,\Omega$, $X_s \in [-50, +50]\,\Omega$,
$P_{\mathrm{av}} \in [-30, 0]$~dBm, 250 tolerance groups, 12-bit noisy ADC).
To avoid software-division penalties on division-less ARM Cortex-M0+ cores,
every depth-5 Decision Tree node is reformulated via exact Q15 integer
cross-multiplication and compiled with \texttt{arm-none-eabi-gcc 13.2.1}
(\texttt{-mcpu=cortex-m0plus -mthumb -Os}). Across 5-fold grouped
cross-validation, the Q15 Decision Tree achieves
$R^2 = @@DT_R2@@ \pm @@DT_R2_STD@@$, MAE $= @@DT_MAE@@ \pm @@DT_MAE_STD@@$~pF,
and 95th-percentile DC-power regret of @@DT_P95@@\%, versus $R^2 = @@CPLR_R2@@$
for the unobservable coupler baseline. Compiled to @@DT_OBJ_FLASH@@~bytes
(@@DT_LINK_FLASH@@~bytes linked, zero soft-float libraries) and
@@DT_MIN_CYC@@--@@DT_MAX_CYC@@~clock cycles, the proposed controller consumes
an estimated @@DT_E@@~nJ per tuning event---@@PO1_RATIO@@$\times$ lower than
1-sample directional Perturb and Observe (P\&O), @@PO4_RATIO@@$\times$ lower
than 4-sample-averaged P\&O, and @@SWP_RATIO@@$\times$ lower than a 32-state
sweep.
\end{abstract}

\begin{IEEEkeywords}
RF energy harvesting, adaptive impedance matching, TinyML, observability,
decision tree, HSMS-2850, ARM Cortex-M0+.
\end{IEEEkeywords}

\section{Introduction}

Ambient and dedicated RF energy harvesting can supplement or eliminate
batteries in low-duty-cycle Internet of Things (IoT) nodes, yet available
ambient power typically falls in the microwatt range
\cite{paradiso2005,visser2013}. Under tight energy budgets, impedance
mismatch between a receiving antenna and a nonlinear Schottky rectifier
severely degrades end-to-end Power Conversion Efficiency (PCE)
\cite{hemour2014}. In deployed environments, nearby dielectric or conductive
objects shift the antenna impedance $Z_s = R_s + jX_s$, while fluctuations in
incident power vary the nonlinear input resistance and junction capacitance
of zero-bias Schottky diodes \cite{shieh2018,grosinger2025}.

\subsection{Related Work}

Recent RF energy-harvesting (RFEH) front ends have pursued compact static
matching networks \cite{mohan2021,kim2024} and antenna/network co-design
\cite{lauder2020}, which cannot track continuous environmental detuning.
Closed-loop adaptive impedance matching networks (AIMNs) commonly employ dual
directional couplers with switchable capacitor arrays \cite{huang2020} or
varactor networks \cite{rezayat2019,deoliveira2023}. While effective for
transmitter load tuning, placing a directional coupler ahead of a microwatt
harvester introduces RF insertion loss and, as proved in Section~II, cannot
uniquely resolve source-side detuning from a single state. Alternative
coupler-free RFEH controllers rely on absolute peak detection or iterative
hill-climbing such as Perturb and Observe (P\&O) and iterative learning
control \cite{ozbek2024,palesa2022}, which expend multiple tuning transitions
and ADC conversions and can stall under quantization noise.

Machine learning offers rapid one-shot prediction of optimal tuning states:
recent studies have applied deep neural networks \cite{cheng2025,romerolopera2023}
and shallow models \cite{hasan2023} to adaptive matching. However, neural
networks typically require tens of kilobytes of memory and floating-point
arithmetic unsuitable for microwatt Cortex-M0+ edge nodes \cite{warden2019},
and prior studies rarely address receiver-side observability, software
division penalties on ARMv6-M cores, or complete varactor-biasing energy.

\subsection{Contributions}

This work bridges these gaps with five contributions:
\begin{enumerate}
    \item \emph{Receiver-Side Observability Proof:} We prove mathematically
    and verify numerically that single-state passive measurements---including
    $50\,\Omega$ directional-coupler waves—cannot identify antenna detuning
    under unknown RF power.
    \item \emph{Coupler-Free 3-State Ratio Probing:} We formulate a
    conditioning-selected 3-probe DC-voltage scheme that eliminates RF
    coupler insertion loss and resolves $(R_s, X_s, P_{\mathrm{av}})$.
    \item \emph{HSMS-2850 SPICE Calibration and Verification:} We calibrate
    closed-form nonlinear rectifier equations directly from \texttt{ngspice}
    HSMS-2850 simulations and verify 15 full detuned circuits in transient
    SPICE.
    \item \emph{Division-Free Q15 Cortex-M0+ Firmware Profiling:} We eliminate
    all software divisions via exact integer cross-multiplication and measure
    real compiled Flash bytes and disassembled clock cycles using
    \texttt{arm-none-eabi-gcc 13.2.1}.
    \item \emph{Fair Grouped Benchmarking and Transparent Budgeting:} We
    benchmark against 4D LUT, Random Forest, RBF-SVR, and documented 1-sample
    and 4-sample-averaged P\&O baselines starting from $C_{\mathrm{static}}$.
\end{enumerate}

\section{Observability Analysis and SPICE-Calibrated Model}

\subsection{Single-State Unobservability in Receiving Harvesters}

In transmitter tuners, a fixed $50\,\Omega$ generator drives a detuned
antenna load, allowing a directional coupler to observe load reflection. In a
receiving harvester, the detuned antenna is the \emph{source} and the
matching network plus rectifier is the \emph{load}.

\begin{theorem}[Single-State Source Unobservability]
Consider a receiving antenna modeled by a Th\'evenin source with unknown
available power $P_{\mathrm{av}} > 0$ and unknown impedance
$Z_s = R_s + jX_s$ ($R_s > 0$), driving a harvester whose input impedance at
fixed varactor capacitance $C_k$ is $Z_{\mathrm{in}}(C_k, |I|)$. Then every
passive electrical magnitude measurable inside the harvester---including
$50\,\Omega$ directional-coupler forward power $|a_1|^2$, reflected power
$|b_1|^2$, and rectified voltage $V_{\mathrm{DC}}$---depends on
$(R_s, X_s, P_{\mathrm{av}})$ solely through the scalar port current
magnitude $|I|$. Consequently, no single-state measurement can uniquely
identify $Z_s$ or the optimal matching capacitance $C^\star$.
\end{theorem}

\begin{IEEEproof}
At the antenna terminals, $V = Z_{\mathrm{in}}(C_k, |I|)I$ and
\begin{equation}
|I|^2 = \frac{|V_{\mathrm{th}}|^2}{|Z_s + Z_{\mathrm{in}}(C_k, |I|)|^2}
      = \frac{4 R_s P_{\mathrm{av}}}{|Z_s + Z_{\mathrm{in}}(C_k, |I|)|^2}.
\label{eq:port_i}
\end{equation}
For a $Z_0$-referenced directional coupler placed between the antenna and
matching network, the Kurokawa power waves \cite{kurokawa1965} are
\begin{equation}
a_1 = I\frac{Z_{\mathrm{in}} + Z_0}{2\sqrt{Z_0}}, \qquad
b_1 = I\frac{Z_{\mathrm{in}} - Z_0}{2\sqrt{Z_0}}.
\end{equation}
Without an external phase reference, all measurable magnitudes $|a_1|^2$,
$|b_1|^2$, and $V_{\mathrm{DC}}$ depend exclusively on $(C_k, |I|)$; even the
complex ratio $b_1/a_1 = \Gamma_{\mathrm{in}}$ characterizes $Z_{\mathrm{in}}$
rather than $Z_s$. For any distinct source impedance $Z'_s = R'_s + jX'_s$
($R'_s > 0$), setting
\begin{equation}
P'_{\mathrm{av}} = P_{\mathrm{av}} \frac{R_s}{R'_s}
\frac{|Z'_s + Z_{\mathrm{in}}(C_k, |I|)|^2}
     {|Z_s + Z_{\mathrm{in}}(C_k, |I|)|^2} > 0
\end{equation}
produces the identical $|I|$ in \eqref{eq:port_i} and thus identical
$(|a_1|^2, |b_1|^2, V_{\mathrm{DC}})$, even though $Z'_s \neq Z_s$ generally
requires a different optimal capacitance $C^\star$.
\end{IEEEproof}

\begin{proposition}[Three-State Ratio Probing]
Evaluating $V_{\mathrm{DC}}$ at three distinct known probe capacitances
$\{C_{p1}, C_{p2}, C_{p3}\}$ generates three distinct port impedances
$Z_{\mathrm{in},m}$ ($m \in \{1,2,3\}$). Forming two independent normalized
voltage ratios cancels the common multiplicative factor $4 R_s P_{\mathrm{av}}$
in the linear regime and yields a locally invertible mapping to a locally
identifiable point $(R_s, X_s)$, while $\max_m V_{\mathrm{DC}}(C_{pm})$
resolves $P_{\mathrm{av}}$ and rectifier nonlinearity.
\end{proposition}

\subsection{Coupler-Free 3-Probe Architecture and Design Trade-Offs}

Guided by Theorem~1 and Proposition~1, Fig.~\ref{fig:arch} eliminates the
lossy RF directional coupler and samples $V_{\mathrm{DC}}$ at a
diode-isolated, low-capacitance sense node preceding the bulk storage
capacitor. During a tuning event, the controller briefly steps the varactor
across three fixed probe states, acquires 12-bit SAR ADC codes
$(a_1, a_2, a_3)$, executes the division-free Q15 Decision Tree, jumps to
$\hat{C}$, and performs one verification read (falling back to
$\arg\max_m a_m$ if verification drops below the best probe).

\begin{figure}[t]
    \centering
    \includegraphics[width=\columnwidth]{../figures/fig1_architecture.pdf}
    \caption{Proposed coupler-free 3-probe TinyML AIMN architecture. Removing
    the directional coupler avoids front-end RF insertion loss while
    preserving full receiver-side observability.}
    \label{fig:arch}
\end{figure}

\emph{Probe Selection Rule:} Evaluating 27 candidate triples spanning the
lower, central, and upper thirds of the varactor range strictly on the Fold-0
training calibration split (preventing test leakage) selected
$\{C_{p1}, C_{p2}, C_{p3}\} = \{@@CP1@@, @@CP2@@, @@CP3@@\}$~pF to minimize
95th-percentile validation regret while keeping low-power probe voltages
above the ADC noise floor.

\emph{1-DOF vs.\ 2-DOF Matching Trade-Off:} A single varactor traces a
one-dimensional arc on the Smith chart, leaving a small residual mismatch for
extreme two-dimensional corners of $(R_s, X_s)$. This 1-DOF topology was
chosen intentionally to avoid the extra series ESR, parasitic capacitance,
second DAC channel, and doubled biasing energy of a 2-DOF $\Pi$/T network.

\emph{Sense-Node Settling:} With a $C_{\mathrm{sense}} = 10$~pF RF bypass
node into $R_L = 10~\mathrm{k}\Omega$, the discharge time constant is
$\tau = R_L C_{\mathrm{sense}} = 100$~ns ($5\tau = 0.5\,\mu\mathrm{s}$). At
$-30$~dBm, diode small-signal dynamic resistance rises into the
multi-k$\Omega$ regime, requiring a brief probe dwell of $2$--$10\,\mu\mathrm{s}$
(handled in sleep/idle wait prior to each ADC conversion).

\subsection{SPICE-Calibrated HSMS-2850 Equivalent-Circuit Model}

At $f_0 = 2.45$~GHz ($\omega = 2\pi f_0$), the matching network combines a
standard E12 series chip inductor ($L_s = 12.0$~nH, $Q = 45$) with a shunt
tunable LC tank comprising $L_p = 4.7$~nH ($Q = 45$) and a 32-state varactor
$C_{\mathrm{var}} \in [0.82, 1.62]$~pF ($Q = 55$, step $0.026$~pF):
\begin{equation}
Z_{L} = \frac{\omega L}{Q_L} + j\omega L, \qquad
Z_{\mathrm{var}} = \frac{1}{\omega C_{\mathrm{var}} Q_v}
                   + \frac{1}{j\omega C_{\mathrm{var}}}.
\end{equation}

The rectifier is a Greinacher voltage doubler using Broadcom HSMS-2850
zero-bias Schottky diodes \cite{broadcom_hsms285x} ($I_S = 3\,\mu\mathrm{A}$,
$N = 1.06$, $R_S = 25\,\Omega$, $C_{J0} = 0.18$~pF, $V_J = 0.35$~V,
$M = 0.5$, $B_V = 3.8$~V). Because a $100~\mathrm{k}\Omega$ load drives
$V_{\mathrm{DC}}$ into HSMS-2850 reverse breakdown ($B_V = 3.8$~V) above
$-5$~dBm, the load is sized to $R_L = 10~\mathrm{k}\Omega$, keeping
$V_{\mathrm{DC}} \le 2.7$~V across $[-30, 0]$~dBm and directly compatible
with a $3.3$~V ADC without resistive divider loss.

To achieve full reproducibility, an 18-point transient \texttt{ngspice}
characterization sweep extracted fundamental input admittance
$Y_{\mathrm{rect}} = 1/R_{\mathrm{rect}}(P_{\mathrm{rf}}) +
j\omega C_{\mathrm{rect}}(P_{\mathrm{rf}})$ and core efficiency
$\eta_{\mathrm{rect}}(P_{\mathrm{rf}})$ as functions of delivered RF power
$p = P_{\mathrm{rf}}$ (in dBm), fitted with closed-form logistic curves:
\begin{align}
R_{\mathrm{rect}}(p) &= @@R_MIN@@ + \frac{@@R_SPAN@@}
                        {1 + \exp\!\left((p - (@@P_R0@@))/@@S_R@@\right)}\,\Omega, \label{eq:rrect}\\
C_{\mathrm{rect}}(p) &= @@C_MIN@@ + \frac{@@C_SPAN@@}
                        {1 + \exp\!\left((p - (@@P_C0@@))/@@S_C@@\right)}\,\mathrm{pF}, \label{eq:crect}\\
\eta_{\mathrm{rect}}(p) &= \frac{@@ETA_MAX@@}
                        {1 + \exp\!\left(-(p - (@@P_E0@@))/@@S_E@@\right)}. \label{eq:etarect}
\end{align}
Fig.~\ref{fig:spice}(a)--(b) demonstrates near-exact agreement with
\texttt{ngspice} ($R^2 = @@R2_R@@$, $@@R2_C@@$, and $@@R2_E@@$ for
\eqref{eq:rrect}--\eqref{eq:etarect}). Inside the matching network,
\eqref{eq:rrect}--\eqref{eq:crect} are solved self-consistently via damped
fixed-point iteration (relative residual $< @@SOLVER_RES@@$).
Fig.~\ref{fig:spice}(c) cross-checks the complete solver against 15
independent full-circuit transient \texttt{ngspice} simulations spanning
detuned $(R_s, X_s, P_{\mathrm{av}}, C_{\mathrm{var}})$ points, achieving
PCE $R^2 = @@VAL_R2@@$ and MAE $= @@VAL_MAE@@$~percentage points.

\begin{figure}[t]
    \centering
    \includegraphics[width=\columnwidth]{../figures/fig2_spice_validation.pdf}
    \caption{Broadcom HSMS-2850 \texttt{ngspice} calibration and full-circuit
    verification at $2.45$~GHz ($R_L = 10~\mathrm{k}\Omega$): (a) input
    impedance fits, (b) core efficiency fit, and (c) 15-point full detuned
    transient SPICE validation.}
    \label{fig:spice}
\end{figure}

True mismatch against a detuned source $Z_s$ is evaluated using the Kurokawa
conjugate power-wave reflection coefficient \cite{kurokawa1965,pozar2011}:
\begin{equation}
\Gamma_p = \frac{Z_{\mathrm{in}} - Z_s^*}{Z_{\mathrm{in}} + Z_s}, \qquad
\mathrm{RL}_p = -20\log_{10}|\Gamma_p|.
\end{equation}
At nominal conditions ($Z_s = 50 + j0\,\Omega$, $P_{\mathrm{av}}=-15$~dBm),
the static optimal capacitance is $C_{\mathrm{static}} = @@STATIC_CAP@@$~pF.
All simulation scripts, \texttt{ngspice} netlists, and C99 firmware are
archived for reproducibility.\footnote{Code repository:
\url{https://github.com/aadinarayanank/tinyml-aimn-245ghz} (replace with an
anonymized Zenodo artifact link if submitted under double-blind review).}

\section{Dataset, Division-Free Features, and Validation}

\subsection{Parametric Dataset and Grouped Cross-Validation}

We evaluated 5,000 detuned operating conditions spanning
$R_s \in [10, 100]\,\Omega$, $X_s \in [-50, +50]\,\Omega$, and
$P_{\mathrm{av}} \in [-30, 0]$~dBm across all 32 varactor states (160,000
nonlinear evaluations), assigning component tolerances ($\sigma_L = 2\%$,
$\sigma_Q = 8\%$, $\sigma_{C_{\mathrm{rect}}} = 5\%$) across 250 independent
hardware groups. Every ADC reading injects $2\%$ relative noise, $0.8$~mV
thermal noise, and 12-bit quantization ($V_{\mathrm{FS}} = 3.3$~V,
$1~\mathrm{LSB} = 0.806$~mV). The ground-truth target maximizes delivered DC
power:
\begin{equation}
C^\star = \arg\max_{C \in \mathcal{C}} P_{\mathrm{DC}}(C).
\end{equation}
Fig.~\ref{fig:coverage} depicts the impedance space and nonlinear power
dependence of $C^\star$. All models are evaluated via 5-fold grouped
cross-validation (\texttt{GroupKFold}), ensuring zero hardware-group overlap
between training and testing.

\begin{figure}[t]
    \centering
    \includegraphics[width=\columnwidth]{../figures/fig3_dataset_coverage.pdf}
    \caption{Simulated dataset coverage across 5,000 detuned operating
    conditions and dependence of optimal capacitance $C^\star$ on impedance
    and RF power.}
    \label{fig:coverage}
\end{figure}

\subsection{Scale-Invariant Features and Division-Free Q15 Splits}

Given 12-bit integer probe codes $(a_1, a_2, a_3) \in [0, 4095]$, the model
uses three scale-invariant normalized ratios (with $\epsilon = 1$~LSB) plus
the peak code proxy:
\begin{align}
g_1 &= \frac{a_2 - a_1}{a_1 + a_2 + 1}, &
g_2 &= \frac{a_3 - a_2}{a_2 + a_3 + 1}, \\
g_3 &= \frac{a_3 - a_1}{a_1 + a_3 + 1}, &
g_4 &= \max(a_1, a_2, a_3).
\end{align}
Although $g_3$ is algebraically redundant with $(g_1, g_2)$ as
$\epsilon \to 0$ (via $(1+g_3)/(1-g_3) = \frac{1+g_1}{1-g_1}\frac{1+g_2}{1-g_2}$),
retaining $g_3$ gives axis-aligned Decision Trees \cite{breiman1984} direct
low-to-high pairwise splits at shallower depth.

Critically, ARM Cortex-M0+ cores (ARMv6-M) lack hardware integer/floating-point
divide instructions (\texttt{SDIV}/\texttt{UDIV}), meaning three software
floating-point divisions can alone exceed 300~cycles and pull in kilobytes of
\texttt{libgcc} routines. Because every denominator satisfies
$a_j + a_k + 1 \ge 1 > 0$, each tree split $g_m \le \tau$ is reformulated
exactly via Q15 integer cross-multiplication with zero divisions:
\begin{equation}
(a_k - a_j) \ll 15 \;\le\; \lfloor 32768\,\tau \rfloor \cdot (a_j + a_k + 1).
\label{eq:q15split}
\end{equation}
Since $|a_k - a_j| \le 4095$ and $a_j + a_k + 1 \le 8191$, both sides remain
strictly bounded within 32-bit signed integers ($< 2.7 \times 10^8 < 2^{31}$),
executing via a single-cycle \texttt{MULS} instruction. Physical accuracy is
evaluated by relative DC-power regret:
\begin{equation}
r_i = \frac{P_{\mathrm{DC}}(C_i^\star) - P_{\mathrm{DC}}(\hat{C}_i)}
           {P_{\mathrm{DC}}(C_i^\star)}.
\label{eq:regret}
\end{equation}

\section{Results and Cortex-M0+ Profiling}

\subsection{Theorem~1 Verification and Fair Benchmark Comparison}

To avoid a handicapped iterative baseline, both P\&O comparators start from
the nominal match $C_{\mathrm{static}}$ (not a random state), use a step size
of $\pm 1$ DAC state and a noise hysteresis of $h = 2$~LSB ($1.6$~mV), probe
$+1$ first while climbing until $V_{\mathrm{next}} \le V_{\mathrm{curr}} + h$
(stepping back one state to the peak), and test $-1$ from $C_{\mathrm{static}}$
if $+1$ fails. We evaluate both standard 1-sample P\&O and a noise-suppressed
4-sample-averaged P\&O ($K = 4$ ADC reads per step).

\begin{figure}[t]
    \centering
    \includegraphics[width=\columnwidth]{../figures/fig4_theorem1_regret.pdf}
    \caption{Out-of-fold verification of Theorem~1 (5,000 samples): (a)
    single-state coupler failure, (b) 3-probe Q15 Decision Tree recovery, and
    (c) cumulative distribution of physical DC-power regret.}
    \label{fig:thm1}
\end{figure}

Fig.~\ref{fig:thm1} and Table~\ref{tab:bench} confirm Theorem~1: single-state
$50\,\Omega$ coupler sensing collapses to $R^2 = @@CPLR_R2@@$ and
@@CPLR_P95@@\% 95th-percentile regret, whereas 3-probe sensing lifts the
depth-5 Decision Tree to $R^2 = @@DT_R2@@ \pm @@DT_R2_STD@@$,
MAE $= @@DT_MAE@@ \pm @@DT_MAE_STD@@$~pF, and @@DT_P95@@\% 95th-percentile
regret across unseen device groups.

\begin{table*}[t]
\caption{Five-Fold Grouped Cross-Validation Benchmark on Unseen Component Groups (Mean $\pm$ Std; $^*$Compiled Cortex-M0+ Values)}
\label{tab:bench}
\centering
\footnotesize
\setlength{\tabcolsep}{4.2pt}
\sbox{\tblbox}{%
\begin{tabular}{lccccccc}
\toprule
Method & $R^2$ & MAE & Med. Reg. & P95 Reg. & Mean PCE & Flash & Cycles \\
 & & (pF) & (\%) & (\%) & (\%) & (bytes) & (max/est.) \\
\midrule
@@TABLE1_ROWS@@
\bottomrule
\end{tabular}%
}%
\ifdim\wd\tblbox>\textwidth\resizebox{\textwidth}{!}{\usebox{\tblbox}}\else\usebox{\tblbox}\fi
\end{table*}

\emph{Decision Tree vs.\ 4D LUT:} Although the 6-bin/axis Q15 4D LUT achieves
similar mean PCE (@@LUT_PCE@@\% vs.\ @@DT_PCE@@\%) and comparable cycle count
(@@LUT_MAX_CYC@@ vs.\ @@DT_MAX_CYC@@), the depth-5 Decision Tree is strongly
preferable for embedded deployment (Fig.~\ref{fig:models}): it requires
@@LUT_FLASH_RATIO@@$\times$ less compiled Flash (@@DT_OBJ_FLASH@@~B vs.\
@@LUT_OBJ_FLASH@@~B), yields higher $R^2$ (@@DT_R2@@ vs.\ @@LUT_R2@@) and
lower MAE (@@DT_MAE@@ vs.\ @@LUT_MAE@@~pF) on unseen tolerances due to
adaptive hierarchical splitting rather than sparse quantile hyper-rectangles,
and scales without exponential blow-up ($O(2^D)$ vs.\ $O(b^d)$) if extra
inputs such as temperature or a second varactor are introduced. Random Forest
and RBF-SVR slightly reduce MAE but exceed microwatt Flash and cycle budgets
by more than an order of magnitude.

\begin{figure}[t]
    \centering
    \includegraphics[width=\columnwidth]{../figures/fig5_models_residuals.pdf}
    \caption{(a) Capacitance MAE, (b) Flash footprint (compiled for DT/LUT,
    analytical for RF/SVR), and (c) out-of-fold DT residuals versus RF power.}
    \label{fig:models}
\end{figure}

\subsection{RF Resonance Recovery and Sensor-Noise Robustness}

Under severe detuning ($Z_s = 25 - j40\,\Omega$, $P_{\mathrm{av}} = -10$~dBm),
Fig.~\ref{fig:smith} shows the static $50\,\Omega$ matcher degrading to
$@@REP_S11_STAT@@$~dB conjugate reflection and @@REP_PCE_STAT@@\% PCE
(transient \texttt{ngspice}: @@REP_SP_STAT@@\%). Executing the 3-probe Q15
Decision Tree selects $\hat{C} = @@REP_CAP_DT@@$~pF, shifting $Z_{\mathrm{in}}$
along the 1-DOF varactor arc toward $Z_s^*$, deepening conjugate return loss
to $@@REP_S11_DT@@$~dB at $2.45$~GHz, and restoring PCE to @@REP_PCE_DT@@\%
(exhaustive optimum: @@REP_PCE_OPT@@\%; transient \texttt{ngspice}:
@@REP_SP_DT@@\%).

Across all 5,000 out-of-fold operating points, 3-probe TinyML outperformed
the static $50\,\Omega$ matcher in @@IMPROVED_PCT@@\% of cases, raising
median PCE from @@MED_STAT_PCE@@\% to @@MED_DT_PCE@@\% (exhaustive optimum:
@@MED_OPT_PCE@@\%) and median conjugate return loss from @@MED_STAT_RL@@~dB
to @@MED_DT_RL@@~dB. Fig.~\ref{fig:pce_rob}(a) confirms close tracking of the
exhaustive optimum over the 30~dB dynamic range, while Fig.~\ref{fig:pce_rob}(b)
shows that 3-probe TinyML maintains substantially lower tail regret than
1-sample P\&O---and matches or outperforms 4-sample-averaged P\&O---as sensor
noise scales up to $5\times$ nominal.

\begin{figure}[t]
    \centering
    \includegraphics[width=\columnwidth]{../figures/fig6_smith_resonance.pdf}
    \caption{Representative severe detuning ($Z_s = 25 - j40\,\Omega$,
    $P_{\mathrm{av}} = -10$~dBm): (a) 1-DOF Smith-chart arc toward $Z_s^*$
    and (b) conjugate power-wave return loss across 2.0--2.9~GHz.}
    \label{fig:smith}
\end{figure}

\begin{figure}[t]
    \centering
    \includegraphics[width=\columnwidth]{../figures/fig7_pce_robustness.pdf}
    \caption{(a) Median out-of-fold system PCE versus available RF power and
    (b) 95th-percentile DC-power regret under scaled sensor noise.}
    \label{fig:pce_rob}
\end{figure}

\subsection{Compiled Cortex-M0+ Profiling and Energy Budget}

Table~\ref{tab:fw} reports exact compiled measurements produced by
\texttt{arm-none-eabi-gcc 13.2.1} (\texttt{-mcpu=cortex-m0plus -mthumb -Os
-Wl,--gc-sections}) assuming a single-cycle \texttt{MULS} Cortex-M0+ core
(ARMv6-M TRM Table~3-1 instruction cycle timings). Host C99 verification
across all 1,000 Fold-0 test vectors confirmed @@Q15_MATCH@@\% bit-exact
state agreement with the Python floating-point tree. Eliminating the three
software divisions via \eqref{eq:q15split} cuts linked Flash by
@@FLT_FLASH_RATIO@@$\times$ (@@DT_LINK_FLASH@@~B vs.\ @@FLT_LINK_FLASH@@~B,
removing \texttt{\_\_aeabi\_fdiv} and soft-float helpers) and reduces
worst-case inference from $\approx @@FLT_MAX_CYC@@$~cycles to exactly
@@DT_MAX_CYC@@~cycles (minimum @@DT_MIN_CYC@@~cycles, $0$~B static RAM).

\begin{table}[t]
\caption{Compiled ARM Cortex-M0+ Firmware \& Energy Comparison (\texttt{gcc 13.2.1 -Os})}
\label{tab:fw}
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\sbox{\tblbox}{%
\begin{tabular}{lcccc}
\toprule
Controller & Obj./Linked & Cycles & Comp. & Total \\
 & Flash (B) & (min--max) & (nJ) & (nJ) \\
\midrule
\textbf{3-Probe Q15 DT} & \textbf{@@DT_OBJ_FLASH@@ / @@DT_LINK_FLASH@@} & \textbf{@@DT_MIN_CYC@@--@@DT_MAX_CYC@@} & \textbf{@@DT_COMP_E@@} & \textbf{@@DT_E@@} \\
3-Probe Float DT & @@FLT_OBJ_FLASH@@ / @@FLT_LINK_FLASH@@ & $\approx$@@FLT_MAX_CYC@@ & @@FLT_COMP_E@@ & @@FLT_E@@ \\
3-Probe Q15 4D LUT & @@LUT_OBJ_FLASH@@ / @@LUT_LINK_FLASH@@ & @@LUT_MIN_CYC@@--@@LUT_MAX_CYC@@ & @@LUT_COMP_E@@ & @@LUT_E@@ \\
P\&O (1-Sample, est.) & 180 / -- & @@PO1_CYC@@ & @@PO1_COMP_E@@ & @@PO1_E@@ \\
P\&O (4-Sample, est.) & 180 / -- & @@PO4_CYC@@ & @@PO4_COMP_E@@ & @@PO4_E@@ \\
\bottomrule
\end{tabular}%
}%
\ifdim\wd\tblbox>\columnwidth\resizebox{\columnwidth}{!}{\usebox{\tblbox}}\else\usebox{\tblbox}\fi
\end{table}

Total tuning energy is modeled at $1.8$~V, $60\,\mu\mathrm{A}$/MHz
($0.108$~nJ/cycle) with wake-up ($E_{\mathrm{wake}} = 3.0$~nJ), capacitive
charge-pump startup ($E_{\mathrm{cp}} = 4.0$~nJ, $\eta_{\mathrm{cp}} = 60\%$),
12-bit ADC reads ($E_{\mathrm{ADC}} = 2.0$~nJ/sample), DAC updates
($E_{\mathrm{DAC}} = 1.5$~nJ), and varactor transitions
($E_{\mathrm{bias}} = 2.0$~nJ including $C_{\mathrm{eq}} = 150$~pF capacitive
charging and pump switching):
\begin{equation}
E_{\mathrm{tot}} = E_{\mathrm{wake}} + E_{\mathrm{cp}} + N_s E_{\mathrm{ADC}}
+ E_{\mathrm{comp}} + N_t(E_{\mathrm{DAC}} + E_{\mathrm{bias}}) + E_{\mathrm{ver}}.
\end{equation}
Fig.~\ref{fig:energy}(a) shows that the 3-probe Q15 Decision Tree requires an
estimated @@DT_E@@~nJ per tuning event---@@PO1_RATIO@@$\times$ lower than
1-sample P\&O (@@PO1_E@@~nJ, mean @@PO1_RD@@ ADC reads), @@PO4_RATIO@@$\times$
lower than 4-sample-averaged P\&O (@@PO4_E@@~nJ, mean @@PO4_RD@@ reads), and
@@SWP_RATIO@@$\times$ lower than a 32-state sweep (@@SWP_E@@~nJ). The median
break-even duration $t_{\mathrm{BE}} = E_{\mathrm{tot}} /
(P_{\mathrm{DC,DT}} - P_{\mathrm{DC,static}})$ across positive-gain cases is
@@MED_BE_MS@@~ms (Fig.~\ref{fig:energy}(b)).

\begin{figure}[t]
    \centering
    \includegraphics[width=\columnwidth]{../figures/fig8_energy_breakeven.pdf}
    \caption{(a) Itemized control-energy budget (including wake-up and
    charge-pump startup) and (b) median break-even time versus RF input power.}
    \label{fig:energy}
\end{figure}

\section{Limitations and Future Hardware Validation}

Although calibrated against \texttt{ngspice} HSMS-2850 diode models and
compiled with \texttt{arm-none-eabi-gcc}, this study has four explicit
boundaries: (1)~microstrip PCB parasitics, inductor self-resonance, package
bondwires, and temperature drift are excluded; (2)~peripheral energy figures
($E_{\mathrm{ADC}}, E_{\mathrm{DAC}}, E_{\mathrm{cp}}$) are datasheet-based
estimates rather than shunt-resistor current measurements, and continuous
DAC/charge-pump hold leakage (typically $10$--$50$~nW) must be budgeted
separately near $-30$~dBm; (3)~cycle counts are derived from static ARMv6-M
disassembly rather than hardware DWT/oscilloscope tracing; and (4)~probe
dwell time at $-30$~dBm requires experimental verification on the physical
diode-isolated sense node. Future work will fabricate the 2.45-GHz board,
measure conjugate return loss and PCE on a calibrated VNA/signal-generator
bench, and profile live MCU power on a Cortex-M0+ microcontroller.

\section{Conclusion}

We proved analytically and verified numerically that single-state directional
couplers cannot observe receiver-side antenna detuning under unknown RF power.
Replacing the RF coupler with conditioning-selected 3-state normalized DC
probing and a division-free Q15 Decision Tree compiled for ARM Cortex-M0+
restores observability, achieves $R^2 = @@DT_R2@@ \pm @@DT_R2_STD@@$ across
5,000 SPICE-calibrated detuned conditions in @@DT_OBJ_FLASH@@~bytes and
@@DT_MAX_CYC@@~cycles, and reduces estimated tuning energy by
@@PO1_RATIO@@--@@PO4_RATIO@@$\times$ versus fair directional P\&O baselines.

\begin{thebibliography}{25}

\bibitem{paradiso2005}
J. A. Paradiso and T. Starner, ``Energy scavenging for mobile and wireless
electronics,'' \emph{IEEE Pervasive Comput.}, vol. 4, no. 1, pp. 18--27,
Jan.--Mar. 2005.

\bibitem{visser2013}
H. J. Visser and R. J. M. Vullers, ``RF energy harvesting and transport for
wireless sensor network applications: Principles and requirements,''
\emph{Proc. IEEE}, vol. 101, no. 6, pp. 1410--1423, Jun. 2013.

\bibitem{hemour2014}
S. Hemour and K. Wu, ``Radio-frequency rectifier for electromagnetic energy
harvesting: Development path and future outlook,'' \emph{Proc. IEEE}, vol.
102, no. 11, pp. 1667--1691, Nov. 2014.

\bibitem{shieh2018}
S. Shieh and M. Kamarei, ``Transient input impedance modeling of rectifiers
for RF energy harvesting applications,'' \emph{IEEE Trans. Circuits Syst. II,
Exp. Briefs}, vol. 65, no. 3, pp. 311--315, Mar. 2018.

\bibitem{grosinger2025}
J. Grosinger, ``What's your take on chips? Chip impedance measurement
practice for RF energy harvesting,'' \emph{IEEE Microw. Mag.}, vol. 26,
no. 4, pp. 76--82, Apr. 2025.

\bibitem{mohan2021}
A. Mohan and S. Mondal, ``An impedance matching strategy for micro-scale RF
energy harvesting systems,'' \emph{IEEE Trans. Circuits Syst. II, Exp.
Briefs}, vol. 68, no. 4, pp. 1458--1462, Apr. 2021.

\bibitem{kim2024}
S.-J. Kim, S. Kim, J.-H. Lee, and J.-W. Yu, ``A compact RF energy harvesting
system with an improved impedance matching network,'' \emph{IEEE Antennas
Wireless Propag. Lett.}, vol. 23, no. 1, pp. 289--293, Jan. 2024.

\bibitem{lauder2020}
D. Lauder and Y. Sun, ``Design considerations of antennas and adaptive
impedance matching networks for RF energy harvesting,'' in \emph{Proc. Eur.
Conf. Circuit Theory Design (ECCTD)}, Sep. 2020, pp. 1--4.

\bibitem{huang2020}
Z. Huang, L. Wang, Y. Zhang, and R. Liu, ``Design of WPT RF power supply
based on dual directional coupler and capacitor array impedance matching
network,'' \emph{IEEE Access}, vol. 8, pp. 68209--68218, 2020.

\bibitem{rezayat2019}
S. Rezayat \emph{et al.}, ``Real-time amplifier load-impedance optimization
for adaptive radar transmitters using a nonlinear tunable varactor matching
network,'' \emph{IEEE Trans. Aerosp. Electron. Syst.}, vol. 55, no. 1,
pp. 160--169, Feb. 2019.

\bibitem{deoliveira2023}
T. C. De-Oliveira, A. G. Girardi, P. C. C. de Aguirre, and
L. Compassi-Severo, ``A 915-MHz RF-EH with varactor-based adaptive impedance
matching for ULV batteryless devices,'' in \emph{Proc. Argentine Conf.
Electron. (CAE)}, Mar. 2023, pp. 112--116.

\bibitem{ozbek2024}
B. \"Ozbek, J. Ge, P. Feng, and T. G. Constandinou, ``An adaptive impedance
matching system with absolute peak detection for RF energy harvesting,'' in
\emph{Proc. IEEE Biomed. Circuits Syst. Conf. (BioCAS)}, Oct. 2024, pp. 1--5.

\bibitem{palesa2022}
G. Palesa, S. Baba, S. Bachman, and A. Gieraltowski, ``Iterative learning
control for impedance matching network,'' in \emph{Proc. 24th Int. Microw.
Radar Conf. (MIKON)}, Sep. 2022, pp. 1--5.

\bibitem{cheng2025}
W. Cheng, L. Chen, and W. Wang, ``A time--frequency domain adaptive impedance
matching approach based on deep neural network,'' \emph{IEEE Antennas
Wireless Propag. Lett.}, vol. 24, no. 1, pp. 202--206, Jan. 2025.

\bibitem{romerolopera2023}
J. Romero Lopera \emph{et al.}, ``Adaptive NFC WPT system implementing neural
network-based impedance matching with bypass functionality,'' in \emph{Proc.
IEEE/MTT-S Int. Microw. Symp. (IMS)}, Jun. 2023, pp. 879--882.

\bibitem{hasan2023}
M. M. Hasan and M. Cheffena, ``Adaptive antenna impedance matching using
low-complexity shallow learning model,'' \emph{IEEE Access}, vol. 11,
pp. 74101--74111, 2023.

\bibitem{warden2019}
P. Warden and D. Situnayake, \emph{TinyML: Machine Learning with TensorFlow
Lite on Arduino and Ultra-Low-Power Microcontrollers}. Sebastopol, CA, USA:
O'Reilly Media, 2019.

\bibitem{kurokawa1965}
K. Kurokawa, ``Power waves and the scattering matrix,'' \emph{IEEE Trans.
Microw. Theory Techn.}, vol. 13, no. 2, pp. 194--202, Mar. 1965.

\bibitem{pozar2011}
D. M. Pozar, \emph{Microwave Engineering}, 4th ed. Hoboken, NJ, USA: Wiley,
2011.

\bibitem{broadcom_hsms285x}
Broadcom Inc., ``HSMS-285x Series: Surface Mount Zero Bias Schottky Detector
Diodes,'' Data Sheet AV02-1377EN, 2018.

\bibitem{breiman1984}
L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone,
\emph{Classification and Regression Trees}. Belmont, CA, USA: Wadsworth,
1984.

\end{thebibliography}

\end{document}
"""

def fmt_sci_tex(val):
    s = f"{max(val, 1e-7):.1e}"
    mant, exp = s.split("e")
    return f"{mant} \\times 10^{{{int(exp)}}}"

repl = {
    "@@TABLE1_ROWS@@": table1_rows,
    "@@VAL_MAE@@": f"{val_pce_mae:.2f}",
    "@@VAL_R2@@": f"{val_pce_r2:.4f}",
    "@@R_MIN@@": f"{R_MIN:.1f}",
    "@@R_SPAN@@": f"{R_MAX - R_MIN:.1f}",
    "@@P_R0@@": f"{P_R0:.2f}",
    "@@S_R@@": f"{S_R:.2f}",
    "@@C_MIN@@": f"{C_MIN_PF:.3f}",
    "@@C_SPAN@@": f"{C_MAX_PF - C_MIN_PF:.3f}",
    "@@P_C0@@": f"{P_C0:.2f}",
    "@@S_C@@": f"{S_C:.2f}",
    "@@ETA_MAX@@": f"{ETA_MAX:.3f}",
    "@@P_E0@@": f"{P_E0:.2f}",
    "@@S_E@@": f"{S_E:.2f}",
    "@@R2_R@@": f"{fit_r_r2:.4f}",
    "@@R2_C@@": f"{fit_c_r2:.4f}",
    "@@R2_E@@": f"{fit_e_r2:.4f}",
    "@@SOLVER_RES@@": fmt_sci_tex(sim["max_res"]),
    "@@CP1@@": f"{PROBE_CAPS_PF[0]:.2f}",
    "@@CP2@@": f"{PROBE_CAPS_PF[1]:.2f}",
    "@@CP3@@": f"{PROBE_CAPS_PF[2]:.2f}",
    "@@STATIC_CAP@@": f"{STATIC_CAP_PF:.2f}",
    "@@DT_R2@@": f"{dt_row['r2_mean']:.3f}",
    "@@DT_R2_STD@@": f"{dt_row['r2_std']:.3f}",
    "@@DT_MAE@@": f"{dt_row['mae_pf_mean']:.3f}",
    "@@DT_MAE_STD@@": f"{dt_row['mae_pf_std']:.3f}",
    "@@DT_P95@@": f"{dt_row['p95_regret_pct']:.2f}",
    "@@DT_PCE@@": f"{dt_row['mean_pce_pct']:.2f}",
    "@@CPLR_R2@@": f"{cplr_row['r2_mean']:.3f}",
    "@@CPLR_P95@@": f"{cplr_row['p95_regret_pct']:.2f}",
    "@@LUT_R2@@": f"{lut_row['r2_mean']:.3f}",
    "@@LUT_MAE@@": f"{lut_row['mae_pf_mean']:.3f}",
    "@@LUT_PCE@@": f"{lut_row['mean_pce_pct']:.2f}",
    "@@DT_OBJ_FLASH@@": f"{prof_dt_q15['obj_flash_bytes']:,}",
    "@@DT_LINK_FLASH@@": f"{prof_dt_q15['linked_flash_bytes']:,}",
    "@@DT_MIN_CYC@@": f"{prof_dt_q15['min_cycles']}",
    "@@DT_MAX_CYC@@": f"{prof_dt_q15['max_cycles']}",
    "@@FLT_OBJ_FLASH@@": f"{prof_dt_flt['obj_flash_bytes']:,}",
    "@@FLT_LINK_FLASH@@": f"{prof_dt_flt['linked_flash_bytes']:,}",
    "@@FLT_MAX_CYC@@": f"{flt_est_max_cyc}",
    "@@LUT_OBJ_FLASH@@": f"{prof_lut_q15['obj_flash_bytes']:,}",
    "@@LUT_LINK_FLASH@@": f"{prof_lut_q15['linked_flash_bytes']:,}",
    "@@LUT_MIN_CYC@@": f"{prof_lut_q15['min_cycles']}",
    "@@LUT_MAX_CYC@@": f"{prof_lut_q15['max_cycles']}",
    "@@LUT_FLASH_RATIO@@": f"{lut_flash_ratio:.1f}",
    "@@FLT_FLASH_RATIO@@": f"{flt_flash_ratio:.1f}",
    "@@Q15_MATCH@@": f"{q15_match_pct:.1f}",
    "@@DT_COMP_E@@": f"{prof_dt_q15['max_cycles'] * NJ_PER_CYCLE:.1f}",
    "@@FLT_COMP_E@@": f"{flt_est_max_cyc * NJ_PER_CYCLE:.1f}",
    "@@LUT_COMP_E@@": f"{prof_lut_q15['max_cycles'] * NJ_PER_CYCLE:.1f}",
    "@@PO1_CYC@@": f"{int(po1_row['cycles'])}",
    "@@PO4_CYC@@": f"{int(po4_row['cycles'])}",
    "@@PO1_COMP_E@@": f"{float(po1_row['cycles']) * NJ_PER_CYCLE:.1f}",
    "@@PO4_COMP_E@@": f"{float(po4_row['cycles']) * NJ_PER_CYCLE:.1f}",
    "@@DT_E@@": f"{dt_e_nj:.1f}",
    "@@FLT_E@@": f"{flt_e_nj:.1f}",
    "@@LUT_E@@": f"{lut_e_nj:.1f}",
    "@@PO1_E@@": f"{po1_e_nj:.1f}",
    "@@PO4_E@@": f"{po4_e_nj:.1f}",
    "@@SWP_E@@": f"{swp_e_nj:.1f}",
    "@@PO1_RATIO@@": f"{po1_ratio:.1f}",
    "@@PO4_RATIO@@": f"{po4_ratio:.1f}",
    "@@SWP_RATIO@@": f"{swp_ratio:.1f}",
    "@@PO1_RD@@": f"{po1_rd:.1f}",
    "@@PO4_RD@@": f"{po4_rd:.1f}",
    "@@REP_S11_STAT@@": f"{rep_s11_stat:.1f}",
    "@@REP_S11_DT@@": f"{rep_s11_dt:.1f}",
    "@@REP_PCE_STAT@@": f"{rep_pce_stat:.1f}",
    "@@REP_PCE_DT@@": f"{rep_pce_dt:.1f}",
    "@@REP_PCE_OPT@@": f"{rep_pce_opt:.1f}",
    "@@REP_SP_STAT@@": f"{rep_sp_static_pce:.1f}",
    "@@REP_SP_DT@@": f"{rep_sp_dt_pce:.1f}",
    "@@REP_CAP_DT@@": f"{CAP_STATES_PF[rep_dt_st]:.2f}",
    "@@IMPROVED_PCT@@": f"{frac_imp:.1f}",
    "@@MED_STAT_PCE@@": f"{med_stat_pce:.2f}",
    "@@MED_DT_PCE@@": f"{med_dt_pce:.2f}",
    "@@MED_OPT_PCE@@": f"{med_opt_pce:.2f}",
    "@@MED_STAT_RL@@": f"{med_stat_rl:.2f}",
    "@@MED_DT_RL@@": f"{med_dt_rl:.2f}",
    "@@MED_BE_MS@@": f"{med_be_ms:.1f}"
}

for k, v in repl.items():
    latex = latex.replace(k, v)
assert "@@" not in latex, "Unreplaced placeholder detected!"

tex_path = PAPER_DIR / "main.tex"
tex_path.write_text(latex)

subprocess.run(["latexmk", "-C", "main.tex"], cwd=PAPER_DIR, capture_output=True)
proc = subprocess.run(
    ["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"],
    cwd=PAPER_DIR, capture_output=True, text=True
)

log_text = (PAPER_DIR / "main.log").read_text(errors="ignore")
errs = [l for l in log_text.splitlines() if l.startswith("!")]
ovf = [l for l in log_text.splitlines() if "Overfull \\hbox" in l]
pgs = [l for l in log_text.splitlines() if "Output written on main.pdf" in l]

print("\n=== FINAL BUILD DIAGNOSTICS ===")
print("LaTeX errors:", len(errs))
if errs:
    print("\n".join(errs[:15]))
print("Overfull hbox warnings:", len(ovf))
print("PDF status:", pgs[-1] if pgs else "BUILD FAILED")

src_pdf = PAPER_DIR / "main.pdf"
if src_pdf.exists():
    dst_pdf = PAPER_DIR / "paper_ieee_submission.pdf"
    dst_pdf.write_bytes(src_pdf.read_bytes())
    print("Saved:", dst_pdf)
