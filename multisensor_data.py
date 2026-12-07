#!/usr/bin/env python3
"""
multisensor_data.py -- mock forward model + dataset generator (plan phases 1-2)

Unknowns  : T (deg C), E = UV irradiance (W/m^2), B (T)
Sensors   : temperature (diode-connected pMOS), UV (photodiode + TIA), Hall (plate + amp)
Chain     : physics -> readout volts -> noise + process variation -> ADC -> codes

Every coefficient is an ASSUMED general relation (see CFG).  Values marked [paper] are
anchored to the three reference papers; everything else is a placeholder to be replaced.

    python multisensor_data.py generate [--out DIR] [--bits 12] [--seed 7] [--hall-offset compensated|raw]
    python multisensor_data.py feasibility
"""
import argparse
import json
import os
import numpy as np

K_B = 8.617333e-5  # eV/K

CFG = dict(
    # operating ranges
    T_min=25.0, T_max=500.0, E_min=0.0, E_max=100.0, B_min=-0.5, B_max=0.5,
    # temperature channel: diode-connected pMOS
    vt0=0.30, s_t=4.35e-3,            # [paper] 4.35 mV/C
    bow=116.0,                        # curvature giving linear-fit R^2 ~ 0.996 [paper]
    a_uv=0.02, a_b=2.0,               # ASSUMED cross terms: C per W/m^2 (heating), C per T^2
    t_off_sd=5e-3, t_gain_sd=0.01, t_noise=0.5e-3,
    # UV channel
    s_uv=0.25e-9,                     # A per W/m^2 -> 25 nA at 100 W/m^2 [paper: ~19-24 nA under lamp]
    kappa_T=2e-4, beta_B=0.10,        # ASSUMED: responsivity per C, B^2 suppression per T^2
    i_d0=30e-12, ea=0.25, dark_sd=0.2,  # [paper] ~30 pA dark at RT; activation energy ASSUMED
    rf=50e6, rf_sd=0.01, u_gain_sd=0.03, u_off_sd=2e-3, u_noise_i=20e-12,
    u_bias=0.02,                      # ASSUMED 20 mV output bias so a unipolar ADC never clips at E = 0
    # Hall channel (constant-current bias)
    ib=1e-3, si0=48.0, si_inf=24.5, si_tau=110.0,   # [paper] 48 V/AT at RT -> ~25 V/AT at 500 C
    g_e=1e-3,                                        # ASSUMED UV gain per W/m^2
    amp_gain=40.0, amp_gain_sd=0.01, h_gain_sd=0.05, v_mid=1.65,   # [paper] ~5% sensitivity spread
    h_off_sd=0.25e-3, h_drift_sd=0.5e-6,             # residual offset after spinning-current (ASSUMED)
    h_amp_noise=3e-6, det_rt=60e-6, det_hot=150e-6, bw=10.0,       # [paper] 60 -> 150 uT/rtHz at 1 Hz
    # ADC
    vref=3.3, bits=12, adc_gain_sd=1e-3, adc_off_sd=0.8e-3, adc_inl=0.8e-3, adc_noise=0.4e-3,
)
RAW_HALL = dict(h_off_sd=3e-3, h_drift_sd=4e-6)      # no offset compensation [paper: few-mV offsets]
DEV_KEYS = ["t_off", "t_gain", "u_gain", "rf", "dark", "u_off", "h_gain", "h_off", "h_drift", "amp"]


# ---------------------------------------------------------------- forward model
def dev_sd(c):
    return dict(t_off=c["t_off_sd"], t_gain=c["t_gain_sd"], u_gain=c["u_gain_sd"], rf=c["rf_sd"],
                dark=c["dark_sd"], u_off=c["u_off_sd"], h_gain=c["h_gain_sd"], h_off=c["h_off_sd"],
                h_drift=c["h_drift_sd"], amp=c["amp_gain_sd"])


def draw_dev(n, c, rng):
    return {k: rng.normal(0.0, s, n) for k, s in dev_sd(c).items()}


def nominal_dev(n):
    return {k: np.zeros(n) for k in DEV_KEYS}


def hall_si(T, c):
    """Current-related sensitivity S_I(T) in V/(A*T)."""
    return c["si_inf"] + (c["si0"] - c["si_inf"]) * np.exp(-(T - 25.0) / c["si_tau"])


def analog(T, E, B, d, c):
    """Noise-free readout voltages (vT, vU, vH) for one device instance d."""
    x = (T - c["T_min"]) / (c["T_max"] - c["T_min"])
    t_eff = (T - 25.0) + c["bow"] * x * (1 - x) + c["a_uv"] * E + c["a_b"] * B ** 2
    vT = c["vt0"] + d["t_off"] + c["s_t"] * (1 + d["t_gain"]) * t_eff

    TK = T + 273.15
    i_ph = c["s_uv"] * (1 + d["u_gain"]) * E * (1 + c["kappa_T"] * (T - 25.0)) * (1 - c["beta_B"] * B ** 2)
    i_dk = c["i_d0"] * np.exp(d["dark"]) * np.exp(c["ea"] / K_B * (1 / 298.15 - 1 / TK))
    vU = c["rf"] * (1 + d["rf"]) * (i_ph + i_dk) + d["u_off"] + c["u_bias"]

    vh_in = (c["ib"] * hall_si(T, c) * (1 + d["h_gain"]) * B * (1 + c["g_e"] * E)
             + d["h_off"] + d["h_drift"] * (T - 25.0))
    vH = c["v_mid"] + c["amp_gain"] * (1 + d["amp"]) * vh_in
    return vT, vU, vH


def node_noise(T, c):
    """1-sigma readout noise (volts) per channel."""
    sT = c["t_noise"] * np.ones_like(T)
    sU = c["rf"] * c["u_noise_i"] * np.ones_like(T)
    det = c["det_rt"] + (c["det_hot"] - c["det_rt"]) * (T - 25.0) / (c["T_max"] - 25.0)
    sB = det * np.sqrt(c["bw"])
    sH = c["amp_gain"] * np.sqrt((c["ib"] * hall_si(T, c) * sB) ** 2 + c["h_amp_noise"] ** 2)
    return sT, sU, sH


def adc_front(v, rng, c):
    """ADC analog non-idealities (gain, offset, INL, noise) before quantization."""
    n = v.shape[0]
    g = 1 + rng.normal(0, c["adc_gain_sd"], (n, 3))
    o = rng.normal(0, c["adc_off_sd"], (n, 3))
    inl = rng.uniform(-c["adc_inl"], c["adc_inl"], (n, 3))
    nz = rng.normal(0, c["adc_noise"], (n, 3))
    return np.clip(v * g + o + inl * np.sin(np.pi * v / c["vref"]) + nz, 0.0, c["vref"])


def quantize(v, bits, vref):
    lsb = vref / 2 ** bits
    return np.clip(np.rint(v / lsb), 0, 2 ** bits - 1).astype(np.int32)


# ---------------------------------------------------------------- sampling and splits
def sample_space(rng, c, core_pow=15, n_edge=4000, corner_rep=200):
    from scipy.stats import qmc
    lo = np.array([c["T_min"], c["E_min"], c["B_min"]])
    hi = np.array([c["T_max"], c["E_max"], c["B_max"]])
    core = qmc.Sobol(3, scramble=True, seed=int(rng.integers(1 << 31))).random_base2(core_pow)
    edge = rng.random((n_edge, 3))
    for i in range(n_edge):                       # pin 1 or 2 coordinates at a bound
        k = int(rng.integers(1, 3))
        edge[i, rng.permutation(3)[:k]] = rng.integers(0, 2, k)
    corners = np.repeat(np.array([[a, b, d] for a in (0, 1) for b in (0, 1) for d in (0, 1)], float),
                        corner_rep, axis=0)
    u = np.vstack([core, edge, corners])
    tag = np.r_[np.zeros(len(core)), np.ones(n_edge), 2 * np.ones(len(corners))].astype(int)  # 0 core,1 edge,2 corner
    return lo + u * (hi - lo), tag


def region_id(X):
    """0 = normal; 1 = held-out temperature slab; 2 = held-out hot/bright/strong-field corner block."""
    T, E, B = X.T
    r = np.zeros(len(T), int)
    r[(T >= 300) & (T <= 350)] = 1
    r[(T >= 420) & (E >= 70) & (np.abs(B) >= 0.35)] = 2
    return r


def make_splits(region, rng):
    split = np.empty(len(region), "<U12")
    split[region > 0] = "test_holdout"
    idx = np.flatnonzero(region == 0)
    rng.shuffle(idx)
    a, b = int(0.8 * len(idx)), int(0.9 * len(idx))
    split[idx[:a]], split[idx[a:b]], split[idx[b:]] = "train", "val", "test_iid"
    return split


# ---------------------------------------------------------------- generate
def generate(out, seed=7, bits=12, hall_offset="compensated"):
    c = dict(CFG)
    c["bits"] = bits
    if hall_offset == "raw":
        c.update(RAW_HALL)
    rng = np.random.default_rng(seed)
    X, tag = sample_space(rng, c)
    T, E, B = X.T
    n = len(T)
    dev = draw_dev(n, c, rng)
    v_clean = np.column_stack(analog(T, E, B, nominal_dev(n), c))      # nominal device, no noise
    v_dev = np.column_stack(analog(T, E, B, dev, c))                   # + process variation
    sT, sU, sH = node_noise(T, c)
    v_node = v_dev + rng.normal(size=(n, 3)) * np.column_stack([sT, sU, sH])   # + readout noise
    v_pre = adc_front(v_node, rng, c)                                  # + ADC analog effects
    code = quantize(v_pre, bits, c["vref"])
    region = region_id(X)
    split = make_splits(region, rng)
    lsb = c["vref"] / 2 ** bits

    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "multisensor_dataset.npz"),
                        Y=X, v_clean=v_clean, v_node=v_node, v_pre_adc=v_pre, code=code, tag=tag,
                        region=region, split=split, cfg=json.dumps(c),
                        **{"dev_" + k: v for k, v in dev.items()})
    import pandas as pd
    df = pd.DataFrame({
        "id": np.arange(n), "split": split, "region": region, "tag": tag,
        "T_C": T, "UV_Wm2": E, "B_T": B,
        "code_T": code[:, 0], "code_UV": code[:, 1], "code_H": code[:, 2],
        "v_T": code[:, 0] * lsb, "v_UV": code[:, 1] * lsb, "v_H": code[:, 2] * lsb})
    df.to_csv(os.path.join(out, "multisensor_dataset.csv"), index=False, float_format="%.6g")

    clipped = ((v_pre <= 0) | (v_pre >= c["vref"])).any(axis=1).mean()
    print(f"samples: {n}  (core {np.sum(tag==0)}, edge {np.sum(tag==1)}, corner {np.sum(tag==2)})")
    for s in ("train", "val", "test_iid", "test_holdout"):
        print(f"  {s:13s}{np.sum(split==s):6d}")
    print(f"  holdout slab T 300-350 C: {np.sum(region==1)}   corner block: {np.sum(region==2)}")
    print(f"ADC {bits}-bit, LSB = {lsb*1e3:.3f} mV, clipped samples = {clipped*100:.2f}%")
    for name, col in zip(("v_T", "v_UV", "v_H"), v_pre.T):
        print(f"  {name:5s} range {col.min():.3f} .. {col.max():.3f} V")
    return c


# ---------------------------------------------------------------- feasibility (plan phase 1)
def feasibility(c=CFG, n=9):
    Ts, Es, Bs = (np.linspace(c["T_min"], c["T_max"], n), np.linspace(c["E_min"], c["E_max"], n),
                  np.linspace(c["B_min"], c["B_max"], n))
    G = np.array(np.meshgrid(Ts, Es, Bs, indexing="ij")).reshape(3, -1).T
    M = len(G)
    nd = nominal_dev(M)
    f = lambda X, d: np.column_stack(analog(X[:, 0], X[:, 1], X[:, 2], d, c))
    steps = [0.5, 0.1, 0.002]
    J = np.zeros((M, 3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = steps[j]
        J[:, :, j] = (f(G + e, nd) - f(G - e, nd)) / (2 * steps[j])
    Jinv = np.linalg.inv(J)
    v0 = f(G, nd)
    lsb = c["vref"] / 2 ** c["bits"]
    sT, sU, sH = node_noise(G[:, 0], c)
    var_noise = np.column_stack([sT, sU, sH]) ** 2 + c["adc_noise"] ** 2 + lsb ** 2 / 12
    var_adc = c["adc_off_sd"] ** 2 + (v0 * c["adc_gain_sd"]) ** 2
    cov_noise = np.einsum("mi,ij->mij", var_noise, np.eye(3))
    cov_dev = np.einsum("mi,ij->mij", var_adc, np.eye(3))
    for k, sd in dev_sd(c).items():                       # first-order process-variation covariance
        d = nominal_dev(M)
        d[k] = np.full(M, sd)
        dv = f(G, d) - v0
        cov_dev += np.einsum("mi,mj->mij", dv, dv)

    def sig(cov):
        """1-sigma error of (T, E, B) = sqrt(diag(Jinv @ cov @ Jinv^T))."""
        return np.sqrt(np.einsum("mik,mkl,mil->mi", Jinv, cov, Jinv))

    s_noise = sig(cov_noise)
    s_dev = sig(cov_dev)
    s_tot = sig(cov_noise + cov_dev)
    names = ["T (C)", "UV (W/m2)", "B (mT)"]
    scale = np.array([1, 1, 1e3])
    print(f"Feasibility grid: {M} nominal points, ADC {c['bits']}-bit")
    print(f"{'output':10s}{'noise-only median / max':>28s}{'process-var median / max':>28s}{'total median / max':>26s}")
    for i, nm in enumerate(names):
        a, b, t = s_noise[:, i] * scale[i], s_dev[:, i] * scale[i], s_tot[:, i] * scale[i]
        print(f"{nm:10s}{np.median(a):14.3g} /{a.max():9.3g}{np.median(b):15.3g} /{b.max():9.3g}"
              f"{np.median(t):13.3g} /{t.max():9.3g}")
    rng_half = np.array([(c["T_max"] - c["T_min"]) / 2, (c["E_max"] - c["E_min"]) / 2,
                         (c["B_max"] - c["B_min"]) / 2])
    Jn = J * rng_half[None, None, :] / np.sqrt(np.diagonal(cov_noise + cov_dev, axis1=1, axis2=2))[:, :, None]
    sv = np.linalg.svd(Jn, compute_uv=False)
    cond = sv[:, 0] / sv[:, -1]
    print(f"whitened Jacobian condition number: median {np.median(cond):.1f}, max {cond.max():.1f}")
    for i, nm in enumerate(names):
        w = np.argmax(s_tot[:, i])
        print(f"  worst {nm:10s} at T={G[w,0]:.0f} C, UV={G[w,1]:.0f} W/m2, B={G[w,2]:+.2f} T")
    return s_noise, s_dev, s_tot


def anchors(c=CFG):
    nd = nominal_dev(1)
    one = lambda T, E, B: [float(v[0]) for v in analog(np.array([T]), np.array([E]), np.array([B]), nd, c)]
    Tg = np.linspace(c["T_min"], c["T_max"], 200)
    vT = np.array(analog(Tg, 0 * Tg, 0 * Tg, nominal_dev(200), c)[0])
    p = np.polyfit(Tg, vT, 1)
    r2 = 1 - np.sum((vT - np.polyval(p, Tg)) ** 2) / np.sum((vT - vT.mean()) ** 2)
    print(f"T sensor: linear-fit slope {p[0]*1e3:.2f} mV/C [paper 4.35], R2 = {r2:.4f} [paper 0.996]")
    print(f"Hall S_I: {hall_si(25.0, c):.1f} V/AT at 25 C [paper 48], {hall_si(500.0, c):.1f} at 500 C [paper ~25]")
    i_ph = c["s_uv"] * 100
    i_dk25 = c["i_d0"]
    i_dk500 = c["i_d0"] * np.exp(c["ea"] / K_B * (1 / 298.15 - 1 / 773.15))
    print(f"UV: photocurrent at 100 W/m2 = {i_ph*1e9:.1f} nA [paper 19-24 nA under lamp]; dark {i_dk25*1e12:.0f} pA at 25 C "
          f"[paper ~30 pA], {i_dk500*1e9:.1f} nA at 500 C (assumed)")
    print("nominal node voltages  (T,E,B) -> (vT, vU, vH):")
    for pt in [(25, 0, 0), (25, 100, 0.5), (500, 0, -0.5), (500, 100, 0.5)]:
        print("  ", pt, "->", np.round(one(*pt), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="generate", choices=["generate", "feasibility", "anchors"])
    ap.add_argument("--out", default=".")
    ap.add_argument("--bits", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hall-offset", choices=["compensated", "raw"], default="compensated")
    a = ap.parse_args()
    cfg = dict(CFG)
    cfg["bits"] = a.bits
    if a.hall_offset == "raw":
        cfg.update(RAW_HALL)
    if a.cmd == "generate":
        generate(a.out, a.seed, a.bits, a.hall_offset)
    elif a.cmd == "feasibility":
        feasibility(cfg)
    else:
        anchors(cfg)
