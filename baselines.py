#!/usr/bin/env python3
"""
baselines.py -- plan phase 3: the numbers the AI model has to beat

  1. Linear decoupling: linearize the forward model around one nominal point and invert that matrix.
  2. Numerical inversion: solve  forward_model(x) = measured voltages  per sample (Newton's method).

Both use the NOMINAL device (they cannot know each sample's process variation).
Needs multisensor_data.py and multisensor_dataset.csv in the same folder.   Run:  python baselines.py
"""
import numpy as np
import pandas as pd
from multisensor_data import CFG, analog, nominal_dev

c = dict(CFG)
LO = np.array([c["T_min"], c["E_min"], c["B_min"]])
HI = np.array([c["T_max"], c["E_max"], c["B_max"]])
HALF, MID = (HI - LO) / 2, (HI + LO) / 2
FLOOR = {"T_C": 2.95, "UV_Wm2": 3.17, "B_mT": 17.5}          # median floors from feasibility()


def fwd(X):
    """(N,3) true (T, E, B) -> (N,3) noise-free volts for the nominal device."""
    return np.column_stack(analog(X[:, 0], X[:, 1], X[:, 2], nominal_dev(len(X)), c))


def jac(X):
    """Numerical Jacobian d(volts)/d(T, E, B) at each row of X."""
    J = np.zeros((len(X), 3, 3))
    h = np.array([0.5, 0.1, 0.002])
    for j in range(3):
        e = np.zeros(3)
        e[j] = h[j]
        J[:, :, j] = (fwd(X + e) - fwd(X - e)) / (2 * h[j])
    return J


def linear_decoupling(V, x0=MID):
    """x ~= x0 + J(x0)^-1 (v - v0): one fixed matrix, valid only near x0."""
    x0 = np.asarray(x0, float)[None, :]
    J, v0 = jac(x0)[0], fwd(x0)[0]
    return x0 + (V - v0) @ np.linalg.inv(J).T


def newton_inversion(V, iters=40):
    """Solve fwd(x) = V for every sample at once; steps clipped, x kept near the operating box."""
    X = np.tile(MID, (len(V), 1))
    lo, hi = LO - 0.1 * (HI - LO), HI + 0.1 * (HI - LO)
    for _ in range(iters):
        dx = np.linalg.solve(jac(X), -(fwd(X) - V)[:, :, None])[:, :, 0]
        X = np.clip(X + np.clip(dx, -0.5 * HALF, 0.5 * HALF), lo, hi)
    return X, np.abs(fwd(X) - V).max(axis=1)


def main(csv="multisensor_dataset.csv"):
    df = pd.read_csv(csv)
    ev = df[df.split != "train"].reset_index(drop=True)
    V = ev[["v_T", "v_UV", "v_H"]].to_numpy()
    Y = np.column_stack([ev.T_C, ev.UV_Wm2, ev.B_T * 1000.0])             # B in mT
    groups = {"val": ev.split == "val", "test_iid": ev.split == "test_iid",
              "holdout_R1": (ev.split == "test_holdout") & (ev.region == 1),
              "holdout_R2": (ev.split == "test_holdout") & (ev.region == 2)}

    X_lin = linear_decoupling(V)
    X_new, resid = newton_inversion(V)
    print(f"Newton: {np.mean(resid < 5e-3)*100:.1f}% of samples fit all 3 channels within 5 mV "
          f"(median residual {np.median(resid)*1e3:.2f} mV)")

    rows = []
    for method, X in [("linear_decoupling", X_lin), ("numerical_inversion", X_new)]:
        P = np.column_stack([X[:, 0], X[:, 1], X[:, 2] * 1000.0])
        for g, m in groups.items():
            r = np.sqrt(((P[m] - Y[m]) ** 2).mean(axis=0))
            rows.append(dict(method=method, split=g, n=int(m.sum()), T_C=r[0], UV_Wm2=r[1], B_mT=r[2]))
    out = pd.DataFrame(rows).round(2)
    out.to_csv("baseline_results.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nfeasibility floors (median): T {FLOOR['T_C']} C, UV {FLOOR['UV_Wm2']} W/m2, B {FLOOR['B_mT']} mT")
    print("saved baseline_results.csv")


if __name__ == "__main__":
    main()
