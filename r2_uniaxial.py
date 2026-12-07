"""Parallel and perpendicular end-to-end distances of an RLC in the uniaxial phase (defect.tex, hairpin section).
Rotor transfer operator H = (1/2) sum_i J_i^2/M_ii - alpha D^2_00 in the normalized Wigner basis |l m k> (m = lab index,
k = body index), units M_yy = 1. alpha is self-consistent, alpha = (2/3) aA <D^2_00>. Bulk tangent correlators
  C_par(s)  = <cos th(s) cos th(0)>      = sum_n |<n,m=0|D^1_00|0>|^2 e^{-D_n s}
  C_perp(s) = <t_perp(s).t_perp(0)>       = 2 sum_n |<n,m=1|D^1_10|0>|^2 e^{-D_n s}
give <R^2> = sum_n w_n [2l/D_n - 2(1-e^{-D_n l})/D_n^2]. Correlation lengths l_c = int C ds / C(0).
Args: aA (in 1/M_yy) [Mxx Mzz lmax]. Writes r2_uniaxial.json."""
import sys, json, numpy as np
from functools import lru_cache
from sympy.physics.wigner import clebsch_gordan
aA = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
Mxx = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
Mzz = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
L = int(sys.argv[4]) if len(sys.argv) > 4 else 16
Myy = 1.0
A, B = 0.5 * (1 / Mxx + 1 / Myy), 0.5 * (1 / Mxx - 1 / Myy)

@lru_cache(None)
def cg(j1, m1, j2, m2, j, m):
    return float(clebsch_gordan(j1, j2, j, m1, m2, m))

def basis(m):   # even k only (ground-state sector; kappa=0 observables keep it)
    return [(l, k) for l in range(abs(m), L + 1) for k in range(-l, l + 1) if k % 2 == 0]

def mult(Lr, mu, m, bi, bo):   # <l' m+mu k'| D^Lr_{mu 0} |l m k>
    idx = {s: i for i, s in enumerate(bo)}; O = np.zeros((len(bo), len(bi)))
    for j, (l, k) in enumerate(bi):
        for lp in range(abs(l - Lr), l + Lr + 1):
            if (lp, k) in idx and abs(m + mu) <= lp:
                O[idx[(lp, k)], j] += np.sqrt((2 * l + 1) / (2 * lp + 1)) * cg(l, m, Lr, mu, lp, m + mu) * cg(l, k, Lr, 0, lp, k)
    return O

def kinetic(b):
    idx = {s: i for i, s in enumerate(b)}; T = np.zeros((len(b),) * 2)
    for j, (l, k) in enumerate(b):
        T[j, j] = 0.5 * (A * (l * (l + 1) - k * k) + k * k / Mzz)
        if (l, k + 2) in idx:
            v = 0.25 * B * np.sqrt((l - k) * (l + k + 1) * (l - k - 1) * (l + k + 2))
            T[idx[(l, k + 2)], j] += v; T[j, idx[(l, k + 2)]] += v
    return T

b0, b1 = basis(0), basis(1)
T0, T1 = kinetic(b0), kinetic(b1)
P2_0, P2_1 = mult(2, 0, 0, b0, b0), mult(2, 0, 1, b1, b1)
D100, D110 = mult(1, 0, 0, b0, b0), mult(1, 1, 0, b0, b1)

alpha = 0.5 * aA
for it in range(200):
    E, V = np.linalg.eigh(T0 - alpha * P2_0); g = V[:, 0]
    Q = g @ P2_0 @ g; new = 2 / 3 * aA * Q
    if abs(new - alpha) < 1e-12: break
    alpha = 0.5 * alpha + 0.5 * new
E0 = E[0]
E1, V1 = np.linalg.eigh(T1 - alpha * P2_1)
w_par, D_par = (V.T @ D100 @ g) ** 2, E - E0
w_perp, D_perp = 2 * (V1.T @ D110 @ g) ** 2, E1 - E0
keep = lambda w, D: (w[D > 1e-10], D[D > 1e-10])
w_par, D_par = keep(w_par, D_par); w_perp, D_perp = keep(w_perp, D_perp)
lc = lambda w, D: float((w / D).sum() / w.sum())
# leading gaps
i_par, i_perp = int(np.argmax(w_par)), int(np.argmax(w_perp))
out = dict(E0=float(E0), f=float(3 * alpha**2 / (4 * aA) + E0), aA=aA, Mxx=Mxx, Mzz=Mzz, lmax=L, alpha=float(alpha), Q=float(Q),
           C0_par=float(w_par.sum()), C0_perp=float(w_perp.sum()), check_sum=float(w_par.sum() + w_perp.sum()),
           cos2_exact=float((1 + 2 * Q) / 3), l_par=lc(w_par, D_par), l_perp=lc(w_perp, D_perp),
           gap_par=float(D_par[i_par]), wfrac_par=float(w_par[i_par] / w_par.sum()),
           gap_perp=float(D_perp[i_perp]), wfrac_perp=float(w_perp[i_perp] / w_perp.sum()),
           S_H=float(2 * np.sqrt(3 * alpha)), nH_formula=float(8 * np.sqrt(2 / np.pi) * (3 * alpha / 4) ** 0.75 * np.exp(-2 * np.sqrt(3 * alpha))),
           w_par=w_par.tolist(), D_par=D_par.tolist(), w_perp=w_perp.tolist(), D_perp=D_perp.tolist())
json.dump(out, open("r2_uniaxial.json", "w"))
print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=1))
