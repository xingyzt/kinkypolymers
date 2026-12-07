"""Extension of the achiral B boundary of mf_phase.py to small uniaxial coupling, 0.1 <= alpha_old <= 3.5, so that the
phase map covers the region of Sagireddy et al. Fig. 7A (b in [0,3], a in [0,8]). Same E0(kappa,h) tables and the same
global minimization of F = kappa^2/3alpha + h^2/2beta + E0 as mf_phase.py (old notation internally: alpha_old = aA,
beta_old = 2 bA, kappa = 3/2 alpha_field, h = 2 beta_field). Below alpha_IU every B point found is reached from I.
Args: Mzz. Writes mf_phase_ext_M{Mzz}.json (boundary rows in the format of mf_phase_M*.json)."""
import sys, json, numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize
M = float(sys.argv[1])
d = json.load(open(f"sc_grid_M{M:g}_w0_L16.json"))
k, h, E = np.array(d["kappa"]), np.array(d["h"]), np.array(d["E0"])
hf = np.concatenate([-h[:0:-1], h]); Ef = np.concatenate([E[:, :0:-1], E], axis=1)
spl = RectBivariateSpline(k, hf, Ef, kx=3, ky=3, s=0)
KM, HM = k[-1], h[-1]
kk = np.linspace(0, KM, 97); hh = np.linspace(0, HM, 81); EE = spl(kk, hh)

def solve(a, b):   # identical to mf_phase.solve
    F = kk[:, None] ** 2 / (3 * a) + hh[None, :] ** 2 / (2 * b) + EE
    f = lambda x: x[0] ** 2 / (3 * a) + x[1] ** 2 / (2 * b) + spl(x[0], x[1])[0, 0]
    starts = {np.unravel_index(np.argmin(F), F.shape), (int(np.argmin(F[:, 0])), 0), (0, 0), (0, int(np.argmin(F[0])))}
    best = None
    for i, j in starts:
        r = minimize(f, [kk[i], hh[j]], bounds=[(0, KM), (0, HM)], method="L-BFGS-B", options=dict(ftol=1e-13, gtol=1e-10))
        if best is None or r.fun < best[2] - 1e-11: best = (float(r.x[0]), float(r.x[1]), float(r.fun))
    kap, hb, fv = best
    return dict(kappa=kap, h=hb, F=fv, s1=kap / a, s2=hb / b, edge=bool(kap > 0.98 * KM or hb > 0.98 * HM))
isB = lambda s: s["s2"] > 2e-3          # below alpha_IU there is no U phase: any sigma2 > 0 minimum is B

bound = []
for a in np.round(np.arange(0.1, 3.5001, 0.1), 3):
    lo, hi = 0.05, 20.0
    top = solve(a, hi)
    if not isB(top): bound.append(dict(alpha=float(a), beta_t=None)); continue
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if isB(solve(a, mid)): hi = mid
        else: lo = mid
    below, above = solve(a, lo), solve(a, hi)
    row = dict(alpha=float(a), beta_t=hi, beta_c=float("nan"), below=below, above=above, from_phase="I",
               s1_jump=above["s1"] - below["s1"], s2_jump=above["s2"])
    bound.append(row); print(json.dumps(dict(alpha=a, beta_t=round(hi, 4), s1=round(above["s1"], 3), s2=round(above["s2"], 3),
                                             edge=above["edge"])), flush=True)
json.dump(dict(Mzz=M, boundary=bound), open(f"mf_phase_ext_M{M:g}.json", "w"))
print("done")
