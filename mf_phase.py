"""Achiral mean-field phase map and self-consistent cuts (M_xx=10, M_yy=1), from the E0(kappa,h) tables of sc_grid.py,
mirrored in h (E0 is even in h: rotating the lab by 90 deg about e_z maps h -> -h) so that h=0 is not a spline boundary.
For each M_zz:
  (i)  B boundary beta_t(alpha) by bisection on the global minimum of F = kappa^2/3alpha + h^2/2beta + E0;
       below alpha_IU it is the direct I-B line, above it the U-B line; sigma1, sigma2 just above beta_t give the jumps.
       Compared with the exact spinodal beta_c(alpha) of mf_exact.py: beta_t < beta_c means first order.
  (ii) cuts at alpha = 6, 8, 12, refined near onset (Delta beta/beta_c = 0.02 up to 1.6), with the four-level defect
       amplitudes (d2_gaps, l_max = 24, deterministic start vector) at the self-consistent fields.
Args: Mzz. Needs mf_exact_M{Mzz}.json. Writes mf_phase_M{Mzz}.json."""
import sys, json, numpy as np, scipy.sparse as sp
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
from rlc2 import Model2, body_pi_y
M = float(sys.argv[1])
d = json.load(open(f"sc_grid_M{M:g}_w0_L16.json"))
k, h, E = np.array(d["kappa"]), np.array(d["h"]), np.array(d["E0"])
hf = np.concatenate([-h[:0:-1], h]); Ef = np.concatenate([E[:, :0:-1], E], axis=1)
spl = RectBivariateSpline(k, hf, Ef, kx=3, ky=3, s=0)
KM, HM = k[-1], h[-1]
X = json.load(open(f"mf_exact_M{M:g}.json"))
xa = np.array([r["alpha"] for r in X["rows"] if "beta_c" in r]); xb = np.array([r["beta_c"] for r in X["rows"] if "beta_c" in r])
beta_c_exact = lambda a: float(np.interp(a, xa, xb)) if a >= xa[0] else np.nan
kk = np.linspace(0, KM, 97); hh = np.linspace(0, HM, 81); EE = spl(kk, hh)

def solve(a, b):
    F = kk[:, None] ** 2 / (3 * a) + hh[None, :] ** 2 / (2 * b) + EE
    f = lambda x: x[0] ** 2 / (3 * a) + x[1] ** 2 / (2 * b) + spl(x[0], x[1])[0, 0]
    starts = {np.unravel_index(np.argmin(F), F.shape), (int(np.argmin(F[:, 0])), 0), (0, 0), (0, int(np.argmin(F[0])))}
    best = None
    for i, j in starts:
        r = minimize(f, [kk[i], hh[j]], bounds=[(0, KM), (0, HM)], method="L-BFGS-B", options=dict(ftol=1e-13, gtol=1e-10))
        if best is None or r.fun < best[2] - 1e-11: best = (float(r.x[0]), float(r.x[1]), float(r.fun))
    kap, hb, fv = best
    return dict(kappa=kap, h=hb, F=fv, s1=kap / a, s2=hb / b, edge=bool(kap > 0.98 * KM or hb > 0.98 * HM))
isB = lambda s: s["s2"] > 2e-3 and s["s1"] > 1e-3

# ---------- (i) B boundary ----------
bound = []
for a in np.round(np.arange(3.6, 14.01, 0.1), 3):
    lo, hi = 0.05, 9.0
    if not isB(solve(a, hi)): bound.append(dict(alpha=float(a), beta_t=None)); continue
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if isB(solve(a, mid)): hi = mid
        else: lo = mid
    below, above = solve(a, lo), solve(a, hi)
    row = dict(alpha=float(a), beta_t=hi, beta_c=beta_c_exact(a), below=below, above=above,
               from_phase="I" if below["s1"] < 1e-3 else "U", s1_jump=above["s1"] - below["s1"], s2_jump=above["s2"])
    bound.append(row); print(json.dumps(dict(alpha=a, beta_t=round(hi, 4), beta_c=row["beta_c"], frm=row["from_phase"],
                                             s1j=round(row["s1_jump"], 3), s2j=round(row["s2_jump"], 3))), flush=True)

# ---------- (ii) cuts with defect amplitudes ----------
m = Model2(M=(10.0, 1.0, M), kappa=0.0, L=24)
P = {s: body_pi_y(m.B[s]) for s in m.B}
def gaps(kap, hb, pen=1e3):
    m.kappa = kap; Ed = {}
    for s, cz in (((0, 0), 1), ((1, 1), -1)):
        H = m.H(s, hb); I = sp.identity(H.shape[0])
        for cy in (1, -1):
            Hs = (H + pen * (I - cy * P[s]) / 2).tocsc()
            Ed[(cy, cz)] = float(eigsh(Hs, k=1, which="SA", tol=1e-12, v0=np.ones(H.shape[0]))[0][0])
    g0 = Ed[(1, 1)]; Gxz, Gxy, Gyz = Ed[(1, -1)] - g0, Ed[(-1, 1)] - g0, Ed[(-1, -1)] - g0
    return dict(nX=(Gxz + Gxy - Gyz) / 4, nH=(Gxy + Gyz - Gxz) / 4, nK=(Gxz + Gyz - Gxy) / 4)
cuts = {}
for a in (6.0, 8.0, 12.0):
    bc = beta_c_exact(a)
    xs = np.concatenate([np.arange(1.0, 1.6001, 0.02), np.arange(1.65, 2.6001, 0.05), np.arange(2.7, 4.0001, 0.1)])
    rows = []
    for x in xs:
        s = solve(a, x * bc); s.update(alpha=a, beta=float(x * bc), x=float(x), u=M * s["h"], r=(s["kappa"] / s["h"] if s["h"] > 1e-6 else None))
        if isB(s) and not s["edge"]: s.update(gaps(s["kappa"], s["h"]))
        rows.append(s); print(json.dumps({q: (round(v, 5) if isinstance(v, float) else v) for q, v in s.items()}), flush=True)
        if s["edge"]: break
    cuts[str(a)] = rows
json.dump(dict(Mzz=M, alpha_IU=X["alpha_IU"], sigma1_jump=X["sigma1_jump"], alpha_sp=X["alpha_sp"], boundary=bound, cuts=cuts),
          open(f"mf_phase_M{M:g}.json", "w"))
print("done")
