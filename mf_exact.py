"""Nonchiral mean field with exact eigenvalues (M_xx=10, M_yy=1, l_max=16): for each M_zz,
 (i)  uniaxial branch: kappa_U(alpha) = argmin_kappa [kappa^2/3alpha + E0(kappa,0)], sigma1, F_U;
      I-U transition alpha_IU where F_U = 0 (first order), and the sigma1 jump there;
 (ii) exact biaxial susceptibility chi_B = 2 <0|Rc2 (H - E0)^-1 Rc2|0> at kappa_U (resolvent, ground state projected out)
      and the U-B spinodal beta_c = 1/chi_B;  check against 1/<(Re c2)^2>_U;
 (iii) isotropic susceptibility of D^2_00 at kappa=0 -> isotropic spinodal alpha_sp = -2/(3 d2E0/dkappa2).
Args: Mzz. Writes mf_exact_M{Mzz}.json."""
import sys, json, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.optimize import minimize_scalar
from rlc2 import Model2
Mzz = float(sys.argv[1])
m = Model2(M=(10.0, 1.0, Mzz), kappa=0.0, L=16, sectors=((0, 0),))
s = (0, 0); R = m.Rc2[s]; P2 = m.P2[s]
def ground(k):
    m.kappa = k; E, V = m.lowest(s, 0.0); return E[0], V[:, 0]
def FU(alpha):
    r = minimize_scalar(lambda k: k * k / (3 * alpha) + ground(k)[0], bounds=(0.05, 16), method="bounded", options=dict(xatol=1e-6))
    return min(r.fun, 0.0), (r.x if r.fun < 0 else 0.0)
def chiB(k):
    E0, psi = ground(k)
    x = R @ psi; x = x - (psi @ x) * psi
    lu = splu((m.H(s, 0.0) - E0 * sp.identity(m.B[s].n) + 1e-12 * sp.identity(m.B[s].n)).tocsc())
    return float(2 * x @ lu.solve(x)), float(psi @ (R @ (R @ psi)))
# isotropic spinodal from curvature of E0 at kappa=0 (second-order perturbation in D^2_00 coupling)
dk = 1e-3; e0, ep, em = ground(0.0)[0], ground(dk)[0], ground(-dk)[0]
alpha_sp = -2 / (3 * (ep - 2 * e0 + em) / dk ** 2)
# I-U transition: F_U(alpha) = 0 crossing
alphas = np.round(np.arange(3.5, 14.01, 0.25), 3)
rows = []
for a in alphas:
    f, k = FU(a)
    row = dict(alpha=float(a), FU=float(f), kappa_U=float(k), sigma1=float(k / a))
    if k > 0:
        c, r2 = chiB(k); row.update(chiB=c, beta_c=1 / c, beta_c_pred=1 / r2, ReC2sq=r2)
    rows.append(row); print(json.dumps(row), flush=True)
iu = next(i for i, r in enumerate(rows) if r["kappa_U"] > 0)
# refine alpha_IU as the smallest alpha with a nontrivial minimum below zero
lo, hi = rows[iu - 1]["alpha"], rows[iu]["alpha"]
for _ in range(30):
    mid = 0.5 * (lo + hi)
    if FU(mid)[1] > 0: hi = mid
    else: lo = mid
kj = FU(hi)[1]
json.dump(dict(Mzz=Mzz, alpha_sp=alpha_sp, alpha_IU=hi, sigma1_jump=kj / hi, rows=rows), open(f"mf_exact_M{Mzz:g}.json", "w"))
print("alpha_sp", alpha_sp, "alpha_IU", hi, "jump", kj / hi)
