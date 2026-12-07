"""Direct (table-free) phase-map points of the achiral mean field (M_xx = 10, M_yy = 1), exact eigenvalues.
 (i) Triple point. The U branch has h = 0 and does not depend on beta, and F_U = F_I = 0 at alpha_IU, so the I, U and B
     phases meet on the line alpha = alpha_IU, at the beta_T where the biaxial minimum reaches F_B = 0 (bisection in
     beta; F_B from L-BFGS-B with Hellmann-Feynman gradients, started on the B branch).
 (ii) End of the first-order U-B segment (tricritical point). At alpha > alpha_IU and beta = beta_c(alpha) = 1/chi_B
     (exact resolvent at kappa_U), G(h) = min_kappa[kappa^2/3alpha + E0(kappa,h)] + h^2/(2 beta_c) - G(0) = b4 h^4 + b6 h^6;
     b4 < 0 means a first-order transition before the spinodal. alpha_tc is where b4 changes sign (bisection).
Args: Mzz [L]. Reads mf_exact_M{Mzz}.json for alpha_IU. Writes mf_direct_M{Mzz}_L{L}.json."""
import sys, json, numpy as np, scipy.sparse as sp
from scipy.optimize import minimize, minimize_scalar, brentq
from scipy.sparse.linalg import splu
from chiral_ops import ChiralModel
Mzz = float(sys.argv[1]); L = int(sys.argv[2]) if len(sys.argv) > 2 else 16
C = ChiralModel(Mzz, L=L); s = (0, 0)
aIU = json.load(open(f"mf_exact_M{Mzz:g}.json"))["alpha_IU"]


def gr(k, h): return C.ground(k, h, 0.0)


def FB(alpha, beta, x0):
    def fj(x):
        g = gr(*x); return (x[0] ** 2 / (3 * alpha) + x[1] ** 2 / (2 * beta) + g["E0"], np.array([2 * x[0] / (3 * alpha) + g["dk"], x[1] / beta + g["dh"]]))
    r = minimize(fj, x0, jac=True, method="L-BFGS-B", bounds=[(0.5, 40), (1e-3, 60)], options=dict(ftol=1e-15, gtol=1e-10, maxiter=300))
    return float(r.fun), r.x


def kappaU(alpha):
    r = minimize_scalar(lambda k: k * k / (3 * alpha) + gr(k, 0.0)["E0"], bounds=(0.5, 20), method="bounded", options=dict(xatol=1e-8))
    return float(r.x), float(r.fun)


def chiB(k):
    A = C.H(s, k, 0.0); g = C.m.lowest(s, 0.0)  # m.kappa set by C.H
    E0, psi = g[0][0], g[1][:, 0]; R = C.m.Rc2[s]; x = R @ psi; x = x - (psi @ x) * psi
    lu = splu((A - E0 * sp.identity(A.shape[0]) + 1e-12 * sp.identity(A.shape[0])).tocsc())
    return float(2 * x @ lu.solve(x))


def b4(alpha):
    kU, FU0 = kappaU(alpha); bc = 1 / chiB(kU)
    hs = np.array([0.04, 0.06, 0.08, 0.10, 0.12])
    G = []
    for h in hs:
        r = minimize_scalar(lambda k: k * k / (3 * alpha) + gr(k, h)["E0"], bounds=(kU - 0.3, kU + 0.3), method="bounded", options=dict(xatol=1e-10))
        G.append(r.fun + h * h / (2 * bc) - FU0)
    G = np.array(G); A = np.vstack([hs ** 4, hs ** 6]).T
    c, *_ = np.linalg.lstsq(A, G, rcond=None)
    return float(c[0]), bc, kU


out = dict(Mzz=Mzz, L=L, alpha_IU=aIU)
# (i) triple point
x0 = np.array([0.75 * aIU, 2.0]); prev = None
def g_beta(beta):
    global x0
    f, x = FB(aIU, beta, x0)
    if x[1] > 0.05: x0 = x
    return f if x[1] > 0.05 else 1.0
bs = np.linspace(0.6, 12, 58) / Mzz
vals = [(b, g_beta(b)) for b in bs[::-1]]                   # from deep B downwards (warm start on the B branch)
neg = [b for b, v in vals if v < 0]; lo = max(b for b, v in vals if v >= 0 and b < min(neg))
x0 = FB(aIU, min(neg), x0)[1]
bT = brentq(g_beta, lo, min(neg), xtol=1e-6)
fT, xT = FB(aIU, bT, x0); gT = gr(*xT)
out.update(beta_T=bT, kappa_T=float(xT[0]), h_T=float(xT[1]), s1_T=gT["s1"], s2_T=gT["s2"])
print("triple point", aIU, bT, xT, gT["s2"], flush=True)
# (ii) end of the first-order U-B segment
al = np.round(aIU + np.array([0.02, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.2]), 4)
scan = []
for a in al:
    c4, bc, kU = b4(a); scan.append(dict(alpha=float(a), b4=c4, beta_c=bc, kappa_U=kU)); print("b4", a, c4, bc, flush=True)
out["b4_scan"] = scan
sg = [(r["alpha"], r["b4"]) for r in scan]
j = next((i for i in range(len(sg) - 1) if sg[i][1] < 0 <= sg[i + 1][1]), None)
if j is not None:
    atc = brentq(lambda a: b4(a)[0], sg[j][0], sg[j + 1][0], xtol=1e-4); out["alpha_tc"] = atc; print("alpha_tc", atc, flush=True)
json.dump(out, open(f"mf_direct_M{Mzz:g}_L{L}.json", "w"), indent=1)
