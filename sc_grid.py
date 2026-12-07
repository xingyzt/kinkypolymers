"""Self-consistent mean field (Part IV): tabulate the single-chain ground level E0(kappa, h; omega0) on a grid,
with sigma1 = <D^2_00>, sigma2 = <Re c_2> (Hermitian case only; for omega0 > 0 they follow from -dE0/dfield).
M_xx = 10, M_yy = 1. F(kappa, h; alpha, beta) = kappa^2/(3 alpha) + h^2/(2 beta) + E0 is minimized afterwards.
Args: Mzz L w0 kstep hstep kmax hmax"""
import sys, json, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigs
from rlc2 import Model2
MXX = 10.0
Mzz, L, w0 = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
kstep, hstep, kmax, hmax = (float(x) for x in sys.argv[4:8])
ks = np.round(np.arange(0, kmax + 1e-9, kstep), 4); hs = np.round(np.arange(0, hmax + 1e-9, hstep), 4)
m = Model2(M=(MXX, 1.0, Mzz), kappa=0.0, L=L, sectors=((0, 0),))
K = sp.diags([float(k) for (l, mm, k) in m.B[(0, 0)].states])
E = np.zeros((len(ks), len(hs))); S1 = np.full_like(E, np.nan); S2 = np.full_like(E, np.nan)
for i, k in enumerate(ks):
    m.kappa = k
    for j, h in enumerate(hs):
        g = m.ground(h)
        if w0 == 0:
            E[i, j], S1[i, j], S2[i, j] = g["E0"], g["S"], g["ReB"]
        else:
            H = (m.H((0, 0), h) - 1j * w0 * K).tocsc()
            e = eigs(H, k=3, sigma=g["E0"] - 0.5, which="LM", return_eigenvectors=False, tol=1e-12)
            E[i, j] = float(np.min(e.real))
    print(f"kappa {k} done", flush=True)
json.dump(dict(Mzz=Mzz, L=L, MXX=MXX, w0=w0, kappa=ks.tolist(), h=hs.tolist(), E0=E.tolist(), sigma1=S1.tolist(), sigma2=S2.tolist()),
          open(f"sc_grid_M{Mzz:g}_w{w0:g}_L{L}.json", "w"))
