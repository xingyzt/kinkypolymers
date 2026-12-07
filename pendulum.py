"""Parts I-II: twist-only ribbon (M_xx = M_yy = inf). Lengths in units of M_zz.
    beta E = int ds [ 1/2 (chi' - w)^2 - u cos 2chi ],   u = M_zz h,  w = M_zz omega_0.
Transfer operator in the Fourier basis psi(chi) = sum_n c_n e^{i n chi}:
    H(w) = sum_n (n^2/2 - i w n) |n><n| - (u/2) sum_n (|n+2><n| + h.c.)      [includes the w^2/2 constant]
Ground state lives in even n; e^{i chi} maps even n -> odd n.
Observables (per unit length, units of M_zz):
  twist rate   <chi'> = w - dE0/dw
  CD / twist susceptibility  chi_tw = d<chi'>/dw = 1 - d2E0/dw2  (= M_zz Var(Tw)/l)
  edge polarization  C(s) = <t_y(s).t_y(0)> = Re <e^{i(chi(s)-chi(0))}> = Re sum_n A_n e^{-D_n s}
                     <P.P>/l = 2 Re sum_n A_n / D_n ,  P = int t_y ds
"""
import numpy as np

def Hmat(u, w, parity, N=60):
    n = np.arange(-N - (parity % 2 == 1) * 1 + 0, N + 1)
    n = n[(n - parity) % 2 == 0]
    H = np.diag(n**2 / 2.0 - 1j * w * n).astype(complex)
    i = np.arange(len(n) - 1)
    H[i, i + 1] = H[i + 1, i] = -u / 2
    return n, H

def E0(u, w, N=60):
    _, H = Hmat(u, w, 0, N)
    e = np.linalg.eigvals(H)
    return e[np.argmin(e.real)].real

def twist(u, w, d=1e-3):
    ep, e0, em = E0(u, w + d), E0(u, w), E0(u, w - d)
    return dict(rate=w - (ep - em) / (2 * d), chi=1 - (ep - 2 * e0 + em) / d**2)

def tz(u):
    """kink density t_z (lengths in M_zz): half the even/odd splitting at w=0."""
    return (E0odd(u) - E0(u, 0.0)) / 2

def E0odd(u, N=60):
    _, H = Hmat(u, 0.0, 1, N)
    return np.min(np.linalg.eigvalsh(H.real))

def edge(u, w, N=60):
    """Spectral weights A_n and rates D_n (complex) of C(s) = Re sum A_n exp(-D_n s)."""
    n0, H0 = Hmat(u, w, 0, N); n1, H1 = Hmat(u, w, 1, N)
    e0, L0, R0 = _eig(H0); j = np.argmin(e0.real)
    E, L, R = _eig(H1)
    # e^{i chi}: coefficient c_n -> c_{n-1}: maps |n> to |n+1>
    S = np.zeros((len(n1), len(n0)), complex)          # <n1| e^{i chi} |n0>
    S2 = np.zeros((len(n0), len(n1)), complex)         # <n0| e^{-i chi} |n1>
    pos1 = {v: k for k, v in enumerate(n1)}; pos0 = {v: k for k, v in enumerate(n0)}
    for a, v in enumerate(n0):
        if v + 1 in pos1: S[pos1[v + 1], a] = 1
    for a, v in enumerate(n1):
        if v - 1 in pos0: S2[pos0[v - 1], a] = 1
    A = (L0[:, j].conj() @ S2 @ R) * (L.conj().T @ S @ R0[:, j])
    D = E - e0[j]
    return A, D

def _eig(H):
    e, R = np.linalg.eig(H)
    L = np.linalg.inv(R).conj().T          # rows of R^{-1} are left eigenvectors: (L_n|R_m) = delta
    return e, L, R

def PP(u, w, ell=None):
    A, D = edge(u, w)
    if ell is None:
        return float(2 * np.real(np.sum(A / D)))
    return float(2 * np.real(np.sum(A * (ell / D - (1 - np.exp(-D * ell)) / D**2))))

def slowest(u, w):
    A, D = edge(u, w); k = np.argmin(D.real)
    return D[k], A[k]

def classical(u, w, nE=400):
    """Zero-temperature mean twist rate (commensurate-incommensurate): minimize over kink-lattice states."""
    wc = 4 / np.pi * np.sqrt(u)
    if w <= wc: return 0.0
    x = np.linspace(0, np.pi, 4001)
    best = (-0.0, 0.0)  # (free energy per length, rate) of pinned state: f = -u
    fbest, qbest = -u + w**2 / 2, 0.0
    for Eps in u * (1 + np.logspace(-8, 3, nE)):
        v = np.sqrt(2 * (Eps - u * np.cos(2 * x)))
        dlen = np.trapz(1 / v, x)
        f = (np.trapz(0.5 * v - u * np.cos(2 * x) / v, x) - w * np.pi) / dlen + w**2 / 2
        if f < fbest: fbest, qbest = f, np.pi / dlen
    return qbest

if __name__ == "__main__":
    print("free rotor checks: PP(0,0)=", PP(1e-9, 0), "(expect 4);  PP(0,1)=", PP(1e-9, 1.0), "(expect 1/(1/4+1)=0.8)")
    for u in (2, 8, 16):
        t = tz(u); print(u, "tz", t, "chi", twist(u, 0)["chi"], "pi^2 tz", np.pi**2 * t, "PP", PP(u, 0), "1/tz", 1 / t,
                         "slowest", slowest(u, 0))
    u = 8; t = tz(u)
    for w in (0.5, 1, 2, 3):
        print("u=8 w", w, twist(u, w), "dilute", np.pi * t * np.sinh(np.pi * w), "PP", PP(u, w), "slowest", slowest(u, w), "classical", classical(u, w))
