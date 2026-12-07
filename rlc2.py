"""
Stage 2: RLC in uniaxial field kappa AND lab biaxial field h,
    calH = 1/2 sum_i Jhat_i^2/M_ii - kappa (2/3) D^2_00 - h Re c_2,
    Re c_2 = (b_xx - b_yy)/2 = (c_2 + c_-2)/2 ,  c_mu = D^2_{mu,2} + D^2_{mu,-2}.
Full basis (l, m, k), restricted by parities (m mod 2, k mod 2), which are conserved.
  (even, even): contains the ground state.
  (odd , odd ): odd under a pi rotation about t_z (and about lab z): kink-parity sector.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from math import sqrt
from rlc import cg, kinetic_block


class FullBasis:
    def __init__(self, L, pm, pk):
        self.states = [(l, m, k) for l in range(L + 1) for m in range(-l, l + 1) for k in range(-l, l + 1)
                       if (m - pm) % 2 == 0 and (k - pk) % 2 == 0]
        self.index = {s: i for i, s in enumerate(self.states)}
        self.n = len(self.states)


def mult_D2(basis, mu, kap):
    """Multiplication by D^2_{mu,kap} within basis (mu, kap even)."""
    rows, cols, vals = [], [], []
    for (l, m, k), j in basis.index.items():
        M, K = m + mu, k + kap
        for Lp in range(max(abs(M), abs(K), l - 2), l + 3):
            i = basis.index.get((Lp, M, K))
            if i is None:
                continue
            v = sqrt((2 * l + 1) / (2 * Lp + 1)) * cg(l, m, 2, mu, Lp, M) * cg(l, k, 2, kap, Lp, K)
            if v:
                rows.append(i); cols.append(j); vals.append(v)
    return sp.csr_matrix((vals, (rows, cols)), shape=(basis.n, basis.n))


def kinetic(basis, inv_M):
    rows, cols, vals = [], [], []
    blocks = {}
    for (l, m, k), j in basis.index.items():
        if l not in blocks:
            blocks[l] = kinetic_block(l, inv_M)
        ks, Hk = blocks[l]
        a = k + l
        for b, kb in enumerate(ks):
            if Hk[b, a] != 0 and (l, m, kb) in basis.index:
                rows.append(basis.index[(l, m, kb)]); cols.append(j); vals.append(Hk[b, a])
    return sp.csr_matrix((vals, (rows, cols)), shape=(basis.n, basis.n))


class Model2:
    def __init__(self, M=(np.inf, 1.0, 1.0), kappa=0.0, L=16, sectors=((0, 0), (1, 1))):
        self.inv_M = tuple(0.0 if np.isinf(x) else 1.0 / x for x in M)
        self.kappa, self.L = kappa, L
        self.B, self.K, self.P2, self.Rc2 = {}, {}, {}, {}
        for s in sectors:
            b = FullBasis(L, *s)
            self.B[s] = b
            self.K[s] = kinetic(b, self.inv_M)
            self.P2[s] = mult_D2(b, 0, 0)
            c2 = mult_D2(b, 2, 2) + mult_D2(b, 2, -2)
            cm2 = mult_D2(b, -2, 2) + mult_D2(b, -2, -2)
            self.Rc2[s] = 0.5 * (c2 + cm2)

    def H(self, s, h):
        H = self.K[s] - self.kappa * 2 / 3 * self.P2[s] - h * self.Rc2[s]
        return ((H + H.T) / 2).tocsc()

    def lowest(self, s, h, k=1):
        H = self.H(s, h)
        if H.shape[0] < 600:
            E, V = np.linalg.eigh(H.toarray())
            return E[:k], V[:, :k]
        E, V = eigsh(H, k=k, sigma=-1e3 if False else None, which="SA", tol=1e-10)
        o = np.argsort(E)
        return E[o], V[:, o]

    def ground(self, h):
        E, V = self.lowest((0, 0), h)
        psi = V[:, 0]
        s = (0, 0)
        return dict(E0=E[0], ReB=psi @ (self.Rc2[s] @ psi), S=psi @ (self.P2[s] @ psi))

    def kink_gap(self, h):
        E0, _ = self.lowest((0, 0), h)
        E1, _ = self.lowest((1, 1), h)
        return E1[0] - E0[0]


def body_pi_y(basis):
    """Right action of body pi-rotation about t_y: D^l_{mk} -> (-1)^(l-k) D^l_{m,-k}."""
    rows, cols, vals = [], [], []
    for (l, m, k), j in basis.index.items():
        rows.append(basis.index[(l, m, -k)]); cols.append(j); vals.append((-1) ** ((l - k) % 2))
    return sp.csr_matrix((vals, (rows, cols)), shape=(basis.n, basis.n))


def d2_gaps(model, h, penalty=1e3):
    """Lowest energies in the four body-D2 irreps, labelled (chi_y, chi_z).
    chi_z = (-1)^k  (sector k parity; lab m parity taken equal to k parity),
    chi_y from projecting with the body pi_y operator. Returns tunnelling amplitudes."""
    E = {}
    for s, cz in (((0, 0), 1), ((1, 1), -1)):
        H = model.H(s, h)
        Py = body_pi_y(model.B[s])
        I = sp.identity(H.shape[0])
        for cy in (1, -1):
            Hs = (H + penalty * (I - cy * Py) / 2).tocsc()
            e = eigsh(Hs, k=1, which="SA", tol=1e-12)[0][0]
            E[(cy, cz)] = e
    g0 = E[(1, 1)]
    G_xz, G_xy, G_yz = E[(1, -1)] - g0, E[(-1, 1)] - g0, E[(-1, -1)] - g0  # = 2(tx+tz), 2(tx+ty), 2(ty+tz)
    tx = (G_xz + G_xy - G_yz) / 4
    ty = (G_xy + G_yz - G_xz) / 4
    tz = (G_xz + G_yz - G_xy) / 4
    return dict(E=E, G_xz=G_xz, G_xy=G_xy, G_yz=G_yz, tx=tx, ty=ty, tz=tz)
