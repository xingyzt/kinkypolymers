"""
Single ribbon-like chain (RLC) in an external uniaxial (sigma_1) field.

Continuum model (lengths in any unit; M_ii have units of length):
    beta H = int ds [ 1/2 sum_i M_ii (omega_i^body)^2  -  kappa (t_z.e_z^2 - 1/3) ]

Transfer-matrix generator acting on functions of Omega in SO(3):
    calH = 1/2 sum_i Jhat_i^2 / M_ii  -  kappa * (2/3) D^2_{00}(Omega)
where Jhat_i are the standard Hermitian spin matrices acting on the *body* (right)
index k of Wigner D^l_{mk}(Omega) = <m|U(Omega)|k>, Omega = R_z(phi) R_y(theta) R_z(psi)
(active, zyz, same as main.tex).  G(s) = exp(-s calH).

Orthonormal basis  e_{lmk} = sqrt((2l+1)/8pi^2) D^l_{mk}.
The lab magnetic number m is conserved (field is uniaxial about e_z).
Only even body k are needed (ground state and all operators used here keep k even).

Lab-frame biaxial tensor b = t_x t_x - t_y t_y has spherical components
    c_mu(Omega) = D^2_{mu,2} + D^2_{mu,-2},   sum_mu |c_mu|^2 = b:b = 2,
with c_0 = sqrt(3/2) b_zz,  c_{+-2} = (b_xx - b_yy)/2 +- i b_xy  (planar biaxiality).
"""
from functools import lru_cache
from math import factorial, sqrt
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply, eigsh
from scipy.linalg import eigh


@lru_cache(maxsize=None)
def cg(j1, m1, j2, m2, J, M):
    """Clebsch-Gordan <j1 m1 j2 m2 | J M> (integer spins), Racah formula, exact ints."""
    if m1 + m2 != M or not (abs(j1 - j2) <= J <= j1 + j2):
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(M) > J:
        return 0.0
    f = factorial
    pre = Fraction((2 * J + 1) * f(J + j1 - j2) * f(J - j1 + j2) * f(j1 + j2 - J), f(j1 + j2 + J + 1))
    pre *= f(J + M) * f(J - M) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2)
    s = Fraction(0)
    for k in range(0, j1 + j2 - J + 1):
        d = [k, j1 + j2 - J - k, j1 - m1 - k, j2 + m2 - k, J - j2 + m1 + k, J - j1 - m2 + k]
        if min(d) < 0:
            continue
        den = 1
        for x in d:
            den *= f(x)
        s += Fraction((-1) ** k, den)
    if s == 0:
        return 0.0
    return (1.0 if s > 0 else -1.0) * sqrt(float(pre * s * s))


class Sector:
    """Basis states (l,k) for fixed lab m, l=|m|..L, even k with |k|<=l."""

    def __init__(self, m, L):
        self.m = m
        self.states = [(l, k) for l in range(abs(m), L + 1) for k in range(-l, l + 1) if k % 2 == 0]
        self.index = {s: i for i, s in enumerate(self.states)}
        self.n = len(self.states)


def kinetic_block(l, inv_M):
    """1/2 sum_i Jhat_i^2 / M_ii on the (2l+1)-dim body index, basis k=-l..l."""
    ax, ay, az = inv_M
    ks = np.arange(-l, l + 1)
    Jz = np.diag(ks).astype(float)
    Jp = np.zeros((2 * l + 1, 2 * l + 1))
    for i, k in enumerate(ks[:-1]):  # <k+1|J+|k>
        Jp[i + 1, i] = sqrt(l * (l + 1) - k * (k + 1))
    Jx = (Jp + Jp.T) / 2
    Jy = (Jp - Jp.T) / 2j
    H = 0.5 * (ax * Jx @ Jx + ay * (Jy @ Jy).real + az * Jz @ Jz)
    return ks, H.real


def build_H(sec, inv_M, kappa):
    rows, cols, vals = [], [], []
    ls = sorted({l for l, _ in sec.states})
    for l in ls:
        ks, Hk = kinetic_block(l, inv_M)
        for a, ka in enumerate(ks):
            for b, kb in enumerate(ks):
                if ka % 2 or kb % 2 or Hk[a, b] == 0:
                    continue
                rows.append(sec.index[(l, ka)]); cols.append(sec.index[(l, kb)]); vals.append(Hk[a, b])
    m = sec.m
    for (l, k), j in sec.index.items():
        for Lp in range(max(abs(m), l - 2), l + 3):
            if (Lp, k) not in sec.index:
                continue
            v = sqrt((2 * l + 1) / (2 * Lp + 1)) * cg(l, m, 2, 0, Lp, m) * cg(l, k, 2, 0, Lp, k)
            if v != 0:
                rows.append(sec.index[(Lp, k)]); cols.append(j); vals.append(-kappa * 2 / 3 * v)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(sec.n, sec.n))
    return ((H + H.T) / 2).tocsr()


def build_c(sec0, secmu, mu):
    """Multiplication by c_mu = D^2_{mu,2}+D^2_{mu,-2}: sector m=0 -> sector m=mu."""
    rows, cols, vals = [], [], []
    for (l, k), j in sec0.index.items():
        for Lp in range(max(abs(mu), l - 2), l + 3):
            a = sqrt((2 * l + 1) / (2 * Lp + 1)) * cg(l, 0, 2, mu, Lp, mu)
            if a == 0:
                continue
            for kap in (2, -2):
                K = k + kap
                if (Lp, K) in secmu.index:
                    v = a * cg(l, k, 2, kap, Lp, K)
                    if v != 0:
                        rows.append(secmu.index[(Lp, K)]); cols.append(j); vals.append(v)
    return sp.csr_matrix((vals, (rows, cols)), shape=(secmu.n, sec0.n))


def build_P2(sec):
    """Multiplication by P2(cos theta) = D^2_{00} within a sector."""
    rows, cols, vals = [], [], []
    m = sec.m
    for (l, k), j in sec.index.items():
        for Lp in range(max(abs(m), l - 2), l + 3):
            if (Lp, k) in sec.index:
                v = sqrt((2 * l + 1) / (2 * Lp + 1)) * cg(l, m, 2, 0, Lp, m) * cg(l, k, 2, 0, Lp, k)
                if v:
                    rows.append(sec.index[(Lp, k)]); cols.append(j); vals.append(v)
    return sp.csr_matrix((vals, (rows, cols)), shape=(sec.n, sec.n))


class Model:
    def __init__(self, M=(np.inf, 1.0, 1.0), kappa=0.0, L=24):
        self.M = M
        self.inv_M = tuple(0.0 if np.isinf(x) else 1.0 / x for x in M)
        self.kappa = kappa
        self.L = L
        self.sec = {mu: Sector(mu, L) for mu in (0, 1, 2)}
        self.H = {mu: build_H(self.sec[mu], self.inv_M, kappa) for mu in (0, 1, 2)}
        self.c = {mu: build_c(self.sec[0], self.sec[mu], mu) for mu in (0, 1, 2)}
        # dense spectra (sectors are small)
        self.eig = {mu: eigh(self.H[mu].toarray()) for mu in (0, 1, 2)}
        E, V = self.eig[0]
        self.E0, self.psi0 = E[0], V[:, 0]
        self.v_end = np.zeros(self.sec[0].n); self.v_end[self.sec[0].index[(0, 0)]] = 1.0  # free end

    # ---------------- bulk (long-chain) quantities ----------------
    def mean_c0(self):
        return self.psi0 @ (self.c[0] @ self.psi0)

    def S_uniaxial(self):
        """<P2(cos theta)> in the bulk."""
        return self.psi0 @ (build_P2(self.sec[0]) @ self.psi0)

    def spectral_weights(self, mu):
        """Amplitudes |<n|c_mu|0>|^2 and gaps E_n - E_0 (connected for mu=0)."""
        E, V = self.eig[mu]
        amp = V.T @ (self.c[mu] @ self.psi0)
        w = amp ** 2
        gap = E - self.E0
        if mu == 0:
            w, gap = w[1:], gap[1:]  # remove ground state (disconnected part)
        return w, gap

    def corr(self, mu, s):
        """Connected bulk correlation C_mu(s) = <c_mu(s)^* c_mu(0)>_c."""
        w, gap = self.spectral_weights(mu)
        s = np.atleast_1d(s)
        return (w[None, :] * np.exp(-np.outer(s, gap))).sum(1)

    def chi(self, mu):
        """lim_{l->inf} l * Var(Bhat_mu) = 2 int_0^inf C_mu(s) ds."""
        w, gap = self.spectral_weights(mu)
        return 2 * np.sum(w / gap)

    def xi(self, mu):
        """Integrated correlation length int C / C(0)."""
        w, gap = self.spectral_weights(mu)
        return np.sum(w / gap) / np.sum(w)

    # ---------------- finite chain with free ends ----------------
    def var_finite(self, mu, ell):
        """Var(Bhat_mu) for Bhat = (1/ell) int_0^ell c_mu(s) ds, free ends (Van Loan)."""
        H0 = self.H[0] - self.E0 * sp.identity(self.sec[0].n)
        Hm = self.H[mu] - self.E0 * sp.identity(self.sec[mu].n)
        n0, nm = H0.shape[0], Hm.shape[0]
        c = self.c[mu]
        v = self.v_end
        Z = v @ expm_multiply(-ell * H0, v)
        Z3 = sp.bmat([[-H0, c.T, None], [None, -Hm, c], [None, None, -H0]], format="csr")
        x = np.concatenate([np.zeros(n0 + nm), v])
        y = expm_multiply(ell * Z3, x)[:n0]
        second = 2 * (v @ y) / Z / ell ** 2
        if mu != 0:
            return second
        Z2 = sp.bmat([[-H0, c], [None, -H0]], format="csr")
        y1 = expm_multiply(ell * Z2, np.concatenate([np.zeros(n0), v]))[:n0]
        first = (v @ y1) / Z / ell
        return second - first ** 2


def var_series(model, mu, ell0=1 / 32, nsq=14):
    """Var(Bhat_mu) (mu != 0) at ell = ell0 * 2^n, n=0..nsq, free ends.
    Dense Van Loan block exponential at ell0, then repeated squaring (exact semigroup)."""
    from scipy.linalg import expm
    H0 = model.H[0].toarray() - model.E0 * np.eye(model.sec[0].n)
    Hm = model.H[mu].toarray() - model.E0 * np.eye(model.sec[mu].n)
    c = model.c[mu].toarray()
    n0, nm = H0.shape[0], Hm.shape[0]
    Z3 = np.zeros((2 * n0 + nm, 2 * n0 + nm))
    Z3[:n0, :n0] = -H0; Z3[:n0, n0:n0 + nm] = c.T
    Z3[n0:n0 + nm, n0:n0 + nm] = -Hm; Z3[n0:n0 + nm, n0 + nm:] = c
    Z3[n0 + nm:, n0 + nm:] = -H0
    E = expm(ell0 * Z3)
    v = model.v_end
    ells, out = [], []
    ell = ell0
    for n in range(nsq + 1):
        Z = v @ E[:n0, :n0] @ v
        second = 2 * (v @ E[:n0, n0 + nm:] @ v) / Z / ell ** 2
        ells.append(ell); out.append(second)
        E = E @ E
        ell *= 2
    return np.array(ells), np.array(out)
