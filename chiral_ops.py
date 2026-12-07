"""Homogeneous biaxial order with intrinsic twist: exact levels of calH(kappa, h) - i w0 J_z with lab-D2 labels,
and Hellmann-Feynman derivatives for direct (table-free) self-consistent mean field.

Symmetry (notes Sec. 6.2, appendix Sec. 3.3). -i w0 J_z breaks body C2x, C2y but keeps lab D2 (left action), because
J_z generates the right action and both fields are lab-invariant:
  lab C2z = (-1)^m, body C2z = (-1)^k: sectors (m, k parity) = (0,0) [chi_z = +1] and (1,1) [chi_z = -1];
  lab C2y : D^l_{mk} -> (-1)^(l-m) D^l_{-m,k}.
Lab D2 acts regularly on the four wells, so the lowest level of each lab irrep (chi_y, chi_z) gives
  G_xz = E(+,-)-E(+,+) = 2(n_X+n_K),  G_xy = E(-,+)-E(+,+) = 2(n_X+n_H),  G_yz = E(-,-)-E(+,+) = 2(n_H+n_K),
the hop amplitudes n_K (C2z), n_H (C2y), n_X (C2x) between wells, equal to the body-labelled ones at w0 = 0.
The ground level is real and simple by Perron-Frobenius (real diffusion with drift on connected SO(3)); the four
lowest levels lie in four different lab blocks and cannot coalesce with each other; an exceptional point is a level
meeting the next level of its own block (validity test: imag4 < 1e-8 and gap5 > 0.1).
Derivatives: dE0/dp = <L|dH/dp|R>/<L|R>, left and right ground vectors."""
import sys, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigs, eigsh
from rlc2 import Model2, body_pi_y


def lab_pi_y(basis):
    rows, cols, vals = [], [], []
    for (l, m, k), j in basis.index.items():
        rows.append(basis.index[(l, -m, k)]); cols.append(j); vals.append(float((-1) ** ((l - m) % 2)))
    return sp.csr_matrix((vals, (rows, cols)), shape=(basis.n, basis.n))


class ChiralModel:
    SECT = ((0, 0), (1, 1))

    def __init__(self, Mzz, L=16, MXX=10.0, MYY=1.0):
        self.Mzz, self.L = Mzz, L
        self.m = Model2(M=(MXX, MYY, Mzz), kappa=0.0, L=L, sectors=self.SECT)
        self.Jz, self.Py, self.Pyb, self.I = {}, {}, {}, {}
        for s in self.SECT:
            b = self.m.B[s]
            self.Jz[s] = sp.diags([float(st[2]) for st in b.states]).tocsr()
            self.Py[s] = lab_pi_y(b); self.Pyb[s] = body_pi_y(b); self.I[s] = sp.identity(b.n, format="csr")

    def H(self, s, kappa, h, w0=0.0):
        self.m.kappa = kappa
        A = self.m.H(s, h)
        return (A - 1j * w0 * self.Jz[s]).tocsc() if w0 else A.tocsc()

    def e_herm(self, kappa, h):
        A = self.H((0, 0), kappa, h)
        return float(eigsh(A, k=1, which="SA", tol=1e-13, v0=np.ones(A.shape[0]))[0][0])

    def ground(self, kappa, h, w0=0.0):
        """E0 and dE0/dkappa, dE0/dh, dE0/dw0; sigma1 = <D^2_00>, sigma2 = <Re c2>, realized twist <omega_z>."""
        s = (0, 0); A = self.H(s, kappa, h, w0)
        P2, Rc2 = self.m.P2[s], self.m.Rc2[s]
        if w0 == 0:
            e, v = eigsh(A, k=1, which="SA", tol=1e-13, v0=np.ones(A.shape[0])); R = Lv = v[:, 0]; E = e[0]
        else:
            sig = self.e_herm(kappa, h) - 0.5; v0 = np.ones(A.shape[0], complex)
            e, vr = eigs(A, k=1, sigma=sig, which="LM", tol=1e-13, v0=v0)
            el, vl = eigs(A.T.tocsc(), k=1, sigma=sig, which="LM", tol=1e-13, v0=v0)
            R, Lv, E = vr[:, 0], vl[:, 0], e[0]
        nrm = Lv @ R; ex = lambda X: complex((Lv @ (X @ R)) / nrm)
        s1, s2, jz = ex(P2).real, ex(Rc2).real, ex(self.Jz[s])
        dw = (-1j * jz).real
        return dict(E0=float(E.real), imag=float(abs(np.imag(E))), s1=float(s1), s2=float(s2),
                    dk=float(-(2 / 3) * s1), dh=float(-s2), dw=float(dw), rate=float(w0 - dw / self.Mzz))

    def _low(self, A, n, sig):
        e = eigs(A, k=n, sigma=sig, which="LM", tol=1e-13, return_eigenvectors=False, v0=np.ones(A.shape[0], A.dtype))
        return e[np.argsort(e.real)]

    def levels4(self, kappa, h, w0=0.0, penalty=1e3, body=False):
        """Lowest level of each D2 irrep (lab labels; body labels if body=True, valid only at w0 = 0) with the
        next level of the same block. Returns n_K, n_H, n_X, imag4, gap5 and the level average E_b."""
        sig = self.e_herm(kappa, h) - 0.5
        E, nxt = {}, []
        for s, cz in ((self.SECT[0], 1), (self.SECT[1], -1)):
            A = self.H(s, kappa, h, w0); P = self.Pyb[s] if body else self.Py[s]
            for cy in (1, -1):
                e = self._low((A + penalty * (self.I[s] - cy * P) / 2).tocsc(), 4, sig)
                E[(cy, cz)] = e[0]; nxt.append(e[1])
        g0 = E[(1, 1)]
        Gxz, Gxy, Gyz = [float((E[k] - g0).real) for k in ((1, -1), (-1, 1), (-1, -1))]
        return dict(nX=(Gxz + Gxy - Gyz) / 4, nH=(Gxy + Gyz - Gxz) / 4, nK=(Gxz + Gyz - Gxy) / 4,
                    Eb=float(np.mean([v.real for v in E.values()])), E00=float(g0.real),
                    imag4=float(max(abs(v.imag) for v in E.values())),
                    gap5=float(min(z.real for z in nxt) - max(v.real for v in E.values())))
