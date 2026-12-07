"""Segment-length scaling of the edge polarization <P^2> and of the twist variance Var(Tw_l) for the locked tangent with
intrinsic twist (twist-only ribbon of pendulum.py; lengths in units of M_zz, u = M_zz h, w = M_zz omega_0).
Both follow from the spectrum of the tilted Mathieu operator H(w) (biorthogonal left/right eigenvectors):
  <P^2>(l)     = 2 Re sum_n A_n [l/D_n - (1 - e^{-D_n l})/D_n^2]            (pendulum.PP; odd sector, e^{i chi})
  Var(Tw_l)    = l + 2 Re sum_{n != 0} a_n [l/D_n - (1 - e^{-D_n l})/D_n^2]  (even sector, twist rate K = i n + w)
with a_n = <L0|K|R_n><L_n|K|R0>, D_n = E_n - E_0. The bare term l is the free-face diffusion (-d^2H/dt^2 = 1);
l -> inf gives Var/l -> chi_tw = 1 - E0''(w). The mean is exactly <Tw_l> = <omega_z> l at every l (stationary chain).
Writes scaling_lt.json and num_scaling.tex; the figure is made by fig_scaling.py."""
import json, numpy as np
from pendulum import Hmat, _eig, edge, tz, twist, slowest
import numtex


def tw_spec(u, w, N=60):
    n, H = Hmat(u, w, 0, N); e, L, R = _eig(H); j = np.argmin(e.real)
    K = np.diag(1j * n + w)
    a = (L[:, j].conj() @ K @ R) * (L.conj().T @ K @ R[:, j]); D = e - e[j]
    m = np.arange(len(e)) != j
    return a[m], D[m], float(np.real(L[:, j].conj() @ K @ R[:, j]))


def var_tw(u, w, ell):
    a, D, _ = tw_spec(u, w); ell = np.atleast_1d(ell)[:, None]
    return np.real(ell[:, 0] + 2 * np.sum(a * (ell / D - (1 - np.exp(-D * ell)) / D ** 2), axis=1))


def pp(u, w, ell):
    A, D = edge(u, w); ell = np.atleast_1d(ell)[:, None]
    return np.real(2 * np.sum(A * (ell / D - (1 - np.exp(-D * ell)) / D ** 2), axis=1))


def slope(x, y): return np.gradient(np.log(y), np.log(x))


if __name__ == "__main__":
    # checks: long-l limits against E0'' and PP, mean against the Hellmann-Feynman rate, free rotor
    for u, w in ((8.0, 0.0), (8.0, 1.0), (8.0, 3.0), (1e-9, 0.7)):
        a, D, rate = tw_spec(u, w); chi = 1 + 2 * np.real(np.sum(a / D)); t = twist(u, w)
        print(f"check u={u:g} w={w:g}: chi_spec={chi:.8f} chi_E0''={t['chi']:.8f} rate_K={rate:.8f} rate_HF={t['rate']:.8f}")
    ell = np.logspace(-3, 8, 441)
    out = {}
    for u in (4.0, 8.0, 16.0):
        wc = 4 / np.pi * np.sqrt(u); nK = tz(u); wK = 1 / (2 * np.sqrt(u)); rows = []
        for x in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5):
            w = x * wc; lam = np.pi * w
            V = var_tw(u, w, ell); P = pp(u, w, ell); t = twist(u, w)
            Dslow, _ = slowest(u, w)
            sV, sP = slope(ell, V), slope(ell, P)
            i0 = np.argmin(sV)                                    # deepest caging
            plateau = float(V[i0]); s_min = float(sV[i0])
            # crossover to linear growth: where Var reaches twice its plateau value (beyond the minimum slope)
            k = np.where((np.arange(len(ell)) > i0) & (V > 2 * plateau))[0]; lx = float(ell[k[0]]) if len(k) else None
            # edge: end of the l^2 regime, where the local exponent of <P^2> drops below 1.5; minimum exponent (stall)
            kp = np.where(sP < 1.5)[0]; lP = float(ell[kp[0]]) if len(kp) else None
            r = dict(u=u, x=x, w=w, lam=lam, chi=t["chi"], rate=t["rate"], plateau=plateau, slopeVmin=s_min, ell_cross=lx,
                     ell_cross_dilute=float(1 / (2 * np.sqrt(u) * np.pi ** 2 * nK * np.cosh(lam))),
                     ellP=lP, ellP_dilute=float(1 / (2 * nK * np.cosh(lam))), slopePmin=float(sP[(ell > 1e-1)].min()),
                     Gamma=float(Dslow.real), q=float(abs(Dslow.imag)), PPlong=float(P[-1] / ell[-1]), Vlong=float(V[-1] / ell[-1]),
                     V=V.tolist(), P=P.tolist())
            rows.append(r)
            print(f"u={u:g} x={x:.2f} chi={t['chi']:.4g} plateau={plateau:.4f} (1/2sqrt u={1/(2*np.sqrt(u)):.4f}) minslopeV={s_min:.3f} "
                  f"l_x={lx} (dilute {r['ell_cross_dilute']:.3g}) l_P={lP} (dilute {r['ellP_dilute']:.3g}) minslopeP={r['slopePmin']:.3f} "
                  f"Gamma={r['Gamma']:.3g} q={r['q']:.3g} rate={t['rate']:.3g}", flush=True)
        out[f"{u:g}"] = dict(u=u, wc=wc, nK=nK, wK=wK, rows=rows)
    json.dump(dict(ell=ell.tolist(), runs=out), open("scaling_lt.json", "w"))
