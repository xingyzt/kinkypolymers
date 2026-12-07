"""Chiral twist-only RLC in the biaxial phase (defect.tex sec:Chiral). Uses pendulum.py (old notation inside:
u_old = 2 beta lam_zz, w = lam_zz omega_0). Left: realized twist <omega_z>/omega_0; right: twist susceptibility
chi_tw = lam_zz Var(Tw)/l = d<omega_z>/d omega_0, vs omega_0/omega_c, omega_c = 4 sqrt(2 beta lam_zz)/(pi lam_zz).
Dotted: zero temperature (kink lattice). Writes figures/chiral.pdf."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pendulum import twist, classical, tz
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "font.size": 11,
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
cols = {1: "#9ecae1", 2: "#4f9bd1", 4: "#08519c"}
x = np.linspace(0, 1.6, 161); out = {}
f, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.9), constrained_layout=True)
for bl, c in cols.items():
    uo = 2 * bl; wc = 4 / np.pi * np.sqrt(uo)
    T = [twist(uo, xi * wc) for xi in x]
    r = np.array([t["rate"] for t in T]); chi = np.array([t["chi"] for t in T])
    frac = np.where(x > 0, r / np.maximum(x * wc, 1e-12), np.nan)
    frac[0] = chi[0]                                   # limit omega_0 -> 0: <omega_z>/omega_0 -> chi_tw(0)
    a1.plot(x, frac, color=c, lw=1.4, label=rf"$\beta\lambda_{{zz}}={bl}$")
    a2.semilogy(x, chi, color=c, lw=1.4)
    out[bl] = dict(wc=wc, nK=tz(uo), chi0=float(chi[0]), frac=frac.tolist(), chi=chi.tolist())
xc = np.linspace(0, 1.6, 161); wc4 = 4 / np.pi * np.sqrt(8)
a1.plot(xc, [classical(8, xi * wc4) / (xi * wc4) if xi > 0 else 0 for xi in xc], color="k", lw=0.96, ls=":")
a1.text(0.97, 0.3, r"$T=0$", fontsize=11, ha="right")
a1.set(xlim=(0, 1.6), ylim=(0, 1.05)); a1.set_xlabel(r"$\omega_0\ [\omega_c]$"); a1.set_ylabel(r"$\langle\omega_z\rangle\ [\omega_0]$")
a1.legend(fontsize=9, frameon=False, loc="upper left")
a2.set(xlim=(0, 1.6), ylim=(1e-3, 5)); a2.set_xlabel(r"$\omega_0\ [\omega_c]$"); a2.set_ylabel(r"$\langle\delta\mathrm{Tw}^2\rangle\ [\ell/\lambda_{zz}]$")
f.savefig("figures/chiral.pdf")
json.dump(dict(x=x.tolist(), runs=out), open("chiral_fig.json", "w"))
for bl in cols: print(bl, "wc", out[bl]["wc"], "nK", out[bl]["nK"], "chi0", out[bl]["chi0"], "pi^2 nK", np.pi**2*out[bl]["nK"])
