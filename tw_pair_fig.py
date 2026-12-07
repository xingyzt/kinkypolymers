"""Twist variance <Tw^2> vs segment length, twist-only RLC (defect.tex fig:VarTw), shared vertical axis.
Left: isotropic, <Tw^2> = l/lam_zz (eqn:TwIso). Right: biaxial at beta lam_zz = 4 from the Mathieu spectrum
(scaling_lt.var_tw, old notation inside: u_old = 2 beta lam_zz). Writes figures/Tw_var_pair.pdf."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scaling_lt import var_tw, tw_spec
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "font.size": 11,
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
bl = 4.0; uo = 2 * bl
x = np.logspace(-4, 7, 1100); V = var_tw(uo, 0.0, x)
a, D, _ = tw_spec(uo, 0.0); chi = 1 + 2 * np.real(np.sum(a / D)); icpt = -2 * np.real(np.sum(a / D ** 2))
w, lx = 1 / (2 * np.sqrt(2 * bl)), icpt / chi
c, cd = "#2b6cb0", "#7fb3dc"
f, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True, constrained_layout=True)
a1.loglog(x, x, color=c, lw=1.4); a1.axvline(1, color="k", lw=0.96, ls="--")
a1.text(3e-3, 1.5e-4, r"$\propto\ell$", fontsize=11)
a2.loglog(x, V, color=c, lw=1.4)
for v, lab in ((w, r"$\ell_T$"), (lx, r"$\ell_\times$")):
    a2.axvline(v, color=cd, lw=0.96, ls="--"); a2.text(0.6 * v, 2e3, lab, fontsize=11, ha="right", color=cd)
a2.text(3e-3, 1.5e-4, r"$\propto\ell$", fontsize=11)
a2.text(3.2, 0.05, r"confined", fontsize=11, ha="center")
a2.text(3e4, 8, r"$\propto\ell$", fontsize=11)
for ax in (a1, a2):
    ax.set_xlim(1e-4, 1e7); ax.set_ylim(1e-5, 1e5); ax.set_xlabel(r"$\ell\ [\lambda_{zz}]$")
a1.set_ylabel(r"$\langle\mathrm{Tw}^2\rangle$")
f.savefig("figures/Tw_var_pair.pdf")
print(dict(w=w, lx=lx))
