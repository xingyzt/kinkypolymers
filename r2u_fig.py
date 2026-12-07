"""<R_par^2>, <R_perp^2> vs chain length in the uniaxial phase, from r2_uniaxial.json (run r2_uniaxial.py 8 first).
Dashed lines at the correlation lengths l_par, l_perp. Writes figures/R2_uniaxial.pdf."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "font.size": 11,
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
d = json.load(open("r2_uniaxial.json"))
x = np.logspace(-3, 5, 800)
def R2(w, D):
    w, D = np.array(w)[:, None], np.array(D)[:, None]
    return (w * (2 * x / D - 2 * (1 - np.exp(-D * x)) / D ** 2)).sum(0)
cpar, cperp = "#2b6cb0", "#7fb3dc"
f, a = plt.subplots(figsize=(3.4, 2.9), constrained_layout=True)
a.loglog(x, R2(d["w_par"], d["D_par"]), color=cpar, lw=1.4)
a.loglog(x, R2(d["w_perp"], d["D_perp"]), color=cperp, lw=1.4)
a.axvline(d["l_par"], color=cpar, lw=0.96, ls="--"); a.axvline(d["l_perp"], color=cperp, lw=0.96, ls="--")
a.text(0.6 * d["l_par"], 3e4, r"$\ell_\parallel$", fontsize=11, ha="right", color=cpar)
a.text(0.6 * d["l_perp"], 3e4, r"$\ell_\perp$", fontsize=11, ha="right", color=cperp)
a.text(1200, 5e3, r"$\langle R_\parallel^2\rangle$", fontsize=11, ha="center", color=cpar)
a.text(300, 2.5, r"$\langle R_\perp^2\rangle$", fontsize=11, color=cperp)
a.set_xlim(1e-2, 1e4); a.set_ylim(1e-5, 1e6)
a.set_xlabel(r"$\ell\ [\lambda_{yy}]$"); a.set_ylabel(r"$\langle R^2\rangle\ [\lambda_{yy}^2]$")
f.savefig("figures/R2_uniaxial.pdf")
