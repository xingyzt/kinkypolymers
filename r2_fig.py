"""<R^2> vs chain length for the isotropic RLC (defect.tex eqn:R2iso):
<R^2> = 4 lam_perp l - 8 lam_perp^2 (1 - e^{-l/2 lam_perp}), lam_perp = (1/lam_xx + 1/lam_yy)^{-1}, persistence length 2 lam_perp.
Plotted in units of lam_perp, so it holds for any stiffnesses. Dashed: l = lam_perp. Writes figures/R2.pdf."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "font.size": 11,
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
x = np.logspace(-4, 5, 900); R2 = 4 * x - 8 * (1 - np.exp(-x / 2))      # x = l / lam_perp
f, a = plt.subplots(figsize=(3.4, 2.9), constrained_layout=True)
a.loglog(x, R2, color="#2b6cb0", lw=1.4)
a.text(0.012, 2.4e-5, r"$\propto\ell^2$", fontsize=11)
a.text(300, 480, r"$\propto\ell$", fontsize=11)
a.axvline(1, color="k", lw=0.96, ls="--")
a.set_xlim(0.000502, 7.96e+03); a.set_ylim(1.02e-06, 4.68e+05)
a.set_xlabel(r"$\ell\ [\lambda_\perp]$"); a.set_ylabel(r"$\langle R^2\rangle\ [\lambda_\perp^2]$")
f.savefig("figures/R2.pdf")
