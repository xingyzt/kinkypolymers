"""Achiral mean field: fig_MF.pdf/png and num_MF.tex (macros quoted in notes_v2.tex, section 'Mean field of an achiral nematic'
and 'The kink window of the self-consistent phase'). Reads mf_exact_M*.json and mf_phase_M*.json."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import brentq
from pendulum import tz
import numtex
import os; Ms = [M for M in (0.5, 1, 2, 4) if os.path.exists(f"mf_phase_M{M:g}.json")]; NM = {0.5: "Half", 1: "One", 2: "Two", 4: "Four"}
SEQ = {0.5: "#c7defa", 1: "#84b9f3", 2: "#4a93e6", 4: "#0b3a78"}; GRAY = "#666666"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888888", "lines.linewidth": 1.8, "lines.markersize": 4, "legend.frameon": False})
X = {M: json.load(open(f"mf_exact_M{M:g}.json")) for M in Ms}
P = {M: json.load(open(f"mf_phase_M{M:g}.json")) for M in Ms}
u1 = {N: brentq(lambda u: tz(u) / (2 * np.sqrt(u)) - 1 / N, 0.05, 5) for N in (10, 20, 50)}
N = {}
# New notation (2026-12-03) at the output stage only: fields alpha = (2/3) kappa, beta = h/2; couplings aA = alpha_old,
# bA = beta_old/2; u = M_zz beta = u_old/2; r = alpha/beta = (4/3) r_old. The computation below keeps the old symbols.
FK, FH, FB, FU, FR = 2 / 3, 1 / 2, 1 / 2, 1 / 2, 4 / 3   # factors for kappa, h, beta (coupling), u, r
def cv(v, fac, fmt):
    """v * fac, to as many significant figures as format(v, fmt) shows."""
    s_ = format(v, fmt); return numtex.f(v * fac, len(s_.lstrip("-0.").replace(".", "")))
def cross(x, y, level, start=0):
    """First x (linear interpolation) at which y crosses level, searching from index start."""
    for i in range(max(start, 0), len(y) - 1):
        if (y[i] - level) * (y[i + 1] - level) <= 0 and y[i] != y[i + 1]:
            return x[i] + (x[i + 1] - x[i]) * (level - y[i]) / (y[i + 1] - y[i])
    return None
dev = []; tpdev = []
for M in Ms:
    x = X[M]; nm = NM[M]
    N["aIU" + nm] = f"{x['alpha_IU']:.2f}"; N["sJ" + nm] = f"{x['sigma1_jump']:.2f}"; N["aSp" + nm] = f"{x['alpha_sp']:.2f}"
    r8 = next(r for r in x["rows"] if abs(r["alpha"] - 8) < 1e-9)
    N["bc" + nm] = cv(r8['beta_c'] * M, FB, ".2f"); N["bp" + nm] = cv(r8['beta_c_pred'], FB, ".2f")   # beta_c_pred = 1/<(Re c2)^2> is already beta_c M_zz (old); new (bA)_c M_zz = 1/(2<(Re c2)^2>)
    dev += [100 * (r["beta_c_pred"] / (r["beta_c"] * M) - 1) for r in x["rows"] if "beta_c" in r]
    # triple point: B boundary at alpha_IU (interpolate beta_t between the last I-B and first U-B rows)
    B = [b for b in P[M]["boundary"] if b["beta_t"] is not None]
    iU = next(i for i, b in enumerate(B) if b["from_phase"] == "U")
    a0, a1 = B[iU - 1]["alpha"], B[iU]["alpha"]; b0, b1 = B[iU - 1]["beta_t"], B[iU]["beta_t"]
    aT = x["alpha_IU"]; bT = b0 + (b1 - b0) * (aT - a0) / (a1 - a0)
    N["tpA" + nm] = f"{aT:.2f}"; N["tpB" + nm] = cv(bT, FB, ".2f")
    # end of the first-order U-B segment: the contiguous run of U-side points with a sigma2 jump > 0.1 starting at alpha_IU.
    # Spline noise gives isolated spurious jumps (spurLow for M <= 2, spurFour for M = 4); if any occur outside the run,
    # the tables do not resolve the order of the transition and tc is reported as n.r.
    UB = [b for b in B if b["from_phase"] == "U"]; run = []
    for b in UB:
        if b["s2_jump"] > 0.1: run.append(b)
        else: break
    stray = [b for b in UB[len(run):] if b["s2_jump"] > 0.1]
    P[M]["spur"] = max([b["s2_jump"] for b in UB[len(run):]] + [0.0])   # largest spurious sigma2 jump at a continuous onset
    N["tc" + nm] = "n.r." if stray else (f"{run[-1]['alpha'] + 0.05:.1f}" if run else "--")
    P[M]["fo_alpha"] = run[-1]["alpha"] if (run and not stray) else None
    P[M]["triple"] = (aT, bT)
    # direct (table-free) triple point and end of the first-order U-B segment (mf_direct.py, l_max = 16) replace the table values
    if os.path.exists(f"mf_direct_M{M:g}_L16.json"):
        Dd = json.load(open(f"mf_direct_M{M:g}_L16.json"))
        N["tpBTab" + nm], N["tcTab" + nm] = N["tpB" + nm], N["tc" + nm]
        N["tpB" + nm], N["tc" + nm] = cv(Dd['beta_T'], FB, ".2f"), f"{Dd['alpha_tc']:.2f}"
        tpdev.append(100 * abs(bT / Dd["beta_T"] - 1))
        P[M]["fo_alpha"] = Dd["alpha_tc"]; P[M]["triple"] = (aT, Dd["beta_T"])
    # table onset against the exact spinodal, on the continuous part of the U-B boundary (one-sided: the table onset is low)
    ex = sorted([(r["alpha"], r["beta_c"]) for r in x["rows"] if "beta_c" in r])
    fo = P[M]["fo_alpha"] if P[M]["fo_alpha"] is not None else -1
    sd = [100 * (1 - b["beta_t"] / np.interp(b["alpha"], *zip(*ex))) for b in UB if b["alpha"] > fo + 0.05 and ex[0][0] <= b["alpha"] <= ex[-1][0]]
    N["specDev" + nm] = f"{max(abs(v) for v in sd):.1f}"   # largest |deviation| (%); the table onset is low at the largest ones
bc8 = np.array([float(N["bc" + NM[M]]) for M in Ms])
N["predDevLo"], N["predDevHi"] = f"{min(dev):+.0f}", f"{max(dev):+.0f}"   # signed percent deviation of the estimate from the exact value
N["tpDev"] = f"{max(tpdev):.1f}"   # largest table-vs-direct difference of the triple-point beta (%)
N["bcVar"] = f"{100 * (bc8.max() - bc8.min()) / bc8.mean():.0f}"
N["spurLow"] = f"{max(P[M]['spur'] for M in Ms if M <= 2):.2f}"; N["spurFour"] = f"{P[4]['spur']:.2f}"
print("largest spurious sigma2 jumps:", {M: P[M]["spur"] for M in Ms})
# ---------- cut alpha = 8 ----------
def cut(M, a="8.0"): return [r for r in P[M]["cuts"][a] if "nK" in r]
c1 = cut(1); xx = np.array([r["x"] for r in c1]); rr = np.array([r["r"] for r in c1]); uu = np.array([r["u"] for r in c1])
N["uDeep"] = cv(np.interp(3.0, xx, uu), FU, ".1f")
N["xrFive"] = f"{cross(xx, rr, 5):.2f}"; N["xrTwo"] = f"{cross(xx, rr, 2):.2f}"   # old r = 5, 2 is new r = 20/3, 8/3
N["uAtrFive"] = cv(np.interp(cross(xx, rr, 5), xx, uu), FU, ".1f")   # face pinning where the cut passes r_old = 5 (new r = 20/3)
rs1 = sorted([r for r in X[1]["rows"] if "beta_c" in r], key=lambda r: r["alpha"])   # alpha dependence of beta_c M_zz at M_zz = M_yy
N["bcAHi"], N["aFirstOne"] = cv(rs1[0]['beta_c'], FB, ".2f"), f"{rs1[0]['alpha']:.1f}"
N["bcALo"], N["aLastOne"] = cv(rs1[-1]['beta_c'], FB, ".2f"), f"{rs1[-1]['alpha']:.0f}"
from pendulum import tz as tz_lt
def q_sketch(M, r):
    """n_H/n_K from the two reduced models: twist-free hairpin (planar rotor, mass M_yy, u_H = (2r+1) M_yy u / (4 M_zz)) and
    locked-tangent kink (mass M_zz, u); both are Mathieu instantons, n = tz(u)/M (lengths in M_yy, M_yy = 1)."""
    uH = (2 * r["r"] + 1) * r["u"] / (4 * M)
    return M * tz_lt(uH) / tz_lt(r["u"])
def window(M, a="8.0", ut=u1[20], full=False):
    c = cut(M, a); x = np.array([r["x"] for r in c]); u = np.array([r["u"] for r in c])
    q = np.array([r["nH"] / r["nK"] for r in c]) if full else np.array([q_sketch(M, r) for r in c])
    lo = cross(x, u, ut)
    if lo is None: return None
    i0 = int(np.searchsorted(x, lo))
    if q[i0] > 1:  # hairpins already dominate at the lower edge
        return dict(lo=lo, hi=None, none=True, qmin=float(q[i0:].min()))
    hi = cross(x, q, 1.0, i0)
    sel = (x >= lo) & (x <= (hi if hi else x[-1]))
    return dict(lo=lo, hi=hi, none=False, umax=float(np.interp(hi, x, u)) if hi else float(u[sel].max()),
                qlo=float(q[sel].min()), qhi=float(q[sel].max()), xend=float(x[-1]))
rows = []
for M in Ms:
    w = window(M); lab = {0.5: r"$\tfrac12$", 1: "1", 2: "2", 4: "4"}[M]
    if w is None or w["none"]:
        rows.append(f"{lab} & none & -- & $>{w['qmin']:.2g}$\\\\" if w else f"{lab} & none & -- & --\\\\")
    else:
        win = f"{w['lo']:.2f}--{w['hi']:.2f}" if w["hi"] else f"$\\ge{w['lo']:.2f}$ (to the end of the scan, {w['xend']:.2f})"
        rows.append(f"{lab} & {win} & {cv(w['umax'], FU, '.1f')} & {w['qlo']:.2g}--{w['qhi']:.2g}\\\\")
    P[M]["window"] = w
N["KinkWindowTable"] = (r"\begin{tabular}{lccc}\toprule $M_{zz}/M_{yy}$ & kink window ($bA/(bA)_c$) & largest $u$ in window & $n_H/n_K$ in window\\\midrule "
                        + " ".join(rows) + r"\bottomrule\end{tabular}")
for k, Nw in (("Ten", 10), ("Twenty", 20), ("Fifty", 50)):
    w = window(1, ut=u1[Nw]); N["xLow" + k] = f"{w['lo']:.2f}"
for k, a in (("Six", "6.0"), ("Eight", "8.0"), ("Twelve", "12.0")):
    w = window(1, a); N["xUp" + k] = f"{w['hi']:.2f}" if w and w["hi"] else "--"
    wf = window(1, a, full=True); N["xUp" + k + "Full"] = f"{wf['hi']:.2f}" if wf and wf["hi"] else "--"
for M in Ms:   # full-model (finite-bending, four-level) window edges, for the bending digression
    wf = window(M, full=True); NMs = {0.5: "Half", 1: "One", 2: "Two", 4: "Four"}[M]
    N["winFull" + NMs] = ("none" if (wf is None or wf["none"]) else (f"{wf['lo']:.2f}--{wf['hi']:.2f}" if wf["hi"] else f"$\\ge{wf['lo']:.2f}$"))
wd = []   # largest difference of the upper window edge (beta/beta_c), sketch against full model
for M in Ms:
    ws_, wf_ = window(M), window(M, full=True)
    if ws_ and wf_ and ws_["hi"] and wf_["hi"]:
        wd.append(abs(ws_["hi"] - wf_["hi"]))
        # per stiffness; at M_zz = M_yy the crossing sits at kappa = 3h/2 (r = 3/2), where u_H = u in the sketch and the full
        # operator is symmetric under y <-> z, so the two agree there by construction
        N["winDiff" + {0.5: "Half", 1: "One", 2: "Two", 4: "Four"}[M]] = f"{abs(ws_['hi'] - wf_['hi']):.3f}"
        print("upper edge sketch vs full, M =", M, ws_["hi"], wf_["hi"])
for a_ in ("6.0", "8.0", "12.0"):
    ws_, wf_ = window(1, a_), window(1, a_, full=True)
    if ws_ and wf_ and ws_["hi"] and wf_["hi"]:
        wd.append(abs(ws_["hi"] - wf_["hi"])); print("upper edge sketch vs full, M = 1, alpha =", a_, ws_["hi"], wf_["hi"])
N["winDiff"] = f"{max(wd):.2f}"
# hairpin spacing 1/n_H (reduced model, lengths in M_yy) inside the self-consistent kink window: the alpha = 8 cuts have
# kappa ~ 5-7, far from the fixed-field point (u, r) = (8, 5), kappa = 40, where hairpins are absent on any realistic length
def hsp(M, a="8.0"):
    w = window(M, a)
    if not w or w["none"]: return None
    c = [r for r in cut(M, a) if w["lo"] <= r["x"] <= (w["hi"] or w["xend"])]   # no upper edge: window runs to the end of the scan
    return [1 / tz_lt((2 * r["r"] + 1) * r["u"] / (4 * M)) for r in c], [r["r"] * r["u"] / M for r in c]
for M, k in ((1, "One"), (0.5, "Half")):
    sp_, ka_ = hsp(M); N["HSpWin" + k + "Lo"], N["HSpWin" + k + "Hi"] = f"{min(sp_):.0f}", f"{max(sp_):.0f}"
    print("hairpin spacing in window, M =", M, min(sp_), max(sp_), "kappa", min(ka_), max(ka_))
spa = [v for a_ in ("6.0", "8.0", "12.0") for v in (hsp(1, a_) or ([], []))[0]]
N["HSpWinAlphaLo"], N["HSpWinAlphaHi"] = numtex.f(min(spa), 2), numtex.f(max(spa), 2)
ka8 = hsp(1)[1]; N["kappaWinLo"], N["kappaWinHi"] = cv(min(ka8), FK, ".1f"), cv(max(ka8), FK, ".1f")   # uniaxial field alpha M_yy (new)
# locked-tangent kink density per M_yy inside the kink windows (all stiffnesses with a window)
nkw = []
for M in Ms:
    w = window(M)
    if w and not w["none"]:
        nkw += [tz_lt(r["u"]) / M for r in cut(M) if w["lo"] <= r["x"] <= (w["hi"] or w["xend"])]
N["nKWinLo"], N["nKWinHi"] = numtex.f(min(nkw), 1), numtex.f(max(nkw), 1)
print("n_K per M_yy in the windows:", min(nkw), max(nkw))
print("alpha = 6-12:", min(spa), max(spa))
nxw = []   # size of the (negative) correlation amplitude n_X relative to n_H inside the window: the four-level accuracy there
for M in Ms:
    w = P[M]["window"]
    if w and not w["none"]:
        for r in cut(M):
            if r["x"] >= w["lo"] and r["x"] <= (w["hi"] if w["hi"] else 1e9): nxw.append(r["nX"] / r["nH"])
N["nXwin"] = f"{100 * max(abs(min(nxw)), abs(max(nxw))):.0f}"
N["uWinMax"] = cv(max(P[M]['window']['umax'] for M in Ms if P[M]['window'] and not P[M]['window']['none']), FU, ".0f")
q1 = np.array([q_sketch(1, r) for r in c1]); N["uHKcross"] = cv(np.interp(cross(xx, q1, 1.0), xx, uu), FU, ".1f")
q1f = np.array([r["nH"] / r["nK"] for r in c1]); N["uHKcrossFull"] = cv(np.interp(cross(xx, q1f, 1.0), xx, uu), FU, ".1f")
numtex.write("num_MF.tex", N, "v2/mf_fig.py"); print(N)
# ---------- figure ----------
fig, axs = plt.subplots(2, 3, figsize=(7.4, 5.0), constrained_layout=True); ax = axs.ravel()
for M in Ms:
    c = SEQ[M]; x = X[M]; B = [b for b in P[M]["boundary"] if b["beta_t"] is not None]
    fa = P[M]["fo_alpha"]
    B1 = [b for b in B if b["from_phase"] == "I" or (fa is not None and b["alpha"] <= fa + 1e-9)]   # first-order part of the B boundary
    # panel (a) in the layout of Sagireddy et al. Fig. 7A: bA across, aA up; small-aA I-B rows from mf_phase_ext.py
    Bx = [b for b in json.load(open(f"mf_phase_ext_M{M:g}.json"))["boundary"] if b["beta_t"] is not None] \
        if os.path.exists(f"mf_phase_ext_M{M:g}.json") else []
    Ba = sorted(Bx + B1, key=lambda b: b["alpha"])
    ax[0].plot([FB * b["beta_t"] for b in Ba], [b["alpha"] for b in Ba], color=c, label=fr"$M_{{zz}}/M_{{yy}}={M:g}$")
    rs = [r for r in x["rows"] if "beta_c" in r]
    ax[0].plot([FB * r["beta_c"] for r in rs], [r["alpha"] for r in rs], "--", color=c, lw=1.1)
    aT, bT = P[M]["triple"]; bT = FB * bT
    ax[0].plot([0, bT], [aT, aT], ":", color=c, lw=1.2); ax[0].plot(bT, aT, "o", color=c, mec="k", mew=0.5, ms=5)
    ax[1].plot([r["alpha"] for r in rs], [FB * r["beta_c"] * M for r in rs], color=c, label=fr"${M:g}$")
    ax[1].plot([r["alpha"] for r in rs], [FB * r["beta_c_pred"] for r in rs], ":", color=c, lw=1.2)
    cc = [r for r in P[M]["cuts"]["8.0"] if r["s2"] > 2e-3 and not r["edge"]]
    xs = [r["x"] for r in cc]
    ax[2].plot(xs, [r["s2"] for r in cc], color=c); ax[2].plot(xs, [r["s1"] for r in cc], "--", color=c, lw=1.1)
    ax[3].plot(xs, [FU * r["u"] for r in cc], color=c)
    ax[4].semilogy(xs, [FR * r["r"] for r in cc], color=c)
    cd = [r for r in cc if "nK" in r and r["nK"] > 0 and r["nH"] > 0]
    cs = [r for r in cc if r["u"] > 0.05]
    ax[5].semilogy([r["x"] for r in cs], [q_sketch(M, r) for r in cs], color=c)
    ax[5].semilogy([r["x"] for r in cd], [r["nH"] / r["nK"] for r in cd], ":", color=c, lw=1.1)
ax[0].plot(1.6, 4.8, "*", color="#d62728", mec="k", mew=0.4, ms=8, zorder=5)   # Sagireddy et al. Fig. 7A triple point (A3 = A2)
ax[0].text(1.68, 5.05, "Ref. Fig. 7A", fontsize=6, color="#d62728")
ax[0].set(xlabel=r"$bA\,M_{yy}$", ylabel=r"$aA\,M_{yy}$", title="(a) phase map", xlim=(0, 3), ylim=(0, 8))
ax[0].text(0.25, 1.5, "I", fontsize=9); ax[0].text(0.25, 6.6, "U", fontsize=9); ax[0].text(2.6, 6.6, "B", fontsize=10)
ax[1].set(xlabel=r"$aA\,M_{yy}$", ylabel=r"$(bA)_cM_{zz}$", title=r"(b) U--B spinodal")
ax[1].axhline(1, color=GRAY, lw=0.8); ax[1].text(0.97, 0.05, r"dotted: estimate $1/[2\langle(\mathrm{Re}\,c_2)^2\rangle]$" + "\nline: locked tangent, 1", transform=ax[1].transAxes, fontsize=6, color=GRAY, ha="right")
ax[2].set(xlabel=r"$bA/(bA)_c$ ($aA=8$)", ylabel="order parameter", title=r"(c) $\sigma_2$ (solid), $\sigma_1$ (dashed)", xlim=(1, 4))
ax[3].axhline(FU * u1[20], color=GRAY, lw=0.8, ls="--"); ax[3].text(3.0, FU * u1[20] + 0.15, r"$u_1$", fontsize=7, color=GRAY)
ax[3].set(xlabel=r"$bA/(bA)_c$", ylabel=r"$u=M_{zz}\beta$", title="(d) face pinning", xlim=(1, 4))
ax[4].axhline(20 / 3, color=GRAY, lw=0.8, ls=":"); ax[4].set(xlabel=r"$bA/(bA)_c$", ylabel=r"$r=\alpha/\beta$", title="(e) field ratio", xlim=(1, 4))
ax[5].axhline(1, color=GRAY, lw=0.8); ax[5].set(xlabel=r"$bA/(bA)_c$", ylabel=r"$n_H/n_K$", title="(f) hairpins per kink", xlim=(1, 4))
ax[5].text(0.97, 0.05, "solid: action sketch\ndotted: full bending model", transform=ax[5].transAxes, fontsize=6, color=GRAY, ha="right")
h0, l0 = ax[0].get_legend_handles_labels(); fig.legend(h0, l0, loc="outside lower center", ncol=4, fontsize=7)
fig.savefig("figures/fig_MF.pdf")

# ---------- standalone phase map for defect.tex (Nematic phases): one stiffness set, shaded regions ----------
M0 = 1   # M_xx = 10 M_yy, M_zz = M_yy: Sagireddy et al. Fig. 7A (A1 = 10, A2 = A3 = 1)
B0 = [b for b in P[M0]["boundary"] if b["beta_t"] is not None]; fa0 = P[M0]["fo_alpha"]
B10 = [b for b in B0 if b["from_phase"] == "I" or (fa0 is not None and b["alpha"] <= fa0 + 1e-9)]
Bx0 = [b for b in json.load(open(f"mf_phase_ext_M{M0:g}.json"))["boundary"] if b["beta_t"] is not None]
fo = sorted([(b["alpha"], FB * b["beta_t"]) for b in Bx0 + B10])                       # first-order B boundary (I-B, then U-B)
fo = [(0.0, fo[0][1])] + fo   # I-B line is flat as aA -> 0 (continuous isotropic spinodal)
amax_fo = fo[-1][0]
sp_ = sorted([(r["alpha"], FB * r["beta_c"]) for r in X[M0]["rows"] if "beta_c" in r and r["alpha"] > amax_fo])  # continuous U-B
aT0, bT0 = P[M0]["triple"]; bT0 = FB * bT0; aIU0 = X[M0]["alpha_IU"]
ya = np.array([p[0] for p in fo + sp_]); xb = np.array([p[1] for p in fo + sp_])
yy = np.linspace(0, 8, 801); xx_ = np.interp(yy, ya, xb)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})   # Computer Modern, as in defect.tex
f2, a2 = plt.subplots(figsize=(3.4, 2.9), constrained_layout=True)
cI, cU, cB = "#deebf7", "#9ecae1", "#4f9bd1"   # shades of blue, darker = more order
a2.fill_betweenx(yy, 0, xx_, where=yy <= aIU0, color=cI, lw=0)
a2.fill_betweenx(yy, 0, xx_, where=yy >= aIU0, color=cU, lw=0)
a2.fill_betweenx(yy, xx_, 4, color=cB, lw=0)
a2.plot([p[1] for p in fo], [p[0] for p in fo], color="k", lw=0.96)
a2.plot([p[1] for p in sp_], [p[0] for p in sp_], "--", color="k", lw=0.96)
a2.plot([0, bT0], [aIU0, aIU0], color="k", lw=0.96)
a2.plot(bT0, aT0, "o", color="w", mec="k", mew=0.8, ms=5, zorder=5)
a2.set(xlabel=r"$b\cdot \lambda_{yy}A$", ylabel=r"$a\cdot \lambda_{yy}A$", xlim=(0, 4), ylim=(0, 8), xticks=[0, 1, 2, 3, 4], yticks=[0, 2, 4, 6, 8])
a2.grid(False)
a2.xaxis.label.set_size(11); a2.yaxis.label.set_size(11)   # axis labels 11 pt, same as phase labels
# phase labels, each with three ribbon segments (box 5:2:1 along t_z : t_y : t_x) in orthographic projection
from matplotlib.patches import Polygon
from scipy.spatial.transform import Rotation as _R
_el, _az = np.radians(18), np.radians(-35)
_Vx = np.array([-np.sin(_az), np.cos(_az), 0.0])                                         # screen right
_Vy = np.array([-np.sin(_el) * np.cos(_az), -np.sin(_el) * np.sin(_az), np.cos(_el)])     # screen up (lab z stays vertical)
_Vd = np.cross(_Vx, _Vy)                                                                  # toward the viewer
_half = np.array([0.35, 1.0, 2.5])                                                         # half thickness (t_x), width (t_y), height (t_z)
_fc = {0: "#ffffff", 1: "#ececec", 2: "#dcdcdc"}                                           # broad face, edge face, end face
def _box(ax, R, x0):
    for a_ in range(3):
        for sg in (1, -1):
            n = sg * R[:, a_]
            if n @ _Vd <= 0: continue                                                    # back face
            b_, c_ = [q for q in range(3) if q != a_]
            pts = []
            for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                X = R @ (np.eye(3)[a_] * sg * _half[a_] + np.eye(3)[b_] * u * _half[b_] + np.eye(3)[c_] * v * _half[c_])
                pts.append((x0 + X @ _Vx, X @ _Vy))
            ax.add_patch(Polygon(pts, closed=True, fc=_fc[a_], ec="k", lw=0.35, joinstyle="round"))
def _trio(cx, cy, Rs, w=1.05, h=1.45):
    ia = a2.inset_axes([cx - w / 2, cy - h / 2, w, h], transform=a2.transData)
    for i_, R in enumerate(Rs): _box(ia, R, 4.2 * (i_ - 1))
    ia.set_xlim(-7.2, 7.2); ia.set_ylim(-3.6, 3.6); ia.set_aspect("equal", adjustable="datalim"); ia.axis("off"); ia.patch.set_alpha(0)
Rz = lambda deg: _R.from_euler("z", deg, degrees=True).as_matrix()
a2.text(0.6, 7.35, "uniaxial", fontsize=11, ha="center"); _trio(0.6, 6.05, [Rz(0), Rz(60), Rz(120)])        # t_z vertical, spins vary
a2.text(2.95, 7.35, "biaxial", fontsize=11, ha="center"); _trio(2.95, 6.05, [Rz(-5), Rz(-5), Rz(-5)])     # t_z vertical, same spin
a2.text(1.1, 3.0, "isotropic", fontsize=11, ha="center")
_trio(1.1, 1.7, [_R.from_euler("ZYZ", e, degrees=True).as_matrix() for e in ((20, 65, 40), (130, 25, 10), (250, 105, 75))])  # all vary
f2.savefig("figures/phase.pdf")
print("phase_defect: triple", aT0, bT0, "fo_alpha", amax_fo, "I-B at aA=0.1:", fo[0])
