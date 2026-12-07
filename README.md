# Polymer defects in the biaxial nematic phase - Accompanying code

## Quick start

```bash
pip install -r requirements.txt      # numpy, scipy, matplotlib, sympy
./make_figures.sh                    # ~30 s; writes figures/*.pdf from the cached json
./make_data.sh                       # optional, slow: recomputes all cached json from scratch
```

Use `PY=/path/to/python ./make_figures.sh` to pick an interpreter.

## Figure → script → data

| figure in `defect.tex` | script | inputs |
|---|---|---|
| `R2.pdf` (isotropic ⟨R²⟩) | `r2_fig.py` | closed form |
| `R2_uniaxial.pdf` (⟨R∥²⟩, ⟨R⊥²⟩, uniaxial phase) | `r2u_fig.py` | `r2_uniaxial.json` ← `r2_uniaxial.py 8` |
| `phase.pdf` (mean-field phase diagram) | `mf_fig.py` | `mf_exact_M*.json`, `mf_phase_M*.json`, `mf_phase_ext_M*.json`, `mf_direct_M*_L16.json` |
| `Tw_var_pair.pdf` (twist variance) | `tw_pair_fig.py` | Mathieu spectrum (`scaling_lt.py`, `pendulum.py`) |
| `chiral.pdf` (chiral twist, susceptibility) | `chiral_fig.py` | Mathieu spectrum (`pendulum.py`) |
| `packing.pdf`, `frame.pdf` (schematics) | drawn in Inkscape | `drawings/` (`frame.svg` is the source of `frame.pdf`; `packing.pdf` has no separate source) |

Data pipeline for `phase.pdf`, for each M_zz ∈ {0.5, 1, 2, 4} (see `make_data.sh`):

```
sc_grid.py  → sc_grid_M*_w0_L16.json ─┬→ mf_phase_ext.py → mf_phase_ext_M*.json
mf_exact.py → mf_exact_M*.json ───────┼→ mf_phase.py     → mf_phase_M*.json
                                      └→ mf_direct.py    → mf_direct_M*_L16.json
```

## Modules

| file | what |
|---|---|
| `rlc.py` | Wigner-D transfer operator of the rigid-rotor chain (uniaxial field). |
| `rlc2.py` | Full (l, m, k) basis with biaxial field; used by `sc_grid`, `mf_exact`, `mf_phase`, `chiral_ops`. |
| `chiral_ops.py` | Transfer operator with chirality; used by `mf_direct`. |
| `pendulum.py` | Twist-only chain: Mathieu (pendulum) spectrum, twist rate and susceptibility, kink density. |
| `scaling_lt.py` | ⟨Tw²⟩(ℓ) from the Mathieu spectrum. |
| `numtex.py` | Helper that writes LaTeX number macros. |

Notation: units M_yy = 1 (or λ as stated in each plot). The pendulum-based scripts use an older parameter internally, `u_old = 2 β λ_zz`; the plots are labelled in the notation of `defect.tex`.

Side outputs not used by `defect.tex`: `figures/fig_MF.pdf`, `num_MF.tex` (from `mf_fig.py`), `chiral_fig.json` (from `chiral_fig.py`).

Tested with Python 3.12.3, numpy 1.26.4, scipy 1.11.4, matplotlib 3.8.4, sympy 1.12: the figures from `make_figures.sh` match the PDFs used in `defect.tex` pixel for pixel, and rerunning `r2_uniaxial.py 8` and `mf_exact.py 4` reproduces the cached json exactly.
