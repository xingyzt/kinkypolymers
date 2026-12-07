#!/bin/bash
# Draw the computed figures of defect.tex into figures/ from the cached data (*.json) in this directory.
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
mkdir -p figures
$PY r2_fig.py         # figures/R2.pdf           (closed form)
$PY r2u_fig.py        # figures/R2_uniaxial.pdf  (reads r2_uniaxial.json)
$PY mf_fig.py         # figures/phase.pdf        (reads mf_exact_M*, mf_phase_M*, mf_phase_ext_M*, mf_direct_M*_L16 .json)
$PY tw_pair_fig.py    # figures/Tw_var_pair.pdf  (Mathieu spectrum, pendulum.py)
$PY chiral_fig.py     # figures/chiral.pdf       (Mathieu spectrum, pendulum.py)
