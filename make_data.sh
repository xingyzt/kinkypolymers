#!/bin/bash
# Recompute from scratch the cached data (*.json) behind figures/phase.pdf and figures/R2_uniaxial.pdf.
# Slow (sc_grid is a full transfer-operator scan). Run make_figures.sh afterwards.
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
for M in 0.5 1 2 4; do
  $PY sc_grid.py $M 16 0 0.5 0.25 16 10   # -> sc_grid_M${M}_w0_L16.json  (args: Mzz L w0 kstep hstep kmax hmax)
  $PY mf_exact.py $M                      # -> mf_exact_M${M}.json
  $PY mf_phase.py $M                      # -> mf_phase_M${M}.json      (needs sc_grid, mf_exact)
  $PY mf_phase_ext.py $M                  # -> mf_phase_ext_M${M}.json  (needs sc_grid)
  $PY mf_direct.py $M 16                  # -> mf_direct_M${M}_L16.json (needs mf_exact)
done
$PY r2_uniaxial.py 8                      # -> r2_uniaxial.json  (aA = 8, Mxx = 10, Mzz = 1, lmax = 16)
