#!/bin/sh
set -eu
cd "$(dirname "$0")/checks"
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -V
python3 -c 'import numpy, scipy, sympy; print("NumPy", numpy.__version__, "SciPy", scipy.__version__, "SymPy", sympy.__version__); assert __debug__'
for test in check-*.py finite_checks.py independent.py
do
    printf '\n--- %s ---\n' "$test"
    python3 "$test"
done
