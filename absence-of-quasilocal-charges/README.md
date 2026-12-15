# Proof of the absence of quasilocal conserved quantities in a translation-invariant quantum spin chain

These 15 scripts check selected identities and estimates on finite examples. The proofs do not rely on their outputs. The scripts do not run the coefficient searches in Sections 23 and 28 or produce a numerical realization of the final Hamiltonian.

## Reproduce the checks

Use Python 3 in a fresh environment. Run the following from this directory in a POSIX shell. The reference run used Python 3.12.16.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy==2.3.5 scipy==1.17.0 sympy==1.14.0
sh run.sh > rerun.txt
diff -u results.txt rerun.txt
```

[run.sh](run.sh) stops on the first error. All inputs are generated within the scripts. Compare with [results.txt](results.txt) allowing for platform-dependent floating-point rounding. To run one test, use e.g. `python3 checks/check-derivative.py` with assertions enabled. Keep the scripts together because the position test loads the gradient test.

## Guide to the scripts

The table uses the paper's section numbers. In the original scripts, a reference to Chapter n or Ch n corresponds to Section n + 3. Eq(7) in the derivative output denotes (19.7), and (T5) through (T8) denote (25.5) through (25.8).

| Sections | Script | Scope |
|---|---|---|
| 2 | [check-blocking.py](checks/check-blocking.py) | Regroup Pauli words into blocks and compare commutators on a small open chain. |
| 7, 14, 21, 23 | [check-finite-box.py](checks/check-finite-box.py) | Check reflection counts, telescoping, Laurent boundary terms and the Pauli example. |
| 7, 8, 27 | [check-position.py](checks/check-position.py) | Test word rewrites, window restrictions and the length-one cut. |
| 7, 8, 18, 19 | [check-paths.py](checks/check-paths.py) | Enumerate edge orders, track lengths and Dyck words. |
| 7, 8, 27 | [finite_checks.py](checks/finite_checks.py) | Count walks, trace over end segments, and test ranks modulo 1,000,003 on 285 intervals. |
| 8, 9, 15 | [check-gradient.py](checks/check-gradient.py) | Test endpoint responses, flux identities and odd commutators numerically. |
| 10, 15, 17, 27 | [independent.py](checks/independent.py) | Check discriminants and exchange signs exactly, odd operators and momentum traces numerically. |
| 11, 12, 31 | [check-resonance.py](checks/check-resonance.py) | Check trace degrees, ranks and three-cycle constructions. |
| 14 | [check-polynomial.py](checks/check-polynomial.py) | Compare finite differences, interpolation and boundary estimates for five zero modes and one internal qubit. |
| 19 | [check-derivative.py](checks/check-derivative.py) | Check 384 derivative identities with rational arithmetic, including changes in the endpoint states. |
| 19 | [check-transfer.py](checks/check-transfer.py) | Compare a four-edge path sum with a product of matrices on five cells. |
| 25 | [check-finite-moment.py](checks/check-finite-moment.py) | Compare polynomial moments and kernel projections on small rings. |
| 26 | [check-ring-paths.py](checks/check-ring-paths.py) | Enumerate untagged word paths at lengths 10–16. This checks the combinatorics only. |
| 27 | [check-ring-trace.py](checks/check-ring-trace.py) | Count closed paths and track the trace of the data permutation at lengths 6–13. |
| 27 | [check-ring-loops.py](checks/check-ring-loops.py) | Enumerate loops independently with a fixed marker at lengths 10–16. |
