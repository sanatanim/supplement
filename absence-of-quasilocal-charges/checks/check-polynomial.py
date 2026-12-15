#!/usr/bin/env python3
"""Finite checks for §11.4. Standard library, Python 3.10+, assertions on.

All matrix entries and Laurent coefficients are integers. Fourier polynomials
are compared coefficient by coefficient, not just at a few chosen phases.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb, factorial
from random import Random

rng = Random(1142026)
L = 5                     # five zero modes and one parity-even internal qubit
N = 2 ** (L + 1)
h, field = 3, 7
atom = 2 ** (L - 1)       # envelopes below use exp(-rho) = 1/2
sites = range(L)
positions = range(-(L // 2), L // 2 + 1)
tag_bit = 1 << L
stats = Counter()


def hamiltonian_edges():
    """Matrix of T+D in the occupation basis. Open ends keep diagonal -2h."""
    for i in range(N):
        yield i, i, field * (i >> L) - 2 * h * (i % tag_bit).bit_count()
        for x in range(L - 1):
            if (i >> x) & 3 in (1, 2):
                yield i ^ (3 << x), i, h


def exterior(word, tag):
    """Sparse entries of a normalized exterior word times I, raising or lowering.

    Letter 2*x is creation, 2*x+1 annihilation. Their antisymmetrized
    on-site product is 2n-1. The number of unpaired letters is even.
    """
    terms = [(x, (2*x in word), (2*x+1 in word)) for x in reversed(sites)]
    scale = 2 ** (sum(a != b for _, a, b in terms) // 2)
    for j in range(N):
        if tag and (j >> L) != (1 - tag) // 2:
            continue
        i, v = j + tag * tag_bit, scale
        for x, create, destroy in terms:
            mask = 1 << x
            if create and destroy:
                v *= 1 if i & mask else -1
            elif create or destroy:
                if bool(i & mask) == create:
                    break
                if (i & (mask-1)).bit_count() % 2:
                    v = -v
                i ^= mask
        else:
            yield i, j, v


def add_matrix(mat, entries, scale):
    for row, col, val in entries:
        mat[row][col] += val * scale


def matrix():
    return [[0] * N for _ in range(N)]


def actual_commutator(m, tag):
    """Construct matrix Q, multiply HQ-QH, and read the coefficients back."""
    q, g, recon = matrix(), matrix(), matrix()
    aq, ag = {}, {}
    words = list(combinations(range(2 * L), m))
    for w in words:
        xs = [i // 2 for i in w] + ([L // 2] if tag else [])
        diam = max(xs) - min(xs)
        aq[w] = rng.randrange(-1, 2) * (atom >> diam)
        add_matrix(q, exterior(w, tag), aq[w])
    for i, j, v in hamiltonian_edges():
        for k in range(N):
            g[i][k] += v * q[j][k]
            g[k][j] -= q[k][i] * v
    for w in words:
        entries = list(exterior(w, tag))
        norm = sum(v*v for _, _, v in entries)
        assert norm == (N // 2 if tag else N)
        raw = sum(g[i][j] * v for i, j, v in entries)
        assert raw % norm == 0
        ag[w] = raw // norm
        add_matrix(recon, entries, ag[w])
    assert recon == g
    return aq, ag


def read(table, signs, x):
    if any(j not in positions for j in x):
        return 0
    w = [2*(j + L//2) + int(s < 0) for s, j in zip(signs, x)]
    if len(set(w)) != len(w):
        return 0
    inversions = sum(i > j for i, j in combinations(w, 2))
    return (-1)**inversions * table[tuple(sorted(w))]


def shifted(x, d):
    return tuple(a+b for a, b in zip(x, d))


def axes(dim):
    for j in range(dim):
        for k in (-1, 1):
            yield j, tuple(k if j == i else 0 for i in range(dim))


def arrays(aq, ag, signs, tag):
    """Check (11b) against full matrix multiplication, including collisions.

    For polynomial checks we extend the finite supported a by zero and include
    its one-step output halo. Interior g is always taken from the matrix.
    """
    m = len(signs)
    a = {x: read(aq, signs, x) for x in product(positions, repeat=m)}
    g = Counter()
    delta = tag * field
    for x, c in a.items():
        if not c:
            continue
        g[x] += (delta - 2*h*sum(signs)) * c
        for j, step in axes(m):
            g[shifted(x, step)] += h * signs[j] * c
    for x in a:
        value = read(ag, signs, x)
        assert g[x] == value
        g[x] = value
        stats["matrix coefficients"] += 1
    return a, g


def cut(poly, r):
    return {x: val for x, val in poly.items() if val and max(map(abs, x)) <= r}


def plus(target, source, scale, shift):
    for x, val in source.items():
        target[shifted(x, shift)] += val * scale


def norm(poly):
    return sum(map(abs, poly.values()))


def boundary(lhs, rhs, r, count):
    """At each boundary-crossing edge, each of the two coefficients is
    bounded by atom * 2**(-r). This is a uniform l1 bound on any unit torus.
    """
    residual = Counter(lhs)
    residual.subtract(rhs)
    assert all(max(map(abs, x)) in (r, r+1) for x, val in residual.items() if val)
    assert norm(residual) * 2**r <= 2 * h * atom * count
    if norm(residual):
        stats["nonzero boundary errors"] += 1
    stats["boundary bounds"] += 1
    return norm(residual)


def mixed(a, g, signs, tag):
    """g = (tag*field + h sum sign*(z+1/z-2)) F."""
    m = len(signs)
    for r in range(4):
        f = cut(a, r)
        rhs = Counter()
        plus(rhs, f, tag * field - 2*h*sum(signs), (0,) * m)
        for j, step in axes(m):
            plus(rhs, f, h*signs[j], step)
        err = boundary(cut(g, r), rhs, r, 2*m*(2*r+1)**(m-1))
        if r == 3:
            assert err == 0
            stats["mixed Laurent identities"] += 1


def relative(poly):
    out = defaultdict(dict)
    for x, val in poly.items():
        if val:
            n = x[-1]
            out[n][tuple(j-n for j in x[:-1])] = val
    return out


def max_principle(f, residual, signs):
    """Use exact quarter turns and l1 on Gaussian integers. Check contraction
    after each step. The preceding Laurent tests already handle all phases.
    """
    d = len(signs)-1
    roots = (1, 1j, -1, -1j)
    for exps in product(range(4), repeat=d):
        diag = 2 + sum(s * signs[-1] * (2 - 2*int(roots[p].real))
                       for s, p in zip(signs, exps))
        if diag < 4:
            continue
        def ev(poly):
            return sum(v * roots[sum(a*b for a, b in zip(x, exps)) % 4]
                       for x, v in poly.items())
        def size(z):
            return abs(int(z.real)) + abs(int(z.imag))
        vals = {n: ev(f[n]) for n in range(-4, 5)}
        phase = roots[sum(exps) % 4]
        err = 0
        for n in range(-3, 4):
            value = h*signs[-1]*(phase*vals[n+1] + phase.conjugate()*vals[n-1]
                                  - diag*vals[n])
            assert value == ev(residual[n])
            err = max(err, size(value))
        bound = max(map(size, vals.values()))
        for k in range(1, 4):
            inner = max(size(v) for n, v in vals.items() if abs(n) <= 4-k)
            assert (2**k)*h*inner <= h*bound + (2**(k-1))*err
            stats["diagonal contractions"] += 1


def pure(a, g, signs):
    """Relative Fourier polynomial uses z**(x_i-n), hence plus n shift
    multiplies F_{n+1} by the product of the z_i, not its inverse.
    """
    ar, gr = relative(a), relative(g)
    d = len(signs)-1
    for r in range(6):
        f = {n: cut(ar[n], r) for n in range(-5, 6)}
        coordinates = {}
        for n in range(-4, 5):
            rhs = Counter()
            plus(rhs, f[n], -2*h*sum(signs), (0,) * d)
            for j, step in axes(d):
                plus(rhs, f[n], h*signs[j], step)
            for k in (-1, 1):
                plus(rhs, f[n+k], h*signs[-1], (k,) * d)
            lhs = cut(gr[n], r)
            width = 2*r+1
            count = 2*d*width**(d-1) + 2*(width**d - (width-1)**d)
            err = boundary(lhs, rhs, r, count)
            coordinates[n] = rhs_from_cut(f, n, signs)
            assert {k:v for k,v in rhs.items() if v} == coordinates[n]
            if r == 5:
                assert err == 0
                stats["pure Laurent identities"] += 1
        if signs[0] == signs[-1]:
            max_principle(f, coordinates, signs)


def rhs_from_cut(f, n, signs):
    # Independent polynomial via (11b) in physical coordinates.
    d = len(signs)-1
    local = {}
    for j in (n-1, n, n+1):
        for y, val in f[j].items():
            local[tuple(v+j for v in y) + (j,)] = val
    coeffs = Counter()
    for x, c in local.items():
        coeffs[x] -= 2*h*sum(signs)*c
        for i, step in axes(d+1):
            coeffs[shifted(x, step)] += h*signs[i]*c
    return relative(coeffs)[n]


def interpolation():
    """One-step Lagrange extrapolation underlying (11c). Use exact powers
    of z=(39999+400i)/40001, whose angle delta=2 atan(1/200) < 1/100.
    Nodes 0,...,n have spacing delta. Test every monomial up to order 8.
    """
    den = 40001
    powers = [(1,0)]
    for _ in range(128):
        x,y = powers[-1]
        powers.append((39999*x-400*y, 400*x+39999*y))
    for n in range(1,9):
        for t in range(n+1, 2*n+1):
            weights = [(-1)**(n-j)*comb(t,j)*comb(t-j-1,n-j)
                       for j in range(n+1)]
            assert sum(map(abs,weights))*factorial(n) <= (4*n)**n
            for d in range(n+1):
                assert sum(w*j**d for j,w in enumerate(weights)) == t**d
            for k in range(1,9):
                rx,ry = powers[k*t]
                for j,w in enumerate(weights):
                    x,y = powers[k*j]
                    scale = w*den**(k*(t-j))
                    rx -= x*scale
                    ry -= y*scale
                # Real and imaginary interpolation errors are separately at
                # most (k*delta)**(n+1) * comb(t,n+1), before clearing den.
                assert max(abs(rx),abs(ry))*100**(n+1) <= (
                    k**(n+1)*comb(t,n+1)*den**(k*t))
                stats["interpolation remainders"] += 1


def difference():
    """Test (11d) on a larger random, nonuniform array with integer entries."""
    a = {(i, j): rng.randrange(-1, 2) * 2**(100-abs(i-j))
         for i in range(-50, 51) for j in range(-50, 51)}
    def g(x, y):
        return h*(a[x+1, y]+a[x-1, y]-a[x, y+1]-a[x, y-1])
    def b(n, y):
        return a[n+y+1, n+1]-a[n+y, n]
    for n in range(-8, 9):
        for y in range(-10, 11):
            for k in range(1, 21):
                vals = [g(n+y+j+1, n-j) for j in range(k)]
                assert h*b(n,y) == h*b(n-k,y+2*k) - sum(vals)
                stats["telescoping identities"] += 1
                if k > 10:
                    assert h*abs(b(n,y)) <= 2*h*2**(100-2*k+10) + k*max(map(abs,vals))
                    stats["translation bounds"] += 1


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all checks are active")
    for m in (2, 4):
        for tag in (0, 1, -1):
            aq, ag = actual_commutator(m, tag)
            for signs in product((1,-1), repeat=m):
                a, g = arrays(aq, ag, signs, tag)
                if tag:
                    mixed(a, g, signs, tag)
                else:
                    pure(a, g, signs)
    interpolation()
    difference()
    print("PASS five zero modes and one internal qubit, total dimension", N)
    for key in sorted(stats):
        print(key, stats[key])
