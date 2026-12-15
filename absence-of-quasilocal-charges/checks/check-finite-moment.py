#!/usr/bin/env python3
"""Finite checks of Chapter 22, (T5)--(T8). Run with assertions enabled.

The inputs are small examples of neutral Fourier sums, not a simulation
of the 64-state Hamiltonian. Matrix moments, projections onto the kernel,
sign averages and Chebyshev bounds are tested with exact arithmetic.
NumPy handles bounded integer products and object arrays of Python ints.
"""
from fractions import Fraction as F
from math import comb, factorial as fac, gcd, lcm
import numpy as np


def pairings(m):
    return fac(2*m) // (2**m * fac(m))


def moment(m, v, u):
    # Pairings according to the number j of pairs of two unstarred factors.
    a = sum(fac(m)**2 // (fac(m-2*j)*4**j*fac(j)**2)
            * abs(u)**(2*j) * v**(m-2*j) for j in range(m//2+1))
    # Independent expansion into the two signed coordinates.
    b = sum(comb(m, j) * ((v+abs(u))/2)**j * ((v-abs(u))/2)**(m-j)
            * pairings(j) * pairings(m-j) for j in range(m+1))
    assert a == b and 0 <= a <= pairings(m) * v**m
    return a


def coeff(r, Y):
    # F_r(Y^2 x) = [1 - T_r(1 - 2 Y^2 x/r^2)]/(2 Y^2 x).
    assert r >= 3 and r % 2 and Y > 0
    slope = -2*Y**2 / r**2
    prev = [F(1)]
    cur = [F(1), slope]
    for _ in range(1, r):
        nxt = [F(0)] * (len(cur)+1)
        for j, c in enumerate(cur):
            nxt[j] += 2*c
            nxt[j+1] += 2*slope*c
        for j, c in enumerate(prev):
            nxt[j] -= c
        prev, cur = cur, nxt
    p = [-c/(2*Y**2) for c in cur[1:]]
    assert cur[0] == p[0] == 1 and len(p) == r and p[-1] > 0
    assert p[1] == -(r*r-1)*Y**2/(3*r*r)
    return p


def dot(p, vals):
    assert len(p) == len(vals)
    return sum(a*b for a, b in zip(p, vals))


def cap(t):
    return F(1) if t <= 1 else 1/t


def check_scalar():
    count = 0
    for r in (3, 5, 9, 17):
        for Y in (F(1,2), F(1), F(2), F(5)):
            p = coeff(r, Y)
            for t in (F(0), F(1,9), F(1), F(7), F(r*r-1), F(r*r),
                      F(r*r+1), F(3*r*r)):
                s = 1-2*t/r**2
                a, b = F(1), s
                for _ in range(1, r):
                    a, b = b, 2*s*b-a
                value = dot(p, [(t/Y**2)**j for j in range(r)])
                assert value == ((1-b)/(2*t) if t else F(1))
                assert max(0, 1-t/3) <= value <= cap(t)+(4*t/r**2)**r
                if t <= r*r:
                    assert 1-(r*r-1)*t/(3*r*r) <= value <= cap(t)
                count += 1
    print(f'(T6) {count} exact Chebyshev checks')


def signs(n):
    # (sum epsilon)^2/n and probability, combining +/-.
    return [(F(4*j*j, n), F((1 if j == 0 else 2)*comb(n, n//2+j), 2**n))
            for j in range(n//2+1)]


def check_signs():
    count = 0
    for k in (2, 3, 4):
        n = 2*k*k
        root = F(1, k)
        assert root**2 == F(2, n)
        vals = signs(n)
        assert sum(w for x, w in vals) == 1 and vals[0][1] <= root
        for v, u in ((F(1,4), F(0)), (F(1), F(1)), (F(1), F(-1)),
                     (F(3), F(1,3))):
            sigma2, beta2 = (v+abs(u))/2, (v-abs(u))/2
            law = [(sigma2*x+beta2*y, p*q)
                   for x, p in vals for y, q in vals]
            exact = [sum(w*t**j for t, w in law) for j in range(8)]
            target = [moment(j,v,u) for j in range(8)]
            err = [F(0)] + [v**j/n*((2*j)**(2*j) + comb(j,2)*pairings(j))
                            for j in range(1,8)]
            assert all(abs(a-b) <= c for a, b, c in zip(exact,target,err))
            for Y in (F(1,2), F(1), F(5), F(40)):
                # Compare with the one-coordinate sum; avoid irrational b by squaring.
                small = sum(w*cap(Y**2*t) for t,w in law)
                projected = sum(w*cap(Y**2*sigma2*x) for x,w in vals)
                b2 = n/(4*Y**2*sigma2)
                assert max(0, projected/root-1)**2 <= 16*b2
                assert 16*b2*root**2 <= (8/Y)**2
                assert small <= projected <= root+8/Y
                for r in (3, 5, 7):
                    p = coeff(r,Y)
                    finite = dot(p, exact[:r])
                    paired = dot(p, target[:r])
                    assert abs(finite-paired) <= dot(list(map(abs,p)), err[:r])
                    c = (4*Y**2/r**2)**r
                    assert 0 <= finite <= small + c*exact[r]
                    assert paired <= 8/Y + c*target[r] <= 8/Y + (8*Y**2*v/r)**r
                    count += 1
    print(f'(T5)--(T7) {count} finite sign and pairing comparisons')


def primitive(v):
    g = gcd(*v)
    return v if g <= 1 else v // g


def kernel(M):
    # Exact row reduction over the integers, keeping each row primitive.
    rows = M.astype(object)
    size = len(rows)
    pivots = []
    for col in range(size):
        i = len(pivots)
        first = next((j for j in range(i,size) if rows[j,col]), None)
        if first is None:
            continue
        rows[[i,first]] = rows[[first,i]]
        rows[i] = primitive(rows[i])
        for j in range(size):
            a, b = rows[i,col], rows[j,col]
            if i != j and b:
                rows[j] = primitive(a*rows[j]-b*rows[i])
        pivots.append(col)
    scale = lcm(*(rows[j,c] for j,c in enumerate(pivots)))
    orth = []
    for free in range(size):
        if free in pivots:
            continue
        v = np.zeros(size, dtype=object)
        v[free] = scale
        for j,c in enumerate(pivots):
            v[c] = -rows[j,free] * (scale//rows[j,c])
        for w in orth:
            v = primitive((w@w)*v - (w@v)*w)
        orth.append(primitive(v))
    B = np.array(orth,dtype=object).reshape(-1,size)
    norms = np.sum(B*B,axis=1)
    assert len(B)+len(pivots) == size and len(B)%2 == 0
    assert np.all(norms > 0) and np.array_equal(B@B.T,np.diag(norms))
    assert np.all(M.astype(object) @ B.T == 0)
    return B,norms


def projected_trace(P,basis):
    B, norms = basis
    vals = np.sum((B @ P.astype(object))*B, axis=1)
    return sum((F(x, s) for x,s in zip(vals,norms)), F(0))/2


def realify(A):
    assert np.all(A.real == A.real.astype(np.int64))
    assert np.all(A.imag == A.imag.astype(np.int64))
    return np.block([[A.real,-A.imag],[A.imag,A.real]]).astype(np.int64)


def block(L, n, phase, herm):
    # q_j = (3 Z_j + 4 [(1+i)h_j + (1-i)h_j*])/5, or (3 Z_j + 8 h_j)/5,
    # h_j = sigma^+_j sigma^-_{j+1}. Both have norm one per left endpoint.
    words = [k for k in range(1 << L) if k.bit_count() == n]
    index = {w:k for k,w in enumerate(words)}
    D = np.zeros((len(words), len(words)), dtype=complex)
    H = D.copy()
    for j in range(L):
        a,b = 1 << j, 1 << ((j+1)%L)
        for k,w in enumerate(words):
            D[k,k] += 3 * phase**j * (1 if w & a else -1)
            if (w & b) and not (w & a):
                l = index[w ^ a ^ b]
                H[l,k] += phase**j * (4+4j if herm else 8)
                if herm:
                    H[k,l] += phase**j * (4-4j)
    Q = D+H
    assert np.array_equal(Q,Q.conj().T) or not herm
    ix = [index[(w << 1) % (1<<L) + (w >> (L-1))] for w in words]
    assert np.array_equal(Q[np.ix_(ix, ix)], phase*Q)
    # Complex entries above are small Gaussian integers. Below, realification
    # doubles traces. Row/column sums bound all powers used in the moments.
    D,Q = realify(D),realify(Q)
    for A in (D,Q,Q-D):
        assert max(abs(A).sum(axis=0)) <= 11*L
        assert max(abs(A).sum(axis=1)) <= 11*L
    assert len(Q)*(11*L)**8 < 2**63
    return D,Q,kernel(Q)


def check_ring(L, phase, herm):
    # e^mu = 2, C=16. Use 7/8 > 2^(-1/4) as a rational upper bound.
    # L < 2 R0, so the variance and tail must still be tested directly.
    C0, R0, b = 16, 24, F(7,8)
    assert b**4 > F(1,2)
    C1_up = 4*(1+2*b/(1-b)**2)
    assert C1_up * F(1,2)**(R0//2) <= F(1,8)
    assert F(65537,65536)**(2*R0) < 1+F(1,32*R0) < F(9,8)**(2*R0)
    assert F(9,8)**2 < 2
    assert 4*F(9,25)+16*F(16,25) <= C0
    blocks = [block(L,n,phase,herm) for n in range(L+1)]
    for tilt in (F(1), F(65537,65536), F(9,8)):
        weights = [tilt**n / (1+tilt)**L for n in range(L+1)]
        pk = sum(w*len(b[0])/2 for w,(_,_,b) in zip(weights,blocks))
        for R in (1,2):
            mom = [F(0)] * 5
            pmom = [F(0)] * 5
            u,tail = F(0),F(0)
            for w,(D,Q,basis) in zip(weights,blocks):
                A = D if R == 1 else Q
                C = A.T @ A
                P = np.eye(len(A),dtype=np.int64)
                AA = A @ A
                assert AA[len(A)//2:,:len(A)//2].trace() == 0
                u += w * int(AA.trace())/(2*25*L)
                E = Q-A
                tail += w * int((E.T @ E).trace())/(2*25*L)
                for m in range(5):
                    mom[m] += w * int(P.trace())/(2*(25*L)**m)
                    pmom[m] += w * projected_trace(P,basis)/(25*L)**m
                    if m < 4:
                        P = P @ C
            v = mom[1]
            assert mom[0] == 1 and abs(u) <= v and F(1,4) <= v <= 2
            assert tail <= 2*F(1,2)**R
            assert pmom[0] == pk and pmom[1] <= tail
            if tilt == 1:
                assert v == (F(9,25) if R == 1 else 1)
            W = [moment(m,v,u) for m in range(6)]
            K = [0]+[(1+pairings(m))*(2*m*(4*m*R+1)*2)**(2*m)*2**(R*m)
                     for m in range(1,5)]
            assert all(abs(mom[m]-W[m])*L <= K[m] for m in range(5))
            for r in (3,5):
                for Y in (F(1,2), F(1), F(3,2), F(5)):
                    p = coeff(r,Y)
                    poly = dot(p,mom[:r])
                    restricted = dot(p,pmom[:r])
                    paired = dot(p,W[:r])
                    err = dot(list(map(abs,p)),K[:r])/L
                    assert abs(poly-paired) <= err
                    bound = 8/Y+(8*Y**2*v/r)**r
                    assert paired <= 8/Y+(4*Y**2/r**2)**r*W[r] <= bound
                    assert poly <= bound+err
                    assert 0 <= restricted <= poly
                    assert pk <= restricted+Y**2/3*pmom[1] <= poly+Y**2/3*tail
                    assert pk <= 8/Y+(8*Y**2*2/r)**r+Y**2/3*2*F(1,2)**R+err
    dim = sum(len(b[0])//2 for _,_,b in blocks)
    print(f'L={L}, phase={phase}, Hermitian={herm}, kernel dimension={dim}')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions are required.')
    check_scalar()
    check_signs()
    for length in (6,8):
        check_ring(length,-1,True)
        check_ring(length,-1,False)
    check_ring(8,1j,False)
    print('PASS 30 ring/tilt/truncation cases, 240 exact polynomial and kernel comparisons')
