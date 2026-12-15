#!/usr/bin/env python3
"""Rational arithmetic checks for the examples in Chapters 8, 9 and 28.
These are small models. They do not test the physical cell matrices.
"""
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import prod

def reduction(a):
    """Return rank, and determinant for square inputs."""
    a = [list(map(Q,row)) for row in a]
    m,n = len(a),len(a[0])
    pos=0
    det=1
    for j in range(n):
        k=next((s for s in range(pos,m) if a[s][j]),None)
        if k is None:
            continue
        if k!=pos:
            det=-det
            a[k],a[pos]=a[pos],a[k]
        pivot=a[pos][j]
        det*=pivot
        a[pos]=[x/pivot for x in a[pos]]
        for i in range(pos+1,m):
            a[i]=[x-a[i][j]*y for x,y in zip(a[i],a[pos])]
        pos+=1
    return pos, (det if pos==n else Q(0)) if m==n else None

def hankel():
    def check(mults):
        r=len(mults)
        traces=[sum(a**k*n for a,n in mults.items()) for k in range(2*r+1)]
        for s in (r,r+1):
            H=[[traces[i+j] for j in range(s)] for i in range(s)]
            expected=prod(mults.values())*prod((a-b)**2 for a,b in combinations(mults,2))
            assert reduction(H)==(r,expected if s==r else 0)
    count=0
    for r in range(1,5):
        for roots in combinations(range(-2,3),r):
            for m in product(range(1,4), repeat=r):
                check(dict(zip(roots,m)))
                count+=1
    print("Ch 8: Hankel exact degree tests:",count)

def jets():
    # Coordinates rho,x,y,z,t. The fifth energy uses 8*t.
    labels=[[1,0,0,0,0],[1,1,0,0,0],[1,0,1,0,0],[1,0,0,1,0],[1,1,1,1,8]]
    assert reduction(labels)[0]==5
    for S in combinations(labels,4):
        assert reduction([r[:4] for r in S])[0]==4
    m=(-3,1,1,1,0)
    assert [sum(c*x for c,x in zip(m,s)) for s in zip(*labels)]==[0,1,1,1,0]
    # Taylor series for sqrt(((1+u)^2+c)/(1+c)) via coefficient comparison.
    def derivs(c):
        q=[Q(1)]
        for k in (1,2,3):
            z=Q([0,2,1,0][k],1+c)-sum(q[i]*q[k-i] for i in range(1,k))
            q.append(z/2)
        return q[0],q[1],2*q[2],6*q[3]
    ds=list(zip(derivs(1),derivs(4)))
    assert reduction(ds[2:])==(2,Q(9,250))
    # restriction z=-x-y, and 6 rows (value, d_x, d_t, d_rho, d_x^2, d_x^3).
    rows=[[12,1,2,-3,1,*ds[0]],[0,1,0,-1,0,*ds[1]],
          [0,0,0,0,1,Q(1,2),Q(4,5)],[1,0,0,0,0,0,0],
          [0]*5+list(ds[2]),[0]*5+list(ds[3])]
    assert reduction(rows)[0]==6
    assert reduction(rows+[[0,0,0,1,0,0,0]])[0]==7
    # Independent root signs, rational normalized square roots at x=t.
    count=0
    for rho,x,y,a,b in product((12,23),(1,2,3),(2,3,5),(-1,1),(-1,1)):
        row=[rho,x,y,-x-y,x,a*x,b*x]
        assert reduction(rows+[row])[0]==6
        count+=1
    print("Ch 9: 5 tag minors, restricted rank 6, ambient rank 7, minor 9/250, extra evaluations:",count)

def groups():
    def compose(a,b):
        return tuple(a[j] for j in b)
    def inverse(a):
        return tuple(a.index(i) for i in range(len(a)))
    count=0
    for g in range(5,8):
        ident=tuple(range(g))
        for rho in permutations(ident):
            if rho==ident:
                continue
            moved=[i for i in ident if rho[i]!=i]
            i=moved[0]
            j=next(j for j in ident if j not in (i,rho[i]))
            for step in range(2):
                t=list(ident)
                t[i],t[j]=t[j],t[i]
                rho=compose(compose(rho,t),compose(inverse(rho),t))
                moved=[i for i in ident if rho[i]!=i]
                if len(moved)==3:
                    break
                assert len(moved)==4 and compose(rho,rho)==ident
                i=moved[0]
                j=next(j for j in ident if j not in moved)
            assert len(moved)==3
            count+=1
    print("Ch 28: commutator yields three-cycle in at most two steps:",count)

if __name__=="__main__":
    hankel()
    jets()
    groups()
    print("PASS: exact integer and rational calculations")
