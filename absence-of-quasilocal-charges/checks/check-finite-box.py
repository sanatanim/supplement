"""Internal checks of finite-window algebra. The Pauli examples test projection
and dual residual identities only, not the 64-dimensional existence proof.
Run without -O. All tests except the norm comparisons use integer arithmetic.
"""
from itertools import product
from math import comb, sqrt
import numpy as np

# Symmetric-walk extension used to span the local tests, count heights.
count=0
for ell in range(1,17):
    hist=[0]*(ell+1)
    for steps in product((-1,1),repeat=ell):
        h=low=0
        for a in steps:
            h+=a
            low=min(low,h)
        hist[h-low]+=1
    for s in range(1,ell+2):
        assert sum(hist[:s])<=2*(s+1)*comb(ell,ell//2)
        # Reflection principle: P(max<s) = P(-s<=S_l<s).
        assert sum(hist[:s])==sum(comb(ell,j) for j in range(ell+1) if -s<=2*j-ell<s)
        count+=1
print(count, "reflection counts, lengths 1..16: exact")

rng=np.random.default_rng(7969)
# The anti-diagonal sum in Chapter 11, Sec. 5
ncase=0
for L in range(6,30):
    X=rng.integers(-50,51,size=(L,L))
    T=np.eye(L,k=1,dtype=int)+np.eye(L,k=-1,dtype=int)-2*np.eye(L,dtype=int)
    G=T@X-X@T
    for v in range(1,L-1):
        for r in range(min(v,L-1-v)):
            x,y=v-r,v+r
            z=sum(G[v+j,v-j] for j in range(-r,r+1))
            assert z==X[y+1,x]+X[x-1,y]-X[x,y+1]-X[y,x-1]
            ncase+=1
print(ncase,"finite anti-diagonal cancellations: exact")

# Laurent-polynomial identity in Chapter 18 with both inner and outer
# boundary errors. Evaluate at several nonperiodic exact resonance points.
def site(delta,x,y): return (x+delta[0],y+delta[1])
resonances=0
for r in (2,3,5,7):
    A={(x,y):int(rng.integers(-12,13)) for x in range(-r-1,r+2) for y in range(-r-1,r+2)}
    inner={(x,y) for x,y in A if max(abs(x),abs(y))<=r}
    for s,sp in product([-1,1],repeat=2):
        edge=[(d,sgn) for d,sgn in [((1,0),s),((-1,0),s),((0,1),sp),((0,-1),sp)]]
        # z,w are Gaussian units, so all arithmetic is exact in float
        for z,w in product([1,-1,1j,-1j],repeat=2):
            lam=-(s*(z+1/z-2)+sp*(w+1/w-2)).real
            if not lam or abs(2*(s+sp)-lam)!=2: continue
            bulk=border=0j
            for x,y in inner:
                bulk+=z**x*w**y*((lam-2*(s+sp))*A[x,y]+sum(c*A[site(d,x,y)] for d,c in edge))
                for d,c in edge:
                    u,v=site(d,x,y)
                    if (u,v) not in inner:
                        border+=c*(z**u*w**v*A[x,y]-z**x*w**y*A[u,v])
            assert bulk+border==0
            resonances+=1
print(resonances,"finite Laurent resonance evaluations with both edge terms: exact")

# A 5-site arc in an 8-site ring. Exact Pauli expansion of i[H,Q].
# Lists and tuples use the ring order. We use I,X,Y,Z = 0,1,2,3.
L=8
def insert(A,k,v):
    A[k]=A.get(k,0)+v
    if not A[k]: del A[k]
def word(*data):
    w=[0]*L
    for i,a in data: w[i%L]=a
    return tuple(w)
def comm(H,Q):
    S={}
    for v,c in H.items():
        for w,d in Q.items():
            t=0
            for i,j in zip(v,w):
                if i and j and i!=j: t+=1 if j-i in (1,-2) else -1
            if t%2:
                insert(S,tuple(i^j for i,j in zip(v,w)),(-2 if t%4==1 else 2)*c*d)
    return S
def restrict(Q,start,end):
    return {w:v for w,v in Q.items() if all(not a or start<=i<=end for i,a in enumerate(w)) and any(w)}
def byinterval(Q):
    b={}
    for w,v in Q.items():
        inds=[i for i,a in enumerate(w) if a]
        if inds: insert(b,(inds[0],inds[-1]),v*v)
    return b
def prod(A,B):return sum(v*B.get(w,0) for w,v in A.items())
H={}
for x in range(L):
    insert(H,word((x,1)),5)
    insert(H,word((x,3),(x+1,3)),1)
Hr=restrict(H,1,5)
# Z_c expected against i[H,-Y_c]/10, residual X_c (Z_left+Z_right)/5
Y={word((3,2)):-1}
Z={word((3,3)):10}
res=Z.copy()
for w,c in comm(Hr,Y).items():insert(res,w,-c)
assert res=={word((3,1),(2,3)):2,word((3,1),(4,3)):2}
assert sum(sqrt(v)*2**(-(j-i+1)) for (i,j),v in byinterval(res).items())==1
for _ in range(80):
    Q={tuple(rng.integers(0,4,L)):int(rng.integers(-9,10)) for _ in range(130)}
    for _ in range(120):
        a,b=sorted(rng.integers(0,L,2))
        insert(Q,word(*[(j,int(rng.integers(4))) for j in range(a,b+1)]),int(rng.integers(-9,10)))
    Qr=restrict(Q,1,5)
    full=restrict(comm(H,Q),2,4)
    assert full==restrict(comm(Hr,Qr),2,4)
    # i ad_H is skew for the real trace inner product.
    assert prod(Z,Q)==prod(res,Qr)-prod(Y,full)
    M=max(sqrt(v)*2**(j-i+1) for (i,j),v in byinterval(Qr).items())
    assert abs(prod(Z,Q))<=M+sqrt(prod(full,full))+1e-10
print('80 ring-to-box identities and dual residual norm checks: passed')
