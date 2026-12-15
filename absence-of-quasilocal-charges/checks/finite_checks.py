"""Finite checks of the walk, parity and cyclicity arguments.
Field nonzero minors witness nonvanishing over the rationals for these specific
instances; they do not test a single final Hamiltonian or unbounded lengths.
"""
from itertools import product
from math import comb
from fractions import Fraction as F
import numpy as np

P=1000003
def inv(x):
    return pow(int(x),-1,P)
def scalar(x):
    return x.numerator*inv(x.denominator)%P
def rank(A):
    A=A.copy()%P
    n,r=len(A),0
    for i in range(A.shape[1]):
        nz=np.flatnonzero(A[r:,i])
        if len(nz)==0:continue
        j=r+nz[0]
        A[[r,j]]=A[[j,r]]
        A[r]=(inv(A[r,i])*A[r])%P
        A[r+1:]=(A[r+1:]-A[r+1:,i:i+1]*A[r:r+1])%P
        r+=1
    return r
def cos_sin(k):
    c,s=F(1),F(0)
    for _ in range(k):c,s=(3*c-4*s)/5,(4*c+3*s)/5
    return c,s
def one_particle(m,seq,parameters):
    # seq[i]=0 indicates a direct bridge, otherwise a double track.
    c,sn=cos_sin(1)
    a,b,p,q,X,g=map(F,parameters)
    assert a*a+b*b==1 and m not in seq
    delta=cos_sin(m+1)[0]/cos_sin(m)[0]
    s=sn/abs(cos_sin(m)[0])
    assert s*s==1-2*c*delta+delta*delta
    sites=len(seq)+1
    N=3*sites-1+2*m+2*sum(seq)
    A=np.zeros((N,N),dtype=np.int64)
    def put(i,j,v):
        A[i,j]=(A[i,j]+scalar(v))%P
        A[j,i]=A[i,j]
    def track(start,k):
        for l in range(k):
            put(start+l,start+l,2*c-delta*(l==0))
            if l:put(start+l-1,start+l,-1)
    def edge(i,j,t):
        put(i,i,t/(b*b));put(j,j,t/(a*a));put(i,j,-t/(a*b))
    for i in range(sites):
        # ordinary inputs 0,3,..., outputs 1,4,..., auxiliary precedes each later input
        u=3*i
        edge(u+1,u,p)
        if i:
            put(u-1,u-1,X);put(u-1,u,g/a);put(u-1,u+1,-g/b)
    v=3*sites-1
    track(v,m);put(v+m-1,0,-1/a);put(0,0,c/a**2)
    v+=m
    track(v,m);put(v,3*sites-2,-s/b);put(3*sites-2,3*sites-2,(c-delta)/b**2)
    v+=m
    for j,k in enumerate(seq):
        left,right=3*j+1,3*j+3
        if k==0:
            edge(left,right,q)
            continue
        put(left,left,(c-delta)/b**2);put(right,right,c/a**2)
        for t,(d,e) in enumerate(zip((1-delta*c,-delta*sn),cos_sin(k+1))):
            track(v,k);put(left,v,-d/b);put(right,v+k-1,-e/a)
            v+=k
    assert v==N and np.all(A==A.T)
    x=np.zeros(N,dtype=np.int64);x[0]=scalar(1/a);x[1]=scalar(-1/b)
    K=[x]
    for j in range(N-1):K.append((A@K[-1])%P)
    return N,rank(A),rank(np.array(K).T)
def witness():
    counts=[];trials=0
    for m in (1,2,3,5,7):
        pool=[i for i in range(8) if i!=m]
        sub=[]
        for l in range(3):
            for seq in product(pool,repeat=l):
                for param in [(F(5,13),F(12,13),7,11,13,2),(F(8,17),F(15,17),17,19,5,3)]:
                    trials+=1
                    N,r,k=one_particle(m,seq,param)
                    if r==k==N-1:break
                assert r==k==N-1,(m,seq,N,r,k)
                sub.append(N)
        counts+=sub
        print("8,27 cut",m,"instances",len(sub),"matrix dimensions",min(sub),max(sub))
    print("cyclicity: rank H and rank Krylov reach N-1 mod",P,"in",len(counts),"intervals,",trials,"evaluations")

def walk(l):
    # Recurrence for a binomial row, followed by subtraction of the reflected paths.
    a=[];v=1
    for i in range(l+1):
        j=2*i-l
        if j>=0:a.append(v-v*(l-i)//(i+1))
        if i<l:v=v*(l-i)//(i+1)
    return a
def central():
    # n=2^k, window length k. Group all strings by (height change,minimum).
    # Work entirely with integers until printing.
    for k in (6,8,10,12):
        n,w=2**k,k
        t={(0,0):1}
        for j in range(w):
            y={}
            for (x,h),cnt in t.items():
                for u in (-1,1):
                    key=x+u,min(h,x+u)
                    y[key]=y.get(key,0)+cnt
            t=y
        l=n-w//2
        d=walk(l); height=range(l%2,l+1,2)
        maxerr=maxlow=allcnt=0;cat=comb(2*n,n)//(n+1)
        for u in range(-w,w+1,2):
            ways=[d[i]*d[i+u//2] if 0<=i+u//2<len(d) else 0 for i in range(len(d))]
            c=sum(ways)
            for (x,h),num in t.items():
                if x!=u:continue
                skip=sum(ways[:max(0,(-h-(l%2)+1)//2)])
                good=c-skip
                low=sum(ways[:(2*w-l%2)//2+1])-skip
                assert 0<=low<=good
                allcnt+=num*good
                maxerr=max(maxerr,abs((good<<w)-cat))
                maxlow=max(maxlow,low<<w)
        assert allcnt==cat
        print("7 n=%4d w=%2d words=%4d max|ratio-1|=%.6g max_low_ratio=%.6g"%(n,w,2**w,maxerr/cat,maxlow/cat))
    # The terminal partial trace is checked in parity() below.

def parity():
    # End segment on the left or right. The sector parity times the parity
    # of one arbitrary mode vanishes on tracing two terminal modes.
    def annih(i,n):
        z=np.diag([1,-1]);x=np.array([[0,1],[0,0]])
        mat=np.array([[1]])
        for j in range(n):
            mat=np.kron(mat, z if j<i else x if j==i else np.eye(2,dtype=int))
        return mat
    count=0
    for n in (3,4,5,6):
        Pj=np.diag([(-1)**i.bit_count() for i in range(2**n)])
        ops=[annih(i,n) for i in range(n)]
        for i,j in product(range(n),repeat=2):
            op=Pj@(ops[i].T@ops[j])
            for q in range(2,n):
                a,b=2**q,2**(n-q)
                assert not op.reshape(a,b,a,b).trace(axis1=0,axis2=2).any()
                assert not op.reshape(b,a,b,a).trace(axis1=1,axis2=3).any()
                count+=2
    print("7 end segment parity, ordered pairs and left/right traces:",count)

if __name__=="__main__":
    witness();central();parity()

