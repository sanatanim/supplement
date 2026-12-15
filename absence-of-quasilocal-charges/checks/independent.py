"""Finite checks of sensors, odd operators, exchange signs and ring traces.
Run with Python 3 and numpy, scipy, sympy. These tests cover finite instances only.
"""
from itertools import product, combinations
from fractions import Fraction as F
import numpy as np
import scipy.sparse as sp
import sympy as sy

def sensor():
    """Polynomial tests in Z[z,h]. Include the second marker s=1."""
    z,h=sy.symbols('z h')
    p=[sy.Integer(1),z]
    for i in range(2,21):
        p.append(sy.expand(z*p[-1]-p[-2]))
    discs=[]
    for k in range(2,len(p)):
        P,Q=p[k],p[k-1]
        deriv=sy.diff(P,z)*Q-P*sy.diff(Q,z)
        assert not sy.expand((z**2-4)*deriv-(2*k+1)*z*P*Q+2*(k+1)*Q*Q+2*k*P*P)
        d=sy.Poly(sy.discriminant(P-h*Q,z),h)
        assert d.degree()==2*k-2 and d.is_sqf
        assert sy.gcd(d,sy.Poly((P-h*Q).subs(z,h),h)).degree()==0
        discs.append(d)
    print("10,27 sensor lengths 2..20, critical values counted with lengths:",sum(d.degree() for d in discs))
    print(" common critical values in 171 pairs:",sum(sy.gcd(x,y).degree() for x,y in combinations(discs,2)))

def odd():
    """Three cells (one zero mode plus one internal mode per cell).
    Construct the physical spin operators with strings and implement the
    auxiliary L independently as exterior hopping in operator space.
    Use unnormalised wedge basis, [c*,c]/2 for a doubled slot.
    """
    from functools import reduce
    K=lambda *xs:reduce(np.kron,xs)
    I=np.eye(2); Z=np.diag([1.,-1.]); C=np.array([[0.,1.],[0.,0.]])
    one=[I,C.T,C,-Z/2]
    def site(A,t):
        return K(*[Z if i<t else A if i==t else I for i in range(6)])
    c=[site(C,j) for j in range(0,6,2)]
    # Exact binary fractions, nonzero diagonal internal contributions
    J=1.25
    H=sum(J*(u.T@v+v.T@u) for u,v in zip(c,c[1:]))
    H+=sum(0.5*u.T@u for u in c)
    H+=sum((-1)**j*0.75*site(C,2*j+1).T@site(C,2*j+1) for j in range(3))
    def Kphys(x):return H@x-x@H
    cols=[]; lrows=[]; lcols=[]; vals=[]
    for intword in range(64):
        for wedge in range(64):
            curr=64*intword+wedge
            factors=[I]*6
            # Put all dressed internal factors first, then the zero-mode factors.
            for b,offset in ((intword,1),(wedge,0)):
                for j in range(3):
                    t=2*j+offset; r=(b>>(2*j))&3
                    if r==1 or r==2:
                        for i in range(t): factors[i]=factors[i]@Z
                    factors[t]=factors[t]@one[r]
            cols.append(sp.csc_matrix(K(*factors).reshape(-1,1)))
            # Exterior action, slots ordered by site, creation before annihilation
            for a in range(6):
                if not (wedge>>a)&1:continue
                for inc in [-2,2]:
                    b=a+inc
                    if not 0<=b<6 or (wedge>>b)&1:continue
                    sign=(-1)**((wedge>>(min(a,b)+1))&1)
                    lrows.append(curr^(1<<a)^(1<<b));lcols.append(curr)
                    vals.append(1j*sign*(inc//2)*(-1)**(a%2))
    U=sp.hstack(cols,format='csc')
    G=U.T@U
    assert (G-sp.diags(G.diagonal())).nnz==0 and min(G.diagonal())>0
    L=sp.csr_matrix((vals,(lrows,lcols)),shape=G.shape)
    assert (G@L-L.getH()@G).nnz==0
    def Lphys(x):
        return (U@(L@((U.T@x.reshape(-1))/G.diagonal()))).reshape(64,64)
    # Complete odd operator basis on physical central cell.
    err=[]
    for i,j in product(range(4),repeat=2):
        if ((i in [1,2])+(j in [1,2]))!=1:continue
        x=K(I,I,one[i],one[j],I,I)
        coords=U.T@x.reshape(-1)
        assert all((idx&3)==3 and (idx&48)==0 for idx in np.flatnonzero(coords))
        actual=Kphys(Lphys(x))-Lphys(Kphys(x))
        err.append(np.max(abs(actual-4j*J*x)))
    print('15 physical odd single-cell tests:',len(err),'max residual:',max(err))
    assert max(err)<1.e-12

def exchange():
    """Modes of zero energy first, then outer L, middle and outer R.
    Use ordinary Fock bits to compute two actions of a number-preserving hop.
    The overall exchange parity sign is compared with a direct hop L -> R.
    """
    def hop(bits,a,b):
        assert bits&(1<<a) and not bits&(1<<b)
        return bits^(1<<a)^(1<<b),(-1)**((bits>> (min(a,b)+1)) & ((1<<(abs(a-b)-1))-1)).bit_count()
    cases=0
    for r in range(1,7):
        for N in range(1<<(3+r)):
            st=(N&7)|8|((N>>3)<<4)
            R=r+4
            final,sgn=hop(st,3,R)
            # mode 1 is the zero mode of the middle cell
            total=F(0);target=F(0)
            for k,q in enumerate([1]+list(range(4,R))):
                gap=F(9,5)-F(3*k,4)
                w=F((-1)**k*(k+2),k+3)
                target+=w/gap
                if st&(1<<q):
                    tmp,s=hop(st,q,R);end,t=hop(tmp,3,q);total-=s*t*w/gap
                else:
                    tmp,s=hop(st,3,q);end,t=hop(tmp,q,R);total+=s*t*w/gap
                assert end==final
            assert total==sgn*target
            cases+=1
    print("17 exchange with occupied, empty and zero modes:",cases,"rational equalities")
    
def ring():
    """Work directly on site words, one W at site zero, all downs isolated.
    A nonnegative integer matrix records paths and all one-particle data.
    A Laurent monomial is tracked via the displacement of the W marker.
    For a second check actually insert the momentum phase in the matrix.
    """
    count=0; sectors=0; worst=0
    for n in range(5,14):
        for D in range(2,(n-1)//2+1):
            reps=[(0,)+p for p in combinations(range(2,n-1),D-1) if all(b-a>1 for a,b in zip(p,p[1:]))]
            # Keep 3 modes at each ordinary site, 2 at W
            size=3*n-1
            one=[]; words=[]
            for i,p in enumerate(reps):
                for a in p:
                    if (a-2)%n in p:continue
                    m=int(a==0)
                    nxt=tuple(sorted(((b-(a==b))+m)%n for b in p))
                    j=reps.index(nxt)
                    words.append((i,j,m))
                    for site in range(n):
                        newsite=(site-(site==a)+(site==(a-1)%n)+m)%n
                        for l in range(3-int(site==0)):
                            src=i*size+3*site-(site!=0)+l
                            dst=j*size+3*newsite-(newsite!=0)+l
                            one.append((src,dst,m))
            def amplitudes(edges,dim,phase):
                x,y,r=map(np.array,zip(*edges))
                vals=np.ones(len(x),dtype=np.int64) if phase is None else phase**r
                A=sp.csr_matrix((vals,(y,x)),(dim,dim))
                return (A**D).diagonal().sum()
            expect=4*(3*D-2)*D*(n-2*D)**(D-1)
            for k in range(n):
                phi=None if k==0 else np.exp(-2j*np.pi*k/n)
                tr=4*(amplitudes(one,len(reps)*size,phi)-amplitudes(words,len(reps),phi))
                if phi is None:assert tr==expect
                error=abs(tr/expect-(phi if k else 1))
                worst=max(worst,error)
                assert error<1e-12
                sectors+=1
            count+=1
    print("27 trace including momentum phase:",count,"size/count pairs,",sectors,"momenta, max relative residual: %.3g"%worst)

if __name__=='__main__':
    from sys import version
    import scipy
    print(version.split()[0],np.__version__,scipy.__version__,sy.__version__)
    sensor();odd();exchange();ring()

