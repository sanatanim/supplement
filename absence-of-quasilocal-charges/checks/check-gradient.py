"""Numerical consistency checks for the finite matrices, not proofs."""
import numpy as np

def check_case(m, lengths, theta, include_root_leaf=False):
    a, b = np.sqrt([.31, .69])
    c = np.cos(theta)
    delta = np.cos((m+1)*theta)/np.cos(m*theta)
    q = .27
    s = np.sqrt(1-2*c*delta+delta*delta)
    z = 3.2 + 2.4j
    def ck(k):
        return (np.cos((k+1)*theta)-delta*np.cos(k*theta))/s
    def rail(k):
        t = np.diag(np.ones(k-1),1)
        h = 2*c*np.eye(k)-t-t.T
        h[0,0] -= delta
        return h
    def resolvent(h):
        return np.linalg.inv(z*np.eye(len(h))-h)
    def attach(h,block):
        n0=len(h)
        new=np.zeros((n0+len(block),n0+len(block)))
        new[:n0,:n0]=h
        new[n0:,n0:]=block
        return new
    def link(h,i,j,v):
        h[i,j]+=v
        h[j,i]+=v
    h=rail(m)
    prev='wire'
    kk=m
    B=None
    site_info=[]
    for i,kout in enumerate([*lengths,m]):
        A=len(h)
        h=attach(h,np.zeros((3 if i or include_root_leaf else 2,)*2))
        if prev=='wire':
            h[A,A]+=c/a**2
            direction=ck(kk) if i else 1.
            link(h, A, A-1,-direction/a)
            if i:
                link(h,A,A-1-kk,-np.sqrt(1-direction**2)/a)
        else:
            h[A,A]+=q/a**2
            link(h,A,B,-q/(a*b))
        p=1.1+.13*i
        B=A+1
        h[A,A]+=p/a**2
        h[B,B]+=p/b**2
        link(h,A,B,-p/(a*b))
        u=.29 if i or include_root_leaf else 0.
        X=4.8
        if u:
            h[B+1,B+1]+=X
            link(h,B+1,A,u/a)
            link(h,B+1,B,-u/b)
        site_info.append((A,B,p,X,u,kout))
        if kout:
            h[B,B]+=(c-delta)/b**2
            if i<len(lengths):
                h=attach(h,rail(kout))
            position=len(h)
            h=attach(h,rail(kout))
            link(h,B,position,-s/b)
            prev='wire'
            kk=kout
        else:
            h[B,B]+=q/b**2
            prev='direct'
    spec,U=np.linalg.eigh(h)
    i0=np.argmin(abs(spec))
    assert abs(spec[i0])<1e-10
    assert np.min(abs(np.delete(spec,i0)))>1e-9
    v=U[:,i0]
    source=np.eye(len(h))[0]
    r=source-v*(v@source)
    x=np.linalg.pinv(h,rcond=1e-12)@r
    maxerr=0.
    for A,B,p,X,u,_ in site_info:
        diff=(p-u*u/X)*(x[A]/a-x[B]/b)-a/v[A]*(v@source)*(v[B:]@v[B:])
        maxerr=max(maxerr,abs(diff))
    assert maxerr<3e-9,maxerr
    if include_root_leaf:
        return
    A,B,p,X,u,kout=site_info[0]
    d=np.eye(len(h))[A]/a-np.eye(len(h))[B]/b
    assert np.min(abs(d@np.delete(U,i0,axis=1)))>1e-15
    M=d@resolvent(h)@d
    mA=1/(z-c/a**2-resolvent(rail(m))[-1,-1]/a**2)
    mB=b**2*(M/(1+p*M)-mA/a**2)
    for i,(A,B,p,X,u,kout) in enumerate(site_info):
        if i:
            w=p+u*u/(z-X)
            value=z-1/mA-((c if lengths[i-1] else q)+w)/a**2
            mB=value/(w*w/(a*a*b*b)+value*w/b**2)
        hr=h[B:,B:].copy()
        hr[0,0]-=p/b**2
        if u:
            hr[0,1]=hr[1,0]=0
        assert abs(mB-resolvent(hr)[0,0])<2e-6, (i,mB,resolvent(hr)[0,0])
        if kout:
            R=(z-1/mB-(c-delta)/b**2)*b**2/s**2
            W=resolvent(rail(kout))
            GL,GR,F=W[0,0],W[-1,-1],W[0,-1]
            if i<len(lengths):
                mA=a**2*(R-GL)/(ck(kout)**2*F**2+GR*(R-GL))
            else:
                assert abs(R-GL)<1e-5
        else:
            mA=(z-1/mB-q/b**2)*a*a*b*b/q**2
    print(f"m={m}, internal={lengths}, dimension={len(h)}, max flux error={maxerr:.3g}")

def check_kink(L):
    S=np.diag(np.ones(L-1),-1)
    h=S+S.T-2*np.eye(L)
    k=1j*(S-S.T)
    C=h@k-k@h
    boundary=np.zeros(L,complex)
    boundary[0]=2j
    boundary[-1]=-2j
    assert np.allclose(C,np.diag(boundary))
    print(f"kink commutator on {L} cells, two filled left modes = {2*C[0,0]}")

if __name__=='__main__':
    for m,ks in [(2,[1]),(2,[3]),(3,[0,1]),(4,[1,0]),(5,[2])]:
        for leaf in (True,False):
            check_case(m,ks,.735,leaf)
    for n in range(3,8):
        check_kink(n)
