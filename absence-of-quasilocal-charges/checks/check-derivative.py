from fractions import Fraction as F
from itertools import product
lam=[2,5,11,29];Delta=101;n=len(lam);f=1<<n;D=2*f
d=[1,4,3,-2];R=[3,-1,1,4];L=[1,5,-1,-3]
states=range(D)
es=[sum(lam[j]*((b>>j)&1) for j in range(n))+(b>>n)*Delta for b in states]
assert len(set(es))==D
def particle(v,create,b):
    for i,a in enumerate(v):
        if bool(b>>i&1)!=create:
            yield (b^(1<<i),a*(-1)**((b%(1<<i)).bit_count()))
def V(b):
    for c,u in particle(d,False,b):
        for w,q in particle(d,True,c):
            yield w^f,u*q
def chains(a,b,ops):
    xs={a:F(1)}
    for o in ops:
        ys={}
        for k,v in xs.items():
            for j,w in o(k):
                ys[j]=ys.get(j,F(0))+v*w
        xs=ys
    return xs.get(b,0)
def resolvent(u):
    return lambda b:[] if es[b]==u else [(b,F(1,u-es[b]))]
def phi(U,u,W):
    return sum(F(x*y,u-z) for x,y,z in zip(U,W,lam))
cnt=0
for a,beta,alpha,r in product(range(f),range(2),range(2),range(-2,4)):
    b=f+a;E=es[a];z=r*Delta
    def Rb(j):
        for w,v in particle(R,bool(beta),j):
            yield w,(-1)**((w%f).bit_count()+beta)*v
    def La(j):
        yield from particle(L,not alpha,j)
    actual=0
    for x,u,y in [(La,E+z,Rb),(Rb,E+Delta-z,La)]:
        G=resolvent(u)
        for ops in [[V,resolvent(E),x,G,y],[x,G,y,resolvent(es[b]),V],[x,G,V,G,y]]:
            actual+=chains(a,b,ops)
    pred=0 if beta!=alpha else (-1)**a.bit_count()*(phi(R,z-Delta,d)*phi(d,z,L) if not beta else phi(L,-z,d)*phi(d,Delta-z,R))
    assert actual==pred,(a,beta,alpha,r,actual,pred)
    cnt+=1
print(cnt,'Eq(7) exact')
