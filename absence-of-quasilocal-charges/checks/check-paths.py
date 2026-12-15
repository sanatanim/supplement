"""Independent finite checks for Chapters 4, 5, 15 and 16. Python 3, stdlib."""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from math import comb

def shuffle(n):
    # All proper nonempty subset sums are nonzero. Exact arithmetic.
    xs = [i*i+1 for i in range(1, n)]
    xs += [-sum(xs)]
    sums = Counter()
    for pi in permutations(range(n)):
        inv = tuple(pi.index(i)>pi.index(i+1) for i in range(n-1))
        part, term=0, F(1)
        for i in pi[:-1]:
            part += xs[i]
            term /= part
        sums[inv] += term
    prod = F(1)
    for k in range(1,n):
        prod /= sum(xs[:k])
    assert len(sums)==2**(n-1)
    for inv,s in sums.items():
        assert s == (-1)**sum(inv)*prod

def wire(k, limit):
    c,s = F(3,5),F(4,5)
    cosines,sines=[F(1)],[F(0)]
    for j in range(limit+1):
        a,b=cosines[-1],sines[-1]
        cosines.append(c*a-s*b)
        sines.append(s*a+c*b)
    delta=cosines[k+1]/cosines[k]
    for l in range(1,limit+1):
        nr=cosines[l+1]-delta*cosines[l]
        ni=sines[l+1]-delta*sines[l]
        assert (nr == 0) == (l == k)
        assert ni
        assert nr*nr+ni*ni==1-2*c*delta+delta**2
        # Tridiagonal determinant by the continuant recurrence.
        det0,det1=F(1),2*c-delta
        for _ in range(1,l):
            det0,det1=det1,2*c*det1-det0
        assert det1==ni/s

def words(n,k):
    # Exact count with signed heights weighted by local physical dimensions.
    states = Counter({(0,0):1})
    for _ in range(2*n):
        nxt=Counter()
        for (h,w),v in states.items():
            nxt[h+1,0] += 32*v
            if h:
                nxt[h-1,0] += 16*v
                nxt[h-1,min(w+1,k)] +=16*v
        states=nxt
    # Separate automaton for words with no k-W run.
    good = Counter({(0,0):1})
    for _ in range(2*n):
        nxt=Counter()
        for (h,w),v in good.items():
            nxt[h+1,0] += 32*v
            if h:
                nxt[h-1,0] += 16*v
                if w+1<k:
                    nxt[h-1,w+1]+=16*v
        good=nxt
    total = sum(v for (h,w),v in states.items() if h==0)
    ok = sum(v for (h,w),v in good.items() if h==0)
    assert total==comb(2*n,n)//(n+1)*32**(2*n)
    assert 0 <= total-ok <= (2*n-k+1)*64**(2*n)//4**k

if __name__=='__main__':
    for r in range(2,9):
        shuffle(r)
    print('all adjacent order constraints, 2..8 edges: exact')
    for k in range(1,31):
        wire(k,60)
    print('30 cuts x 60 wire lengths, cos(theta)=3/5: exact')
    for n in range(2,21):
        for k in range(2,n+1):
            words(n,k)
    print('190 Dyck word counts and exceptional volume bounds: exact')
