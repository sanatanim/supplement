"""Exact small example for Eqs. (1)-(4) of Ch. 16.

The blocks here test the algebraic identity for a general cell Hamiltonian.
They are not a truncation of the 64-state physical Hamiltonian.
Full-chain CAR calculation and ordinary tensor transfer calculation are separate.
Python >= 3.10, no third-party packages.
"""
from fractions import Fraction as F
from itertools import permutations, product

# B,A,B,A,B. Mode zero in each cell is the zero mode, with energy independent
# of its occupation. Internal labels use the three other bits for A and one for B.
modes = (2,4,2,4,2)
base = [sum(modes[:i]) for i in range(5)]
energies_A = (0,13,17,5,19,12,7,23)
energies_B = (0,31)
left = [(1,2),(2,1,-2,3),(1,2),(2,1,-2,3),(1,2)]
right = [(3,-1),(3,-2,1,2),(3,-1),(3,-2,1,2),(3,-1)]

def energy(i, x):
    return (energies_A if i%2 else energies_B)[x >> 1]

def all_energy(bits):
    return sum(energy(i,(bits >> base[i]) % (1<<n)) for i,n in enumerate(modes))

def encode(xs):
    return sum(x << base[i] for i,x in enumerate(xs))

# Direct approach. CAR on a single 14-mode chain. No local parity factors.
def siteop(bits, offset, vec, create):
    for j, v in enumerate(vec, offset):
        mask = 1 << j
        if bool(bits & mask) != create:
            sgn = (-1)**((bits & (mask-1)).bit_count())
            yield bits ^ mask, sgn*v

def edge(bits, e):
    for src, dst, v, w in ((e,e+1,right[e],left[e+1]),
                           (e+1,e,left[e+1],right[e])):
        for mid, a in siteop(bits,base[src],v,False):
            for out, b in siteop(mid,base[dst],w,True):
                yield out, a*b

def direct(initial, final):
    start, end = encode(initial), encode(final)
    E = all_energy(start)
    assert E == all_energy(end)
    total = F(0)
    for order in permutations(range(4)):
        states = {start:F(1)}
        for step,e in enumerate(order):
            new = {}
            for x,val in states.items():
                for y,amp in edge(x,e):
                    # Only the two incident edges act on any given cell.
                    # Filter out states already incompatible with the final state.
                    unused = order[step+1:]
                    frozen = [i for i in range(5) if i not in unused and i-1 not in unused]
                    if any(((y^end)>>base[i]) % (1<<modes[i]) for i in frozen):
                        continue
                    den = E-all_energy(y) if step<3 else 1
                    if not den:  # reduced resolvent is zero on the whole E eigenspace
                        continue
                    new[y] = new.get(y,F(0)) + val*F(amp,den)
            states = new
        total += states.get(end,0)
    return total

# Tensor approach. An independent formula for local matrix entries.
# channel + is 0, channel - is 1. Local parity P multiplies from the left.
def entry(i, is_right, channel, row, col):
    change = row ^ col
    if change.bit_count()!=1:
        return 0
    j = change.bit_length()-1
    creation = (channel==1) if is_right else (channel==0)
    if bool(row & change) != creation:
        return 0
    v = (right if is_right else left)[i][j]
    for k in range(j):
        if (col>>k)&1:
            v = -v
    if is_right:
        v *= (-1)**(row.bit_count()+channel)
    return v

def transfer(initial, final):
    vec = [F(entry(0,True,c,final[0],initial[0])) for c in (0,1)]
    z = 0
    for i in (1,2,3):
        a,b = initial[i],final[i]
        out = [F(0),F(0)]
        for beta,alpha,r in product(range(2),range(2),range(1<<modes[i])):
            u = entry(i,True,beta,b,r)*entry(i,False,alpha,r,a)
            v = entry(i,False,alpha,b,r)*entry(i,True,beta,r,a)
            if u:
                out[beta] += vec[alpha]*F(u,energy(i,a)+z-energy(i,r))
            if v:
                out[beta] += vec[alpha]*F(v,energy(i,b)-z-energy(i,r))
        z -= energy(i,b)-energy(i,a)
        vec = out
    assert z==0
    return sum(vec[c]*entry(4,False,c,final[4],initial[4]) for c in (0,1))

if __name__ == '__main__':
    cases = 0
    seen = set()
    for reverse,mid,x,y,z in product(range(2),repeat=5):
        # A transitions 0 -> 3 (+5), 5 -> 6 (-5). B spectator unchanged.
        initial = [1, x, 2*mid+y, 10+z, 1]
        final = [0, 6+x, 2*mid+y, 12+z, 0]
        if reverse:
            initial,final = final,initial
        val, other = direct(initial,final), transfer(initial,final)
        assert val == other and val != 0, (initial,final,val,other)
        seen.add(abs(val))
        cases += 1
    print(f"4 edges, 24 orders, 14 modes, {cases} cases: exact transfer identity")
    print("absolute amplitudes:", ", ".join(str(x) for x in sorted(seen)))
