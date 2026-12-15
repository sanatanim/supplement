"""Finite tests of the position-dependent argument, Chapters 4, 5, 24 and the earlier window-cutoff example.
Use Python 3 with NumPy and run with assertions enabled.
"""
from pathlib import Path
from runpy import run_path
from itertools import product
from math import acos
import numpy as np

def prefixes(s):
    t = 0
    for u in s:
        t += 1 if u == 'U' else -1
        yield t

def admissible(s, b):
    heights = list(prefixes(s))
    return s[0] == 'U' and heights[-1] == -2*b and min(heights) >= -2*b

def check_window():
    # A direct two-letter walk enumeration; colours and Fock data are spectators.
    n_windows = n_in = n_out = n_rules = 0
    for n in range(3, 9):
        for seq in product('UD',repeat=2*n):
            s=''.join(seq)
            if admissible(s,0):
                n_in+=1
                for width in range(1,min(n,5)):
                    start=n-width//2
                    h=list(prefixes(s))[start-1]
                    if h < width:
                        continue
                    for word in product('UD',repeat=width):
                        b=s[start:start+width].count('U')-word.count('U')
                        if b<=0:
                            continue
                        out=s[:start]+''.join(word)+s[start+width:]
                        assert admissible(out,b)
                        n_windows+=1
            for b in (1,2):
                if not admissible(s,b):
                    continue
                n_out+=1
                # Use D for the fixed final ordinary record, and D for W at the seam.
                framed='DDD'+s+'DDDD'+'UD'
                for i in range(1,len(framed)-3):
                    w=framed[i:i+3]
                    if w in ('UUD','UDU'):
                        out=framed[:i]+('UDU' if w=='UUD' else 'UUD')+framed[i+3:]
                        assert out[:3]==framed[:3] and out[3+2*n:]==framed[3+2*n:]
                        assert admissible(out[3:3+2*n],b)
                        n_rules+=1
                    if framed[i:i+4]=='UUDD':
                        assert i>=3 and i+4<=3+2*n
                        n_rules+=1
    print(f'{n_in} Dyck inputs, {n_out} lowered outputs, {n_windows} non-neutral window maps and {n_rules} allowed rewrite positions: exact')
    assert n_windows>100 and n_rules>100

def check_operator_cutoff():
    # On a qubit ring, use the charge sum Z_j and H=sum(X_j X_{j+1}+Y_j Y_{j+1}).
    # Compute commutator coefficients from traces on a two-site Hilbert space.
    X=np.array([[0,1],[1,0]],complex)
    Y=np.array([[0,-1j],[1j,0]],complex)
    Z=np.diag([1,-1]); I=np.eye(2)
    h=np.kron(X,X)+np.kron(Y,Y)
    def deriv(A):
        return h@A-A@h
    D,E=map(deriv,[np.kron(Z,I),np.kron(I,Z)])
    assert np.array_equal(D,-E)
    for L in (32,64,128,256,512,1024):
        j=np.arange(-L//2,L//2)
        chi=np.maximum(0,np.minimum(1,2-8*np.abs(j)/L))
        out=chi[:,None,None]*D + np.roll(chi,-1)[:,None,None]*E
        # Both endpoints are traceless, hence outputs from distinct bonds are orthogonal.
        c2=np.sum(abs(out)**2)/4
        assert np.isclose(c2*L,128)
    print('Local clipping test L=32..1024: L times squared commutator HS norm = 128')

if __name__=='__main__':
    check_window()
    check_operator_cutoff()
    check=run_path(str(Path(__file__).with_name('check-gradient.py')))['check_case']
    for lengths in ([],[0],[2],[3],[0,2]):
        for include in (True,False):
            check(1,lengths,acos(3/5),include)
