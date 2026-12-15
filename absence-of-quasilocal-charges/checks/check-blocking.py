"""Finite examples for Proposition 2 in the introduction, independent of the model."""
from collections import defaultdict
from itertools import product

import numpy as np


def support_interval(word):
    support = [i for i, a in enumerate(word) if a != 0]
    return support[0], support[-1]


def length(interval):
    return interval[1] - interval[0] + 1


def compare_shells(n, block):
    assert n % block == 0
    norm2_by_interval = defaultdict(int)
    norm2_by_block = defaultdict(int)
    for serial, word in enumerate(product(range(4), repeat=n)):
        if serial == 0:
            continue
        # The blocked local basis consists of Pauli products. The zero digit
        # denotes the identity. Coefficients vary with position and phase.
        digits = [sum(word[i + k] * 4**k for k in range(block))
                  for i in range(0, n, block)]
        original = support_interval(word)
        grouped = support_interval(digits)
        assert grouped == tuple(x // block for x in original)
        assert length(original) <= block * length(grouped) <= length(original) + 2 * block
        norm2 = (serial % 17 - 5)**2 + ((serial // 5) % 13 + 1)**2
        norm2_by_interval[original] += norm2
        norm2_by_block[grouped] += norm2
    for grouped, norm2 in norm2_by_block.items():
        terms = [value for interval, value in norm2_by_interval.items()
                 if tuple(x // block for x in interval) == grouped]
        assert 1 <= len(terms) <= block**2
        assert sum(terms) == norm2
    print(f"block length {block}, {4**n - 1} words, "
          f"{len(norm2_by_interval)} original and {len(norm2_by_block)} blocked intervals: OK")


def embed(term, start, total):
    sites = term.shape[0].bit_length() - 1
    assert term.shape == (2**sites, 2**sites)
    return np.kron(np.eye(2**start), np.kron(term, np.eye(2**(total - start - sites))))


def compare_local_rows():
    # One three-site interaction on an eight-site chain. Entries are Gaussian
    # integers of small magnitude. All additions and products here are exact.
    rng = np.random.default_rng(421)
    a = rng.integers(-3, 4, (8, 8)) + 1j * rng.integers(-3, 4, (8, 8))
    h = a + a.conj().T
    h_block = embed(h, 0, 4) + embed(h, 1, 4)
    original = sum(embed(h, j, 8) for j in range(6))
    blocked = sum(embed(h_block, j, 8) for j in (0, 2, 4))
    assert np.array_equal(original, blocked)
    # Site 3 is strictly inside the six-site subinterval [1,6] with the
    # required two-site margin for commutator tests in Proposition 1.
    inside = sum(embed(h, j, 6) for j in range(4))
    for a, b in product(range(2), repeat=2):
        unit = np.zeros((2, 2))
        unit[a, b] = 1
        test, small = embed(unit, 3, 8), embed(unit, 2, 6)
        large_commutator = blocked @ test - test @ blocked
        small_commutator = inside @ small - small @ inside
        assert np.array_equal(large_commutator, embed(small_commutator, 1, 8))
    print("regrouping 3-site terms and testing 4 interior matrix units: OK")


if __name__ == "__main__":
    for b in (1, 2, 3):
        compare_shells(6, b)
    compare_local_rows()
