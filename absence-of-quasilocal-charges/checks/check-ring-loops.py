#!/usr/bin/env python3
"""Enumerate directed d-step walks in the one-W no-DD trace argument.

Words are anchored at W at time zero.  Each entry of sites is the
initial position of the site data, so one-particle fixed modes are
counted from the actual final permutation.  No phase or floating-point
arithmetic is used.  Standard Python 3 without -O.
"""

from collections import Counter
from itertools import combinations


def words(length, d):
    for pos in combinations(range(2, length - 1), d - 1):
        if any(j == i + 1 for i, j in zip(pos, pos[1:])):
            continue
        word = ["W"] + ["U"] * (length - 1)
        for j in pos:
            word[j] = "D"
        yield "".join(word)


def trace_paths(word, stats):
    length = len(word)
    d = length - word.count("U")
    sites = list(range(length))
    moves = [0] * length
    hits = 0

    def visit(depth):
        nonlocal hits
        if depth == d:
            stats["walks"] += 1
            # There is only one W, so there is only one possible shift.
            shift = sites.index(0)
            if any(word[t] != word[(j - shift) % length]
                   for j, t in enumerate(sites)):
                return
            hits += 1
            assert shift == length - 1 and all(
                count == int(word[j] != "U") for j, count in enumerate(moves)
            ), (word, sites, moves)
            fixed = [t for j, t in enumerate(sites) if (j - shift) % length == t]
            assert 0 in fixed
            # One W has two main modes, all other sites three.  Subtract
            # the fixed protected mode, then multiply by the sensor rank.
            main_trace = sum(2 if word[t] == "W" else 3 for t in fixed)
            assert main_trace >= 2
            stats["coefficient"] += 4 * (main_trace - 1)
            return
        for j, origin in enumerate(sites):
            if word[origin] == "U":
                continue
            if not (word[sites[j - 2]] == word[sites[j - 1]]
                    == word[sites[(j + 1) % length]] == "U"):
                continue
            # U U (D or W) U -> U (D or W) U U
            sites[j - 1], sites[j] = sites[j], sites[j - 1]
            moves[origin] += 1
            visit(depth + 1)
            moves[origin] -= 1
            sites[j - 1], sites[j] = sites[j], sites[j - 1]

    visit(0)
    assert hits > 0, word
    stats["closed"] += hits
    stats["orbits"] += 1


def main():
    if not __debug__:
        raise RuntimeError("run without -O so the assertions execute")
    total = Counter()
    for length in range(10, 17):
        stats = Counter()
        for d in range(2, (length - 2) // 2 + 1):
            for word in words(length, d):
                trace_paths(word, stats)
        print(length, dict(stats))
        total.update(stats)
    print("PASS", dict(total))


if __name__ == "__main__":
    main()
