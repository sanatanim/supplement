#!/usr/bin/env python3
"""Exhaust the untagged ring-word paths of Chapter 23.

Each U stands for any of the four ascending colors/tags.  The local
rewrites used here are available for every such choice, and flip the
specified tag.  Fock and sensor matrix elements are not tested here.
Run with Python 3, standard library only, without optimization (-O).
"""

from collections import Counter
from itertools import combinations, product

# Forward, spatially oriented rules in the orbit construction.
RULES = {"UU0": "U0U", "UU1": "U1U", "UW": "U0", "U1": "U0",
         "U0": "UW", "UUWW": "UU00"}


def meander(word):
    height = 0
    for letter in word:
        height += 1 if letter == "U" else -1
        if height < 0:
            return False
    return True


def check_marker(word, pos, size):
    """Find all maximal runs of exactly size around the *whole* ring."""
    n = len(word)
    doubled = word * 2
    found = [j for j in range(n) if word[j - 1] != "W"
             and doubled.startswith("W" * size, j)
             and doubled[j + size] != "W"]
    assert found == [pos], (word, pos, size, found)
    body = doubled[pos + size:pos + n]
    assert body[0] == "U" and meander(body), (word, pos, size)


def check_path(body, m, counts):
    n = len(body) + m
    word = body + "W" * m
    excess = 2 * word.count("U") - n
    d = len(body) - body.count("U")
    assert d >= 1 and excess >= 2 and m >= 3
    mark, size = len(body), m
    check_marker(word, mark, size)

    def step(i, source):
        nonlocal word
        assert i >= 0 and word.startswith(source, i), (word, i, source)
        target = RULES[source]
        candidate = word[:i] + target + word[i + len(source):]
        # The preceding check_marker applied to the source at the same
        # (mark, size); a marker switch below checks the source anew.
        check_marker(candidate, mark, size)
        assert candidate.count("U") == word.count("U")
        # No other placement of the same untagged oriented rewrite gives
        # this orbit.  Include placements across the fixed index zero.
        cyclic = candidate * 2
        doubled = word * 2
        hits = [j for j in range(n) if doubled.startswith(source, j)
                and target + doubled[j + len(source):j + n] in cyclic]
        assert hits == [i], (word, source, candidate, hits)
        counts[source] += 1
        word = candidate

    def reduce_prefix(start, stop):
        while True:
            choices = [word.find(src, start, stop) for src in ("UU0", "UU1")]
            if max(choices) < 0:
                return
            i = min(x for x in choices if x >= 0)
            step(i, word[i:i + 3])

    while (j := word.find("W", 0, mark)) >= 0:
        reduce_prefix(0, j)
        step(j - 1, "UW")
    reduce_prefix(0, mark)
    for i in range(1, 2 * d, 2):
        if word[i] == "1":
            step(i - 1, "U1")
    assert word == "U0" * d + "U" * (m + excess) + "W" * m

    step(0, "U0")
    mark, size = 1, 1
    check_marker(word, mark, size)
    for j in range(m - 2):
        assert word == ("UW" + "U0" * (d - 1 + j)
                        + "U" * (m + excess - j) + "W" * (m - j))
        k = n - m + j
        step(k - 1, "UW")
        reduce_prefix(2 * (d + j), k + 1)
    step(n - 4, "UUWW")
    reduce_prefix(2, n)  # The last U of the rotated body is at index 0.
    goal = "W" + "U0" * (n - word.count("U") - 1) + "U" * (excess + 1)
    assert word[1:] + word[:1] == goal
    assert all(word[i] == "U" or word[i - 1] == "U" for i in range(n))
    return goal


def check_translation(goal):
    """Move every descent once to the left, routing a spare U around."""
    n = len(goal)
    word = list(goal)
    descents = [i for i, c in enumerate(word) if c != "U"]
    head = next(j for j, i in enumerate(descents)
                if word[i - 2] == word[i - 1] == "U")
    for i in descents[head:] + descents[:head]:
        assert word[i] in "W0" and word[i - 2] == word[i - 1] == "U"
        word[i - 1], word[i] = word[i], word[i - 1]
        assert all(word[j] == "U" or word[j - 1] == "U" for j in range(n))
    assert "".join(word) == goal[1:] + goal[:1]


def bodies(n, m):
    # The unique longest marker fixes a representative of each orbit.
    length = n - m
    for d in range(1, (n - 2) // 2 - m + 1):
        for positions in combinations(range(1, length - 1), d):
            for colors in product("01W", repeat=d):
                body = ["U"] * length
                for j, color in zip(positions, colors):
                    body[j] = color
                body = "".join(body)
                if meander(body) and "W" * m not in body:
                    yield body


def main():
    if not __debug__:
        raise RuntimeError("run without -O so the assertions execute")
    moves, paths = Counter(), Counter()
    goals = set()
    for n in range(10, 17):
        for m in range(3, (n - 2) // 2):
            for body in bodies(n, m):
                goals.add(check_path(body, m, moves))
                paths[n, m] += 1
    for goal in goals:
        check_translation(goal)
    assert set(moves) == set(RULES)
    print("orbits by (L,m):", dict(sorted(paths.items())))
    print("rewrites by source:", dict(sorted(moves.items())))
    print("PASS", sum(paths.values()), "paths,", sum(moves.values()),
          "rewrites,", len(goals), "translated endpoints")


if __name__ == "__main__":
    main()
