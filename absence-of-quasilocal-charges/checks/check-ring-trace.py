"""Exact finite checks of Tr(T^a V^D) in the one-fermion ring sector.

All U have a single fixed colour and tag, ordinary descents are D0, and
there is one W carrying two spectator qubits. No descents may be adjacent.
T moves every site to the right by one. A summand of V swaps the two
middle sites of U U d U, carrying their data, for d either D0 or W.
A one-fermion state acquires no fermionic permutation sign. The global
protected vector is invariant on closed paths, so one dimension must be
removed from the trace on the full one-particle space.
"""
from itertools import combinations


def allowed_words(length, down):
    for points in combinations(range(length), down):
        if any((j + 1) % length in points for j in points):
            continue
        for marker in points:
            yield tuple("W" if j == marker else "D" if j in points else "U"
                        for j in range(length))


def walk(word, sites, steps):
    """Enumerate ordered paths, retaining the origin of every site's data."""
    if steps == 0:
        yield word, sites
        return
    length = len(word)
    for j, letter in enumerate(word):
        if letter == "U" or any(word[(j + k) % length] != "U" for k in (-2, -1, 1)):
            continue
        w, s = list(word), list(sites)
        w[j - 1], w[j] = w[j], w[j - 1]
        s[j - 1], s[j] = s[j], s[j - 1]
        yield from walk(tuple(w), tuple(s), steps - 1)


def right_shift(items, a):
    return items[-a:] + items[:-a]


def fermion_modes(letter):
    return range(2 if letter == "W" else 3)


def trace_on_data(word, origins):
    """Evaluate the transported permutation on every one-particle basis state."""
    modes = [(j, i) for j, letter in enumerate(word) for i in fermion_modes(letter)]
    image = [(origins[j], i) for j, i in modes]
    assert set(image) == set(modes)
    fixed = sum(a == b for a, b in zip(modes, image))
    # Enumerate the two bits of W, transported with that entire site.
    marker = word.index("W")
    states = [(marker, bit0, bit1) for bit0 in range(2) for bit1 in range(2)]
    fixed_sensors = sum((origins[j], x, y) == (j, x, y) for j, x, y in states)
    return (fixed - 1) * fixed_sensors


def check(length, down):
    traces = [0] * length
    paths = [0] * length
    words = 0
    for start in allowed_words(length, down):
        words += 1
        for end, sites in walk(start, tuple(range(length)), down):
            for a in range(length):
                if right_shift(end, a) != start:
                    continue
                paths[a] += 1
                tr = trace_on_data(start, right_shift(sites, a))
                assert tr == 4 * (3 * down - 2)
                traces[a] += tr
    assert words > 0 and paths[1] >= words
    assert all(paths[a] == traces[a] == 0 for a in range(length) if a != 1)
    assert paths[1] == length * down * (length - 2 * down) ** (down - 1)
    assert traces[1] == 4 * (3 * down - 2) * paths[1] > 0
    assert traces[1] % length == 0
    return words, paths[1], traces[1]


if __name__ == "__main__":
    print("L N D words closed_paths trace_a1 trace_a1/L")
    total = [0, 0, 0]
    cases = 0
    for length in range(6, 14):
        for down in range(2, (length + 1) // 2):
            result = check(length, down)
            print(length, length - down, down, *result, result[2] // length)
            total = [a + b for a, b in zip(total, result)]
            cases += 1
    print(f"OK {cases} cases, {total[0]} words, {total[1]} closed paths")
