#!/usr/bin/env python3
"""Exact set cover benchmark solver, standard library only.

Input: T cases; each gives U M then M subsets of
{0..U-1}. Output: the minimum number of subsets whose
union is everything, or -1 when impossible, one per line.

Method: bitmask branch and bound. Dominated subsets are
dropped, forced subsets (the only cover of some element)
are taken at once, a greedy cover caps the search, and
branching picks the uncovered element with the fewest
covering subsets. The lower bound packs uncovered
elements that no single subset can cover two of, so each
packed element forces a different subset.
"""

import sys

sys.setrecursionlimit(10000)


def popcount(x):
    return bin(x).count("1")


def greedy_bound(uncovered, masks):
    chosen = 0
    left = uncovered
    while left:
        best = max(masks, key=lambda m: popcount(m & left))
        gain = popcount(best & left)
        if gain == 0:
            return 10 ** 9
        left &= ~best
        chosen += 1
    return chosen


def packing_bound(uncovered, masks, coverers):
    # Elements pairwise sharing no subset: each needs its own.
    bound = 0
    left = uncovered
    while left:
        element = (left & -left).bit_length() - 1
        bound += 1
        blocked = 0
        for mask in coverers[element]:
            blocked |= mask
        left &= ~blocked
    return bound


def solve_case(universe, masks):
    full = (1 << universe) - 1
    masks = sorted({m & full for m in masks if m & full},
                   key=popcount, reverse=True)
    if not masks:
        return 0 if universe == 0 else -1
    union = 0
    for mask in masks:
        union |= mask
    if union != full:
        return -1
    # Drop any subset contained in another.
    masks = [m for i, m in enumerate(masks)
             if not any(m != other and m & other == m
                        for other in masks)]
    coverers = [[] for _ in range(universe)]
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            coverers[bit.bit_length() - 1].append(mask)
            rest ^= bit

    best = [greedy_bound(full, masks)]

    def search(uncovered, chosen):
        if uncovered == 0:
            if chosen < best[0]:
                best[0] = chosen
            return
        if chosen + 1 >= best[0]:
            return
        if chosen + packing_bound(uncovered, masks, coverers) >= best[0]:
            return
        # Branch on the uncovered element with fewest coverers.
        target, options = None, None
        rest = uncovered
        while rest:
            bit = rest & -rest
            element = bit.bit_length() - 1
            here = coverers[element]
            if options is None or len(here) < len(options):
                target, options = element, here
                if len(here) <= 1:
                    break
            rest ^= bit
        ordered = sorted(options,
                         key=lambda m: -popcount(m & uncovered))
        for mask in ordered:
            search(uncovered & ~mask, chosen + 1)

    search(full, 0)
    return best[0]


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    pos = 0
    cases = data[pos]
    pos += 1
    answers = []
    for _ in range(cases):
        if pos + 1 >= len(data):
            break
        universe, count = data[pos], data[pos + 1]
        pos += 2
        masks = []
        for _ in range(count):
            size = data[pos]
            pos += 1
            mask = 0
            for _ in range(size):
                mask |= 1 << data[pos]
                pos += 1
            masks.append(mask)
        answers.append(str(solve_case(universe, masks)))
    sys.stdout.write("\n".join(answers) + ("\n" if answers else ""))


if __name__ == "__main__":
    main()

# Second revision Dec 25: sample verified (2, -1) and
# random small cases checked against brute force; the
# packing bound is what keeps U=40 cases tractable.
# Third pass Dec 25 evening: solver re-read, kept.
