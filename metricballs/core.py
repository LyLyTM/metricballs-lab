"""Exact small-scale lab on the maximum number of distinct balls in a
finite metric space.

Inspired by the abstract of Petrov & Potapov, "On the maximum number of
balls in finite metric spaces" (arXiv:2612.38716, submitted 23 Dec 2026).
Only the abstract was read: it states that for n >= 4 the maximum number
b_n of distinct balls in an n-point metric space is n^2 - n for even n and
n^2 - n - 1 for odd n, with the same extremal values for semimetric and
ordinal spaces.  This lab does not reproduce the proof or the authors'
construction algorithm; it formalises balls directly and checks the
formula, its sharpness, and where the deficit n^2 - b comes from, by
exact census at small n and seeded search at larger n.

A (closed) ball is {y : d(x, y) <= r} for a centre x in the space and a
radius r >= 0.  Balls are represented as bitmasks over the n points.
For each centre the balls form a chain: points enter in order of
distance, ties entering together.  Only the relative order (with ties)
of the pairwise distances matters for the family of balls.
"""

import itertools
import math
import random
from collections import Counter, deque


# ---------------------------------------------------------------- basics

def formula_b(n):
    """The abstract's extremal value, stated for n >= 4."""
    if n % 2 == 0:
        return n * n - n
    return n * n - n - 1


def pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def chains(d):
    """Per-centre chains of ball masks, smallest first.

    d is a square matrix (list of lists); entries may be int, float or
    Fraction -- only comparisons are used.
    """
    n = len(d)
    out = []
    for x in range(n):
        order = sorted(range(n), key=lambda y: d[x][y])
        chain = []
        cur = 0
        i = 0
        while i < n:
            j = i
            while j < n and d[x][order[j]] == d[x][order[i]]:
                j += 1
            for t in range(i, j):
                cur |= 1 << order[t]
            chain.append(cur)
            i = j
        out.append(chain)
    return out


def balls(d):
    """Set of distinct closed-ball masks."""
    s = set()
    for chain in chains(d):
        s.update(chain)
    return s


def ball_count(d):
    return len(balls(d))


def open_balls(d):
    """Set of distinct open-ball masks {y : d(x, y) < r}, r > 0.

    Every non-empty open ball equals a closed ball of a slightly smaller
    radius, and the empty set is the only extra one, so the open count
    is always the closed count plus one (checked in the tests).
    """
    n = len(d)
    s = {0}
    for x in range(n):
        for r in sorted(set(d[x])):
            if r > 0:
                s.add(sum(1 << y for y in range(n) if d[x][y] < r))
        s.add((1 << n) - 1)
    return s


def profile(d):
    """profile[k] = number of distinct balls of size k (k = 0..n)."""
    n = len(d)
    prof = [0] * (n + 1)
    for mask in balls(d):
        prof[bin(mask).count("1")] += 1
    return prof


def deficit(d):
    """Split n^2 - b into tie deficit and collision deficit.

    Each centre contributes a chain of length L_x <= n; the tie deficit
    sum_x (n - L_x) counts balls lost to equal distances from a centre,
    and the collision deficit sum_x L_x - b counts chain balls that
    coincide across centres (the full set alone contributes n - 1).
    Returns (tie, collision, b).
    """
    n = len(d)
    ch = chains(d)
    total = sum(len(c) for c in ch)
    b = len({mask for c in ch for mask in c})
    return n * n - total, total - b, b


def is_metric(d):
    n = len(d)
    for i in range(n):
        if d[i][i] != 0:
            return False
        for j in range(n):
            if i != j and d[i][j] <= 0:
                return False
            if d[i][j] != d[j][i]:
                return False
            for k in range(n):
                if d[i][j] > d[i][k] + d[k][j]:
                    return False
    return True


def from_ranks(n, ranks):
    """Near-constant metric from a rank assignment to the pairs.

    ranks[p] is a distinct (or tied) label for pairs(n)[p]; the distance
    is 100 + ranks[p], so if all labels lie in [0, 100) every triangle
    inequality holds automatically (max distance < 2 * min distance).
    Distinct labels give a strict space: every chain has length n.
    """
    d = [[0] * n for _ in range(n)]
    for (i, j), r in zip(pairs(n), ranks):
        d[i][j] = d[j][i] = 100 + r
    return d


def from_assignment(n, assign, base=100):
    """Distance matrix from per-pair labels in a small alphabet.

    With base >= max label the triangle inequality is automatic, so an
    alphabet census is simultaneously a metric and a semimetric census.
    """
    d = [[0] * n for _ in range(n)]
    for (i, j), v in zip(pairs(n), assign):
        d[i][j] = d[j][i] = base + v
    return d


# ------------------------------------------------------- census (exact)

def census_values(n, values, metric=True):
    """Census over all symmetric matrices with off-diagonal entries in
    `values` (small alphabets only).  Returns (Counter of ball counts,
    number of spaces, a witness matrix attaining the maximum)."""
    prs = pairs(n)
    cnt = Counter()
    total = 0
    best = -1
    witness = None
    for assign in itertools.product(values, repeat=len(prs)):
        d = [[0] * n for _ in range(n)]
        for (i, j), v in zip(prs, assign):
            d[i][j] = d[j][i] = v
        if metric and not is_metric(d):
            continue
        total += 1
        b = ball_count(d)
        cnt[b] += 1
        if b > best:
            best = b
            witness = [row[:] for row in d]
    return cnt, total, witness


def census_strict_reps(n):
    """Census over strict spaces (all pairwise distances distinct),
    one representative per relabelling that fixes point 0.

    A strict space is determined up to order-isomorphism by a ranking
    of the pairs; relabelling points 1..n-1 lets us assume the ranks of
    the star pairs (0, j) increase with j.  Each representative stands
    for exactly (n-1)! labelled spaces.  Feasible for n <= 5
    (120 representatives at n = 4, 151200 at n = 5).
    Returns a Counter of ball counts over representatives.
    """
    prs = pairs(n)
    m = len(prs)
    star = [prs.index((0, j)) for j in range(1, n)]
    rest = [i for i in range(m) if i not in star]
    cnt = Counter()
    for star_ranks in itertools.combinations(range(m), n - 1):
        rem = [r for r in range(m) if r not in star_ranks]
        for perm in itertools.permutations(rem):
            ranks = [0] * m
            for idx, r in zip(star, star_ranks):
                ranks[idx] = r
            for idx, r in zip(rest, perm):
                ranks[idx] = r
            cnt[ball_count(from_ranks(n, ranks))] += 1
    return cnt


def census_alphabet_star_sorted(n, a):
    """Exact max ball count over label assignments from an alphabet of
    size a, enumerating representatives with non-decreasing star labels
    (relabelling points 1..n-1 sorts the labels of pairs (0, j)).

    Labels are placed at base 100, so every assignment is a genuine
    metric.  Returns (max_count, number_of_representatives, witness
    assignment).  Feasible while a^(pairs among 1..n-1) is small:
    n = 5, a = 4 gives 35 * 4^6 = 143360 representatives.
    """
    prs = pairs(n)
    star_idx = [prs.index((0, j)) for j in range(1, n)]
    rest_idx = [i for i in range(len(prs)) if i not in star_idx]
    best = -1
    reps = 0
    witness = None
    for star in itertools.combinations_with_replacement(range(a), n - 1):
        for rest in itertools.product(range(a), repeat=len(rest_idx)):
            assign = [0] * len(prs)
            for idx, v in zip(star_idx, star):
                assign[idx] = v
            for idx, v in zip(rest_idx, rest):
                assign[idx] = v
            reps += 1
            b = ball_count(from_assignment(n, assign))
            if b > best:
                best = b
                witness = assign[:]
    return best, reps, witness


# ------------------------------------------------------------- searching

def hill_climb_ranks(n, rng, target=None, max_trials=60):
    """Search a strict extremal space by swapping pair ranks.

    Returns (best_count, ranks, evaluations).  Random restarts with
    first-improvement swap hill climbing; deterministic given rng.
    """
    if target is None:
        target = formula_b(n)
    m = n * (n - 1) // 2
    best = -1
    best_ranks = None
    evals = 0
    for _ in range(max_trials):
        ranks = list(range(m))
        rng.shuffle(ranks)
        cur = ball_count(from_ranks(n, ranks))
        evals += 1
        improved = True
        while improved and cur < target:
            improved = False
            order = list(range(m))
            rng.shuffle(order)
            for a in order:
                for b in range(m):
                    if a == b:
                        continue
                    ranks[a], ranks[b] = ranks[b], ranks[a]
                    v = ball_count(from_ranks(n, ranks))
                    evals += 1
                    if v > cur:
                        cur = v
                        improved = True
                        break
                    ranks[a], ranks[b] = ranks[b], ranks[a]
                if improved:
                    break
        if cur > best:
            best = cur
            best_ranks = ranks[:]
        if best >= target:
            break
    return best, best_ranks, evals


def anneal_assignment(n, a, rng, iters=20000, restarts=3):
    """Search label assignments from an alphabet of size a by simulated
    annealing plus a hill-climbing polish.  Returns (best_count,
    assignment).  This is a search, not a proof of impossibility."""
    prs = pairs(n)
    m = len(prs)
    target = formula_b(n)

    def val(assign):
        return ball_count(from_assignment(n, assign))

    best = -1
    best_assign = None
    for _ in range(restarts):
        assign = [rng.randrange(a) for _ in range(m)]
        cur = val(assign)
        for it in range(iters):
            if cur >= target:
                break
            i = rng.randrange(m)
            old = assign[i]
            new = rng.randrange(a)
            if new == old:
                continue
            assign[i] = new
            v = val(assign)
            temp = max(0.01, 1.2 * (1 - it / iters))
            if v >= cur or rng.random() < math.exp((v - cur) / temp):
                cur = v
            else:
                assign[i] = old
        improved = True
        while improved:
            improved = False
            for i in range(m):
                old = assign[i]
                for v in range(a):
                    if v == old:
                        continue
                    assign[i] = v
                    nv = val(assign)
                    if nv > cur:
                        cur = nv
                        old = v
                        improved = True
                        break
                assign[i] = old
        if cur > best:
            best = cur
            best_assign = assign[:]
        if best >= target:
            break
    return best, best_assign


# ------------------------------------------- independent orders (quasi)

def balls_from_orders(orders):
    """Balls when each centre x has its own strict order of the other
    points (orders[x] lists them nearest first).  This is realisable
    by a quasimetric (asymmetric, triangle inequality kept by putting
    all distances in [100, 100 + n)) but not by a symmetric distance.
    The cap is n^2 - n + 1: every chain has length n and only the full
    set can coincide across centres... in fact it must, n times."""
    s = set()
    for x, order in enumerate(orders):
        cur = 1 << x
        s.add(cur)
        for y in order:
            cur |= 1 << y
            s.add(cur)
    return s


def census_orders(n):
    """Census over all independent strict orders (n = 4: 6^4 = 1296)."""
    opts = [list(itertools.permutations([y for y in range(n) if y != x]))
            for x in range(n)]
    cnt = Counter()
    for combo in itertools.product(*opts):
        cnt[len(balls_from_orders(combo))] += 1
    return cnt


def hill_climb_orders(n, rng, max_trials=200):
    """Search independent orders attaining the cap n^2 - n + 1."""
    target = n * n - n + 1
    best = -1
    best_orders = None
    for _ in range(max_trials):
        orders = []
        for x in range(n):
            o = [y for y in range(n) if y != x]
            rng.shuffle(o)
            orders.append(o)
        cur = len(balls_from_orders(orders))
        improved = True
        while improved and cur < target:
            improved = False
            for x in range(n):
                for i in range(n - 1):
                    for j in range(n - 1):
                        if i == j:
                            continue
                        orders[x][i], orders[x][j] = \
                            orders[x][j], orders[x][i]
                        v = len(balls_from_orders(orders))
                        if v > cur:
                            cur = v
                            improved = True
                            break
                        orders[x][i], orders[x][j] = \
                            orders[x][j], orders[x][i]
                    if improved:
                        break
                if improved:
                    break
        if cur > best:
            best = cur
            best_orders = [o[:] for o in orders]
        if best >= target:
            break
    return best, best_orders


# ------------------------------------------------------- structured spaces

def graph_dist(n, edges):
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    d = [[10 ** 9] * n for _ in range(n)]
    for s in range(n):
        d[s][s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if d[s][v] > d[s][u] + 1:
                    d[s][v] = d[s][u] + 1
                    dq.append(v)
    return d


def path_dist(n):
    return graph_dist(n, [(i, i + 1) for i in range(n - 1)])


def cycle_dist(n):
    return graph_dist(n, [(i, (i + 1) % n) for i in range(n)])


def star_dist(n):
    return graph_dist(n, [(0, i) for i in range(1, n)])


def complete_dist(n):
    return graph_dist(n, pairs(n))


def hypercube_dist(dim):
    n = 1 << dim
    edges = [(i, i ^ (1 << k)) for i in range(n) for k in range(dim)
             if i < i ^ (1 << k)]
    return graph_dist(n, edges)


def petersen_dist():
    edges = ([(i, (i + 1) % 5) for i in range(5)]
             + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
             + [(i, 5 + i) for i in range(5)])
    return graph_dist(10, edges)


def grid_dist(m):
    edges = []
    for x in range(m):
        for y in range(m):
            if x + 1 < m:
                edges.append((x * m + y, (x + 1) * m + y))
            if y + 1 < m:
                edges.append((x * m + y, x * m + y + 1))
    return graph_dist(m * m, edges)


def ultrametric_from_merges(n, merges):
    """Ultrametric from a dendrogram: merges is a list of (set, height)
    with increasing heights; d(i, j) is the height of the first merge
    containing both.  Balls are exactly the clusters, at most 2n - 1."""
    d = [[0] * n for _ in range(n)]
    for s, h in merges:
        for i in s:
            for j in s:
                if i != j and d[i][j] == 0:
                    d[i][j] = h
    return d


def circle_step_dist(n):
    """Points on a circle, distance by cyclic step (exact ties):
    chord length is increasing in min(|i-j|, n-|i-j|)."""
    return [[min(abs(i - j), n - abs(i - j)) for j in range(n)]
            for i in range(n)]


def line_dist(positions):
    return [[abs(positions[i] - positions[j]) for j in range(len(positions))]
            for i in range(len(positions))]


def euclid_sq_dist(points):
    """Squared Euclidean distances (same order and ties as Euclidean,
    exact for rational points)."""
    return [[(x1 - x2) ** 2 + (y1 - y2) ** 2 for x2, y2 in points]
            for x1, y1 in points]


# ------------------------------------------------------- collision anatomy

def nearest_neighbours(d):
    n = len(d)
    return [min((d[x][y], y) for y in range(n) if y != x)[1]
            for x in range(n)]


def farthest_points(d):
    n = len(d)
    return [max((d[x][y], y) for y in range(n) if y != x)[1]
            for x in range(n)]


def mutual_nn_pairs(d):
    """Pairs {x, y} that are each other's nearest neighbour.  In a
    strict space the size-2 balls are {x, nn(x)}, and two coincide iff
    the pair is mutual, so #size-2 balls = n - #mutual pairs.  The
    globally closest pair is always mutual: at least one collision at
    size 2 is unavoidable."""
    nn = nearest_neighbours(d)
    return sum(1 for x in range(len(d)) if nn[nn[x]] == x) // 2
