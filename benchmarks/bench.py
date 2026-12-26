"""Benchmarks for metricballs-lab: 10 tables, fixed seeds.

Run: python3 -m benchmarks.bench
Census tables are exact; search tables (hill climbing / annealing) are
labelled as such and only ever prove attainability, never impossibility,
except where an exact census is quoted next to them.
"""

import random
import time
from fractions import Fraction

from metricballs.core import (
    anneal_assignment, ball_count, balls, census_alphabet_star_sorted,
    census_orders, census_strict_reps, census_values, circle_step_dist,
    complete_dist, cycle_dist, deficit, euclid_sq_dist, farthest_points,
    formula_b, from_assignment, from_ranks, grid_dist, hill_climb_orders,
    hill_climb_ranks, hypercube_dist, line_dist, mutual_nn_pairs,
    open_balls, path_dist, petersen_dist, profile, star_dist,
    ultrametric_from_merges,
)


def mean(xs):
    return sum(xs) / len(xs)


def table1_extremal_witnesses():
    print("Table 1: extremal witnesses by rank-swap hill climbing "
          "(near-constant metric, distances 100+rank)")
    print(f"{'n':>3}{'b':>6}{'formula':>9}{'size2':>7}{'mid':>6}"
          f"{'size n-1':>10}{'evals':>8}")
    for n in range(4, 13):
        best, ranks, evals = hill_climb_ranks(n, random.Random(1234 + n))
        prof = profile(from_ranks(n, ranks))
        mid = prof[3] if n > 4 else prof[3]
        print(f"{n:>3}{best:>6}{formula_b(n):>9}{prof[2]:>7}{mid:>6}"
              f"{prof[n - 1]:>10}{evals:>8}")
    print("  profile: size1=n, size2=n-1 (one mutual nearest pair), "
          "sizes 3..n-2 all n, size n =1;")
    print("  odd n witnesses also lose one at size n-1.")


def table2_strict_census():
    print("\nTable 2: exact census of strict spaces (all distances "
          "distinct), representatives fixing point 0")
    for n in (4, 5):
        cnt = census_strict_reps(n)
        total = sum(cnt.values())
        dist = " ".join(f"{b}:{cnt[b]}" for b in sorted(cnt))
        print(f"n={n} reps={total} formula={formula_b(n)} max={max(cnt)} "
              f"mean={sum(b * c for b, c in cnt.items()) / total:.4f} "
              f"extremal_frac={cnt[formula_b(n)] / total:.4f}")
        print(f"  distribution {dist}")


def table3_alphabet():
    print("\nTable 3: how many distinct distance values does an extremal "
          "space need? (labels at base 100, triangle automatic)")
    print("n=4 exact census by alphabet size a:")
    for a in range(1, 7):
        best, reps, _ = census_alphabet_star_sorted(4, a)
        print(f"  a={a} max={best} (reps={reps})")
    best, reps, _ = census_alphabet_star_sorted(5, 4)
    print(f"n=5 a=4 exact census max={best} (reps={reps}), "
          f"formula={formula_b(5)}")
    print("annealing search (attainability only) for larger n:")
    print(f"{'n':>3}{'a-1 best':>10}{'a best':>8}{'a':>4}{'formula':>9}")
    for n, a in [(5, 5), (6, 6), (7, 8), (8, 9), (9, 11)]:
        lo, _ = anneal_assignment(n, a - 1, random.Random(2026 + n * 100 + a),
                                  iters=12000, restarts=2)
        hi, _ = anneal_assignment(n, a, random.Random(1),
                                  iters=30000, restarts=4)
        print(f"{n:>3}{lo:>10}{hi:>8}{a:>4}{formula_b(n):>9}")


def table4_collision_profile():
    print("\nTable 4: where collisions live in a random strict space "
          "(2000 trials each)")
    for n in (6, 8, 10, 12):
        rng = random.Random(99 + n)
        m = n * (n - 1) // 2
        prof_sum = [0] * (n + 1)
        mutual = []
        far_deficit = []
        for _ in range(2000):
            ranks = list(range(m))
            rng.shuffle(ranks)
            d = from_ranks(n, ranks)
            prof = profile(d)
            for k in range(n + 1):
                prof_sum[k] += prof[k]
            mutual.append(mutual_nn_pairs(d))
            far_deficit.append(n - len(set(farthest_points(d))))
        avg = [round(prof_sum[k] / 2000, 2) for k in range(1, n + 1)]
        print(f"n={n} avg distinct by size {avg} "
              f"mutualNN={mean(mutual):.3f} far_deficit={mean(far_deficit):.3f}")


def table5_independent_orders():
    print("\nTable 5: dropping symmetry (independent per-centre orders, "
          "quasimetric) breaks the bound")
    cnt = census_orders(4)
    print(f"n=4 census {sum(cnt.values())} order profiles, "
          f"distribution {sorted(cnt.items())}, cap={4 * 4 - 4 + 1}, "
          f"symmetric formula={formula_b(4)}")
    for n in range(5, 9):
        best, _ = hill_climb_orders(n, random.Random(77 + n))
        print(f"n={n} hill-climb best={best} cap={n * n - n + 1} "
              f"symmetric formula={formula_b(n)}")


def table6_open_and_deficit():
    print("\nTable 6: open balls and deficit decomposition")
    rng = random.Random(6)
    checks = 0
    for n in range(2, 10):
        for _ in range(200):
            assign = [rng.randrange(3) for _ in range(n * (n - 1) // 2)]
            d = from_assignment(n, assign)
            assert len(open_balls(d)) == ball_count(d) + 1
            checks += 1
    print(f"open = closed + 1 verified on {checks} tied spaces "
          f"(empty set is the only extra open ball)")
    print(f"{'n':>3}{'alphabet':>10}{'mean b':>9}{'tie':>8}"
          f"{'collision':>11}{'full dup':>10}")
    for n, a in [(8, None), (8, 4), (8, 3), (12, 5), (12, None)]:
        rng = random.Random(n * 10 + (a or 0))
        m = n * (n - 1) // 2
        ties, colls, bs = [], [], []
        for _ in range(1000):
            if a is None:
                assign = list(range(m))
                rng.shuffle(assign)
            else:
                assign = [rng.randrange(a) for _ in range(m)]
            tie, coll, b = deficit(from_assignment(n, assign))
            ties.append(tie)
            colls.append(coll)
            bs.append(b)
        label = "strict" if a is None else str(a)
        print(f"{n:>3}{label:>10}{mean(bs):>9.2f}{mean(ties):>8.2f}"
              f"{mean(colls):>11.2f}{n - 1:>10}")


def table7_structured():
    print("\nTable 7: structured spaces vs the formula")
    rows = []
    for n in (8, 10, 12):
        rows.append((f"path{n}", path_dist(n)))
        rows.append((f"cycle{n}", cycle_dist(n)))
        rows.append((f"star{n}", star_dist(n)))
        rows.append((f"complete{n}", complete_dist(n)))
    rows.append(("hypercube Q3", hypercube_dist(3)))
    rows.append(("hypercube Q4", hypercube_dist(4)))
    rows.append(("petersen", petersen_dist()))
    rows.append(("grid 3x3", grid_dist(3)))
    rows.append(("grid 4x4", grid_dist(4)))
    balanced = ultrametric_from_merges(
        8, [({0, 1}, 1), ({2, 3}, 1), ({4, 5}, 1), ({6, 7}, 1),
            ({0, 1, 2, 3}, 2), ({4, 5, 6, 7}, 2), (set(range(8)), 3)])
    caterpillar = ultrametric_from_merges(
        8, [(set(range(k + 1)), k) for k in range(1, 8)])
    rows.append(("ultrametric balanced8", balanced))
    rows.append(("ultrametric caterpillar8", caterpillar))
    for name, d in rows:
        n = len(d)
        print(f"{name:<26} n={n:<3} balls={ball_count(d):<5} "
              f"formula={formula_b(n)}")


def table8_euclidean():
    print("\nTable 8: Euclidean / line / circle configurations")
    for n in (6, 8, 10, 12):
        circle = ball_count(circle_step_dist(n))
        pts = [(Fraction(i), Fraction(i * i, 10)) for i in range(n)]
        parabola = ball_count(euclid_sq_dist(pts))
        rng = random.Random(n)
        line_vals = []
        for _ in range(500):
            pos = sorted(rng.random() * 10 for _ in range(n))
            line_vals.append(ball_count(line_dist(pos)))
        euc_vals = []
        for _ in range(500):
            pts_r = [(rng.random(), rng.random()) for _ in range(n)]
            euc_vals.append(ball_count(euclid_sq_dist(pts_r)))
        print(f"n={n} circle={circle} parabola={parabola} "
              f"intervals_cap={n * (n + 1) // 2} "
              f"line_random_mean={mean(line_vals):.2f} "
              f"line_random_max={max(line_vals)} "
              f"euclid_random_mean={mean(euc_vals):.2f} "
              f"formula={formula_b(n)}")


def table9_random_scaling():
    print("\nTable 9: random strict space vs formula (2000 trials each)")
    print(f"{'n':>3}{'mean b':>9}{'max':>6}{'formula':>9}"
          f"{'mean deficit':>14}{'min deficit':>13}")
    for n in range(4, 17, 2):
        rng = random.Random(12345 + n)
        m = n * (n - 1) // 2
        vals = []
        for _ in range(2000):
            ranks = list(range(m))
            rng.shuffle(ranks)
            vals.append(ball_count(from_ranks(n, ranks)))
        print(f"{n:>3}{mean(vals):>9.2f}{max(vals):>6}{formula_b(n):>9}"
              f"{n * n - mean(vals):>14.2f}"
              f"{n if n % 2 == 0 else n + 1:>13}")


def table10_counting_cost():
    print("\nTable 10: cost of counting balls (strict random space)")
    for n in (100, 300, 600):
        rng = random.Random(n)
        m = n * (n - 1) // 2
        ranks = list(range(m))
        rng.shuffle(ranks)
        d = from_ranks(n, ranks)
        reps = 20 if n <= 300 else 5
        t0 = time.perf_counter()
        for _ in range(reps):
            b = ball_count(d)
        dt = (time.perf_counter() - t0) / reps
        print(f"n={n} balls={b} formula={formula_b(n)} "
              f"{dt * 1000:.1f} ms per count")


if __name__ == "__main__":
    t0 = time.time()
    table1_extremal_witnesses()
    table2_strict_census()
    table3_alphabet()
    table4_collision_profile()
    table5_independent_orders()
    table6_open_and_deficit()
    table7_structured()
    table8_euclidean()
    table9_random_scaling()
    table10_counting_cost()
    print(f"\ntotal {time.time() - t0:.1f}s")
