import random
import unittest
from fractions import Fraction

from metricballs.core import (
    anneal_assignment, ball_count, balls, balls_from_orders, census_alphabet_star_sorted,
    census_orders, census_strict_reps, census_values, chains, circle_step_dist,
    complete_dist, cycle_dist, deficit, euclid_sq_dist, farthest_points,
    formula_b, from_assignment, from_ranks, hill_climb_orders, hill_climb_ranks,
    hypercube_dist, is_metric, line_dist, mutual_nn_pairs, nearest_neighbours,
    open_balls, path_dist, petersen_dist, profile, star_dist,
    ultrametric_from_merges,
)


class TestBasics(unittest.TestCase):
    def test_formula_values(self):
        self.assertEqual([formula_b(n) for n in range(4, 11)],
                         [12, 19, 30, 41, 56, 71, 90])

    def test_n3_exception(self):
        # The formula is stated for n >= 4; at n = 3 the maximum is 6,
        # one more than n^2 - n - 1 = 5.
        cnt, total, witness = census_values(3, (1, 2, 3), metric=True)
        self.assertEqual(max(cnt), 6)
        self.assertEqual(ball_count(witness), 6)
        self.assertTrue(is_metric(witness))

    def test_ties_enter_together(self):
        d = [[0, 1, 1], [1, 0, 2], [1, 2, 0]]
        ch = chains(d)
        self.assertEqual(ch[0], [0b001, 0b111])  # both neighbours tie
        self.assertEqual(ball_count(d), 6)

    def test_singletons_and_full_always_present(self):
        rng = random.Random(5)
        for n in range(2, 9):
            ranks = list(range(n * (n - 1) // 2))
            rng.shuffle(ranks)
            b = balls(from_ranks(n, ranks))
            for x in range(n):
                self.assertIn(1 << x, b)
            self.assertIn((1 << n) - 1, b)

    def test_open_equals_closed_plus_one(self):
        rng = random.Random(6)
        for n in range(2, 9):
            for _ in range(30):
                assign = [rng.randrange(3)
                          for _ in range(n * (n - 1) // 2)]
                d = from_assignment(n, assign)
                self.assertEqual(len(open_balls(d)), ball_count(d) + 1)
                self.assertIn(0, open_balls(d))

    def test_deficit_decomposition_identity(self):
        rng = random.Random(7)
        for n in range(3, 10):
            for a in (2, 3, 5):
                assign = [rng.randrange(a)
                          for _ in range(n * (n - 1) // 2)]
                d = from_assignment(n, assign)
                tie, coll, b = deficit(d)
                self.assertEqual(tie + coll + b, n * n)
                self.assertGreaterEqual(coll, n - 1)  # full set copies

    def test_near_constant_is_metric(self):
        rng = random.Random(8)
        for n in range(4, 10):
            ranks = list(range(n * (n - 1) // 2))
            rng.shuffle(ranks)
            self.assertTrue(is_metric(from_ranks(n, ranks)))


class TestCensus(unittest.TestCase):
    def test_strict_census_n4(self):
        cnt = census_strict_reps(4)
        self.assertEqual(sum(cnt.values()), 120)
        self.assertEqual(max(cnt), formula_b(4))
        self.assertEqual(sorted(cnt.items()),
                         [(9, 8), (10, 64), (11, 32), (12, 16)])

    def test_values_census_n4_metric_vs_semimetric(self):
        cnt_m, total_m, _ = census_values(4, (1, 2, 3), metric=True)
        cnt_s, total_s, _ = census_values(4, (1, 2, 3), metric=False)
        self.assertEqual((total_m, total_s), (482, 729))
        self.assertEqual(max(cnt_m), 11)   # alphabet {1,2,3} cannot reach 12
        self.assertEqual(max(cnt_s), 11)
        self.assertNotEqual(cnt_m, cnt_s)  # but distributions differ

    def test_alphabet_n4_exact(self):
        # Labels at base 100: every assignment is a metric.
        for a, expected_max in [(1, 5), (2, 9), (3, 11), (4, 12)]:
            best, reps, witness = census_alphabet_star_sorted(4, a)
            self.assertEqual(best, expected_max)
            self.assertEqual(ball_count(from_assignment(4, witness)), best)

    def test_alphabet_n5_a4_exact_max_18(self):
        best, reps, witness = census_alphabet_star_sorted(5, 4)
        self.assertEqual(reps, 143360)
        self.assertEqual(best, 18)  # one short of formula_b(5) = 19
        self.assertEqual(ball_count(from_assignment(5, witness)), 18)

    def test_extremal_witnesses_by_search(self):
        for n in range(4, 11):
            best, ranks, _ = hill_climb_ranks(n, random.Random(1234 + n))
            self.assertEqual(best, formula_b(n))
            d = from_ranks(n, ranks)
            self.assertTrue(is_metric(d))
            prof = profile(d)
            # Exactly one size-2 collision (the closest pair), no other
            # collision except the full set (even n) or one extra at
            # size n-1 in the witnesses found here (odd n).
            self.assertEqual(prof[1], n)
            self.assertEqual(prof[2], n - 1)
            self.assertEqual(prof[n], 1)
            for k in range(3, n - 1):
                self.assertEqual(prof[k], n)

    def test_alphabet_search_reaches_formula_n5_a5(self):
        best, assign = anneal_assignment(5, 5, random.Random(42),
                                         iters=8000, restarts=3)
        self.assertEqual(best, formula_b(5))
        self.assertEqual(ball_count(from_assignment(5, assign)), 19)


class TestCollisionAnatomy(unittest.TestCase):
    def test_size2_identity(self):
        rng = random.Random(9)
        for n in range(4, 11):
            for _ in range(50):
                ranks = list(range(n * (n - 1) // 2))
                rng.shuffle(ranks)
                d = from_ranks(n, ranks)
                self.assertEqual(profile(d)[2], n - mutual_nn_pairs(d))
                self.assertGreaterEqual(mutual_nn_pairs(d), 1)

    def test_size_n_minus_1_identity(self):
        rng = random.Random(10)
        for n in range(4, 11):
            for _ in range(50):
                ranks = list(range(n * (n - 1) // 2))
                rng.shuffle(ranks)
                d = from_ranks(n, ranks)
                self.assertEqual(profile(d)[n - 1],
                                 len(set(farthest_points(d))))

    def test_closest_pair_is_mutual(self):
        rng = random.Random(11)
        for n in range(4, 10):
            ranks = list(range(n * (n - 1) // 2))
            rng.shuffle(ranks)
            d = from_ranks(n, ranks)
            nn = nearest_neighbours(d)
            # pair with rank 0 sits at distance 100, the global minimum
            i, j = [(a, b) for a in range(n) for b in range(a + 1, n)
                    if d[a][b] == 100][0]
            self.assertEqual((nn[i], nn[j]), (j, i))


class TestIndependentOrders(unittest.TestCase):
    def test_census_n4_exceeds_symmetric_bound(self):
        cnt = census_orders(4)
        self.assertEqual(sum(cnt.values()), 1296)
        self.assertEqual(max(cnt), 13)  # cap n^2-n+1, above formula 12
        self.assertEqual(cnt[13], 60)

    def test_hill_climb_orders_reaches_cap(self):
        for n in range(5, 9):
            best, orders = hill_climb_orders(n, random.Random(77 + n))
            self.assertEqual(best, n * n - n + 1)
            self.assertEqual(len(balls_from_orders(orders)), best)


class TestStructured(unittest.TestCase):
    def test_cycle_formula(self):
        for n in range(4, 15):
            expected = n * n // 2 + 1 if n % 2 == 0 else n * (n - 1) // 2 + 1
            self.assertEqual(ball_count(cycle_dist(n)), expected)
            self.assertEqual(ball_count(circle_step_dist(n)), expected)

    def test_star_and_complete(self):
        for n in range(3, 13):
            self.assertEqual(ball_count(star_dist(n)), 2 * n)
            self.assertEqual(ball_count(complete_dist(n)), n + 1)

    def test_path_counts(self):
        self.assertEqual([ball_count(path_dist(n)) for n in range(4, 11)],
                         [9, 13, 17, 22, 27, 33, 39])

    def test_hypercube_and_petersen(self):
        self.assertEqual(ball_count(hypercube_dist(3)), 25)
        self.assertEqual(ball_count(hypercube_dist(4)), 65)
        self.assertEqual(ball_count(petersen_dist()), 21)

    def test_ultrametric_at_most_2n_minus_1(self):
        balanced = ultrametric_from_merges(
            8, [({0, 1}, 1), ({2, 3}, 1), ({4, 5}, 1), ({6, 7}, 1),
                ({0, 1, 2, 3}, 2), ({4, 5, 6, 7}, 2), (set(range(8)), 3)])
        caterpillar = ultrametric_from_merges(
            8, [(set(range(k + 1)), k) for k in range(1, 8)])
        self.assertEqual(ball_count(balanced), 15)
        self.assertEqual(ball_count(caterpillar), 15)
        self.assertTrue(is_metric(balanced))

    def test_line_balls_are_intervals_capped(self):
        rng = random.Random(12)
        for n in (6, 8, 10):
            for _ in range(50):
                pos = sorted(Fraction(rng.randrange(1000), 7)
                             for _ in range(n))
                if len(set(pos)) < n:
                    continue
                d = line_dist(pos)
                self.assertLessEqual(ball_count(d), n * (n + 1) // 2)
                for mask in balls(d):
                    idx = [i for i in range(n) if mask >> i & 1]
                    self.assertEqual(idx, list(range(idx[0], idx[-1] + 1)))

    def test_parabola_exact_count(self):
        # Points (i, i^2/10) with exact squared distances.
        for n in range(4, 11):
            pts = [(Fraction(i), Fraction(i * i, 10)) for i in range(n)]
            self.assertEqual(ball_count(euclid_sq_dist(pts)),
                             n * (n + 1) // 2)


if __name__ == "__main__":
    unittest.main()
