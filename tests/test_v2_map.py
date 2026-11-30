"""V2: log-odds probability map, map-mode planner, run-clock fire stepping, map parameters."""
import json
import math
import os
import unittest

from mapping.probability_map import ProbabilityMap, logit, sigmoid, from_params
from planning.priority import PriorityPlanner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestProbabilityMap(unittest.TestCase):
    def test_bayes_update_matches_hand_computation(self):
        m = ProbabilityMap(10, 0.6, 0.05, prior=0.01, half_life_s=0)
        m.update_frame([(1, 1), (1, 2)], [(1, 1)], now=0.0)
        self.assertAlmostEqual(m.prob((1, 1), 0.0), sigmoid(logit(0.01) + math.log(0.6 / 0.05)), places=12)
        self.assertAlmostEqual(m.prob((1, 2), 0.0), sigmoid(logit(0.01) + math.log(0.4 / 0.95)), places=12)
        self.assertAlmostEqual(m.prob((5, 5), 0.0), 0.01, places=12)      # never looked at = prior

    def test_hit_outside_footprint_still_counts(self):
        m = ProbabilityMap(10, 0.6, 0.05, half_life_s=0)
        m.update_frame([(0, 0)], [(3, 3)], now=0.0)
        self.assertGreater(m.prob((3, 3), 0.0), 0.01)
        self.assertLess(m.prob((0, 0), 0.0), 0.01)

    def test_one_update_per_cell_per_frame_and_clamp(self):
        m = ProbabilityMap(10, 0.99, 0.001, half_life_s=0, l_max=6.0)
        m.update_frame(None, [(2, 2), (2, 2), (2, 2)], now=0.0)
        self.assertAlmostEqual(m.L[(2, 2)], min(6.0, logit(0.01) + math.log(0.99 / 0.001)))
        for _ in range(20):
            m.update_frame(None, [(2, 2)], now=0.0)
        self.assertEqual(m.L[(2, 2)], 6.0)

    def test_forgetting_halves_toward_prior(self):
        m = ProbabilityMap(10, 0.6, 0.05, prior=0.01, half_life_s=100.0)
        m.update_frame(None, [(4, 4)], now=0.0)
        l1 = m.L[(4, 4)]
        self.assertAlmostEqual(logit(m.prob((4, 4), 100.0)), logit(0.01) + 0.5 * (l1 - logit(0.01)), places=9)

    def test_out_of_grid_ignored_and_validation(self):
        m = ProbabilityMap(10, 0.6, 0.05)
        m.update_frame([(-1, 0), (10, 3)], [(11, 11)], now=0.0)
        self.assertEqual(m.L, {})
        with self.assertRaises(ValueError):
            ProbabilityMap(10, 0.05, 0.6)

    def test_hits_to_go(self):
        m = ProbabilityMap(10, 0.6, 0.05, prior=0.01)      # +2.48 per hit, need +4.6
        self.assertEqual(m.hits_to_go(0.5), 2)


class TestPlannerMapMode(unittest.TestCase):
    def mk(self, s=0.6, f=0.05, thr=0.3):
        p = PriorityPlanner(conf_threshold=thr, investigate_cooldown_s=60.0)
        p.enable_map(ProbabilityMap(10, s, f, prior=0.01, half_life_s=0), p_go=0.5, p_keep=0.25)
        return p

    def test_needs_repeated_hits_for_noisy_model(self):
        p = self.mk()
        p.on_frame([(3, 3)], [(3, 3, 0.9)], now=1.0)
        self.assertIsNone(p.choose((0, 0)))                 # one hit of a noisy model is not enough
        p.on_frame([(3, 3)], [(3, 3, 0.9)], now=2.0)
        self.assertEqual(p.choose((0, 0)), (3, 3))

    def test_sub_threshold_is_a_miss_and_lowers_belief(self):
        p = self.mk()
        p.on_frame([(3, 3)], [(3, 3, 0.9)], now=1.0)
        before = p.map.prob((3, 3), 1.0)
        p.on_frame([(3, 3)], [(3, 3, 0.1)], now=2.0)        # below conf_threshold: the look found nothing
        self.assertLess(p.map.prob((3, 3), 2.0), before)

    def test_target_dropped_when_belief_falls_and_cooldown_on_arrival(self):
        p = self.mk()
        for t in (1.0, 2.0, 3.0):
            p.on_frame([(3, 3)], [(3, 3, 0.9)], now=t)
        self.assertEqual(p.choose((0, 0)), (3, 3))
        p.clear((3, 3), now=4.0)
        self.assertIsNone(p.choose((3, 3)))                 # cooling down
        for t in range(5, 30):
            p.on_frame([(3, 3)], [], now=float(t))          # repeated empty looks
            p.prune(float(t))
        p._now = 100.0
        self.assertIsNone(p.choose((3, 3)))                 # cooldown over, but belief is low now

    def test_ranks_by_probability_then_distance(self):
        p = self.mk(s=0.99, f=0.001)
        p.on_frame(None, [(8, 8, 0.9)], now=1.0)
        p.on_frame(None, [(8, 8, 0.9), (1, 1, 0.9)], now=2.0)
        self.assertEqual(p.choose((1, 0)), (8, 8))           # (8,8) has two hits (clamped higher), despite being far

    def test_peer_detection_is_hit_without_footprint(self):
        p = self.mk(s=0.99, f=0.001)
        self.assertTrue(p.on_detection(2, 2, "smoke", 0.9, 1.0, source="peer"))
        self.assertEqual(p.choose((0, 0)), (2, 2))
        self.assertTrue(p.has_belief())

    def test_reactive_mode_unchanged(self):
        p = PriorityPlanner(conf_threshold=0.3)
        self.assertEqual(p.mode, "reactive")
        p.on_frame([(3, 3)], [(3, 3, 0.31)], now=1.0)        # forwards to on_detection
        self.assertEqual(p.choose((0, 0)), (3, 3))
        self.assertAlmostEqual(p.score((3, 3)), 0.31)


class TestRunClock(unittest.TestCase):
    def test_fire_steps_due(self):
        import fog_tracker
        self.assertEqual(fog_tracker.fire_steps_due(0.0, 1.0), 0)
        self.assertEqual(fog_tracker.fire_steps_due(0.999, 1.0), 0)
        self.assertEqual(fog_tracker.fire_steps_due(1.0, 1.0), 1)
        self.assertEqual(fog_tracker.fire_steps_due(600.4, 1.0), 600)
        self.assertEqual(fog_tracker.fire_steps_due(10.0, 0.5), 20)


class TestMapParams(unittest.TestCase):
    def test_committed_params_shape_and_ordering(self):
        d = json.load(open(os.path.join(ROOT, "eval", "v2_map_params.json")))
        self.assertEqual(set(d["arms"]), {"A0", "A1", "A2", "B2s0", "B2s1", "B2s2"})
        for a in d["arms"].values():
            self.assertLess(a["false_rate"], a["sensitivity"])
            from_params(10, a)                               # constructs
        self.assertLess(d["arms"]["B2s0"]["logodds_hit"], d["arms"]["A0"]["logodds_hit"])


if __name__ == "__main__":
    unittest.main()
