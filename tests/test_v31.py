"""Level 3 v3.1: TRACK probes the fire's neighbours and keeps to its own half; centre start; T = 600 s."""
import os
import tempfile
import unittest

import yaml

from mapping.probability_map import ProbabilityMap
from planning.priority import PriorityPlanner


def planner(**kw):
    p = PriorityPlanner(conf_threshold=0.2)
    p.enable_map(ProbabilityMap(10, 0.9, 0.05, prior=0.01, decay_mode="none"), p_go=0.5, p_keep=0.25)
    p.enable_track(link=2, dwell_s=16.0, **kw)
    return p


def heat(p, cells, t):
    p.map.update_frame(None, cells, t)
    p.map.update_frame(None, cells, t)          # two hits -> p = 0.76


class TestTrackProbe(unittest.TestCase):
    def test_v3_single_square_never_moves(self):
        p = planner()                           # v3 rule: one known square, watched forever
        heat(p, [(2, 2)], 0.0)
        p.start_track((2, 2), 0.0)
        t = 1.0
        for _ in range(10):
            self.assertEqual(p.track_update((2, 2), t, True), (2, 2))
            t += 20.0

    def test_probe_visits_neighbours_and_follows_spread(self):
        p = planner(probe=True, probe_dwell_s=8.0)
        heat(p, [(2, 2)], 0.0)
        p.start_track((2, 2), 0.0)
        p.track_update((2, 2), 1.0, True)
        nxt = p.track_update((2, 2), 18.0, True)    # dwell over at the fire square -> a neighbour (probe)
        self.assertNotEqual(nxt, (2, 2))
        self.assertEqual(max(abs(nxt[0] - 2), abs(nxt[1] - 2)), 1)
        p.track_update(nxt, 19.0, True)
        self.assertNotEqual(p.track_update(nxt, 28.0, True), nxt)   # probes dwell 8 s
        heat(p, [(3, 3)], 30.0)                     # the fire spreads to (3,3): it joins the fire, and its neighbours become probes
        p.track_update(None, 31.0, False)
        self.assertIn((3, 3), p.track_fire)
        self.assertIn((4, 4), p.track_cands)

    def test_waypoint_done_after_two_looks(self):
        p = planner(probe=True)
        heat(p, [(2, 2)], 0.0)
        p.start_track((2, 2), 0.0)
        p.track_update((2, 2), 1.0, False)
        p.on_frame([(2, 2), (3, 3)], [(2, 2, 0.9)], 2.0)
        self.assertEqual(p.track_update((2, 2), 3.0, False), (2, 2))     # one look: stay
        p.on_frame([(2, 2)], [(2, 2, 0.9)], 4.0)
        nxt = p.track_update((2, 2), 5.0, False)                          # two looks: move on, not yet arrived
        self.assertNotEqual(nxt, (2, 2))
        self.assertNotEqual(nxt, (3, 3))                                  # (3,3) was just in view: older squares first

    def test_split_equal(self):
        fire = [(6, 2), (6, 3), (6, 4), (6, 5), (6, 6), (6, 7)]          # a fire long in j, entirely in the east half
        got = []
        for k in (0, 1):
            p = planner(probe=True, split=(k, 2))
            heat(p, fire, 0.0)
            p.start_track((6, 4), 0.0)
            p.track_update(None, 1.0, False)
            got.append(p.track_cands)
        self.assertTrue(got[0] and got[1])
        self.assertFalse(got[0] & got[1])                                  # disjoint
        self.assertLessEqual(abs(len(got[0]) - len(got[1])), 1)          # equal
        self.assertLess(max(c[1] for c in got[0]), min(c[1] for c in got[1]) + 1)   # split along the long (j) axis
        p = planner(probe=True, split=(1, 2))                            # one candidate: the second UAV takes it too
        heat(p, [(2, 2)], 0.0)
        p.start_track((2, 2), 0.0)
        p.track_update(None, 1.0, False)
        self.assertTrue(p.track_cands)

    def test_own_area(self):
        west = {(i, j) for i in range(5) for j in range(10)}
        p = planner(probe=True, area=west)
        heat(p, [(4, 4), (5, 4)], 0.0)
        p.start_track((4, 4), 0.0)
        p.track_update((4, 4), 1.0, False)
        self.assertTrue(p.track_cands and p.track_cands <= west)
        q = planner(probe=True, area=west)
        heat(q, [(7, 7)], 0.0)
        q.start_track((7, 7), 0.0)                 # a fire entirely in the other half: tracking ends at once
        self.assertIsNone(q.track_update((7, 7), 1.0, False))
        self.assertFalse(q.tracking)


class TestHarnessV31(unittest.TestCase):
    def test_plan(self):
        from eval import level3_v31 as V
        with tempfile.TemporaryDirectory() as d:
            rows = V.plan(d)
            self.assertEqual(len(rows), 120)
            c = yaml.safe_load(open(os.path.join(d, "v31-A0-4001.yaml")))
            self.assertEqual(c["fog_tracker"]["max_seconds"], 600)
            pl = c["perception"]["planner"]
            self.assertEqual((pl["track_probe"], pl["track_split"], pl["track_own_half"], pl["dedup_investigate"], pl["decay_mode"]),
                             (True, True, False, False, "unconfirmed"))
            self.assertEqual(c["perception"]["start_look_m"], 140.0)
            for s in V.load_scenarios()["heldout"]:
                i, j = s["ignitions"][0]
                self.assertTrue(3 <= i <= 6 and 3 <= j <= 6)
            p = yaml.safe_load(open(os.path.join(d, "v31-patrol2-4001.yaml")))
            self.assertEqual(p["perception"]["start_look_m"], 140.0)
            self.assertEqual(p["fire_model"]["initial_ignitions"], c["fire_model"]["initial_ignitions"])


if __name__ == "__main__":
    unittest.main()
