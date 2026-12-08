"""Level 3 v3: fire options, map decay modes, TRACK, harness pairing, metrics (docs/experiments/level3_v3.md)."""
import csv
import json
import os
import random
import tempfile
import unittest

from comms import schema
from mapping.probability_map import ProbabilityMap
from planning.priority import PriorityPlanner
from wildfire_sim import BURNING, BURNT, FUEL_FOREST, FUEL_GRASS, FUEL_NONE, FireSim, decode_fuel, encode_fuel


def burned(sim):
    return sum(v in (BURNING, BURNT) for r in sim.snapshot() for v in r)


class TestFireSimV3(unittest.TestCase):
    def test_defaults_unchanged(self):
        """A legacy config gives the same fire whether or not the v3 keys are present at their defaults."""
        a = FireSim(10, p_ignite=0.01, burn_steps=50, random_seed=7)
        b = FireSim(10, p_ignite=0.01, burn_steps=50, random_seed=7, wind_model="boost", diag_factor=1.0, fuel=None, ember_p=0.0)
        for s in (a, b):
            s.ignite(5, 5)
            for _ in range(300):
                s.step()
        self.assertEqual(a.snapshot(), b.snapshot())

    def test_fuel_none_never_burns(self):
        fuel = [[FUEL_FOREST] * 10 for _ in range(10)]
        for j in range(10):
            fuel[4][j] = FUEL_NONE
        s = FireSim(10, p_ignite=0.5, neighborhood="moore", burn_steps=200, fuel=fuel, random_seed=1)
        s.ignite(2, 2)
        s.ignite(4, 4)                      # refused: cannot burn
        for _ in range(200):
            s.step()
        snap = s.snapshot()
        self.assertTrue(all(snap[4][j] == 0 for j in range(10)))
        self.assertTrue(all(snap[i][j] == 0 for i in range(5, 10) for j in range(10)), "fire jumped the road without embers")

    def test_directional_wind_runs_downwind(self):
        east = west = 0
        for seed in range(20):
            s = FireSim(21, p_ignite=0.01, neighborhood="moore", diag_factor=0.7071, burn_steps=400, wind_model="directional",
                        wind_strength=0.6, wind_direction_deg=90.0, random_seed=seed)
            s.ignite(10, 10)
            for _ in range(250):
                s.step()
            snap = s.snapshot()
            east += sum(snap[i][j] != 0 for i in range(11, 21) for j in range(21))
            west += sum(snap[i][j] != 0 for i in range(0, 10) for j in range(21))
        self.assertGreater(east, 2 * west)

    def test_fuel_burn_times(self):
        fuel = [[FUEL_GRASS] * 3 + [FUEL_FOREST] * 7 for _ in range(10)]
        s = FireSim(10, burn_steps=100, burn_time_dist="fuel", fuel=fuel, random_seed=3)
        for j in range(10):
            s.ignite(j, 0)                  # grass column 0
            s.ignite(j, 5)                  # forest
        g = [s.cells[i][0].burn_time_left for i in range(10)]
        f = [s.cells[i][5].burn_time_left for i in range(10)]
        self.assertTrue(all(25 <= x <= 75 for x in g) and all(50 <= x <= 150 for x in f))

    def test_embers_own_stream_and_downwind(self):
        s = FireSim(15, p_ignite=0.0, burn_steps=1000, wind_model="directional", wind_strength=0.6, wind_direction_deg=0.0,
                    ember_p=0.05, random_seed=11)
        s.ignite(7, 3)
        for _ in range(200):
            s.step()
        self.assertTrue(s.embers)
        for _t, fi, fj, ti, tj in s.embers:
            self.assertGreater(tj, fj)          # north = +j
        a = FireSim(10, p_ignite=0.02, burn_steps=100, random_seed=5)
        b = FireSim(10, p_ignite=0.02, burn_steps=100, random_seed=5, wind_model="directional", ember_p=0.0)
        for x in (a, b):
            x.ignite(5, 5)
            for _ in range(100):
                x.step()
        self.assertEqual(a.snapshot(), b.snapshot())  # wind 0: directional == boost, no ember draws

    def test_fuel_codec_and_burnt_time(self):
        f = [[random.Random(i * 10 + j).choice([0, 1, 2]) for j in range(10)] for i in range(10)]
        self.assertEqual(decode_fuel(encode_fuel(f), 10), f)
        s = FireSim(10, p_ignite=0.0, burn_steps=5, random_seed=0)
        s.ignite(1, 1)
        for _ in range(6):
            s.step()
        self.assertEqual(s.cells[1][1].state, BURNT)
        self.assertEqual(s.cells[1][1].burnt_at, 5.0)

    def test_v3_offline_matches_frozen_settings(self):
        from eval import level3_v3_fire_calibration as FC
        from eval import level3_v3_scenarios as SC3
        fire = json.load(open(FC.OUT))
        sc = SC3.load()["calibration"][0]
        a, _ = FC.simulate(fire, sc, 300)
        b, _ = FC.simulate(fire, sc, 300)
        self.assertEqual(a.snapshot(), b.snapshot())


class TestScenariosV3(unittest.TestCase):
    def test_pinned_and_rules(self):
        from eval import level3_v3_scenarios as SC3
        sc = SC3.load()
        self.assertEqual(SC3.digest(sc), sc["heldout_sha256"])
        self.assertEqual(len(sc["heldout"]), 8)
        SC3.verify(sc)
        with self.assertRaises(PermissionError):
            SC3.require_calibration([sc["heldout"][0]["seed"]])

    def test_multi_ignition_option(self):
        from eval.level3_v3_scenarios import scenario_world
        w = scenario_world(4001, n_ignitions=3)
        self.assertEqual(len({tuple(c) for c in w["ignitions"]}), 3)


class TestMapDecayModes(unittest.TestCase):
    def mk(self, mode):
        return ProbabilityMap(10, 0.9, 0.05, prior=0.01, half_life_s=120.0, decay_mode=mode)

    def test_none_keeps_belief_without_looks(self):
        m = self.mk("none")
        m.update_frame([(1, 1)], [(1, 1)], 0.0)
        p0 = m.prob((1, 1), 0.0)
        self.assertAlmostEqual(m.prob((1, 1), 5000.0), p0)
        m.update_frame([(1, 1)], [], 5000.0)              # a look without smoke lowers it
        self.assertLess(m.prob((1, 1), 5000.0), p0)

    def test_all_is_v2(self):
        m, v2 = self.mk("all"), ProbabilityMap(10, 0.9, 0.05, prior=0.01, half_life_s=120.0)
        for x in (m, v2):
            x.update_frame([(1, 1)], [(1, 1)], 0.0)
        self.assertAlmostEqual(m.prob((1, 1), 240.0), v2.prob((1, 1), 240.0))
        self.assertLess(m.prob((1, 1), 240.0), m.prob((1, 1), 0.0))

    def test_unconfirmed(self):
        m = self.mk("unconfirmed")
        m.update_frame(None, [(1, 1)], 0.0)
        for t in (0.0, 1.0, 2.0):
            m.update_frame(None, [(2, 2)], t)
        self.assertLess(m.prob((1, 1), 600.0), m.prob((1, 1), 0.0))              # 1 hit: decays
        self.assertAlmostEqual(m.prob((2, 2), 600.0), m.prob((2, 2), 2.0))       # 3 hits: confirmed

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            self.mk("sometimes")


class TestTrack(unittest.TestCase):
    def planner(self):
        p = PriorityPlanner(conf_threshold=0.2)
        p.enable_map(ProbabilityMap(10, 0.9, 0.05, prior=0.01, decay_mode="none"), p_go=0.5, p_keep=0.25)
        p.enable_track(link=2, dwell_s=16.0)
        return p

    def test_track_needs_map(self):
        with self.assertRaises(ValueError):
            PriorityPlanner().enable_track()

    def test_front_rotation_and_exit(self):
        p = self.planner()
        fire = [(3, 3), (3, 4), (4, 3), (4, 4), (5, 5)]
        p.map.update_frame(None, fire, 0.0)
        p.map.update_frame(None, fire, 0.0)                 # two hits: p = 0.76 (one hit with these rates is only 0.15)
        p.start_track((3, 3), 0.0)
        self.assertTrue(p.tracking)
        self.assertEqual(p.track_fire, set(fire))
        wp = p.track_update((3, 3), 1.0, at_waypoint=False)
        self.assertEqual(wp, (3, 3))
        p.track_update((3, 3), 2.0, at_waypoint=True)     # arrival starts the dwell
        self.assertEqual(p.track_update((3, 3), 10.0, at_waypoint=True), (3, 3))
        nxt = p.track_update((3, 3), 19.0, at_waypoint=True)
        self.assertNotEqual(nxt, (3, 3))                   # dwell over: least recently looked (never) front cell
        self.assertIn(nxt, set(fire))
        visited = {(3, 3), nxt}
        t = 20.0
        for _ in range(10):                                 # every front cell gets a turn before any repeats
            p.track_update(None, t, True)
            t += 17.0
            visited.add(p.track_update(None, t, True))
        self.assertEqual(visited, set(fire))
        for _ in range(3):                                  # looks without smoke at every cell -> fire gone -> TRACK ends
            p.map.update_frame(fire, [], t)
        self.assertIsNone(p.track_update(None, t + 1, True))
        self.assertFalse(p.tracking)

    def test_follows_spread(self):
        p = self.planner()
        for _ in range(2):
            p.map.update_frame(None, [(2, 2)], 0.0)
        p.start_track((2, 2), 0.0)
        for _ in range(2):
            p.map.update_frame(None, [(3, 3)], 5.0)            # new hot cell next to the fire joins the group
        p.track_update(None, 6.0, False)
        self.assertIn((3, 3), p.track_fire)
        p.map.update_frame([(2, 2)], [], 7.0)
        p.map.update_frame([(2, 2)], [], 7.5)              # the start cell burns out
        self.assertEqual(p.track_update(None, 8.0, False), (3, 3))

    def test_interior_not_front(self):
        p = self.planner()
        block = [(i, j) for i in range(3, 6) for j in range(3, 6)]
        p.map.update_frame(None, block, 0.0)
        p.map.update_frame(None, block, 0.0)
        p.start_track((4, 4), 0.0)
        self.assertNotIn((4, 4), p.track_front(1.0))


class TestHarnessV3(unittest.TestCase):
    def test_plan_pairs_and_order(self):
        from eval import level3_v3 as V3
        with tempfile.TemporaryDirectory() as d:
            rows = V3.plan(d)
            self.assertEqual(len(rows), 120)
            self.assertTrue(all(r["batch"] == 1 for r in rows[:80]) and all(r["batch"] == 2 for r in rows[80:]))
            import yaml
            c = yaml.safe_load(open(rows[0]["config"]))
            self.assertEqual(c["fog_tracker"]["max_seconds"], 900)
            self.assertTrue(c["fog_tracker"]["log_pose"])
            b = yaml.safe_load(open(os.path.join(d, "v3-B2s1-4001.yaml")))
            pl = b["perception"]["planner"]
            self.assertEqual((pl["decay_mode"], pl["track"], pl["dedup_scope"], pl["share"]), ("unconfirmed", True, "fire", "obs"))  # pilot trigger fired (level3_v3.md section 10)
            self.assertEqual(b["fire_model"]["initial_ignitions"], [[1, 2]])
            self.assertEqual(b["perception"]["conf_threshold"], 0.01)
            r = yaml.safe_load(open(os.path.join(d, "v3-R10s1-4001.yaml")))
            self.assertEqual(r["perception"]["model_tag"], "real_r10_seed1")

    def test_pose_pm(self):
        m = schema.make_pose(sysid=1, name="A", lat=1.0, lon=2.0, inv=[3, 4], pm="T")
        self.assertEqual((m["pm"], m["inv"]), ("T", [3, 4]))
        self.assertNotIn("pm", schema.make_pose(sysid=1, name="A", lat=1.0, lon=2.0))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


class TestAnalyzeV3(unittest.TestCase):
    def test_metrics_on_synthetic_run(self):
        from eval import level3_v3_analyze as AN
        from mission.geo import ne_to_latlon
        from sim.camera import GridSpec
        g = GridSpec.from_miles(1.0, 10)
        with tempfile.TemporaryDirectory() as d:
            tag = "v3-A0-4001"
            with open(os.path.join(d, f"experiment_end_{tag}.txt"), "w") as f:
                f.write(f"tag={tag}\nvisited_frac=0.5\n")
            write_csv(os.path.join(d, f"fire_burn_{tag}.csv"), [("i", "j", "ignite_t", "burnt_t", "fire_state_end", "fuel"), (2, 2, 0.0, "", 1, 2), (2, 3, 100.0, "", 1, 2),
                         (8, 8, 500.0, "", 1, 2)])
            write_csv(os.path.join(d, f"fire_cells_{tag}.csv"), [("i", "j", "fire_state_end", "ignite_t", "first_visit_t", "visited"), (2, 2, 1, 0.0, 50.0, 1)])
            write_csv(os.path.join(d, f"detections_{tag}.csv"), [("t", "sys", "i", "j", "cls", "conf", "model", "truth_state", "correct", "tag", "strategy"),
                         (40.0, 1, 2, 2, "smoke", 0.9, "m", 1, 1, tag, "l3"), (60.0, 1, 7, 0, "smoke", 0.9, "m", 0, 0, tag, "l3")])
            # UAV 1 sits 70 m south of (2,2)'s centre looking north the whole flight (sees (2,2) and, from t=100, (2,3)?);
            # UAV 2 "tracks" a false target (7,0) for 10 s at the start
            cn, ce = g.center_ne(2, 2)
            lat1, lon1 = ne_to_latlon(cn - 70.0, ce, AN.LAT0, AN.LON0)
            lat2, lon2 = ne_to_latlon(-700.0, 400.0, AN.LAT0, AN.LON0)
            rows = [("t", "sys", "lat", "lon", "alt", "hdg", "pm", "inv_i", "inv_j", "age_s")]
            t = 0.0
            while t <= 900.0:
                rows.append((f"{t:.2f}", 1, lat1, lon1, 120.0, 0.0, "T", 2, 2, 0.1))
                rows.append((f"{t:.2f}", 2, lat2, lon2, 120.0, 0.0, "T" if t < 10 else "P", 7 if t < 10 else "", 0 if t < 10 else "", 0.1))
                t += 0.5
            write_csv(os.path.join(d, f"pose_{tag}.csv"), rows)
            r = AN.run_row(d)
        self.assertEqual(r["first_true_det_s"], 40.0)
        self.assertEqual(r["det_false"], 1)
        self.assertAlmostEqual(r["fire_in_view_after_det"], 1.0)
        self.assertAlmostEqual(r["false_alarm_s"], 10.0)
        self.assertEqual(r["new_cells"], 2)                 # (2,3) at 100 s and (8,8) at 500 s; start square excluded
        self.assertAlmostEqual(r["new_seen_120"], 0.0)      # (2,3) centre is 231 m ahead (far edge ~168 m); (8,8) never seen
        self.assertEqual(r["ign_first_visit_s"], 50.0)
        c = AN.contrast([dict(r, family="A", scenario=s, false_alarm_s=10.0) for s in range(8)]
                        + [dict(r, family="B", scenario=s, false_alarm_s=30.0 if s < 6 else 5.0) for s in range(8)],
                        "A", "B", "false_alarm_s", False)
        self.assertEqual((c["neg"], c["pos"]), (6, 2))
        self.assertIn("consistent", c["reading"])


if __name__ == "__main__":
    unittest.main()
