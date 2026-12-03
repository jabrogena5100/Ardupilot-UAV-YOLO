"""V2 multi-UAV: OBS shared-map messages, peer-frame fusion, investigation de-duplication, shared detector service, run plan."""
import json
import os
import tempfile
import threading
import unittest

import numpy as np

from comms import schema
from mapping.probability_map import ProbabilityMap
from planning.priority import PriorityPlanner


class TestObsMessage(unittest.TestCase):
    def test_roundtrip_and_validity(self):
        looked = [(0, 0), (3, 7), (9, 9)]
        m = schema.make_obs(sysid=2, n_cells=10, looked=looked, hits=[(3, 7)], t=1.0)
        self.assertTrue(schema.is_valid(m))
        self.assertEqual(sorted(schema.obs_looked(m)), sorted(looked))
        self.assertEqual(m["hits"], [[3, 7]])
        self.assertLess(len(json.dumps(m)), 300)

    def test_unknown_footprint_and_out_of_grid(self):
        m = schema.make_obs(sysid=1, n_cells=10, looked=None, hits=[])
        self.assertIsNone(schema.obs_looked(m))
        m = schema.make_obs(sysid=1, n_cells=10, looked=[(10, 0), (-1, 2), (1, 1)], hits=[])
        self.assertEqual(schema.obs_looked(m), [(1, 1)])

    def test_pose_inv_claim_optional(self):
        self.assertNotIn("inv", schema.make_pose(sysid=1, name="A", lat=0.0, lon=0.0))
        self.assertEqual(schema.make_pose(sysid=1, name="A", lat=0.0, lon=0.0, inv=(2, 3))["inv"], [2, 3])


class TestPeerFusion(unittest.TestCase):
    def mk(self):
        p = PriorityPlanner(conf_threshold=0.3)
        p.enable_map(ProbabilityMap(10, 0.6, 0.05, half_life_s=0), 0.5, 0.25)
        return p

    def test_peer_frame_equals_own_frame(self):
        own, peer = self.mk(), self.mk()
        own.on_frame([(1, 1), (1, 2)], [(1, 1, 0.9)], now=1.0)
        peer.on_peer_frame([(1, 1), (1, 2)], [(1, 1)], now=1.0)
        self.assertEqual(own.map.L, peer.map.L)

    def test_shared_map_reaches_go_faster(self):
        a = self.mk()                                       # two UAVs, one hit each: shared = 2 hits = go
        a.on_frame([(4, 4)], [(4, 4, 0.9)], now=1.0)
        self.assertIsNone(a.choose((0, 0)))
        a.on_peer_frame([(4, 4)], [(4, 4)], now=1.5)
        self.assertEqual(a.choose((0, 0)), (4, 4))

    def test_peer_frame_ignored_in_reactive_mode(self):
        p = PriorityPlanner(conf_threshold=0.3)
        p.on_peer_frame([(1, 1)], [(1, 1)], now=1.0)
        self.assertFalse(p.has_belief())


class TestDedup(unittest.TestCase):
    def test_closer_peer_keeps_the_cell(self):
        import swarm_agent as SA
        from mission.grid_mission import GridCfg, GridMission
        g = GridMission(GridCfg(lat0=21.297, lon0=-157.817))

        class Stub:
            pass
        me = Stub()
        me.sysid, me.grid, me.peer_inv = 2, g, {}
        from mission.geo import ne_to_latlon
        lat_c, lon_c = ne_to_latlon(*g.cell_center_ne(5, 5), 21.297, -157.817)
        far = ne_to_latlon(*g.cell_center_ne(0, 0), 21.297, -157.817)
        me.peer_inv = {1: ((5, 5), lat_c, lon_c, 10.0)}           # peer sits on the cell
        self.assertEqual(SA.Agent._peer_investigating(me, far[0], far[1], 10.5), {(5, 5)})
        me.peer_inv = {1: ((5, 5), far[0], far[1], 10.0)}         # peer far away, I am on the cell
        self.assertEqual(SA.Agent._peer_investigating(me, lat_c, lon_c, 10.5), set())
        me.peer_inv = {1: ((5, 5), far[0], far[1], 1.0)}          # stale claim is dropped
        self.assertEqual(SA.Agent._peer_investigating(me, far[0], far[1], 10.5), set())
        self.assertEqual(me.peer_inv, {})


class TestDedupFire(unittest.TestCase):
    """Per-fire de-duplication (dedup_scope: fire): a closer peer owns the whole 8-connected hot group, not just one cell."""

    def make(self, sysid=2):
        import swarm_agent as SA
        from mission.grid_mission import GridCfg, GridMission
        pm = ProbabilityMap(10, sensitivity=0.99, false_rate=0.001)
        pl = PriorityPlanner(conf_threshold=0.5, investigate_cooldown_s=60.0)
        pl.enable_map(pm, p_go=0.5, p_keep=0.25)

        class Stub:
            pass
        me = Stub()
        me.sysid, me.grid, me.planner = sysid, GridMission(GridCfg(lat0=21.297, lon0=-157.817)), pl
        me.peer_inv, me.peer_fire, me.dedup_hold_s, me.dedup_link_cells = {}, {}, 60.0, 2
        me._fire_group = SA.Agent._fire_group.__get__(me)
        for c in [(5, 5), (5, 6), (6, 6)]:          # one fire: three touching cells
            pm.update_frame([c], [c], now=0.0)
        pm.update_frame([(1, 1)], [(1, 1)], now=0.0)  # a separate hot cell
        return SA.Agent._peer_fires.__get__(me), me

    def ll(self, me, c):
        from mission.geo import ne_to_latlon
        return ne_to_latlon(*me.grid.cell_center_ne(*c), 21.297, -157.817)

    def test_closer_peer_owns_the_whole_fire_only(self):
        fires, me = self.make()
        peer = self.ll(me, (5, 5))
        me.peer_inv = {1: ((5, 5), peer[0], peer[1], 10.0)}
        mine = self.ll(me, (9, 9))
        self.assertEqual(fires(mine[0], mine[1], 10.5), {(5, 5), (5, 6), (6, 6)})   # not (1, 1): a different fire

    def test_farther_peer_does_not_own_it(self):
        fires, me = self.make()
        far = self.ll(me, (0, 9))
        me.peer_inv = {1: ((5, 5), far[0], far[1], 10.0)}
        mine = self.ll(me, (6, 6))
        self.assertEqual(fires(mine[0], mine[1], 10.5), set())

    def test_hold_after_last_announcement(self):
        fires, me = self.make()
        peer = self.ll(me, (5, 5))
        me.peer_inv = {1: ((5, 5), peer[0], peer[1], 10.0)}
        mine = self.ll(me, (9, 9))
        fires(mine[0], mine[1], 10.5)
        me.peer_inv = {}                                                      # peer went back to coverage
        self.assertEqual(fires(mine[0], mine[1], 60.0), {(5, 5), (5, 6), (6, 6)})  # still held (49.5 s < 60 s)
        self.assertEqual(fires(mine[0], mine[1], 71.0), set())                # released after the hold

    def test_one_cell_gap_is_one_fire(self):
        fires, me = self.make()
        me.planner.map.update_frame([(5, 8)], [(5, 8)], now=0.0)              # (5, 6) .. gap (5, 7) .. (5, 8): same fire
        peer = self.ll(me, (5, 5))
        me.peer_inv = {1: ((5, 5), peer[0], peer[1], 10.0)}
        mine = self.ll(me, (9, 9))
        self.assertEqual(fires(mine[0], mine[1], 10.5), {(5, 5), (5, 6), (6, 6), (5, 8)})


class TestDetectorService(unittest.TestCase):
    def test_remote_predictor_roundtrip(self):
        from perception.detector_service import RemotePredictor, make_server
        seen = {}

        def predict(frame):
            seen["shape"], seen["sum"] = frame.shape, int(frame.sum())
            return [([1.0, 2.0, 3.0, 4.0], 0.5)]
        srv, stats = make_server(predict, {"sha256": "x", "conf": 0.01, "imgsz": 640}, port=0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            rp = RemotePredictor(f"http://127.0.0.1:{srv.server_address[1]}")
            f = (np.arange(720 * 1280 * 3) % 251).astype(np.uint8).reshape(720, 1280, 3)
            self.assertEqual(rp(f), [([1.0, 2.0, 3.0, 4.0], 0.5)])
            self.assertEqual(seen["shape"], (720, 1280, 3))
            self.assertEqual(seen["sum"], int(f.sum()))          # raw bytes: the frame arrives unchanged
            self.assertEqual(rp.info()["served"], 1)
        finally:
            srv.shutdown()
            srv.server_close()


class TestReplayAlignment(unittest.TestCase):
    def test_dataflash_clock_fit_recovers_drift(self):
        from dashboard import replay_v2_build as RB
        N, cell, half = 10, 160.9344, 804.672
        seq, fog = [], {}
        for k in range(6000):                              # 10 Hz; a UAV sweeping east along row j=0, log clock = (fog t - 7) / 1.05
            t_fog = k / 10.0
            e = -half + 0.2 * k
            seq.append(((t_fog - 7.0) / 1.05 + 1e9, -half + 80.0, e, 120.0, 90.0))
            i = int((e + half) // cell)
            if 0 <= i < N and (i, 0) not in fog:
                fog[(i, 0)] = (t_fog, 1)
        traj, qc = RB.fitted_dataflash({1: seq}, fog, N, cell, half)
        self.assertAlmostEqual(qc["1"]["rate"], 1.05, places=3)
        self.assertLess(qc["1"]["max_abs_s"], 0.6)
        t100 = min(traj["1"], key=lambda r: abs(r[0] - 100.0))
        self.assertAlmostEqual(t100[0], 100.0, delta=0.15)
        self.assertAlmostEqual(t100[2], -half + 200.0, delta=1.0)     # position at fog t=100 s is where the UAV was then


class TestPlan(unittest.TestCase):
    def test_arms_differ_only_in_planner_and_model(self):
        from eval import level3_multi as M
        import yaml
        with tempfile.TemporaryDirectory() as d:
            rows = M.plan(d, seeds=[2001])
            self.assertEqual(len(rows), len(M.ALL_ARMS))
            cfg = {r["arm"]: yaml.safe_load(open(r["config"])) for r in rows}
            self.assertEqual(len(cfg["patrol2"]["agents"]), 2)
            self.assertFalse(cfg["patrol2"]["perception"]["enabled"])
            self.assertEqual(cfg["B2s0S"]["perception"]["planner"]["share"], "obs")
            self.assertEqual(cfg["B2s0I"]["perception"]["planner"]["share"], "none")
            self.assertTrue(all(c["perception"]["planner"].get("dedup_investigate") for a, c in cfg.items() if a != "patrol2"))
            self.assertEqual({a["partition"]["scheme"] for a in cfg["A0S"]["agents"]}, {"halves"})
            self.assertEqual(cfg["A0S"]["fire_model"]["clock"], "run")


if __name__ == "__main__":
    unittest.main()
