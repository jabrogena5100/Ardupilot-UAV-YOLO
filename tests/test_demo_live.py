"""demo_live.py + dashboard live.html: the live flight is the experiment's own config (same arm builder), the page's metadata and recorded
comparison come from committed files, and the dashboard server's 'first drone over fire' follows the FOG_STATE stream. No SITL here."""
import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

import demo_live as DL
from dashboard import server as srv
from eval import level3_multi as M
from eval import level3_scenarios as SC
from eval import level3_pairs as L3
from eval import level3_v2 as V2


class ConfigTest(unittest.TestCase):
    def test_same_as_experiment_config_except_tag(self):
        s = {x["seed"]: x for x in SC.load()["heldout"]}[2001]
        params = json.load(open(V2.MAP_PARAMS))
        for model, dedup, arm in (("A", "fire", "A0F"), ("B", "cell", "B2s0S"), ("patrol", "fire", "patrol2")):
            live = DL.build_config(model, dedup, 2001)
            ref = DL.MF.make_config(M.base_config(), arm, s, L3.load_thresholds(), params)
            self.assertEqual(live["experiment_tag"], "live-" + ref["experiment_tag"])
            live["experiment_tag"] = ref["experiment_tag"]
            self.assertEqual(live, ref, arm)
            self.assertFalse(live["fire_model"]["oracle_hazards"])

    def test_meta_halves_and_recorded(self):
        cfg = DL.build_config("A", "fire", 2001)
        meta = DL.build_meta(cfg, "A", "fire", 2001)
        cells = [tuple(c) for u in meta["uavs"] for c in u["cells"]]
        self.assertEqual((len(cells), len(set(cells))), (100, 100))
        self.assertEqual(meta["recorded"]["family"], "AF")
        self.assertEqual(meta["recorded"]["n"], 3)            # three model seeds flew this scenario
        self.assertTrue(meta["perception"])
        self.assertFalse(DL.build_meta(DL.build_config("patrol", "fire", 2001), "patrol", "fire", 2001)["perception"])

    def test_rejects_non_heldout_scenario(self):
        with self.assertRaises(SystemExit):
            DL.build_config("A", "fire", 1234)


def _fog(t, cell, fire="0" * 100, N=10):
    return {"type": "FOG_STATE", "t": t, "N": N, "fire": fire, "agents": {"1": {"cell": cell}}}


class ScoreTest(unittest.TestCase):
    def test_first_burning_visit_and_reset_without_ignition(self):
        m = srv.Mirror()
        fire = ["0"] * 100
        fire[3 * 10 + 2] = "1"                                 # cell (3, 2) burning: index i*N + j
        fire = "".join(fire)
        m.ingest(_fog(10.0, [2, 3], fire))                      # transposed cell: not over the fire
        self.assertIsNone(m.view()["live"]["first_visit_t"])
        m.ingest(_fog(20.0, [3, 2], fire))
        m.ingest(_fog(30.0, [3, 2], fire))
        self.assertEqual(m.view()["live"]["first_visit_t"], 20.0)
        m.ingest(_fog(0.5, [0, 0], fire))                       # clock went back: new run
        self.assertIsNone(m.view()["live"]["first_visit_t"])

    def test_ignition_cell_endpoint(self):
        m = srv.Mirror(ignition=[[3, 2]])
        fire = ["0"] * 100
        fire[4 * 10 + 2] = "1"                                 # fire has spread to (4, 2); the ignition cell (3, 2) is what counts
        fire = "".join(fire)
        m.ingest(_fog(10.0, [4, 2], fire))
        self.assertIsNone(m.view()["live"]["first_visit_t"])
        m.ingest(_fog(15.0, [3, 2], fire))                      # ignition cell, even though it is not burning in this snapshot
        self.assertEqual(m.view()["live"]["first_visit_t"], 15.0)
        self.assertEqual(m.view()["live"]["first_visit_of"], "ignition cell")

    def test_recorded_caps_unobserved_at_600(self):
        r = DL.recorded("B2s0F", 2004)                          # 2 of 3 Model B flights never visited the ignition cell
        self.assertEqual(r["ign_first_visit_censored"], 2)
        self.assertGreater(r["ign_first_visit_s"], 400)
        self.assertIsNone(DL.recorded("patrol2", 2001)["first_true_det_s"])

    def test_inv_passes_through_and_page_served(self):
        m = srv.Mirror()
        m.ingest({"type": "POSE", "sys": 2, "lat": 21.3, "lon": -157.8, "inv": [4, 5], "t": 1.0})
        self.assertEqual(m.view()["agents"]["2"]["inv"], [4, 5])
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(m, {"uavs": []}))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            for page in ("/live.html", "/live.js", "/multi.html", "/index.html"):
                self.assertEqual(urllib.request.urlopen(base + page).status, 200, page)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
