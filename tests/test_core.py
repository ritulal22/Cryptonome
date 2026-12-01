import json, tempfile, unittest
from pathlib import Path

import numpy as np
import pandas as pd

from . import common
from cryptonome import graph as cg, report
from cryptonome.config import Config, load_config
from cryptonome.enrich import GeoIPResolver
from cryptonome.explain import _shapley
from cryptonome.models import AnomalyEnsemble
from cryptonome.pipeline import evaluate, explain_wallet
from cryptonome.schema import FEATURE_NAMES


class GeoTests(unittest.TestCase):
    def test_geoip_is_disabled_without_a_database(self):
        geo = GeoIPResolver()
        self.assertEqual(geo.source, "none")
        self.assertFalse(geo.synthetic)
        self.assertEqual(geo.lookup("8.8.8.8")["country"], "XX")

    def test_lookup_specific_private_unknown(self):
        tmp = Path(tempfile.mkdtemp()) / "g.csv"
        tmp.write_text("network,country,asn,org\n10.0.0.0/8,AA,1,Big\n10.1.0.0/16,BB,2,Small\n2001:db8::/32,CC,3,V6\n")
        g = GeoIPResolver(tmp)
        self.assertEqual(g.lookup("10.1.2.3")["country"], "BB")        # most specific wins
        self.assertEqual(g.lookup("10.2.2.3")["country"], "AA")
        self.assertEqual(g.lookup("2001:db8::5")["asn"], 3)
        self.assertEqual(g.lookup("192.168.1.1")["country"], "ZZ")
        self.assertEqual(g.lookup("8.8.8.8")["country"], "XX")
        self.assertEqual(g.lookup("garbage")["country"], "XX")

    def test_bad_csv_and_missing(self):
        p = Path(tempfile.mkdtemp()) / "b.csv"; p.write_text("a,b\n1,2\n")
        with self.assertRaises(ValueError): GeoIPResolver(p)
        with self.assertRaises(FileNotFoundError): GeoIPResolver("/nonexistent.csv")


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.paths, cls.res, cls.truth = common.demo()

    def test_detects_planted_patterns(self):
        ev = evaluate(self.res, self.truth)
        self.assertGreaterEqual(ev["core_recall@50"], 0.9)
        self.assertGreaterEqual(ev["core_recall@30"], 0.7)
        for p in ("geo_hopper", "fan_out", "drift", "burst_bot", "collector"):
            self.assertLessEqual(ev["per_pattern_best_rank"][p]["best_rank"], 20, p)
        self.assertLessEqual(ev["per_pattern_best_rank"]["ring"]["best_rank"], 30)

    def test_scores_valid_and_sorted(self):
        S = self.res.scores
        self.assertTrue(S["risk"].is_monotonic_decreasing)
        self.assertTrue(S[["if_score", "ae_score", "anomaly", "confidence", "fusion"]].apply(lambda c: c.between(0, 1)).all().all())
        self.assertFalse(S.isna().any().any())
        self.assertTrue(set(FEATURE_NAMES) <= set(self.res.features.columns))

    def test_alerts_have_evidence_and_reasons(self):
        self.assertGreater(len(self.res.alerts), 10)
        for a in self.res.alerts:
            self.assertTrue(a["reasons"] or a["severity"] == "medium", a["wallet"])
            self.assertIn("trail", a["evidence"])
            for r in a["reasons"]:
                if r["feature"] != "cluster":
                    self.assertGreater(r["value"], r["median"])      # only "too high" signals are reasons
        top = self.res.alerts[0]
        self.assertTrue(top["evidence"]["trail"] and top["evidence"]["origin_ips"])

    def test_deterministic(self):
        from cryptonome.pipeline import analyze_files
        resolver = GeoIPResolver(self.paths["geoip"], synthetic=True)
        r2 = analyze_files([self.paths["transactions"]], [self.paths["network"]], Config(),
                           with_timeline=False, resolver=resolver)
        self.assertEqual(list(r2.scores.index[:25]), list(self.res.scores.index[:25]))

    def test_shapley_is_additive(self):
        ens = self.res.ensemble
        F = self.res.features.loc[self.res.scores.index[:5]]
        Xs = ens.transform(F)
        f = lambda X: ens.if_raw(X) / ens.if_scale
        C = _shapley(f, Xs, n_perm=8, seed=1)
        f0 = f(np.zeros((1, Xs.shape[1])))[0]
        np.testing.assert_allclose(C.sum(axis=1), f(Xs) - f0, atol=1e-9)

    def test_explain_any_wallet(self):
        w = self.res.scores.index[200]
        a = explain_wallet(self.res, w)
        self.assertEqual(a["wallet"], w)
        self.assertIsNone(explain_wallet(self.res, "not-a-wallet"))

    def test_timeline_and_graph(self):
        tl = self.res.timeline
        self.assertEqual(len(tl["windows"]), self.res.cfg.timeline_windows)
        w = self.res.alerts[0]["wallet"]
        self.assertEqual(len(tl["wallets"][w]), len(tl["windows"]))
        # final window reproduces final risk
        self.assertAlmostEqual(tl["wallets"][w][-1]["risk"], self.res.alerts[0]["risk"], places=2)
        P = self.res.ego_payload(w)
        self.assertLessEqual(len(P["nodes"]), self.res.cfg.ego_max_nodes)
        self.assertIn(f"w:{w}", {n["id"] for n in P["nodes"]})
        hops = cg.trace_funds(self.res.graph, w, depth=2, direction="out")
        self.assertIsInstance(hops, list)
        self.assertTrue(any(s["n_wallets"] >= 7 for s in cg.shared_infrastructure(self.res.graph)))   # the ring

    def test_model_save_load_roundtrip(self):
        p = Path(tempfile.mkdtemp()) / "m.joblib"
        self.res.ensemble.save(p)
        m = AnomalyEnsemble.load(p)
        F = self.res.features.loc[self.res.scores.index[:30]]
        np.testing.assert_allclose(m.score(F)["anomaly"].to_numpy(), self.res.ensemble.score(F)["anomaly"].to_numpy())

    def test_no_network_data_still_works(self):
        from cryptonome.pipeline import analyze_files
        r = analyze_files([self.paths["transactions"]], None, Config(), with_timeline=False)
        self.assertIn("warnings", r.meta); self.assertEqual((r.features["n_ips"] == 0).all(), True)

    def test_network_without_geoip_reports_disabled_enrichment(self):
        from cryptonome.pipeline import analyze_files
        r = analyze_files([self.paths["transactions"]], [self.paths["network"]], Config(), with_timeline=False)
        self.assertIn("No GeoIP database supplied - country and ASN enrichment is disabled.", r.meta["warnings"])

    def test_unmatched_network_data_is_reported_as_unavailable(self):
        from cryptonome.pipeline import analyze_files
        network = pd.read_csv(self.paths["network"])
        network["txid"] = "not-in-transactions"
        path = Path(tempfile.mkdtemp()) / "unmatched-network.csv"
        network.to_csv(path, index=False)
        result = analyze_files([self.paths["transactions"]], [path], Config(), with_timeline=False)
        self.assertEqual(result.meta["network_txids_matched"], 0)
        self.assertEqual(result.meta["ip_addresses"], 0)
        self.assertTrue(any("do not match any transaction TXIDs" in warning for warning in result.meta["warnings"]))

    def test_empty_input_is_clear_error(self):
        from cryptonome.pipeline import analyze_files
        p = Path(tempfile.mkdtemp()) / "e.csv"; p.write_text("txid,timestamp,src,dst,amount\n")
        with self.assertRaises(ValueError): analyze_files([p], None, Config())

    def test_small_dataset_uses_rule_fallback_and_empty_scores_stay_empty(self):
        from cryptonome.pipeline import analyze_frames, explain_wallet
        edges = pd.DataFrame([
            {"txid": f"t{i}", "ts": 1700000000 + i * 3600, "src": "A",
             "dst": f"B{i}", "amount_btc": 0.1}
            for i in range(5)
        ])
        net = pd.DataFrame(columns=["txid", "ts", "src_ip", "dst_ip", "src_port", "dst_port"])

        fallback = analyze_frames(edges, net, Config(), with_timeline=True)
        self.assertEqual(fallback.meta["model"]["status"], "fallback")
        self.assertEqual(fallback.meta["model"]["available_wallets"], 1)
        self.assertEqual(fallback.meta["model"]["method"], "rule-based")
        self.assertIsNone(fallback.ensemble)
        self.assertIn("risk", fallback.scores.columns)
        self.assertEqual(explain_wallet(fallback, "A")["scoring_method"], "rule_based")

        unavailable = analyze_frames(edges.iloc[:1], net, Config(), with_timeline=True)
        self.assertEqual(unavailable.meta["model"]["status"], "unavailable")
        self.assertTrue(unavailable.scores.empty)
        self.assertEqual(len(unavailable.timeline["graph_growth"]), 1)

    def test_config_yaml(self):
        p = Path(tempfile.mkdtemp()) / "c.yaml"; p.write_text("seed: 5\nae_backend: none\n")
        c = load_config(p); self.assertEqual((c.seed, c.ae_backend), (5, "none"))
        p.write_text("bogus: 1\n")
        with self.assertRaises(ValueError): load_config(p)

    def test_config_rejects_invalid_ranges_and_threshold_order(self):
        with self.assertRaisesRegex(ValueError, "drift_split"):
            Config(drift_split=1.1)
        with self.assertRaisesRegex(ValueError, "severity_thresholds must be ordered"):
            Config(severity_thresholds={"critical": 0.7, "high": 0.8, "medium": 0.6})
        with self.assertRaisesRegex(ValueError, "group_weights must have a positive total"):
            Config(group_weights={group: 0.0 for group in ("blockchain", "network", "temporal", "behavioral")})


class ReportTests(unittest.TestCase):
    def test_outputs_and_hostile_input(self):
        d, paths, res, _ = common.demo()
        out = Path(tempfile.mkdtemp())
        h = report.write_html(res, out / "r.html"); report.write_json(res, out / "r.json"); report.write_csv(res, out / "a.csv")
        j = json.loads((out / "r.json").read_text()); self.assertEqual(len(j["alerts"]), len(res.alerts))
        self.assertEqual(len(pd.read_csv(out / "a.csv")), len(res.alerts))
        html = h.read_text(encoding="utf-8")
        self.assertEqual(html.count("</script>"), html.count("<script"))      # data cannot break out of its tag
        self.assertIn("SELF-CONTAINED", html)
        self.assertIn("CryptonomeGraph.render", html)
        self.assertNotRegex(html, r"<(?:script[^>]+src|link[^>]+href)=")
        # hostile wallet label inside payload must be neutralised
        s = report.script_safe_json({"x": "</script><img src=x onerror=alert(1)>"})
        self.assertNotIn("</script>", s); self.assertNotIn("<", s)

    def test_nan_becomes_null(self):
        self.assertEqual(json.loads(report.script_safe_json({"a": float("nan"), "b": np.float64(1.5), "c": np.int64(2)})), {"a": None, "b": 1.5, "c": 2})


if __name__ == "__main__":
    unittest.main()
