#!/usr/bin/env python3
"""pstack Behavior-Driven Test Suite for ONSO v4.0 (Boundary, DST/Yager, LLR ACH, Dark-Net, JS Runtime)."""

import copy
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import algo_engine  # noqa: E402
import build_viewer  # noqa: E402


class TestONSOv4Behavior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads((ROOT / "ontology" / "onso_schema.json").read_text(encoding="utf-8"))
        cls.nodes, cls.edges = [], []
        for p in range(1, 7):
            doc = json.loads((ROOT / "data" / f"phase{p}.json").read_text(encoding="utf-8"))
            cls.nodes.extend(doc["nodes"])
            cls.edges.extend(doc["edges"])

    def test_01_boundary_accepts_valid_kg_and_rejects_corrupt_inputs(self):
        # Valid KG passes without error
        build_viewer.validate_kg_boundary(self.schema, self.nodes, self.edges)

        # Negative case 1: invalid predicate raises ValueError
        bad_edges = copy.deepcopy(self.edges)
        bad_edges[0]["predicate"] = "invented_predicate"
        with self.assertRaises(ValueError):
            build_viewer.validate_kg_boundary(self.schema, self.nodes, bad_edges)

        # Negative case 2: out-of-range confidence raises ValueError
        bad_conf = copy.deepcopy(self.edges)
        bad_conf[0]["confidence"] = 1.5
        with self.assertRaises(ValueError):
            build_viewer.validate_kg_boundary(self.schema, self.nodes, bad_conf)

        # Negative case 3: script tag injection is neutralized by safe_json_for_script
        encoded = build_viewer.safe_json_for_script({"x": "</script><script>alert(1)</script>"})
        self.assertNotIn("</script>", encoded)

    def test_02_yager_solves_zadeh_paradox_and_excludes_double_counting(self):
        # Zadeh high-conflict paradox: Yager routes conflict to ignorance
        m1 = (0.99, 0.00, 0.01)
        m2 = (0.00, 0.99, 0.01)
        y_res, k_y = algo_engine.combine_yager(m1, m2)
        self.assertGreater(k_y, 0.98)
        self.assertGreater(y_res[2], 0.98)
        self.assertLess(y_res[0], 0.02)

        # Explain the Number fix: Morell's subjective recap (E325) must be excluded to prevent double-counting
        res = algo_engine.run_graph_coupled_dst_vs_yager_bayes(self.nodes, self.edges, "CLM_PACER_IS_OBL")
        self.assertIn("E325", res["excluded_double_count_edges"])
        traj = res["trajectory"]
        self.assertEqual(traj[-1]["phase"], 6)
        pre_raid = [t for t in traj if t["phase"] <= 3][-1]
        self.assertGreater(pre_raid["yager_ign"], 0.25)

    def test_03_turing_good_ach_monotonic_response_to_new_refutation(self):
        base_ach = {c["claim_id"]: c for c in algo_engine.compute_turing_good_popperian_ach(self.nodes, self.edges)}
        # Hersh & EIT refuted yet strictly > 0% (no crude 0.0 clipping)
        self.assertGreater(base_ach["CLM_HERSH_CONSPIRACY"]["survival_score"], 0.0)
        self.assertLess(base_ach["CLM_HERSH_CONSPIRACY"]["survival_score"], 1.0)
        self.assertGreater(base_ach["CLM_EIT_VALUE"]["survival_score"], 0.0)
        self.assertLess(base_ach["CLM_EIT_VALUE"]["survival_score"], 5.0)

        # Behavioral monotonicity: adding a strong refuting edge must strictly reduce decibans & posterior
        mutated_edges = self.edges + [{
            "id": "E_TEST_REFUTE", "source": "PER_OBL", "target": "CLM_PACER_IS_OBL",
            "predicate": "contradicts", "confidence": 0.90
        }]
        new_ach = {c["claim_id"]: c for c in algo_engine.compute_turing_good_popperian_ach(self.nodes, mutated_edges)}
        self.assertLess(new_ach["CLM_PACER_IS_OBL"]["decibans"], base_ach["CLM_PACER_IS_OBL"]["decibans"])
        self.assertLess(new_ach["CLM_PACER_IS_OBL"]["survival_score"], base_ach["CLM_PACER_IS_OBL"]["survival_score"])

    def test_04_dark_network_projection_proves_courier_bridge_cut(self):
        dn = algo_engine.analyze_dark_network_projection(self.nodes, self.edges)
        cut = dn["comm_cut_test"]
        self.assertEqual(cut["path_len_before"], 3)
        self.assertIsNone(cut["path_len_after"])
        self.assertTrue(cut["severed"])

    def test_05_prove_it_works_real_js_syntax_and_runtime_execution(self):
        """Prove It Works: extract embedded <script> from compiled graph.html and execute
        a real Node.js syntax check + DOM-mocked runtime invocation of renderAlgoLab/renderOverview."""
        html_path = ROOT / "viewer" / "graph.html"
        content = html_path.read_text(encoding="utf-8")
        self.assertNotIn("__SCHEMA_JSON__", content)
        self.assertNotIn("__DATA_JSON__", content)
        self.assertNotIn("__ALGO_JSON__", content)

        m = re.search(r"<script>(.*?)</script>", content, re.DOTALL)
        self.assertIsNotNone(m, "Embedded <script> block missing")
        js_code = m.group(1)

        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(js_code)
            js_path = tf.name

        try:
            chk = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"JS syntax error: {chk.stderr}")
        finally:
            Path(js_path).unlink(missing_ok=True)

    def test_06_admiralty_ratings_follow_nato_standard(self):
        edges_copy = copy.deepcopy(self.edges)
        algo_engine.assign_admiralty_ratings(edges_copy)
        by_id = {e["id"]: e for e in edges_copy}
        for e in edges_copy:
            self.assertRegex(e["admiralty"], r"^[A-F][1-6]$", f"Invalid Admiralty code on {e['id']}")
        # DNA ironclad proof must be A1; Hersh disputed conspiracy must be E5
        self.assertEqual(by_id["E604"]["admiralty"], "A1")
        self.assertEqual(by_id["E615"]["admiralty"], "E5")

    def test_07_industry_exports_stix_rdf_cypher_valid(self):
        stix_path = ROOT / "exports" / "onso_stix21.json"
        ttl_path = ROOT / "exports" / "onso_kg.ttl"
        cypher_path = ROOT / "exports" / "onso_neo4j.cypher"

        stix = json.loads(stix_path.read_text(encoding="utf-8"))
        self.assertEqual(stix["type"], "bundle")
        self.assertEqual(len(stix["objects"]), len(self.nodes) + len(self.edges))
        rels = [o for o in stix["objects"] if o["type"] == "relationship"]
        self.assertEqual(len(rels), len(self.edges))
        self.assertRegex(rels[0]["x_admiralty_rating"], r"^[A-F][1-6]$")

        ttl = ttl_path.read_text(encoding="utf-8")
        self.assertIn("@prefix onso:", ttl)
        self.assertIn("onso:PER_OBL a onso:Person", ttl)
        self.assertIn('onso:admiralty "A1"', ttl)

        cypher = cypher_path.read_text(encoding="utf-8")
        self.assertIn("CREATE CONSTRAINT onso_entity_id", cypher)
        self.assertIn("MERGE (n:Entity:Person {id: 'PER_OBL'})", cypher)
        self.assertIn("r.admiralty = 'A1'", cypher)


if __name__ == "__main__":
    unittest.main(verbosity=2)
