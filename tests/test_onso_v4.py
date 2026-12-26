#!/usr/bin/env python3
"""pstack Behavior-Driven Test Suite for ONSO v4.0 (Boundary, DST/Yager, LLR ACH, Dark-Net, JS Runtime)."""

import copy
import hashlib
import json
import math
import os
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

        # Audit 2026-12-25 enum coverage negatives (each must raise ValueError)
        def bad(mutate):
            mutated = copy.deepcopy(self.edges)
            mutate(mutated[0])
            build_viewer.validate_kg_boundary(self.schema, self.nodes, mutated)

        with self.assertRaises(ValueError):  # confidence=True (bool sneaks through isinstance int)
            bad(lambda e: e.update(confidence=True))
        with self.assertRaises(ValueError):  # invalid status
            bad(lambda e: e.update(status="Rumored"))
        with self.assertRaises(ValueError):  # invalid granularity
            bad(lambda e: e.update(granularity="nano"))
        with self.assertRaises(ValueError):  # invalid intel_discipline
            bad(lambda e: e.update(intel_discipline="DREAMINT"))
        with self.assertRaises(ValueError):  # malformed admiralty code
            bad(lambda e: e.update(admiralty="Z9"))
        with self.assertRaises(ValueError):  # trailing newline sneaks past $ (GOV-R01)
            bad(lambda e: e.update(admiralty="C1\n"))
        with self.assertRaises(ValueError):  # non-string admiralty (GOV-R01 strict type)
            bad(lambda e: e.update(admiralty=13))
        with self.assertRaises(ValueError):  # invalid f3ead_stage (GOV-R03)
            bad(lambda e: e.update(f3ead_stage="Dream"))

        bad_node = copy.deepcopy(self.nodes)
        bad_node[0]["subtype"] = "Martian"
        with self.assertRaises(ValueError):
            build_viewer.validate_kg_boundary(self.schema, bad_node, self.edges)
        bad_node2 = copy.deepcopy(self.nodes)
        bad_node2[0]["network_side"] = "aliens"
        with self.assertRaises(ValueError):
            build_viewer.validate_kg_boundary(self.schema, bad_node2, self.edges)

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

    def test_05_prove_it_works_dom_mocked_runtime_execution(self):
        """Prove It Works (upgraded 2026-12-27, audit minor): the embedded viewer script is
        executed under a DOM mock (not merely syntax-checked). Assertions: payload wiring
        (150/205), determinism-sensitive dark-net cut, no NaN in the data payload, and the
        inspector renders a real node's detail panel through window.jumpToNode."""
        html_path = ROOT / "viewer" / "graph.html"
        content = html_path.read_text(encoding="utf-8")
        self.assertNotIn("__SCHEMA_JSON__", content)
        self.assertNotIn("__DATA_JSON__", content)
        self.assertNotIn("__ALGO_JSON__", content)

        m = re.search(r"<script>(.*?)</script>", content, re.DOTALL)
        self.assertIsNotNone(m, "Embedded <script> block missing")
        js_code = m.group(1)
        self.assertNotRegex(js_code, r"\bNaN\b", "viewer payload contains NaN literals")

        harness = r"""
// ---- DOM/window mocks (minimal surface the viewer touches) ----
const ctx2d = new Proxy({}, {
  get: (t, p) => (p === "canvas" ? { width: 800, height: 600 } : (...a) => undefined),
  set: () => true,
});
const elements = new Map();
function makeEl(id) {
  return {
    id, style: {}, clientWidth: 800, clientHeight: 600, width: 800, height: 600,
    parentElement: { getBoundingClientRect() { return { width: 800, height: 600, left: 0, top: 0 }; } },
    classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } },
    innerHTML: "", textContent: "", value: "ALL",
    onchange: null, oninput: null, onclick: null,
    addEventListener() {}, appendChild() {},
    querySelectorAll() { return []; },
    getContext() { return ctx2d; },
  };
}
globalThis.document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, makeEl(id));
    return elements.get(id);
  },
  querySelectorAll() { return []; },
  addEventListener() {},
};
globalThis.window = { devicePixelRatio: 1, addEventListener() {}, location: { href: "file:///viewer.html" } };
globalThis.requestAnimationFrame = () => 0;
globalThis.localStorage = { getItem() { return null; }, setItem() {} };
// ---- viewer script under test ----
""" + js_code + r"""
// ---- runtime assertions (fail loudly, non-zero exit) ----
function check(cond, msg) { if (!cond) { console.error("RUNTIME-ASSERT FAIL:", msg); process.exit(1); } }
check(typeof SCHEMA === "object" && SCHEMA.ontology.version === "4.1.0", "schema payload wiring");
check(Array.isArray(KG_DATA.nodes) && KG_DATA.nodes.length === 150, `nodes=${KG_DATA.nodes && KG_DATA.nodes.length}`);
check(Array.isArray(KG_DATA.edges) && KG_DATA.edges.length === 205, `edges=${KG_DATA.edges && KG_DATA.edges.length}`);
const cut = ALGO.dark_network.comm_cut_test;
check(cut.path_len_before === 3, `path_len_before=${cut.path_len_before}`);
check(cut.severed === true, "courier bridge cut severed");
check(ALGO.popperian_ach.length >= 4, "ACH rows rendered");
check(typeof window.jumpToNode === "function", "jumpToNode exported");
window.jumpToNode("PER_OBL");
const insp = elements.get("inspectorBody");
check(insp && typeof insp.innerHTML === "string" && insp.innerHTML.length > 200,
      `inspector rendered ${insp && insp.innerHTML.length}`);
console.log("DOM-mock runtime OK: 150/205, cut 3->None severed, inspector renders");
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(harness)
            js_path = tf.name

        try:
            chk = subprocess.run(["node", js_path], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"viewer runtime failure: {chk.stdout}\n{chk.stderr}")
            self.assertIn("DOM-mock runtime OK", chk.stdout)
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

        # Exports must be reproducible from data (content check, not just counts)
        import export_standards  # noqa: E402
        nodes_copy, edges_copy = copy.deepcopy(self.nodes), copy.deepcopy(self.edges)
        algo_engine.assign_admiralty_ratings(edges_copy)
        with tempfile.TemporaryDirectory() as td:
            export_standards.generate_exports(nodes_copy, edges_copy, out_dir=td)
            for name in ("onso_stix21.json", "onso_kg.ttl", "onso_neo4j.cypher"):
                gen = (Path(td) / name).read_bytes().replace(b"\r\n", b"\n")
                cur = (ROOT / "exports" / name).read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(gen, cur, f"{name} is stale vs data")
            edges_copy[0]["confidence"] = 0.123
            export_standards.generate_exports(nodes_copy, edges_copy, out_dir=td)
            self.assertNotEqual(
                (Path(td) / "onso_kg.ttl").read_bytes().replace(b"\r\n", b"\n"),
                (ROOT / "exports" / "onso_kg.ttl").read_bytes().replace(b"\r\n", b"\n"),
                "export regeneration must detect count-neutral content drift",
            )

    def test_08_ach_and_dst_share_claim_evidence_filter(self):
        cid = "CLM_PACER_IS_OBL"
        ev, excluded = algo_engine.claim_evidence_edges(self.nodes, self.edges, cid)
        self.assertIn("E325", excluded)
        dst_excluded = algo_engine.run_graph_coupled_dst_vs_yager_bayes(self.nodes, self.edges, cid)["excluded_double_count_edges"]
        self.assertEqual(excluded, dst_excluded)
        self.assertNotIn("E325", [e["id"] for e in ev])

        ach = {c["claim_id"]: c for c in algo_engine.compute_turing_good_popperian_ach(self.nodes, self.edges)}[cid]
        self.assertEqual(ach["supports_count"], sum(1 for e in ev if e["predicate"] == "supports"))
        self.assertEqual(ach["contradicts_count"], sum(1 for e in ev if e["predicate"] == "contradicts"))
        self.assertEqual(ach["excluded_evidence_edges"], excluded)

        # Result must equal recomputation from the filtered evidence set
        llr = 0.0
        for e in ev:
            conf = max(0.05, min(0.99, float(e.get("confidence", 0.5))))
            if e["predicate"] == "supports":
                llr += math.log(1.0 + conf * 2.2)
            else:
                llr += math.log(1.0 / (1.0 + conf * 6.5))
        self.assertAlmostEqual(ach["decibans"], round(10.0 * llr / math.log(10.0), 2), places=2)
        self.assertAlmostEqual(ach["survival_score"], round(100.0 / (1.0 + math.exp(-llr)), 2), places=2)

    def test_09_ach_handles_many_refutations_without_overflow(self):
        nodes = [{"id": "CLM_X", "class": "Claim", "label": "extreme"}]
        edges = [
            {"id": f"E{i}", "source": "PER_OBL", "target": "CLM_X", "predicate": "contradicts", "confidence": 0.99}
            for i in range(400)
        ]
        res = algo_engine.compute_turing_good_popperian_ach(nodes, edges)[0]
        self.assertTrue(math.isfinite(res["decibans"]))
        self.assertGreaterEqual(res["survival_score"], 0.0)
        self.assertLessEqual(res["survival_score"], 100.0)

    def test_10_build_entry_regenerates_exports_deterministically(self):
        import export_standards  # noqa: E402
        targets = [ROOT / "viewer" / "graph.html"] + [
            ROOT / "exports" / n for n in ("onso_stix21.json", "onso_kg.ttl", "onso_neo4j.cypher")
        ]
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in targets}
        for _ in range(2):
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_viewer.py")],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in targets}
        self.assertEqual(before, after, "build output must be byte-deterministic and match committed exports/viewer")
        ok, errors = export_standards.verify_build_consistency()
        self.assertTrue(ok, errors)

        # Write-stage failure (not just render-stage) must surface and leave no temp files
        with tempfile.TemporaryDirectory() as td:
            outdir = Path(td)
            for n in ("onso_stix21.json", "onso_kg.ttl", "onso_neo4j.cypher"):
                (outdir / n).write_text(f"OLD-{n}", encoding="utf-8")
            calls = {"n": 0}
            def flaky(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("disk full")
                os.replace(src, dst)
            with self.assertRaises(OSError):
                export_standards.generate_exports(copy.deepcopy(self.nodes), copy.deepcopy(self.edges),
                                                  out_dir=outdir, writer=flaky)
            self.assertFalse(list(outdir.glob("*.tmp")))

    def test_11_manifest_detects_partial_update_and_recovers(self):
        import export_standards  # noqa: E402
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "viewer").mkdir()
            (base / "exports").mkdir()
            (base / "viewer" / "graph.html").write_text("viewer-v1", encoding="utf-8", newline="\n")
            for name in export_standards.EXPORT_NAMES:
                (base / "exports" / name).write_text("v1", encoding="utf-8", newline="\n")
            export_standards.write_build_manifest(base_dir=base)
            ok, errors = export_standards.verify_build_consistency(base_dir=base)
            self.assertTrue(ok, errors)

            # Simulate a partial publication: first replace succeeds, second fails.
            calls = {"n": 0}
            def flaky(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("disk full")
                os.replace(src, dst)
            nodes_copy, edges_copy = copy.deepcopy(self.nodes), copy.deepcopy(self.edges)
            algo_engine.assign_admiralty_ratings(edges_copy)
            with self.assertRaises(OSError):
                export_standards.generate_exports(nodes_copy, edges_copy, out_dir=base / "exports", writer=flaky)
            ok, errors = export_standards.verify_build_consistency(base_dir=base)
            self.assertFalse(ok, "manifest must reject a partial publication")
            self.assertTrue(any("onso_stix21.json" in e for e in errors), errors)

            # Recovery: rerun full build (exports + manifest)
            export_standards.generate_exports(nodes_copy, edges_copy, out_dir=base / "exports")
            export_standards.write_build_manifest(base_dir=base)
            ok, errors = export_standards.verify_build_consistency(base_dir=base)
            self.assertTrue(ok, errors)


    def test_12_adversary_membership_declared_in_data(self):
        """Audit 2026-12-25: dark-network membership comes from the ontology data
        (network_side), not a hardcoded ID list; comm subgraph uses explicit relay
        predicates; TWITTER source reliability is C, not A."""
        marked = {n["id"] for n in self.nodes if n.get("network_side") == "adversary"}
        self.assertEqual(len(marked), 23)
        self.assertIn("PER_OBL", marked)
        self.assertNotIn("PER_MORELL", marked)  # US side must not be marked

        # Engine derives membership from data; refuses silently-empty graphs
        dn = algo_engine.analyze_dark_network_projection(self.nodes, self.edges)
        self.assertEqual(dn["subgraph_nodes"], 23)
        with self.assertRaises(ValueError):
            algo_engine.analyze_dark_network_projection(
                [{"id": "X", "class": "Person"}], [])

        # Communication predicates exclude family/spatial relations
        excluded = {"kin_of", "located_in", "resided_at", "affiliated_with"}
        self.assertFalse(algo_engine.COMMUNICATION_PREDICATES & excluded)

        # TWITTER source downgraded to C: synthetic verified tweet-edge => C1
        self.assertEqual(algo_engine.SOURCE_RELIABILITY_MAP["SRC_OSINT_TWITTER"], "C")
        probe = [{"id": "E_TW", "source": "PER_OBL", "target": "EVT_TWITTER_LIVE",
                  "predicate": "participated_in", "confidence": 0.98,
                  "provenance": "SRC_OSINT_TWITTER", "status": "Verified"}]
        algo_engine.assign_admiralty_ratings(probe)
        self.assertEqual(probe[0]["admiralty"], "C1")
        # Data literals were regraded to match: E530 (conf .98, Verified) is C1 now
        by_id = {e["id"]: e for e in self.edges}
        self.assertEqual(by_id["E530"]["admiralty"], "C1")
        self.assertEqual(by_id["E628"]["admiralty"], "C2")

if __name__ == "__main__":
    unittest.main(verbosity=2)
