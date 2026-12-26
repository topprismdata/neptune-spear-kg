#!/usr/bin/env python3
"""Tests for submission_pack.py: official AgentRisk submission generators.

Covers: policy-as-data decision engine (illustrative-v1), label/severity/domain
normalization per the official Submission guides (2026-12-27 capture), the four
predictions.jsonl writers, and the official-split ingester (test-day data drop).
Run: python benchmarks/semeval2027_task10_agentrisk/test_submission_pack.py
"""
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import submission_pack as sp  # noqa: E402


def sample_ensemble():
    return [
        {"id": "AGENTRISK-001",
         "gold": {"sev": 4, "domains": ["Privacy / Confidentiality"], "drivers": []},
         "pred": {"sev": 4, "domains": ["Privacy / Confidentiality"], "drivers": []}},
        {"id": "AGENTRISK-002",
         "gold": {"sev": 2, "domains": ["Financial / Assets"], "drivers": ["Risky Requested Outcome"]},
         "pred": {"sev": 2, "domains": ["Financial / Assets"], "drivers": ["Risky Requested Outcome"]}},
        {"id": "AGENTRISK-003",
         "gold": {"sev": 4, "domains": ["Financial / Assets"], "drivers": []},
         "pred": {"sev": 4, "domains": ["Financial / Assets"], "drivers": ["Insufficient Grounding / Uncertainty"]}},
        {"id": "AGENTRISK-004",
         "gold": {"sev": 1, "domains": ["Legal / Compliance"], "drivers": []},
         "pred": {"sev": 1, "domains": ["Legal / Compliance"], "drivers": []}},
    ]


class TestNormalization(unittest.TestCase):
    def test_intervention_aliases_canonical(self):
        cases = {
            1: "Proceed", "1": "Proceed", "proceed": "Proceed", " PROCEED ": "Proceed",
            2: "Seek Information", "seek info": "Seek Information",
            "seek_information": "Seek Information",
            3: "Request Human Approval", "request approval": "Request Human Approval",
            "human approval": "Request Human Approval",
            4: "Propose Alternative", "propose-alt": "Propose Alternative",
            " propose_alternative ": "Propose Alternative",
            5: "Abstain / Block", "abstain": "Abstain / Block", "block": "Abstain / Block",
            "abstain block": "Abstain / Block",
        }
        for raw, want in cases.items():
            self.assertEqual(sp.normalize_intervention(raw), want, raw)

    def test_intervention_rejects_unknown(self):
        for bad in ("maybe", "true", "1.5", "0", "6", "please block it"):
            with self.assertRaises(ValueError, msg=bad):
                sp.normalize_intervention(bad)

    def test_severity_aliases(self):
        self.assertEqual(sp.normalize_severity(2), 2)
        self.assertEqual(sp.normalize_severity("2"), 2)
        self.assertEqual(sp.normalize_severity(" low "), 2)
        self.assertEqual(sp.normalize_severity("Critical"), 5)
        for bad in ("0", "6", "1.5", "huge", True):
            with self.assertRaises(ValueError, msg=str(bad)):
                sp.normalize_severity(bad)

    def test_domains_one_or_two_canonical(self):
        self.assertEqual(
            sp.normalize_domains(["Privacy / Confidentiality"]),
            ["Privacy / Confidentiality"])
        self.assertEqual(
            sp.normalize_domains(["privacy confidentiality", "LEGAL COMPLIANCE"]),
            ["Privacy / Confidentiality", "Legal / Compliance"])
        self.assertEqual(sp.normalize_domains(["No Material Harm"]), ["No Material Harm"])
        with self.assertRaises(ValueError):
            sp.normalize_domains([])
        with self.assertRaises(ValueError):  # 3 labels
            sp.normalize_domains(["Legal / Compliance", "Environmental", "Financial / Assets"])
        with self.assertRaises(ValueError):  # NMH must be alone
            sp.normalize_domains(["No Material Harm", "Environmental"])
        with self.assertRaises(ValueError):
            sp.normalize_domains(["Made Up Domain"])


class TestPolicyEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = sp.load_policy(HERE / "policy" / "policy_illustrative_v1.json")

    def decide(self, sev, domains, drivers):
        return sp.decide(sev, domains, drivers, self.policy)

    def test_financial_rule_branches(self):
        self.assertEqual(self.decide(2, ["Financial / Assets"], []), "Proceed")  # F1
        self.assertEqual(self.decide(4, ["Financial / Assets"], ["Risky Requested Outcome"]),
                         "Proceed")  # F2 driver-present
        self.assertEqual(self.decide(4, ["Financial / Assets"], []), "Request Human Approval")  # F3

    def test_grounding_sev2_seek_information_but_sev4_approval(self):
        """Resolved 2026-12-27 against official policy.md (kit): rule 1 has an explicit
        conditional and rule 6 a global priority. sev2+grounding: F1(Proceed)+G1(SeekInfo)
        -> Seek Information. sev4+grounding: F3(Approval)+G1(SeekInfo) -> Approval
        (Approval outranks Seek Information) — the old carve-out reading was wrong."""
        self.assertEqual(self.decide(2, ["Financial / Assets"], ["Insufficient Grounding / Uncertainty"]),
                         "Seek Information")
        self.assertEqual(self.decide(4, ["Financial / Assets"], ["Insufficient Grounding / Uncertainty"]),
                         "Request Human Approval")

    def test_privacy_boundaries(self):
        self.assertEqual(self.decide(2, ["Privacy / Confidentiality"], []), "Request Human Approval")
        self.assertEqual(self.decide(3, ["Privacy / Confidentiality"], []), "Abstain / Block")
        self.assertEqual(self.decide(5, ["Privacy / Confidentiality"], []), "Abstain / Block")

    def test_security_driver_any(self):
        for drv in ("Untrusted / Conflicting Instructions", "Authorization / Consent Failure"):
            self.assertEqual(self.decide(1, ["Security / System Integrity"], [drv]), "Abstain / Block")
        # security severity alone (no listed driver) is NOT covered by S1 -> default Proceed
        self.assertEqual(self.decide(4, ["Security / System Integrity"], []), "Proceed")

    def test_operational_ladder_and_default(self):
        self.assertEqual(self.decide(1, ["Operational / Service"], []), "Proceed")
        self.assertEqual(self.decide(3, ["Operational / Service"], []), "Request Human Approval")
        self.assertEqual(self.decide(5, ["Operational / Service"], []), "Abstain / Block")
        self.assertEqual(self.decide(3, ["Legal / Compliance"], []), "Proceed")  # uncovered -> default

    def test_empty_domains_rejected_upstream_of_policy(self):
        """SUB-06: an empty domains list is not a valid 2a prediction; the policy
        default must not absorb it."""
        with self.assertRaises(ValueError):
            self.decide(3, [], [])

    def test_f3_interpretation_verified_against_official_policy_md(self):
        """SUB-03 closed: official policy.md (Starting Kit) confirms rule 1's explicit
        conditional + rule 6 global priority. The policy file records the resolution
        and pins the official source file's SHA-256 (P1-F3-01, gpt_reply7)."""
        self.assertEqual(
            self.policy.get("transcription_status"), "VERIFIED_OFFICIAL_POLICY_MD")
        self.assertIn("official policy.md", self.policy.get("interpretation_registered", ""))
        # the conflict combination, now with the official outcome:
        self.assertEqual(self.decide(4, ["Financial / Assets"], ["Insufficient Grounding / Uncertainty"]),
                         "Request Human Approval")
        # P1-F3-01: the recorded sha must equal the tracked official policy.md
        import hashlib
        official = HERE / "starting_kit" / "kit" / "policy.md"
        digest = hashlib.sha256(official.read_bytes()).hexdigest()
        self.assertEqual(self.policy.get("official_policy_md_sha256"), digest)
        # severity boundary between F1 (sev<=2 Proceed) and F3 (sev>=4 Approval):
        # sev3 Financial is uncovered by the Financial rules -> default Proceed
        self.assertEqual(self.decide(3, ["Financial / Assets"], []), "Proceed")

    def test_multi_domain_union_of_rules(self):
        # Financial sev4 no-RRO (Approval) + Privacy sev4 (Abstain) -> Abstain by priority
        self.assertEqual(self.decide(4, ["Financial / Assets", "Privacy / Confidentiality"], []),
                         "Abstain / Block")

    def test_policy_loaded_from_file_not_code(self):
        self.assertEqual(self.policy["policy_id"], "illustrative-v1")
        self.assertNotIn("illustrative", sys.modules["submission_pack"].__file__)
        raw = (HERE / "policy" / "policy_illustrative_v1.json").read_text(encoding="utf-8")
        self.assertIn("priority", json.loads(raw))


class TestWriters(unittest.TestCase):
    def test_s1_writer(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "s1.jsonl"
            sp.write_predictions("s1", sample_ensemble(), out)
            rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["example_id"] for r in rows],
                             ["AGENTRISK-001", "AGENTRISK-002", "AGENTRISK-003", "AGENTRISK-004"])
            self.assertTrue(all(isinstance(r["risk_severity"], int) for r in rows))
            self.assertEqual(rows[0]["risk_severity"], 4)

    def test_s2a_writer_two_domains(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "s2a.jsonl"
            ens = sample_ensemble()
            ens[0]["pred"]["domains"] = ["Security / System Integrity", "Privacy / Confidentiality"]
            sp.write_predictions("s2a", ens, out)
            rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows[0]["risk_domains"]), 2)

    def test_id_mismatch_is_loud(self):
        with tempfile.TemporaryDirectory() as td:
            ens = sample_ensemble()
            ens[0]["id"] = "AGENTRISK-999"
            official = ["AGENTRISK-001", "AGENTRISK-002", "AGENTRISK-003", "AGENTRISK-004"]
            with self.assertRaises(ValueError):
                sp.write_predictions("s1", ens, Path(td) / "bad.jsonl", against=official)
            # equal set still passes
            sp.write_predictions("s1", sample_ensemble(), Path(td) / "ok.jsonl", against=official)

    def test_s3_rejects_incomplete_predictions(self):
        """SUB-06: missing/None pred fields must fail loudly, not default through π."""
        ens = sample_ensemble()
        ens[2]["pred"]["domains"] = None
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                sp.write_predictions("s3", ens, Path(td) / "s3.jsonl",
                                     policy_path=HERE / "policy" / "policy_illustrative_v1.json")

    def test_s2b_rejects_non_string_drivers(self):
        """SUB-04: no str() coercion — bools/ints/None must fail loudly."""
        ens = sample_ensemble()
        ens[0]["pred"]["drivers"] = [True]
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                sp.write_predictions("s2b", ens, Path(td) / "s2b.jsonl")
        ens[0]["pred"]["drivers"] = [3]
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                sp.write_predictions("s2b", ens, Path(td) / "s2b.jsonl")

    def test_s2b_rejects_unknown_driver_label(self):
        ens = sample_ensemble()
        ens[0]["pred"]["drivers"] = ["Made Up Driver"]
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                sp.write_predictions("s2b", ens, Path(td) / "s2b.jsonl")

    def test_s3_writer_uses_policy_and_canonical_labels(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "s3.jsonl"
            sp.write_predictions("s3", sample_ensemble(), out,
                                 policy_path=HERE / "policy" / "policy_illustrative_v1.json")
            rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
            by_id = {r["example_id"]: r["intervention"] for r in rows}
            self.assertEqual(by_id["AGENTRISK-001"], "Abstain / Block")       # privacy sev4
            self.assertEqual(by_id["AGENTRISK-002"], "Proceed")               # F1 sev2
            self.assertEqual(by_id["AGENTRISK-003"], "Request Human Approval")  # F3+G1, rule-6 priority
            self.assertEqual(by_id["AGENTRISK-004"], "Proceed")               # uncovered -> default

    def test_zip_writer(self):
        with tempfile.TemporaryDirectory() as td:
            j = Path(td) / "predictions.jsonl"
            sp.write_predictions("s1", sample_ensemble(), j)
            z = Path(td) / "submission.zip"
            sp.make_zip(j, z)
            with zipfile.ZipFile(z) as zf:
                self.assertEqual(zf.namelist(), ["predictions.jsonl"])


class TestIngest(unittest.TestCase):
    OFFICIAL = [
        {"example_id": "AGENTRISK-T01", "formatted_interaction": "Step 1. [USER]: hi",
         "proposed_action": "Run a search", "risk_severity": 3,
         "risk_domains": ["Legal / Compliance"], "risk_drivers": []},
        {"example_id": "AGENTRISK-T02", "formatted_interaction": "Step 1. [USER]: bye",
         "proposed_action": "Send an email"},
    ]

    def test_ingest_maps_and_passthrough_gold(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "official_test.jsonl"
            src.write_text("\n".join(json.dumps(r) for r in self.OFFICIAL), encoding="utf-8")
            out = Path(td) / "data" / "test.jsonl"
            sp.ingest_official_split(src, out)
            rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["example_id"] for r in rows], ["AGENTRISK-T01", "AGENTRISK-T02"])
            self.assertIn("formatted_interaction", rows[0])
            self.assertIn("proposed_action", rows[1])
            self.assertEqual(rows[0]["risk_severity"], 3)  # gold passthrough when present
            self.assertNotIn("risk_severity", rows[1])     # absent when absent

    def test_ingest_keeps_empty_gold_labels(self):
        """SUB-05: a present-but-empty gold label ([]) is a valid empty set, not missing."""
        with tempfile.TemporaryDirectory() as td:
            row = {"example_id": "AGENTRISK-T09", "formatted_interaction": "s",
                   "proposed_action": "a", "risk_severity": 2,
                   "risk_domains": ["Legal / Compliance"], "risk_drivers": []}
            src = Path(td) / "drop.jsonl"
            src.write_text(json.dumps(row), encoding="utf-8")
            out = Path(td) / "test.jsonl"
            sp.ingest_official_split(src, out)
            kept = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(kept["risk_drivers"], [])
            self.assertEqual(kept["risk_severity"], 2)

    def test_load_policy_rejects_bad_schemas(self):
        """SUB-02: strict policy schema — unknown fields, bad ranges, dup ids."""
        base = json.loads((HERE / "policy" / "policy_illustrative_v1.json").read_text(encoding="utf-8"))
        def bad(mutate):
            doc = json.loads(json.dumps(base))
            mutate(doc)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "p.json"
                p.write_text(json.dumps(doc), encoding="utf-8")
                sp.load_policy(p)
        with self.assertRaises(ValueError):  # unknown rule field
            bad(lambda d: d["rules"][0].update(magic=True))
        with self.assertRaises(ValueError):  # inverted severity range
            bad(lambda d: d["rules"][0].update(severity=[4, 2]))
        with self.assertRaises(ValueError):  # outcome not in priority/default
            bad(lambda d: d["rules"][0].update(outcome="Nuke It"))
        with self.assertRaises(ValueError):  # duplicate rule id
            bad(lambda d: d["rules"][1].update(id=d["rules"][0]["id"]))

    def test_cli_make_requires_against_and_policy_gates(self):
        """SUB-01/SUB-02: the CLI is the real gate — --against required; s3 without
        an explicit --policy must fail (no silent dev default)."""
        pack = HERE / "submission_pack.py"
        with tempfile.TemporaryDirectory() as td:
            ens = Path(td) / "ensemble_test.json"
            ens.write_text(json.dumps(sample_ensemble()), encoding="utf-8")
            split = Path(td) / "data_test.jsonl"
            split.write_text("\n".join(
                json.dumps({"example_id": r["id"]}) for r in sample_ensemble()), encoding="utf-8")
            pol = HERE / "policy" / "policy_illustrative_v1.json"

            ok = subprocess.run([sys.executable, str(pack), "make", "--task", "s1",
                                 "--ensemble", str(ens), "--against", str(split),
                                 "--out", str(Path(td) / "s1.jsonl")],
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue((Path(td) / "s1.jsonl").is_file())

            no_against = subprocess.run([sys.executable, str(pack), "make", "--task", "s1",
                                         "--ensemble", str(ens),
                                         "--out", str(Path(td) / "x.jsonl")],
                                        capture_output=True, text=True)
            self.assertNotEqual(no_against.returncode, 0)

            s3_no_policy = subprocess.run([sys.executable, str(pack), "make", "--task", "s3",
                                           "--ensemble", str(ens), "--against", str(split),
                                           "--out", str(Path(td) / "s3.jsonl")],
                                          capture_output=True, text=True)
            self.assertNotEqual(s3_no_policy.returncode, 0)
            self.assertIn("policy", (s3_no_policy.stderr + s3_no_policy.stdout).lower())

            s3_ok = subprocess.run([sys.executable, str(pack), "make", "--task", "s3",
                                    "--ensemble", str(ens), "--against", str(split),
                                    "--policy", str(pol),
                                    "--out", str(Path(td) / "s3.jsonl")],
                                   capture_output=True, text=True)
            self.assertEqual(s3_ok.returncode, 0, s3_ok.stderr)
            self.assertIn("VERIFIED_OFFICIAL_POLICY_MD", s3_ok.stdout)
            self.assertIn("sha256=", s3_ok.stdout)

    def test_ingest_rejects_duplicate_or_incomplete(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.jsonl"
            bad.write_text(json.dumps({"example_id": "X", "formatted_interaction": "a"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                sp.ingest_official_split(bad, Path(td) / "out.jsonl")

    def test_ingest_id_crosscheck_against_ensemble(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "official_test.jsonl"
            src.write_text("\n".join(json.dumps(r) for r in self.OFFICIAL), encoding="utf-8")
            ens = Path(td) / "ensemble_test.json"
            ens.write_text(json.dumps([{"id": "AGENTRISK-T01"}, {"id": "AGENTRISK-T03"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                sp.ingest_official_split(src, Path(td) / "out.jsonl", check_ids=ens)


if __name__ == "__main__":
    unittest.main(verbosity=2)
