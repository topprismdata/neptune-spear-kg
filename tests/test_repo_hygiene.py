#!/usr/bin/env python3
"""Structural hygiene checks for the neptune-spear-kg repository.

Guards the mistakes found on 2026-12-20 (see docs/superpowers/specs/2026-12-20-repro-hygiene-design.md):
  - no credential files tracked in git
  - no hardcoded /Users/ghb/neptune-spear-kg paths in runnable scripts
  - ONSO version strings agree with ontology/onso_schema.json
  - data/ exists so scripts/build_viewer.py can rebuild viewer/graph.html
  - benchmarks/datacrunch2/evolution_tree.json records the v2.1 node

Run: python tests/test_repo_hygiene.py
"""
import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARDCODED = "/Users/ghb/neptune-spear-kg"


class TestRepoHygiene(unittest.TestCase):
    def test_no_credential_files_tracked(self):
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
        tracked = [p for p in out.splitlines() if ".crunchdao/token" in p]
        self.assertEqual(tracked, [], f"Credential files still tracked: {tracked}")

    def test_no_hardcoded_local_paths_in_scripts(self):
        hits = []
        for pattern in ("*.py", "*.sh"):
            for path in ROOT.rglob(pattern):
                if "__pycache__" in path.parts or "docs" in path.parts:
                    continue
                if path.resolve() == Path(__file__).resolve():
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                if HARDCODED in text:
                    hits.append(str(path.relative_to(ROOT)))
        self.assertEqual(hits, [], f"Hardcoded paths remain: {hits}")

    def test_no_personal_emails_in_docs(self):
        """Audit 2026-12-25 (minor, PII): a personal Gmail appeared in tracked docs;
        hygiene previously scanned only *.py/*.sh for paths, so docs escaped the gate.
        GOV-R02: scan the GIT-TRACKED *.md set (deterministic per commit), not rglob.
        GOV-R04: failure output is redacted (path:line + masked local-part only)."""
        email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
        allowed_domains = ("forecastingresearch.org", "example.com", "example.org")
        out = subprocess.run(
            ["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
        hits = []
        for rel in out.splitlines():
            path = ROOT / rel
            if not path.is_file():
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                for m in email_re.finditer(line):
                    addr = m.group(0)
                    domain = addr.split("@", 1)[1].lower()
                    if any(domain == d or domain.endswith("." + d) for d in allowed_domains):
                        continue
                    local = addr.split("@", 1)[0]
                    masked = (local[:2] + "***@" + domain) if len(local) > 2 else "***@" + domain
                    hits.append(f"{rel}:{lineno} ({masked})")
        self.assertEqual(hits, [], f"Personal emails in tracked docs: {hits}")

    def test_onso_version_matches_schema(self):
        schema = json.loads((ROOT / "ontology" / "onso_schema.json").read_text(encoding="utf-8"))
        version = schema["ontology"]["version"]  # e.g. 4.1.0
        major_minor = ".".join(version.split(".")[:2])  # 4.1
        stale = []
        for rel in ("README.md", "scripts/build_viewer.py", "scripts/algo_engine.py",
                    "reports/epistemology_and_philosophy.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            for m in re.finditer(r"ONSO v(\d+\.\d+)", text):
                if m.group(1) != major_minor:
                    stale.append(f"{rel}: ONSO v{m.group(1)}")
        self.assertEqual(stale, [], f"Stale ONSO versions: {stale}")

    def test_data_dir_rebuilds_graph(self):
        meta = ROOT / "data" / "meta.json"
        self.assertTrue(meta.is_file(), "data/meta.json missing")
        for p in range(1, 7):
            self.assertTrue((ROOT / "data" / f"phase{p}.json").is_file(),
                            f"data/phase{p}.json missing")
        r = subprocess.run(
            ["python", str(ROOT / "scripts" / "build_viewer.py")],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("150 nodes, 205 edges", r.stdout)

    def test_datacrunch_tree_records_v21(self):
        tree = json.loads(
            (ROOT / "benchmarks" / "datacrunch2" / "evolution_tree.json").read_text(encoding="utf-8")
        )
        ids = {n["id"] for n in tree["nodes"]}
        self.assertIn("v2.1", ids)
        self.assertEqual(tree["best_node_id"], "v2.1")
        self.assertAlmostEqual(tree["high_water_mark_cv"], 0.06160, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
