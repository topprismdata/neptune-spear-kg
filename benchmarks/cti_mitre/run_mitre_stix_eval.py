#!/usr/bin/env python3
"""ONSO v4.3 Real-World Cyber Threat Intelligence (CTI) Benchmark on Official MITRE ATT&CK STIX 2.1.

Downloads the official MITRE ATT&CK Enterprise STIX 2.1 bundle from GitHub (mitre-attack/attack-stix-data),
projects the Adversary Dark Network (Intrusion-Sets <-> Malware/Tools), and runs ONSO's exact
graph intelligence algorithms (Brandes Betweenness, Burt's Structural Hole Constraint, PageRank,
and Targeted Node-Cut Percolation) zero-shot on real APT intelligence data.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from algo_engine import compute_sna_for_graph

DATA_DIR = ROOT / "benchmarks" / "cti_mitre"
STIX_PATH = DATA_DIR / "enterprise-attack.json"
OUT_PATH = DATA_DIR / "mitre_stix_eval_results.json"
MITRE_URL = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"


def ensure_mitre_bundle():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not STIX_PATH.is_file():
        print(f"[DOWNLOAD] Fetching official MITRE ATT&CK Enterprise STIX 2.1 bundle...", flush=True)
        resp = requests.get(MITRE_URL, timeout=60)
        resp.raise_for_status()
        STIX_PATH.write_bytes(resp.content)
        print(f"[DOWNLOAD] Saved {STIX_PATH.stat().st_size / 1e6:.2f} MB", flush=True)
    return json.loads(STIX_PATH.read_text(encoding="utf-8"))


def run_eval():
    bundle = ensure_mitre_bundle()
    objs = bundle.get("objects", [])

    # Index active (non-revoked, non-deprecated) Threat Actors / Intrusion Sets & Malware / Tools
    nodes = {}
    for o in objs:
        if o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        t = o.get("type")
        if t in ("intrusion-set", "malware", "tool"):
            nodes[o["id"]] = {
                "id": o["id"],
                "type": t,
                "name": o.get("name", o["id"]),
            }

    adj = defaultdict(set)
    edge_count = 0
    for o in objs:
        if o.get("type") != "relationship" or o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        if o.get("relationship_type") != "uses":
            continue
        s, tgt = o.get("source_ref"), o.get("target_ref")
        if s in nodes and tgt in nodes and s != tgt:
            adj[s].add(tgt)
            adj[tgt].add(s)
            edge_count += 1

    active_ids = sorted(adj.keys())
    active_nodes = [nodes[u] for u in active_ids]
    adj_sets = {u: adj[u] for u in active_ids}
    n_apt = sum(1 for u in active_ids if nodes[u]["type"] == "intrusion-set")
    n_mal = sum(1 for u in active_ids if nodes[u]["type"] == "malware")
    n_tool = sum(1 for u in active_ids if nodes[u]["type"] == "tool")

    print(
        f"[MITRE ATT&CK STIX 2.1] Total STIX objects={len(objs)} | "
        f"Dark-Net Projection: {len(active_ids)} nodes ({n_apt} APTs, {n_mal} Malware, {n_tool} Tools), {edge_count} edges",
        flush=True,
    )

    sna = compute_sna_for_graph(active_nodes, adj_sets)

    # Top broker tools/malware bridging distinct APT groups (structural holes!)
    tool_mal = [u for u in active_ids if nodes[u]["type"] in ("tool", "malware")]
    top_brokers = sorted(tool_mal, key=lambda u: sna[u]["betweenness"], reverse=True)[:10]

    # Top APT hub intrusion sets
    apts = [u for u in active_ids if nodes[u]["type"] == "intrusion-set"]
    top_apts = sorted(apts, key=lambda u: sna[u]["betweenness"], reverse=True)[:10]

    # Largest connected component & targeted disruption test (removing top-5 ONSO brokers)
    def lcc_size(excluded):
        visited = set()
        best = 0
        for u in active_ids:
            if u in excluded or u in visited:
                continue
            stack = [u]
            visited.add(u)
            sz = 0
            while stack:
                cur = stack.pop()
                sz += 1
                for nb in adj_sets[cur]:
                    if nb not in excluded and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            best = max(best, sz)
        return best

    base_lcc = lcc_size(set())
    cut5_lcc = lcc_size(set(top_brokers[:5]))
    cut10_lcc = lcc_size(set(top_brokers[:10]))

    print("\n=== Top-10 Cross-APT Broker Malware/Tools (ONSO Brandes BC + Burt Structural Hole) ===")
    broker_rows = []
    for u in top_brokers:
        m = sna[u]
        row = {
            "name": nodes[u]["name"],
            "type": nodes[u]["type"],
            "degree": m["degree"],
            "betweenness": m["betweenness"],
            "burt_constraint": m["constraint"],
            "pagerank": m["pagerank"],
        }
        broker_rows.append(row)
        print(
            f"  {row['name']:24s} ({row['type']:7s}) | Deg={row['degree']:3d} | "
            f"BC={row['betweenness']:.4f} | Burt={row['burt_constraint']:.4f} | PR={row['pagerank']:.4f}"
        )

    print("\n=== Top-10 Hub APT Intrusion Sets (ONSO Betweenness) ===")
    apt_rows = []
    for u in top_apts:
        m = sna[u]
        row = {
            "name": nodes[u]["name"],
            "degree": m["degree"],
            "betweenness": m["betweenness"],
            "burt_constraint": m["constraint"],
            "pagerank": m["pagerank"],
        }
        apt_rows.append(row)
        print(
            f"  {row['name']:24s} | Deg={row['degree']:3d} | "
            f"BC={row['betweenness']:.4f} | Burt={row['burt_constraint']:.4f} | PR={row['pagerank']:.4f}"
        )

    print(
        f"\n=== Targeted Chokepoint Disruption ===\n"
        f"  Baseline LCC: {base_lcc} | After removing Top-5 ONSO brokers: {cut5_lcc} "
        f"(-{(base_lcc - cut5_lcc) / base_lcc:.1%}) | Top-10: {cut10_lcc} (-{(base_lcc - cut10_lcc) / base_lcc:.1%})"
    )

    result = {
        "total_stix_objects": len(objs),
        "projected_nodes": len(active_ids),
        "n_apts": n_apt,
        "n_malware": n_mal,
        "n_tools": n_tool,
        "edges": edge_count,
        "baseline_lcc": base_lcc,
        "lcc_after_top5_broker_cut": cut5_lcc,
        "lcc_after_top10_broker_cut": cut10_lcc,
        "top_brokers": broker_rows,
        "top_apts": apt_rows,
    }
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[SAVED] {OUT_PATH}")


if __name__ == "__main__":
    run_eval()
