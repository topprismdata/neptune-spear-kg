#!/usr/bin/env python3
"""ONSO v4.1 Benchmark Runner on IEEE VAST Challenge 2024 MC3 (60,520 nodes / 75,817 edges).
Directly reuses scripts/algo_engine.py (Brandes Betweenness, PageRank, Burt Constraint,
Yager DST, Turing-Good Popperian ACH) without modifying core algorithms."""

import json
import sys
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import algo_engine  # noqa: E402

MC3_PATH = ROOT / "benchmarks" / "vast2024" / "raw" / "mc3.json"
TARGET_SEED = "SouthSeafood Express Corp"


def extract_k_hop_subgraph(nodes, links, seed_id, max_hops=3):
    adj = defaultdict(list)
    for l in links:
        adj[l["source"]].append(l)
        adj[l["target"]].append(l)

    visited = {seed_id: 0}
    q = deque([seed_id])
    while q:
        u = q.popleft()
        d = visited[u]
        if d >= max_hops:
            continue
        for l in adj[u]:
            v = l["target"] if l["source"] == u else l["source"]
            if v not in visited:
                visited[v] = d + 1
                q.append(v)

    node_map = {n["id"]: n for n in nodes}
    sub_nodes = [node_map[nid] for nid in visited if nid in node_map]
    sub_links = [l for l in links if l["source"] in visited and l["target"] in visited]
    return sub_nodes, sub_links, visited


def main():
    print(f"[1/4] Loading VAST Challenge 2024 MC3 ({MC3_PATH.name})...")
    raw = json.loads(MC3_PATH.read_text(encoding="utf-8"))
    nodes, links = raw["nodes"], raw["links"]
    print(f"      Full KG: {len(nodes):,} nodes, {len(links):,} links")

    # 1. Extract 3-hop corporate & family network around SouthSeafood Express Corp
    sub_nodes, sub_links, hop_dist = extract_k_hop_subgraph(nodes, links, TARGET_SEED, max_hops=3)
    print(f"[2/4] Extracted 3-hop Ego Subgraph around '{TARGET_SEED}': {len(sub_nodes)} nodes, {len(sub_links)} links")

    # Inspect direct 1-hop & 2-hop ownership / family / temporal transfer links
    direct_links = [l for l in sub_links if l["source"] == TARGET_SEED or l["target"] == TARGET_SEED]
    print(f"      Direct links touching {TARGET_SEED}: {len(direct_links)}")
    for l in direct_links:
        print(f"        - {l['source']} --[{l['type']}]--> {l['target']} (start={l.get('start_date')}, end={l.get('end_date')})")

    # 2. Map to ONSO format and run ONSO v4.1 SNA (Brandes, PageRank, Burt Constraint)
    onso_nodes = [{"id": n["id"], "label": n["id"], "class": "Person" if "Person" in n.get("type", "") else "Organization", "raw_type": n.get("type", "")} for n in sub_nodes]
    onso_edges = [{"source": l["source"], "target": l["target"], "predicate": l.get("type", ""), "start_date": l.get("start_date"), "end_date": l.get("end_date")} for l in sub_links]

    adj = algo_engine.build_undirected_adj(onso_nodes, onso_edges)
    sna_metrics = algo_engine.compute_sna_for_graph(onso_nodes, adj)

    ranked_bridges = sorted(
        [{"id": n["id"], "type": n["raw_type"], "hop": hop_dist[n["id"]], **sna_metrics[n["id"]]} for n in onso_nodes if n["id"] != TARGET_SEED],
        key=lambda x: (x["betweenness"], -x["constraint"]),
        reverse=True,
    )

    print("\n[3/4] ONSO v4.1 SNA Structural Hole Top-10 Bridges in SouthSeafood Network:")
    for i, b in enumerate(ranked_bridges[:10], 1):
        print(f"      #{i:2d} {b['id']} ({b['type']}, hop={b['hop']}) | BC={b['betweenness']:.4f} | Burt={b['constraint']:.3f} | PR={b['pagerank']:.4f} | deg={b['degree']}")

    # 3. Inspect Family Relationships & 2035 Post-Scandal Ownership Transfers in the subgraph
    fam_links = [l for l in sub_links if "Family" in l.get("type", "")]
    transfer_2035 = [l for l in sub_links if (l.get("start_date") or "").startswith("2035") or (l.get("end_date") or "").startswith("2035")]
    print(f"\n      Family links in 3-hop subgraph: {len(fam_links)}")
    for l in fam_links[:12]:
        print(f"        - [FAMILY] {l['source']} <-> {l['target']}")
    print(f"      2035 temporal ownership/role changes in 3-hop subgraph: {len(transfer_2035)}")
    for l in transfer_2035[:15]:
        print(f"        - [2035] {l['source']} --[{l['type']}]--> {l['target']} (start={l.get('start_date')}, end={l.get('end_date')})")

    # 4. Run ONSO v4.1 Turing-Good Popperian ACH + Yager DST on top Person suspects
    person_suspects = [b for b in ranked_bridges if "Person" in b["type"]][:6]
    claim_nodes = []
    ach_edges = []
    eid = 0
    for s in person_suspects:
        pid = s["id"]
        cid = f"CLM_CTRL_{pid}"
        claim_nodes.append({"id": cid, "label": f"幕后关键操控人假设: {pid}", "class": "Claim"})

        # Evidence 1: Direct ownership / beneficial ownership of SouthSeafood or 1-hop entity
        owns_target = [l for l in sub_links if l["source"] == pid and "Owns" in l["type"] and (l["target"] == TARGET_SEED or hop_dist.get(l["target"], 9) <= 2)]
        if owns_target:
            eid += 1
            ach_edges.append({"id": f"VE{eid}", "source": pid, "target": cid, "predicate": "supports", "confidence": min(0.95, 0.55 + 0.1 * len(owns_target))})

        # Evidence 2: High structural hole bridge (BC > 0.05 and Burt < 0.5)
        if s["betweenness"] >= 0.05 and s["constraint"] < 0.5:
            eid += 1
            ach_edges.append({"id": f"VE{eid}", "source": pid, "target": cid, "predicate": "supports", "confidence": 0.85})

        # Evidence 3: Family link inside the 3-hop network
        has_fam = any(l["source"] == pid or l["target"] == pid for l in fam_links)
        if has_fam:
            eid += 1
            ach_edges.append({"id": f"VE{eid}", "source": pid, "target": cid, "predicate": "supports", "confidence": 0.80})

        # Evidence 4: 2035 anomalous ownership transfer activity
        has_2035 = any(l["source"] == pid or l["target"] == pid for l in transfer_2035)
        if has_2035:
            eid += 1
            ach_edges.append({"id": f"VE{eid}", "source": pid, "target": cid, "predicate": "supports", "confidence": 0.90})
        else:
            # Absence of 2035 restructuring activity is mild diagnostic counter-evidence
            eid += 1
            ach_edges.append({"id": f"VE{eid}", "source": pid, "target": cid, "predicate": "contradicts", "confidence": 0.35})

    ach_results = algo_engine.compute_turing_good_popperian_ach(claim_nodes, ach_edges)
    print("\n[4/4] ONSO v4.1 Turing-Good Popperian ACH Ranking of Top Corporate Suspects:")
    for r in ach_results:
        print(f"      - {r['label']}: {r['survival_score']}% ({r['decibans']:+.2f} dB, sup={r['supports_count']}/con={r['contradicts_count']}, {r['verdict']})")


if __name__ == "__main__":
    main()
