#!/usr/bin/env python3
"""ONSO v4.1 Computational Intelligence & Adversarial Epistemology Engine.
Zero-dependency pure Python implementation addressing all Round 1-3 self-critique flaws:
1. Graph-Coupled Dempster-Shafer vs. Yager Conflict-Conservative Rule (solves Zadeh's Paradox)
   vs. Bayesian Updating — dynamically reading actual Claim evidence edges from the KG.
2. Turing-Good Log-Likelihood Ratio (LLR / Deciban) + Popperian Asymmetric Falsification ACH
   (eliminates arbitrary magic-number linear clipping).
3. Heterogeneous Graph Dual-Layer Projection:
   - Full Event-Centric KG SNA (Brandes Betweenness, PageRank, Burt's Structural Hole Constraint)
   - Isolated Adversary Dark Network Subgraph SNA & Targeted Percolation Simulation
     (proves removing PER_IBRAHIM mathematically severs PER_OBL <-> PER_ATIYAH / External AQ).
"""

import math
from collections import defaultdict, deque


def build_undirected_adj(nodes, edges):
    adj = defaultdict(set)
    ids = {n["id"] for n in nodes}
    for e in edges:
        u, v = e["source"], e["target"]
        if u != v and u in ids and v in ids:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def compute_sna_for_graph(nodes, adj):
    """Compute Degree, Brandes Betweenness, PageRank, and Burt's Structural Hole Constraint."""
    ids = [n["id"] for n in nodes]
    n_cnt = len(ids)

    # 1. Brandes Betweenness Centrality
    bc = {nid: 0.0 for nid in ids}
    for s in ids:
        S = []
        P = {w: [] for w in ids}
        sigma = {w: 0.0 for w in ids}
        sigma[s] = 1.0
        d = {w: -1 for w in ids}
        d[s] = 0
        Q = deque([s])
        while Q:
            v = Q.popleft()
            S.append(v)
            for w in adj[v]:
                if d[w] < 0:
                    Q.append(w)
                    d[w] = d[v] + 1
                if d[w] == d[v] + 1:
                    sigma[w] += sigma[v]
                    P[w].append(v)
        delta = {w: 0.0 for w in ids}
        while S:
            w = S.pop()
            for v in P[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                bc[w] += delta[w]

    norm = 1.0 / ((n_cnt - 1) * (n_cnt - 2)) if n_cnt > 2 else 1.0

    # 2. PageRank
    pr = {nid: 1.0 / n_cnt for nid in ids} if n_cnt else {}
    damping = 0.85
    for _ in range(40):
        new_pr = {}
        sink_sum = sum(pr[u] for u in ids if len(adj[u]) == 0)
        for v in ids:
            rank = (1.0 - damping) / n_cnt + damping * (sink_sum / n_cnt)
            for u in adj[v]:
                rank += damping * (pr[u] / len(adj[u]))
            new_pr[v] = rank
        pr = new_pr

    # 3. Burt's Structural Hole Constraint
    constraint = {}
    for i in ids:
        nbrs = adj[i]
        deg_i = len(nbrs)
        if deg_i == 0:
            constraint[i] = 1.0
            continue
        p_ij = 1.0 / deg_i
        c_i = 0.0
        for j in nbrs:
            indirect = 0.0
            for q in nbrs:
                if q != j and j in adj[q]:
                    indirect += p_ij * (1.0 / len(adj[q]))
            c_i += (p_ij + indirect) ** 2
        constraint[i] = min(1.0, c_i)

    metrics = {}
    for nid in ids:
        metrics[nid] = {
            "degree": len(adj[nid]),
            "betweenness": round(bc[nid] * norm, 4),
            "pagerank": round(pr[nid], 4),
            "constraint": round(constraint[nid], 4),
        }
    return metrics


def compute_advanced_sna(nodes, edges):
    adj = build_undirected_adj(nodes, edges)
    metrics = compute_sna_for_graph(nodes, adj)
    for n in nodes:
        n["sna"] = metrics[n["id"]]
    return adj


def shortest_path_len(adj, start, goal, blocked=None):
    blocked = blocked or set()
    if start in blocked or goal in blocked:
        return None
    q = deque([(start, 0)])
    visited = {start}
    while q:
        u, dist = q.popleft()
        if u == goal:
            return dist
        for v in adj[u]:
            if v not in blocked and v not in visited:
                visited.add(v)
                q.append((v, dist + 1))
    return None


# Operational communication predicates (explicit opsec/relay chain only).
# Audit 2026-12-25: the previous comm subgraph ("everything except affiliated_with")
# wrongly counted kin_of (family ties) and located_in (spatial co-presence) as
# communication. The OBL->Atiyah relay itself runs on enforces/relayed_by/resolved_to.
COMMUNICATION_PREDICATES = {
    "communicates_with", "relayed_by", "resolved_to", "enforces", "utilized",
}


def analyze_dark_network_projection(nodes, edges):
    """Round 3 Fix: Project onto the Adversary Dark Network Subgraph ONLY
    (excluding U.S. decision/intelligence/military apparatus) to test Burt Structural Hole
    and Targeted Percolation mathematically without heterogeneous graph pollution.

    Audit 2026-12-25: membership is declared in the data (``network_side: "adversary"``
    node attribute) instead of a hardcoded ID list. This eliminates ID-list-induced
    membership loss; membership completeness now depends on data declaration quality
    (GOV-02 review note: architecture fix, not a certification of historical analysis)."""
    adversary_ids = {
        n["id"] for n in nodes if n.get("network_side") == "adversary"
    }
    if not adversary_ids:
        raise ValueError(
            "no nodes marked network_side='adversary': dark-network projection "
            "requires ontology-declared membership in the data, not a code list"
        )
    sub_nodes = [n for n in nodes if n["id"] in adversary_ids]
    sub_ids = {n["id"] for n in sub_nodes}
    # Only keep operational/kin/communication/spatial links (exclude pure post-hoc US intelligence events)
    sub_edges = [
        e for e in edges
        if e["source"] in sub_ids and e["target"] in sub_ids
        and e["predicate"] not in ("contradicts",)
    ]
    sub_adj = build_undirected_adj(sub_nodes, sub_edges)
    sub_metrics = compute_sna_for_graph(sub_nodes, sub_adj)

    # Specifically test operational communication path between PER_OBL and PER_ATIYAH (external AQ ops)
    # Strict communication subgraph: explicit opsec/relay predicates only (see COMMUNICATION_PREDICATES).
    comm_edges = [e for e in sub_edges if e["predicate"] in COMMUNICATION_PREDICATES]
    comm_adj = build_undirected_adj(sub_nodes, comm_edges)

    base_dist = shortest_path_len(comm_adj, "PER_OBL", "PER_ATIYAH")
    after_remove_ibrahim = shortest_path_len(comm_adj, "PER_OBL", "PER_ATIYAH", blocked={"PER_IBRAHIM"})

    # Rank adversary dark-net bridges by betweenness
    id_to_label = {n["id"]: n["label"] for n in sub_nodes}
    bridges = sorted(
        [
            {"node_id": nid, "label": id_to_label[nid], **m}
            for nid, m in sub_metrics.items()
        ],
        key=lambda x: x["betweenness"],
        reverse=True,
    )[:5]

    return {
        "subgraph_nodes": len(sub_nodes),
        "subgraph_edges": len(sub_edges),
        "top_darknet_bridges": bridges,
        "comm_cut_test": {
            "source": "奥萨马·本·拉登 (PER_OBL)",
            "target": "阿提亚·阿卜杜勒·拉赫曼 (PER_ATIYAH)",
            "removed_bridge": "易卜拉欣 (PER_IBRAHIM)",
            "path_len_before": base_dist,
            "path_len_after": after_remove_ibrahim,
            "severed": after_remove_ibrahim is None,
        },
    }


def combine_dempster(m1, m2):
    """Classic Dempster's Rule of Combination: normalizes conflict K across remaining hypotheses."""
    h1, n1, u1 = m1
    h2, n2, u2 = m2
    K = h1 * n2 + n1 * h2
    if K >= 0.999999:
        return (0.0, 0.0, 1.0), K
    denom = 1.0 - K
    h = (h1 * h2 + h1 * u2 + u1 * h2) / denom
    n = (n1 * n2 + n1 * u2 + u1 * n2) / denom
    u = (u1 * u2) / denom
    return (h, n, u), K


def combine_yager(m1, m2):
    """Yager's Conflict-Conservative Rule (solves Zadeh's Paradox):
    assigns conflict mass K directly to Epistemic Ignorance (Theta) instead of forcing normalization."""
    h1, n1, u1 = m1
    h2, n2, u2 = m2
    K = h1 * n2 + n1 * h2
    h = h1 * h2 + h1 * u2 + u1 * h2
    n = n1 * n2 + n1 * u2 + u1 * n2
    u = u1 * u2 + K
    return (h, n, u), K


def claim_evidence_edges(nodes, edges, claim_id):
    """Frozen evidence-inclusion rule shared by DST and ACH (single source of truth).

    Rule: candidate evidence = edges targeting `claim_id` with predicate `supports` or
    `contradicts`. A `supports` edge whose source node subtype is `DecisionMaker` is a
    second-hand recap of existing assessments (e.g. PER_MORELL's "60% confidence"
    restatement, label visible on E325) and is excluded to prevent double counting;
    `contradicts` edges are always kept as explicit counter-evidence.

    Scope / known limitation: this is a role-based heuristic. It does not detect recaps
    coming from other source subtypes; adding new data should mark recaps explicitly.
    Excluded edge ids are returned so callers can audit exactly what was dropped.
    """
    node_map = {n["id"]: n for n in nodes}
    excluded, ev_edges = [], []
    for e in edges:
        if e["target"] != claim_id or e["predicate"] not in ("supports", "contradicts"):
            continue
        src_node = node_map.get(e["source"], {})
        if e["predicate"] == "supports" and src_node.get("subtype") == "DecisionMaker":
            excluded.append(e["id"])
            continue
        ev_edges.append(e)
    return ev_edges, excluded


def run_graph_coupled_dst_vs_yager_bayes(nodes, edges, claim_id="CLM_PACER_IS_OBL"):
    """Reads independent evidence edges targeting claim_id from the KG.
    Excludes meta-assessments (OSINT commentary like Morell's 60% recap) to prevent
    double-counting the same underlying evidence in Dempster/Yager/Bayes updates."""
    node_map = {n["id"]: n for n in nodes}
    ev_edges, excluded_meta = claim_evidence_edges(nodes, edges, claim_id)
    ev_edges = list(ev_edges)

    ev_edges.sort(key=lambda e: (e.get("phase", 99), e.get("time_window", ""), e["id"]))

    cur_demp = (0.0, 0.0, 1.0)
    cur_yager = (0.0, 0.0, 1.0)
    bayes_p = 0.20
    trajectory = []

    for e in ev_edges:
        src_label = node_map.get(e["source"], {}).get("label", e["source"])
        conf = float(e.get("confidence", 0.5))
        is_dna = e["source"] == "ART_DNA_MATCH"
        mass_strength = 0.995 if is_dna else round(min(0.65, conf * 0.65), 3)

        if e["predicate"] == "supports":
            m_ev = (mass_strength, 0.0, round(1.0 - mass_strength, 3))
            lr = 199.0 if is_dna else (1.0 + mass_strength * 3.5)
        else:
            m_ev = (0.0, mass_strength, round(1.0 - mass_strength, 3))
            lr = 1.0 / (1.0 + mass_strength * 3.5)

        cur_demp, _ = combine_dempster(cur_demp, m_ev)
        cur_yager, k_yager = combine_yager(cur_yager, m_ev)

        odds = (bayes_p / (1.0 - bayes_p)) * lr
        bayes_p = odds / (1.0 + odds)

        trajectory.append({
            "edge_id": e["id"],
            "phase": e.get("phase", 0),
            "step": f"[P{e.get('phase')}] {src_label} ({e['predicate']})",
            "detail": e.get("label", ""),
            "dempster_bel": round(cur_demp[0], 3),
            "dempster_pl": round(1.0 - cur_demp[1], 3),
            "dempster_ign": round(cur_demp[2], 3),
            "yager_bel": round(cur_yager[0], 3),
            "yager_pl": round(1.0 - cur_yager[1], 3),
            "yager_ign": round(cur_yager[2], 3),
            "conflict_K": round(k_yager, 3),
            "bayes_posterior": round(bayes_p, 3),
        })

    return {"trajectory": trajectory, "excluded_double_count_edges": excluded_meta}


def _sigmoid_log_odds(llr: float) -> float:
    """Numerically stable logistic sigmoid; avoids OverflowError for large |llr|."""
    if llr >= 0.0:
        return 1.0 / (1.0 + math.exp(-llr))
    ex = math.exp(llr)
    return ex / (1.0 + ex)


def compute_turing_good_popperian_ach(nodes, edges):
    """Round 2 Fix: Replaces arbitrary magic-number linear clipping with
    Turing-Good Log-Likelihood Ratio (Weight of Evidence in Decibans) + Popperian Modus Tollens asymmetry.
    - Supports edge: modest log-odds lift (induction cannot prove universality)
    - Contradicts edge: strong negative log-odds penalty (Modus Tollens diagnostic falsification)
    - Strict logistic posterior in (0%, 100%) — never crudely clipped to 0.0%."""
    claims = [n for n in nodes if n["class"] == "Claim"]
    results = []
    for c in claims:
        cid = c["id"]
        ev_edges, excluded = claim_evidence_edges(nodes, edges, cid)
        sup_edges = [e for e in ev_edges if e["predicate"] == "supports"]
        con_edges = [e for e in ev_edges if e["predicate"] == "contradicts"]

        llr = 0.0  # Neutral prior log-odds = 0 (50%)
        for e in sup_edges:
            conf = max(0.05, min(0.99, float(e.get("confidence", 0.5))))
            # Inductive support: bounded diagnostic lift
            lr = 1.0 + conf * 2.2
            llr += math.log(lr)
        for e in con_edges:
            conf = max(0.05, min(0.99, float(e.get("confidence", 0.5))))
            # Popperian Modus Tollens: strong falsification likelihood ratio
            lr = 1.0 / (1.0 + conf * 6.5)
            llr += math.log(lr)

        # Convert natural log-odds to Decibans (10 * log10(odds)) and Logistic posterior %
        decibans = round(10.0 * (llr / math.log(10.0)), 2)
        posterior_pct = round(_sigmoid_log_odds(llr) * 100.0, 2)

        verdict = (
            "高存活 (经受证伪检验)" if posterior_pct >= 70.0
            else ("悬而未决 (战场迷雾/证据僵持)" if posterior_pct >= 25.0 else "已被强证伪 (Popperian Refuted)")
        )
        results.append({
            "claim_id": cid,
            "label": c["label"],
            "supports_count": len(sup_edges),
            "contradicts_count": len(con_edges),
            "decibans": decibans,
            "survival_score": posterior_pct,
            "verdict": verdict,
            "excluded_evidence_edges": excluded,
        })
    results.sort(key=lambda x: x["survival_score"], reverse=True)
    return results



SOURCE_RELIABILITY_MAP = {
    "SRC_CIA_2017_FILES": "A",
    # Audit 2026-12-25: the Twitter stream mixes a bystander's real-time tweets with
    # CBS/White-House correction reporting; edges E530-E532/E535/E536/E628 carry
    # physical-evidence (DOMEX) and later-inference content, not first-hand tweets.
    # Downgraded A -> C (split-the-source alternative would require re-keying data).
    "SRC_OSINT_TWITTER": "C",
    "SRC_CIA_DECLASS": "B",
    "SRC_SENATE_TB_2009": "B",
    "SRC_SSCI_TORTURE_2014": "B",
    "SRC_CTC_LAHOUD_2012": "B",
    "SRC_JTF_GTMO": "B",
    "SRC_ABBOTTABAD_COMM_2013": "C",
    "SRC_OBAMA_MEMOIR": "C",
    "SRC_GATES_PANETTA": "C",
    "SRC_MORELL_2015": "C",
    "SRC_SOF_HISTORY": "C",
    "SRC_BERNTSEN_2005": "C",
    "SRC_FURY_2008": "C",
    "SRC_WAPO_BERGEN": "C",
    "SRC_BERGEN_MANHUNT": "C",
    "SRC_GUARDIAN_COST": "C",
    "SRC_OSPREY_NEPTUNE": "C",
    "SRC_SEAL_MEMOIRS": "C",
    "SRC_HERSH_2015": "E",
    "SRC_ONSO_R1": "F",
    "SRC_ONSO_R2": "F",
    "SRC_ONSO_R3": "F",
    "SRC_ONSO_R4": "F",
}


def assign_admiralty_ratings(edges):
    """Assign NATO/IC Admiralty System (A1-F6) ratings separating Source Reliability (A-F)
    from Information Credibility (1-6)."""
    for e in edges:
        prov = e.get("provenance", "")
        rel = SOURCE_RELIABILITY_MAP.get(prov, "F")
        # Physical DNA ironclad proof upgrades source reliability to A
        if e.get("source") == "ART_DNA_MATCH" or e.get("target") == "ART_DNA_MATCH":
            rel = "A"

        conf = float(e.get("confidence", 0.5))
        status = e.get("status", "Verified")
        if status == "Disputed" and conf < 0.35:
            cred = "5"
        elif status == "Disputed" and conf < 0.65:
            cred = "4"
        elif conf >= 0.95 and status == "Verified":
            cred = "1"
        elif conf >= 0.85:
            cred = "2"
        elif conf >= 0.60:
            cred = "3"
        elif conf >= 0.35:
            cred = "4"
        else:
            cred = "5"

        e["admiralty"] = f"{rel}{cred}"
