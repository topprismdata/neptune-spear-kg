#!/usr/bin/env python3
"""Export ONSO v4.1 Knowledge Graph to three industry-standard interoperability formats:
1. OASIS STIX 2.1 Bundle JSON (OpenCTI compatible) -> exports/onso_stix21.json
2. W3C RDF Turtle (.ttl) (Protege / GraphDB / WebVOWL) -> exports/onso_kg.ttl
3. Neo4j Cypher idempotent MERGE script -> exports/onso_neo4j.cypher
"""

import json
import sys
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import algo_engine  # noqa: E402
import build_viewer  # noqa: E402

SCHEMA_PATH = BASE_DIR / "ontology" / "onso_schema.json"
DATA_DIR = BASE_DIR / "data"
EXPORT_DIR = BASE_DIR / "exports"

NAMESPACE_ONSO = uuid.UUID("7f3b5c1a-4d2e-4f8a-9b1c-201105020001")
CREATED_TS = "2011-05-02T01:08:00.000Z"


def deterministic_stix_id(stix_type, onso_id):
    return f"{stix_type}--{uuid.uuid5(NAMESPACE_ONSO, onso_id)}"


def map_node_to_stix_type(node):
    cls = node["class"]
    sub = node.get("subtype", "")
    if cls == "Person":
        return "threat-actor" if sub in ("Target", "Courier", "Warlord") else "identity"
    if cls == "Organization":
        return "threat-actor" if sub in ("TerroristGroup", "Militia") else "identity"
    if cls == "Location":
        return "location"
    if cls == "Protocol":
        return "course-of-action"
    if cls == "Vulnerability":
        return "vulnerability"
    return "note"


def export_stix21(nodes, edges):
    objects = []
    id_map = {}

    for n in nodes:
        stix_type = map_node_to_stix_type(n)
        sid = deterministic_stix_id(stix_type, n["id"])
        id_map[n["id"]] = sid
        obj = {
            "type": stix_type,
            "spec_version": "2.1",
            "id": sid,
            "created": CREATED_TS,
            "modified": CREATED_TS,
            "x_onso_id": n["id"],
            "x_onso_class": n["class"],
            "x_onso_phase": n["phase"],
            "x_f3ead_stage": n.get("f3ead_stage", ""),
        }
        if stix_type == "note":
            obj["abstract"] = n["label"]
            obj["content"] = n.get("summary", n["label"])
            obj["object_refs"] = [sid]
        else:
            obj["name"] = n["label"]
            obj["description"] = n.get("summary", "")
            if stix_type == "identity":
                obj["identity_class"] = "individual" if n["class"] == "Person" else "organization"
            elif stix_type == "location":
                obj["region"] = "southern-asia"
        objects.append(obj)

    for e in edges:
        rel_id = deterministic_stix_id("relationship", e["id"])
        objects.append({
            "type": "relationship",
            "spec_version": "2.1",
            "id": rel_id,
            "created": CREATED_TS,
            "modified": CREATED_TS,
            "relationship_type": e["predicate"].replace("_", "-"),
            "source_ref": id_map[e["source"]],
            "target_ref": id_map[e["target"]],
            "description": e.get("label", ""),
            "confidence": int(round(float(e.get("confidence", 0.5)) * 100)),
            "x_admiralty_rating": e.get("admiralty", "F6"),
            "x_intel_discipline": e.get("intel_discipline", "OSINT"),
            "x_time_window": e.get("time_window", ""),
            "x_provenance": e.get("provenance", ""),
        })

    bundle = {
        "type": "bundle",
        "id": deterministic_stix_id("bundle", "ONSO_V4_1_BUNDLE"),
        "objects": objects,
    }
    out = EXPORT_DIR / "onso_stix21.json"
    out.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, len(objects)


def ttl_escape(text):
    return str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def export_rdf_turtle(nodes, edges):
    lines = [
        "@prefix onso: <https://onso.intel/ontology/v4#> .",
        "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .",
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .",
        "",
    ]
    for n in nodes:
        lines.append(
            f'onso:{n["id"]} a onso:{n["class"]} ; '
            f'rdfs:label "{ttl_escape(n["label"])}"@zh ; '
            f'onso:phase {n["phase"]} ; '
            f'onso:f3eadStage "{ttl_escape(n.get("f3ead_stage", ""))}" ; '
            f'onso:granularity "{ttl_escape(n.get("granularity", "macro"))}" .'
        )
    lines.append("")
    for e in edges:
        lines.append(f'onso:{e["source"]} onso:{e["predicate"]} onso:{e["target"]} .')
        lines.append(
            f'onso:stmt_{e["id"]} a rdf:Statement ; '
            f'rdf:subject onso:{e["source"]} ; '
            f'rdf:predicate onso:{e["predicate"]} ; '
            f'rdf:object onso:{e["target"]} ; '
            f'onso:admiralty "{ttl_escape(e.get("admiralty", "F6"))}" ; '
            f'onso:confidence "{e.get("confidence", 0.5)}"^^xsd:decimal ; '
            f'onso:intelDiscipline "{ttl_escape(e.get("intel_discipline", "OSINT"))}" ; '
            f'onso:timeWindow "{ttl_escape(e.get("time_window", ""))}" ; '
            f'onso:provenance "{ttl_escape(e.get("provenance", ""))}" .'
        )
    out = EXPORT_DIR / "onso_kg.ttl"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, len(lines)


def cypher_escape(text):
    return str(text).replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ")


def export_neo4j_cypher(nodes, edges):
    lines = [
        "// ONSO v4.1 Idempotent Neo4j Cypher Import Script",
        "CREATE CONSTRAINT onso_entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE;",
        "",
    ]
    for n in nodes:
        cls = n["class"]
        lines.append(
            f"MERGE (n:Entity:{cls} {{id: '{n['id']}'}}) "
            f"SET n.label = '{cypher_escape(n['label'])}', "
            f"n.subtype = '{cypher_escape(n.get('subtype', ''))}', "
            f"n.phase = {n['phase']}, "
            f"n.f3ead = '{cypher_escape(n.get('f3ead_stage', ''))}', "
            f"n.granularity = '{cypher_escape(n.get('granularity', 'macro'))}';"
        )
    lines.append("")
    for e in edges:
        rel_type = e["predicate"].upper()
        lines.append(
            f"MATCH (a:Entity {{id: '{e['source']}'}}), (b:Entity {{id: '{e['target']}'}}) "
            f"MERGE (a)-[r:{rel_type} {{id: '{e['id']}'}}]->(b) "
            f"SET r.label = '{cypher_escape(e.get('label', ''))}', "
            f"r.admiralty = '{cypher_escape(e.get('admiralty', 'F6'))}', "
            f"r.confidence = {e.get('confidence', 0.5)}, "
            f"r.status = '{cypher_escape(e.get('status', 'Verified'))}', "
            f"r.intel_discipline = '{cypher_escape(e.get('intel_discipline', 'OSINT'))}', "
            f"r.time_window = '{cypher_escape(e.get('time_window', ''))}', "
            f"r.provenance = '{cypher_escape(e.get('provenance', ''))}';"
        )
    out = EXPORT_DIR / "onso_neo4j.cypher"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, len(nodes) + len(edges)


def main():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    nodes, edges = [], []
    for p in range(1, 7):
        doc = json.loads((DATA_DIR / f"phase{p}.json").read_text(encoding="utf-8"))
        nodes.extend(doc["nodes"])
        edges.extend(doc["edges"])

    build_viewer.validate_kg_boundary(schema, nodes, edges)
    algo_engine.assign_admiralty_ratings(edges)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    stix_path, stix_cnt = export_stix21(nodes, edges)
    ttl_path, ttl_lines = export_rdf_turtle(nodes, edges)
    cypher_path, cypher_ops = export_neo4j_cypher(nodes, edges)

    print(f"[OK] Exported STIX 2.1: {stix_path} ({stix_cnt} STIX objects)")
    print(f"[OK] Exported RDF Turtle: {ttl_path} ({ttl_lines} lines)")
    print(f"[OK] Exported Neo4j Cypher: {cypher_path} ({cypher_ops} MERGE ops)")


if __name__ == "__main__":
    main()
