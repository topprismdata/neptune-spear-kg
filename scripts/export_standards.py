#!/usr/bin/env python3
"""Export ONSO v4.1 Knowledge Graph to three industry-standard interoperability formats:
1. OASIS STIX 2.1 Bundle JSON (OpenCTI compatible) -> exports/onso_stix21.json
2. W3C RDF Turtle (.ttl) (Protege / GraphDB / WebVOWL) -> exports/onso_kg.ttl
3. Neo4j Cypher idempotent MERGE script -> exports/onso_neo4j.cypher
"""

import hashlib
import json
import os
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


def render_stix21(nodes, edges):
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
    return json.dumps(bundle, ensure_ascii=False, indent=2), len(objects)


def export_stix21(nodes, edges, out_dir=None):
    text, count = render_stix21(nodes, edges)
    out = Path(out_dir or EXPORT_DIR) / "onso_stix21.json"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out, count


def ttl_escape(text):
    return str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def render_rdf_turtle(nodes, edges):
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
    return "\n".join(lines) + "\n", len(lines)


def export_rdf_turtle(nodes, edges, out_dir=None):
    text, count = render_rdf_turtle(nodes, edges)
    out = Path(out_dir or EXPORT_DIR) / "onso_kg.ttl"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out, count


def cypher_escape(text):
    return str(text).replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ")


def render_neo4j_cypher(nodes, edges):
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
    return "\n".join(lines) + "\n", len(nodes) + len(edges)


def export_neo4j_cypher(nodes, edges, out_dir=None):
    text, count = render_neo4j_cypher(nodes, edges)
    out = Path(out_dir or EXPORT_DIR) / "onso_neo4j.cypher"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out, count


EXPORT_NAMES = ("onso_stix21.json", "onso_kg.ttl", "onso_neo4j.cypher")
MANIFEST_NAME = "build_manifest.json"


def generate_exports(nodes, edges, out_dir=None, writer=os.replace):
    """Render all three exports first, then write staged temp files and replace targets.

    Multi-file replace is not one OS transaction: if a replace fails midway the build
    raises (never reports success) and leaves the old build manifest unchanged, so
    verify_build_consistency() flags the partial publication. Recovery: rerun the build.
    """
    out = Path(out_dir or EXPORT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    stix_text, n_stix = render_stix21(nodes, edges)
    ttl_text, n_ttl = render_rdf_turtle(nodes, edges)
    cypher_text, n_cypher = render_neo4j_cypher(nodes, edges)
    staged = []
    try:
        for name, text in (
            ("onso_stix21.json", stix_text),
            ("onso_kg.ttl", ttl_text),
            ("onso_neo4j.cypher", cypher_text),
        ):
            tmp = out / (name + ".tmp")
            tmp.write_text(text, encoding="utf-8", newline="\n")
            staged.append((tmp, out / name))
        for tmp, dst in staged:
            writer(tmp, dst)
    finally:
        for tmp, _ in staged:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError as exc:
                    print(f"[warn] failed to remove staging file {tmp}: {exc}", file=sys.stderr)
    return {
        "dir": out,
        "stix21": out / "onso_stix21.json",
        "turtle": out / "onso_kg.ttl",
        "cypher": out / "onso_neo4j.cypher",
        "counts": {"stix21": n_stix, "turtle": n_ttl, "cypher": n_cypher},
    }


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_manifest_entries(base_dir=BASE_DIR):
    base = Path(base_dir)
    return {
        "viewer/graph.html": base / "viewer" / "graph.html",
        "exports/onso_stix21.json": base / "exports" / "onso_stix21.json",
        "exports/onso_kg.ttl": base / "exports" / "onso_kg.ttl",
        "exports/onso_neo4j.cypher": base / "exports" / "onso_neo4j.cypher",
    }


def write_build_manifest(base_dir=BASE_DIR):
    """Publish the consistency manifest last; a missing/stale manifest means a build
    did not complete and verify_build_consistency() will report it."""
    base = Path(base_dir)
    entries = default_manifest_entries(base)
    manifest = {
        "version": 1,
        "files": {rel: file_sha256(p) for rel, p in entries.items() if p.exists()},
    }
    path = base / "exports" / MANIFEST_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def verify_build_consistency(base_dir=BASE_DIR):
    base = Path(base_dir)
    mpath = base / "exports" / MANIFEST_NAME
    if not mpath.exists():
        return False, ["build manifest missing (run scripts/build_viewer.py)"]
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return False, [f"manifest unreadable: {e}"]
    files = manifest.get("files", {})
    errors = []
    for rel, p in default_manifest_entries(base).items():
        if rel not in files:
            errors.append(f"manifest missing entry: {rel}")
            continue
        if not p.exists():
            errors.append(f"missing artifact: {rel}")
            continue
        if file_sha256(p) != files[rel]:
            errors.append(f"hash mismatch (stale or partial build; rerun scripts/build_viewer.py): {rel}")
    return (len(errors) == 0), errors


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

    res = generate_exports(nodes, edges)
    write_build_manifest()

    print(f"[OK] Exported STIX 2.1: {res['stix21']} ({res['counts']['stix21']} STIX objects)")
    print(f"[OK] Exported RDF Turtle: {res['turtle']} ({res['counts']['turtle']} lines)")
    print(f"[OK] Exported Neo4j Cypher: {res['cypher']} ({res['counts']['cypher']} MERGE ops)")


if __name__ == "__main__":
    main()
