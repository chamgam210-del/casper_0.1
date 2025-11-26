"""
Simple Graph Memory Manager
---------------------------
A lightweight JSON-backed graph store for local graph-like memory.
Stores nodes and directed edges with relationship types in
`memory_db/graph.json`.

Provides functions to add nodes/edges and extract simple relations
from plain text using heuristics.
"""

import json
from pathlib import Path
from typing import List, Tuple
import re
from collections import defaultdict

GRAPH_PATH = Path(__file__).parent / "memory_db" / "graph.json"
GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)


def _load_graph():
    if GRAPH_PATH.exists():
        try:
            with open(GRAPH_PATH, "r") as f:
                return json.load(f)
        except Exception:
            return {"nodes": {}, "edges": []}
    return {"nodes": {}, "edges": []}


def _save_graph(graph):
    with open(GRAPH_PATH, "w") as f:
        json.dump(graph, f, indent=2)


def add_node(node_id: str, metadata: dict = None):
    graph = _load_graph()
    nodes = graph.setdefault("nodes", {})
    if node_id not in nodes:
        nodes[node_id] = metadata or {}
        _save_graph(graph)


def add_edge(source: str, relationship: str, target: str, metadata: dict = None):
    graph = _load_graph()
    edges = graph.setdefault("edges", [])
    edge = {"source": source, "relationship": relationship, "target": target}
    if metadata:
        edge["metadata"] = metadata

    # Avoid exact duplicate edges
    if edge not in edges:
        edges.append(edge)
        _save_graph(graph)


def get_graph():
    return _load_graph()


def clear_graph():
    graph = {"nodes": {}, "edges": []}
    _save_graph(graph)


# Heuristic relation extraction from text
_REL_PATTERNS = [
    (r"(\b[A-Z][a-z]+) (?:works with|works together with|collaborates with|collaborates on) (\b[A-Z][a-z]+)", "works_with"),
    (r"(\b[A-Z][a-z]+) reports to (\b[A-Z][a-z]+)", "reports_to"),
    (r"(\b[A-Z][a-z]+) (?:is friends with|is a friend of) (\b[A-Z][a-z]+)", "friends_with"),
    (r"(\b[A-Z][a-z]+) introduced (\b[A-Z][a-z]+) to (\b[A-Z][a-z]+)", "introduced"),
    (r"(\b[A-Z][a-z]+) (?:manages|leads) (\b[A-Z][a-z]+)", "manages"),
]


def extract_relations_from_text(text: str) -> List[Tuple[str, str, str]]:
    """Extract simple relations from text using regex heuristics.

    Returns list of (source, relationship, target).
    """
    relations = []
    if not text:
        return relations
    # Try each pattern
    for pat, rel in _REL_PATTERNS:
        for m in re.finditer(pat, text):
            groups = m.groups()
            if len(groups) >= 2:
                source = groups[0]
                target = groups[1]
                relations.append((source, rel, target))
            # special case for 'introduced a to b'
            if len(groups) == 3 and rel == "introduced":
                # groups: introducer, a, b -> create edges introducer->a and a->b
                source = groups[0]
                a = groups[1]
                b = groups[2]
                relations.append((source, rel, a))
                relations.append((a, rel, b))
    return relations


def update_graph_from_text(text: str, metadata: dict = None):
    """Extract relations from text and persist them to the graph.

    Returns number of edges added.
    """
    relations = extract_relations_from_text(text)
    if not relations:
        return 0

    for source, rel, target in relations:
        add_node(source)
        add_node(target)
        add_edge(source, rel, target, metadata=metadata)

    return len(relations)


if __name__ == "__main__":
    # Simple CLI for inspection
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="Show graph JSON")
    parser.add_argument("--clear", action="store_true", help="Clear graph")
    args = parser.parse_args()
    if args.clear:
        clear_graph()
        print("Graph cleared")
    elif args.show:
        print(json.dumps(get_graph(), indent=2))
    else:
        print("Usage: memory_graph.py --show | --clear")
