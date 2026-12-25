"""Methodology flow diagram: a node/edge spec drawn by code, in two formats.

The planning model only describes the pipeline (steps and the arrows between them); it never draws.  The same spec
is written as a PDF for the paper and as a draw.io (diagrams.net) file the authors can open and edit.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

MAX_NODES, MAX_LAYERS = 14, 7

# kind -> (fill, edge); light fills so black text stays readable in print
KINDS = {
    "data": ("#DCEBFA", "#2F6EA8"), "process": ("#F1F1F1", "#666666"), "model": ("#E2F2E0", "#3C8B3A"),
    "eval": ("#FCEBD2", "#C27A12"), "output": ("#F0E1F2", "#8A3E96"),
}
KIND_NAMES = {"data": "Data", "process": "Processing", "model": "Model", "eval": "Evaluation", "output": "Result"}


class BadSpec(ValueError):
    pass


def validate(spec: dict) -> dict:
    """Return a clean spec {nodes: [{id, label, kind}], edges: [{src, dst, label}]} or raise BadSpec saying what is wrong."""
    if not isinstance(spec, dict):
        raise BadSpec("the spec must be a JSON object with nodes and edges")
    nodes, seen = [], set()
    for n in spec.get("nodes") or []:
        nid, label = str((n or {}).get("id", "")).strip(), " ".join(str((n or {}).get("label", "")).split())
        if not nid or not label or nid in seen:
            raise BadSpec(f"node {n!r}: needs a unique id and a label")
        seen.add(nid)
        kind = str(n.get("kind", "process")).lower()
        nodes.append({"id": nid, "label": label[:60], "kind": kind if kind in KINDS else "process"})
    if not 3 <= len(nodes) <= MAX_NODES:
        raise BadSpec(f"need 3 to {MAX_NODES} nodes, got {len(nodes)}")
    edges = []
    for e in spec.get("edges") or []:
        src, dst = str((e or {}).get("from", e.get("src", ""))).strip(), str((e or {}).get("to", e.get("dst", ""))).strip()
        if src not in seen or dst not in seen or src == dst:
            raise BadSpec(f"edge {e!r}: both ends must be node ids and differ")
        if (src, dst) not in {(x["src"], x["dst"]) for x in edges}:
            edges.append({"src": src, "dst": dst, "label": " ".join(str(e.get("label", "")).split())[:24]})
    if not edges:
        raise BadSpec("no edges")
    linked = {x for e in edges for x in (e["src"], e["dst"])}
    if any(n["id"] not in linked for n in nodes):
        raise BadSpec("every node must be on at least one edge")
    layers = layer_of(nodes, edges)
    if max(layers.values()) + 1 > MAX_LAYERS:
        raise BadSpec(f"the longest path has {max(layers.values()) + 1} steps; at most {MAX_LAYERS} fit one column width")
    return {"nodes": nodes, "edges": edges}


def layer_of(nodes: list[dict], edges: list[dict]) -> dict[str, int]:
    """Column of each node: the longest path from a source.  An edge that would close a cycle is ignored."""
    order = {n["id"]: i for i, n in enumerate(nodes)}
    fwd, state = {n["id"]: [] for n in nodes}, {}
    for e in edges:
        fwd[e["src"]].append(e["dst"])

    back: set[tuple[str, str]] = set()

    def dfs(u: str) -> None:
        state[u] = 1
        for v in sorted(fwd[u], key=order.get):
            if state.get(v) == 1:
                back.add((u, v))
            elif v not in state:
                dfs(v)
        state[u] = 2

    for n in nodes:
        if n["id"] not in state:
            dfs(n["id"])
    layer = {n["id"]: 0 for n in nodes}
    for _ in nodes:
        for e in edges:
            if (e["src"], e["dst"]) not in back and layer[e["dst"]] < layer[e["src"]] + 1:
                layer[e["dst"]] = layer[e["src"]] + 1
    return layer


def _positions(spec: dict) -> tuple[dict[str, tuple[int, int]], int, int]:
    """(column, row) of each node, the number of columns and the tallest column."""
    layer = layer_of(spec["nodes"], spec["edges"])
    cols: dict[int, list[str]] = {}
    for n in spec["nodes"]:
        cols.setdefault(layer[n["id"]], []).append(n["id"])
    pos = {nid: (c, r) for c, ids in cols.items() for r, nid in enumerate(ids)}
    return pos, max(cols) + 1, max(len(v) for v in cols.values())


def render_pdf(spec: dict, out: Path) -> None:
    pos, ncol, nrow = _positions(spec)
    # a skipping edge from the top row runs over the boxes; one from a lower row, or one that loops back, runs under them
    over = lambda e: pos[e["dst"]][0] - pos[e["src"]][0] > 1 and pos[e["src"]][1] == 0 and pos[e["dst"]][1] == 0
    skips = [e for e in spec["edges"] if over(e)]
    backs = [e for e in spec["edges"] if pos[e["dst"]][0] - pos[e["src"]][0] != 1 and not over(e)]
    width, lane = 7.0, 0.16
    cw = width / ncol
    bw, bh, gap = cw * 0.80, 0.78, 0.42
    pad_top, pad_bot = 0.2 + lane * len(skips), 0.45 + lane * len(backs)
    height = pad_top + nrow * bh + (nrow - 1) * gap + pad_bot
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    fs = 7.5 if ncol <= 4 else 6.5
    chars = max(7, int(bw * 72 / (fs * 0.8)))
    top = height - pad_top

    def box(nid: str) -> tuple[float, float]:
        c, r = pos[nid]
        return c * cw + (cw - bw) / 2, top - r * (bh + gap) - bh

    byid = {n["id"]: n for n in spec["nodes"]}
    for nid, n in byid.items():
        x, y = box(nid)
        fill, edge = KINDS[n["kind"]]
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fill, ec=edge, lw=1.1, zorder=2))
        ax.text(x + bw / 2, y + bh / 2, "\n".join(textwrap.wrap(n["label"], chars, break_long_words=False)[:5]), ha="center", va="center", fontsize=fs, linespacing=1.15, zorder=3)

    def draw(points: list[tuple[float, float]], label: str, at: tuple[float, float]) -> None:
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color="#444444", lw=1.0, zorder=1, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#444444", shrinkA=0, shrinkB=0, zorder=1))
        if label:
            ax.text(at[0], at[1], label, ha="center", va="bottom", fontsize=fs - 1.5, color="#444444", style="italic", zorder=3,
                    bbox=dict(fc="white", ec="none", pad=0.4))

    up = down = 0
    for e in spec["edges"]:
        (x1, y1), (x2, y2) = box(e["src"]), box(e["dst"])
        d = pos[e["dst"]][0] - pos[e["src"]][0]
        if d == 1:
            xm = x1 + bw + (x2 - x1 - bw) / 2
            pts = [(x1 + bw, y1 + bh / 2), (xm, y1 + bh / 2), (xm, y2 + bh / 2), (x2, y2 + bh / 2)]
            draw(pts, e["label"], (xm, (y1 + y2) / 2 + bh / 2 + 0.02))
        elif over(e):  # skips columns: over the top row, in a lane of its own
            ly = top + 0.1 + up * lane
            up += 1
            draw([(x1 + bw / 2, y1 + bh), (x1 + bw / 2, ly), (x2 + bw / 2, ly), (x2 + bw / 2, y2 + bh)], e["label"], ((x1 + x2 + bw) / 2, ly))
        else:  # loops back (or stays in the column): under the bottom row
            ly = 0.25 + down * lane + (pad_bot - 0.45 - lane * len(backs))
            down += 1
            draw([(x1 + bw / 2, y1), (x1 + bw / 2, ly), (x2 + bw / 2, ly), (x2 + bw / 2, y2)], e["label"], ((x1 + x2 + bw) / 2, ly))
    used = [k for k in KINDS if any(n["kind"] == k for n in spec["nodes"])]
    for i, k in enumerate(used):
        ax.add_patch(FancyBboxPatch((0.05 + i * 1.15, 0.03), 0.14, 0.1, boxstyle="round,pad=0.01", fc=KINDS[k][0], ec=KINDS[k][1], lw=0.8))
        ax.text(0.24 + i * 1.15, 0.08, KIND_NAMES[k], va="center", fontsize=fs - 1)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def to_drawio(spec: dict) -> str:
    """The spec as an (uncompressed) draw.io / diagrams.net file, with the same columns and colours."""
    pos, _, _ = _positions(spec)
    ids = {n["id"]: f"n{i + 2}" for i, n in enumerate(spec["nodes"])}
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for n in spec["nodes"]:
        c, r = pos[n["id"]]
        fill, edge = KINDS[n["kind"]]
        style = f"rounded=1;whiteSpace=wrap;html=1;fontSize=12;fillColor={fill};strokeColor={edge};"
        cells.append(f'<mxCell id="{ids[n["id"]]}" value="{escape(n["label"], {chr(34): "&quot;"})}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{40 + c * 200}" y="{40 + r * 110}" width="150" height="70" as="geometry"/></mxCell>')
    for i, e in enumerate(spec["edges"]):
        cells.append(f'<mxCell id="e{i}" value="{escape(e["label"], {chr(34): "&quot;"})}" style="edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;" '
                     f'edge="1" parent="1" source="{ids[e["src"]]}" target="{ids[e["dst"]]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    return ('<mxfile host="paper_orchestra"><diagram name="Methodology"><mxGraphModel dx="1000" dy="600" grid="1" gridSize="10" page="1" pageWidth="1100" pageHeight="600">'
            f'<root>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>\n')
