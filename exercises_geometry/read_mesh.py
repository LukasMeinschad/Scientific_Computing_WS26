"""
(2.1) Create at least two simple geometries in gmsh and mesh them. The end result
should be a .msh file as shown in the lecture.

(2.2) Write a program (based on read-mesh-template.py) that reads the .msh file and
draws the triangulation on the screen. Use different colors for the vertices that
belong to the interior of the domain and the segments that make up the boundary

The geometries are in geo_files/ and the meshes in mesh_files/ 

Usage
python read_mesh.py                       draws all meshes in mesh_files/
python read_mesh.py mesh_files/plate.msh  
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Meshes are read from mesh_files/ and figures saved in plots/ next to this script
MESH_DIR = Path(__file__).resolve().parent / "mesh_files"
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def read_msh2(filename):
    """
    Read an .msc file, returns
    - names: physical tag -> name
    - nodes: node id -> (x, y)
    - edges: boundary segments (node_a, node_b, physical_tag)
    - triangles: (node_a, node_b, node_c)
    """
    with open(filename) as f:
        lines = [l.strip() for l in f]

    names = {}          # physical tag -> name
    nodes = {}          # node id -> (x, y)
    edges = []          # boundary segments: (node_a, node_b, physical_tag)
    triangles = []      # (node_a, node_b, node_c)

    i = 0
    while i < len(lines):
        if lines[i] == "$PhysicalNames":
            n = int(lines[i + 1])
            for l in lines[i + 2:i + 2 + n]:
                dim, tag, name = l.split(maxsplit=2)
                names[int(tag)] = name.strip('"')
            i += n + 2
        elif lines[i] == "$Nodes":
            n = int(lines[i + 1])
            for l in lines[i + 2:i + 2 + n]:
                nid, x, y, z = l.split()
                nodes[int(nid)] = (float(x), float(y))
            i += n + 2
        elif lines[i] == "$Elements":
            n = int(lines[i + 1])
            for l in lines[i + 2:i + 2 + n]:
                v = [int(s) for s in l.split()]
                etype, ntags = v[1], v[2]
                tags = v[3:3 + ntags]
                verts = v[3 + ntags:]
                if etype == 1:        # line segment -> boundary
                    edges.append((verts[0], verts[1], tags[0]))
                elif etype == 2:      # triangle
                    triangles.append(tuple(verts))
                # other types are ignored
            i += n + 2
        else:
            i += 1
    return names, nodes, edges, triangles


def plot_mesh(names, nodes, edges, triangles, filename):
    """Draw the triangulation, boundary segments and interior vertices, save as filename"""
    # map gmsh node ids (1-based, maybe with gaps) to array indices
    ids = sorted(nodes)
    index = {nid: k for k, nid in enumerate(ids)}
    xy = np.array([nodes[nid] for nid in ids])
    tri = np.array([[index[a] for a in t] for t in triangles])

    # smaller vertices for fine meshes, otherwise they hide the triangles
    size = min(3.0, 60.0 / np.sqrt(len(nodes)))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.triplot(xy[:, 0], xy[:, 1], tri, color="gray", lw=0.2 * size)

    # boundary segments, one color per physical name
    colors = plt.cm.tab10.colors
    for k, tag in enumerate(sorted({e[2] for e in edges})):
        first = True
        for a, b, t in edges:
            if t == tag:
                ax.plot(*zip(nodes[a], nodes[b]), color=colors[k % 10], lw=0.8 * size,
                        label=names.get(tag, str(tag)) if first else None)
                first = False

    # interior vertices = vertices not on any boundary segment
    boundary_nodes = {a for e in edges for a in e[:2]}
    interior = [nid for nid in ids if nid not in boundary_nodes]
    pts = np.array([nodes[nid] for nid in interior])
    ax.plot(pts[:, 0], pts[:, 1], "o", color="black", ms=size, label="interior vertices")

    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    ax.set_title(f"{len(nodes)} vertices, {len(triangles)} triangles")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / filename, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    mesh_files = [Path(arg) for arg in sys.argv[1:]] or sorted(MESH_DIR.glob("*.msh"))
    for mesh_file in mesh_files:
        plot_mesh(*read_msh2(mesh_file), filename=f"{mesh_file.stem}.png")
    plt.show()
