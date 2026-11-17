import sys
import numpy as np
import matplotlib.pyplot as plt

def read_msh2(filename):
    """Read an ASCII gmsh .msh file (format 2.2)."""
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
                # other types (e.g. 15 = single point) are ignored
            i += n + 2
        else:
            i += 1
    return names, nodes, edges, triangles

def plot_mesh(names, nodes, edges, triangles):
    # map gmsh node ids (1-based, maybe with gaps) to array indices
    ids = sorted(nodes)
    index = {nid: k for k, nid in enumerate(ids)}
    xy = np.array([nodes[nid] for nid in ids])
    tri = np.array([[index[a] for a in t] for t in triangles])

    fig, ax = plt.subplots()
    ax.triplot(xy[:, 0], xy[:, 1], tri, color="lightgray", lw=0.7)

    # boundary segments, one color per physical name
    colors = plt.cm.tab10.colors
    for k, tag in enumerate(sorted({e[2] for e in edges})):
        first = True
        for a, b, t in edges:
            if t == tag:
                ax.plot(*zip(nodes[a], nodes[b]), color=colors[k % 10], lw=2.5,
                        label=names.get(tag, str(tag)) if first else None)
                first = False

    # interior vertices = vertices not on any boundary segment
    boundary_nodes = {a for e in edges for a in e[:2]}
    interior = [nid for nid in ids if nid not in boundary_nodes]
    pts = np.array([nodes[nid] for nid in interior])
    ax.plot(pts[:, 0], pts[:, 1], "o", color="black", ms=2.5, label="interior vertices")

    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.tight_layout()
    ax.set_title(f"{len(nodes)} vertices, {len(triangles)} triangles")
    plt.show()

if __name__ == "__main__":
    plot_mesh(*read_msh2(sys.argv[1]))