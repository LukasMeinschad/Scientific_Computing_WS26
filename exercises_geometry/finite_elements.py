"""
(2.3) Write a program that reads in the .msh file and outputs a .vtk file. In the .vtk file
set the value in the POINT DATA section to the index of the vertex. Hint: Be
careful, the .msh format uses 1 based indices and the .vtk file as well as Python
uses zero based indices.

(2.4) Implement (based on finite-elements-template.py) the explicit Euler/finite element
scheme described in the lecture. The method should use the data read from the
.msh file and write the simulation output to a .vtk file. Visualize the result for
some interesting simulation using Paraview

Heat equation with u = 0 on the boundary
d/dt u = Laplace(u)

Finite elements with piecewise linear basis functions phi_i = a_i + b_i x + c_i y
and mass lumping give
d/dt U = B U,   B_ij = -1/H_i * sum_k V_k (b_ik b_jk + c_ik c_jk)

Explicit Euler
U^{n+1} = U^n + Delta t * B U^n

where
- the sum goes over all triangles k that include the vertices i and j
- V_k is the area of triangle k
- H_i is the area of all triangles that include vertex i

Note: H_i is used as in the lecture. The integral of phi_i is only H_i / 3, so the
scheme is a factor 3 too slow in time (it solves d/dt u = 1/3 Laplace(u)). Using
H_i / 3 instead gives the correct time scale, but also a 3 times smaller stable Delta t.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from read_mesh import read_msh2

# Explicit Euler is stable for Delta t <= 2 / |lambda_max(B)|, about 0.0058 for simple.msh
DELTA_T = 0.0002
N_STEPS = 2500
VTK_EVERY = 25  # Write every 25th time step to a .vtk file
PLOT_STEPS = [0, 250, 750]  # Time steps shown in the plots

# Meshes are read from mesh_files/, the output is saved in plots/ and vtk_files/
BASE_DIR = Path(__file__).resolve().parent
MESH_FILE = BASE_DIR / "mesh_files" / "simple.msh"
PLOT_DIR = BASE_DIR / "plots"
VTK_DIR = BASE_DIR / "vtk_files"


class point:
    def __init__(self, _x, _y):
        self.x = _x
        self.y = _y


class line:
    def __init__(self, _i1, _i2):
        self.i1 = _i1
        self.i2 = _i2


class triangle:
    def __init__(self, _i1, _i2, _i3):
        self.i1 = _i1
        self.i2 = _i2
        self.i3 = _i3


def read_mesh(filename):
    """Read the .msh file, returns the points, triangles and boundary lines"""
    _, nodes, edges, tris = read_msh2(filename)

    # gmsh node ids are 1-based (and may have gaps) -> 0-based indices into points
    index = {nid: k for k, nid in enumerate(sorted(nodes))}

    points = [point(*nodes[nid]) for nid in index]
    triangles = [triangle(index[a], index[b], index[c]) for a, b, c in tris]
    lines = [line(index[a], index[b]) for a, b, _ in edges]
    return points, triangles, lines


def triangle_has_vertex(t, i):
    """True if vertex i is part of triangle t"""
    return i in (t.i1, t.i2, t.i3)


def on_boundary(i, lines):
    """True if vertex i is part of a boundary line"""
    return any(i in (l.i1, l.i2) for l in lines)


def area_triangle(t, points):
    """V = 1/2 |(x1 - x3)(y2 - y1) - (x1 - x2)(y3 - y1)|"""
    p1, p2, p3 = points[t.i1], points[t.i2], points[t.i3]
    return 0.5 * abs((p1.x - p3.x) * (p2.y - p1.y) - (p1.x - p2.x) * (p3.y - p1.y))


def compute_bc(i, t, points):
    """Coefficients b and c of phi_i = a + b x + c y on triangle t"""
    if not triangle_has_vertex(t, i):
        raise ValueError(f"vertex {i} is not part of the triangle")

    # p1 is vertex i, p2 and p3 are the other two vertices
    p1 = points[i]
    p2, p3 = [points[j] for j in (t.i1, t.i2, t.i3) if j != i]

    # det = eta_0 * (eta_1 x eta_2)
    det = (p1.x * p2.y - p1.x * p3.y - p2.x * p1.y
           + p2.x * p3.y + p3.x * p1.y - p3.x * p2.y)
    b = (p2.y - p3.y) / det
    c = (p3.x - p2.x) / det
    return b, c


def assemble_matrix(points, triangles, lines):
    """Matrix B from the lecture, the rows of boundary vertices are zero"""
    n_v = len(points)
    B = np.zeros((n_v, n_v))
    for i in range(n_v):
        if on_boundary(i, lines):
            continue

        # Only the triangles that include vertex i contribute to row i
        H = 0.0
        for t in triangles:
            if not triangle_has_vertex(t, i):
                continue
            area = area_triangle(t, points)
            H += area
            b_i, c_i = compute_bc(i, t, points)
            for j in (t.i1, t.i2, t.i3):
                b_j, c_j = compute_bc(j, t, points)
                B[i, j] -= area * (b_i * b_j + c_i * c_j)
        B[i, :] /= H
    return B


def explicit_euler(u_0, B, points, lines):
    """Explicit euler method, returns the solution at all time steps"""
    U = np.array([0.0 if on_boundary(i, lines) else u_0(p.x, p.y)
                  for i, p in enumerate(points)])
    U_hist = [U]
    for _ in range(N_STEPS):
        U = U + DELTA_T * (B @ U)
        U_hist.append(U)
    return U_hist


def write_vtk(filename, points, triangles, values):
    """Write the triangulation with one value per vertex to a .vtk file"""
    with open(filename, "w") as f:
        f.write("# vtk DataFile Version 2.0\n")
        f.write("mesh with triangles\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        # Vertices: x y z
        f.write(f"POINTS {len(points)} double\n")
        for p in points:
            f.write(f"{p.x} {p.y} 0.0\n")

        # Triangles: 3 id1 id2 id3
        f.write(f"POLYGONS {len(triangles)} {4 * len(triangles)}\n")
        for t in triangles:
            f.write(f"3 {t.i1} {t.i2} {t.i3}\n")

        # One value per vertex
        f.write(f"POINT_DATA {len(points)}\n")
        f.write("SCALARS value double 1\n")
        f.write("LOOKUP_TABLE default\n")
        for v in values:
            f.write(f"{v}\n")


def write_vtk_series(directory, points, triangles, U_hist):
    """Write every VTK_EVERY-th time step, Paraview opens the files as one time series"""
    directory.mkdir(parents=True, exist_ok=True)
    for n in range(0, len(U_hist), VTK_EVERY):
        write_vtk(directory / f"solution_{n:04d}.vtk", points, triangles, U_hist[n])


def plot_solution(U_hist, points, triangles, title, filename):
    """Plot the solution at the time steps PLOT_STEPS"""
    x = [p.x for p in points]
    y = [p.y for p in points]
    tri = [[t.i1, t.i2, t.i3] for t in triangles]

    # Same color scale for all three plots, symmetric if u has negative values
    vmax = np.abs(U_hist[0]).max()
    negative = U_hist[0].min() < 0.0
    vmin, cmap = (-vmax, "RdBu_r") if negative else (0.0, "inferno")

    fig, axes = plt.subplots(1, len(PLOT_STEPS), figsize=(15, 3.2), layout="constrained")
    for ax, n in zip(axes, PLOT_STEPS):
        im = ax.tripcolor(x, y, tri, U_hist[n], shading="gouraud", cmap=cmap,
                          vmin=vmin, vmax=vmax)
        ax.set_title(f"t = {n * DELTA_T:.2f}, max |u| = {np.abs(U_hist[n]).max():.3f}")
        ax.set_aspect("equal")
        ax.locator_params(nbins=5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(im, ax=axes, label="u")
    fig.suptitle(title)
    fig.savefig(PLOT_DIR / filename, dpi=300)


def plot_decay(solutions, filename):
    """Plot the maximum of |u| over time for all initial values"""
    t = np.arange(N_STEPS + 1) * DELTA_T
    fig, ax = plt.subplots(figsize=(10, 6))
    for title, U_hist in solutions.items():
        ax.semilogy(t, [np.abs(U).max() for U in U_hist], label=title)
    ax.set_xlabel("Time t")
    ax.set_ylabel("max |u|")
    ax.set_title("Decay of the solution for different initial values")
    ax.legend()
    ax.grid()
    fig.savefig(PLOT_DIR / filename, dpi=300)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    VTK_DIR.mkdir(exist_ok=True)

    points, triangles, lines = read_mesh(MESH_FILE)
    print(f"{len(points)} points, {len(triangles)} triangles, {len(lines)} boundary lines")

    # Exercise 2.3: the value of each vertex is its index
    write_vtk(VTK_DIR / "vertex_index.vtk", points, triangles, range(len(points)))

    # Exercise 2.4: heat equation with different initial values
    initial_values = {
        "constant": ("u_0 = 1", lambda x, y: 1.0),
        "quadratic": ("u_0 = x^2 + y^2", lambda x, y: x**2 + y**2),
        "sinusoidal": ("u_0 = sin(pi x) sin(pi y)",
                       lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)),
    }

    B = assemble_matrix(points, triangles, lines)
    solutions = {}
    for name, (title, u_0) in initial_values.items():
        U_hist = explicit_euler(u_0, B, points, lines)
        write_vtk_series(VTK_DIR / name, points, triangles, U_hist)
        plot_solution(U_hist, points, triangles, title, f"heat_equation_{name}.png")
        solutions[title] = U_hist

    plot_decay(solutions, "heat_equation_decay.png")
    plt.show()
