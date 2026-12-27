"""
(2.6) Modify the finite element program to accommodate the source term and Robin
boundary conditions.

Heat equation with source term
d/dt u = Laplace(u) + s,   s = sigma for y <= 0.3 and 0 otherwise

Boundary conditions
- "air":    partial_n u = h (T_fluid - u)   (Robin)
- "bottom": partial_n u = 0                 (no heat flux, nothing to add)
Note: in the current heatsink.msh all boundary edges are tagged "air", also the bottom

Finite element scheme for all vertices (also the ones on the boundary)
H_i d/dt u_i = sum_j (A_ij - h R_ij) u_j + h T_fluid l_i / 2 + H_i s_i / 3

Dividing by H_i gives
d/dt U = B U + S

where
- H_i is the area of all triangles that include vertex i
- l_i is the length of the air boundary edges at vertex i
- A and R are described in assemble_A and assemble_robin

Note: As in finite_elements.py, H_i is used as in the lecture instead of H_i / 3 on the
left side. This makes the time evolution a factor 3 too slow, but does not change the
steady state.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix

from finite_elements import (BASE_DIR, PLOT_DIR, VTK_DIR, area_triangle, compute_bc,
                             point, triangle, write_vtk)
from read_mesh import read_msh2

SIGMA = 100.0   # Intensity of the heat source
H_AIR = 0.1     # Heat transfer coefficient h
T_FLUID = 25.0  # Temperature of the air

# Explicit Euler is stable for Delta t <= 2 / |lambda_max(B)|, about 0.0011 for heatsink.msh
DELTA_T = 0.001
N_STEPS = 50000
SAVE_EVERY = 500  # Keep every 500th time step
VTK_EVERY = 4     # Write every 4th saved time step to a .vtk file

MESH_FILE = BASE_DIR / "mesh_files" / "heatsink.msh"


class line:
    def __init__(self, _i1, _i2, _tag):
        self.i1 = _i1
        self.i2 = _i2
        self.tag = _tag  # Name of the physical group, "air" or "bottom"


def read_mesh(filename, points, triangles, lines):
    """Read the .msh file and fill the (initially empty) lists"""
    names, nodes, edges, tris = read_msh2(filename)

    # gmsh node ids are 1-based (and may have gaps) -> 0-based indices into points
    index = {nid: k for k, nid in enumerate(sorted(nodes))}

    points.extend(point(*nodes[nid]) for nid in index)
    triangles.extend(triangle(index[a], index[b], index[c]) for a, b, c in tris)
    lines.extend(line(index[a], index[b], names[tag]) for a, b, tag in edges)


def compute_H(points, triangles):
    """H_i = area of all triangles that include vertex i"""
    H = np.zeros(len(points))
    for t in triangles:
        area = area_triangle(t, points)
        for i in (t.i1, t.i2, t.i3):
            H[i] += area
    return H


def assemble_A(points, triangles):
    """
    A_ij = - sum_k V_k (b_ik b_jk + c_ik c_jk)

    Every triangle only couples its own three vertices, so we loop over the
    triangles and add a 3x3 block to A for each of them
    """
    A = np.zeros((len(points), len(points)))
    for t in triangles:
        area = area_triangle(t, points)
        vertices = (t.i1, t.i2, t.i3)
        bc = [compute_bc(i, t, points) for i in vertices]
        for i, (b_i, c_i) in zip(vertices, bc):
            for j, (b_j, c_j) in zip(vertices, bc):
                A[i, j] -= area * (b_i * b_j + c_i * c_j)
    return A


def assemble_robin(points, lines, name="air"):
    """
    Boundary integrals over the part of the boundary called name

    R_ij = 1/3 l_i          if i = j lies on the boundary
           1/6 |x_i - x_j|  if i and j are adjacent on the boundary
           0                otherwise

    Returns R and the lengths l_i
    """
    R = np.zeros((len(points), len(points)))
    ell = np.zeros(len(points))
    for l in lines:
        if l.tag != name:
            continue
        p1, p2 = points[l.i1], points[l.i2]
        length = np.hypot(p1.x - p2.x, p1.y - p2.y)

        R[l.i1, l.i1] += length / 3
        R[l.i2, l.i2] += length / 3
        R[l.i1, l.i2] += length / 6
        R[l.i2, l.i1] += length / 6

        ell[l.i1] += length
        ell[l.i2] += length
    return R, ell


def source(points, sigma):
    """s = sigma if y <= 0.3, 0 otherwise (with a tolerance for rounding errors)"""
    return np.array([sigma if p.y <= 0.3 + 1e-10 else 0.0 for p in points])


def assemble_system(points, triangles, lines, sigma, h, T_fluid):
    """Matrix B and vector S of d/dt U = B U + S"""
    H = compute_H(points, triangles)
    A = assemble_A(points, triangles)
    R, ell = assemble_robin(points, lines)
    s = source(points, sigma)

    B = (A - h * R) / H[:, None]  # Divide row i by H_i
    S = h * T_fluid * ell / (2 * H) + s / 3
    return B, S


def explicit_euler(B, S, U_0, delta_t, n_steps, every=500):
    """Explicit euler method, returns the solution at every every-th time step"""
    B = csr_matrix(B)  # Most entries are zero, this makes B @ U much faster
    U = U_0.copy()
    U_hist = [U]
    for n in range(1, n_steps + 1):
        U = U + delta_t * (B @ U + S)
        if n % every == 0:
            U_hist.append(U)
    return U_hist


def steady_state(B, S):
    """Solve d/dt U = 0, i.e. B U = -S"""
    return np.linalg.solve(B, -S)


def plot_temperature(points, triangles, U, title, filename=None):
    """Plot the temperature on the triangulation, saved in plots/ if filename is given"""
    x = [p.x for p in points]
    y = [p.y for p in points]
    tri = [[t.i1, t.i2, t.i3] for t in triangles]

    fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
    im = ax.tripcolor(x, y, tri, U, shading="gouraud", cmap="inferno")
    fig.colorbar(im, ax=ax, label="Temperature T")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    if filename is not None:
        fig.savefig(PLOT_DIR / filename, dpi=300)


def plot_max_temperature(U_hist, T_max_steady, filename):
    """Plot the maximum temperature over time together with the steady state"""
    t = np.arange(len(U_hist)) * SAVE_EVERY * DELTA_T
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, [U.max() for U in U_hist], label="Explicit Euler")
    ax.axhline(T_max_steady, color="black", linestyle="--", label="Steady state")
    ax.set_xlabel("Time t")
    ax.set_ylabel("Maximum temperature")
    ax.set_title("Heat sink: maximum temperature over time")
    ax.legend()
    ax.grid()
    fig.savefig(PLOT_DIR / filename, dpi=300)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    vtk_series_dir = VTK_DIR / "heatsink"
    vtk_series_dir.mkdir(parents=True, exist_ok=True)

    points, triangles, lines = [], [], []
    read_mesh(MESH_FILE, points, triangles, lines)
    print(f"{len(points)} points, {len(triangles)} triangles, {len(lines)} boundary lines")

    B, S = assemble_system(points, triangles, lines, SIGMA, H_AIR, T_FLUID)

    # Steady state
    U_steady = steady_state(B, S)
    print(f"Steady state:           T_max = {U_steady.max():.3f}")
    write_vtk(VTK_DIR / "heatsink_steady.vtk", points, triangles, U_steady)
    plot_temperature(points, triangles, U_steady, "Heat sink: steady state",
                     "heatsink_steady.png")

    # Time evolution, starting with the temperature of the air
    U_0 = np.full(len(points), T_FLUID)
    U_hist = explicit_euler(B, S, U_0, DELTA_T, N_STEPS, every=SAVE_EVERY)
    print(f"Explicit Euler, t = {N_STEPS * DELTA_T:.0f}: T_max = {U_hist[-1].max():.3f}")
    for k in range(0, len(U_hist), VTK_EVERY):
        write_vtk(vtk_series_dir / f"solution_{k:04d}.vtk", points, triangles, U_hist[k])
    plot_max_temperature(U_hist, U_steady.max(), "heatsink_max_temperature.png")

    plt.show()
