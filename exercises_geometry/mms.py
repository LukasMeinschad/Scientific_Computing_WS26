""" 
Check the heat sink implementation with the method 
of the manifactured solutions (derivation is in .md file)

Manufactured solution is:

+ u_ex = sin(x) cos(y)

Source Term:

+ s = 2 sin(x) cos(y)

Boundary data on "air":

+ g = u_ex + 1/h partial_n u _ex

Steady state of the finite element scheme
(A - h R) U = -(1/3 H s + F)
"""

import numpy as np
import matplotlib.pyplot as plt

from finite_elements_source import (BASE_DIR, H_AIR, PLOT_DIR, assemble_A,
                                    assemble_robin, compute_H, read_mesh)
from heatsink import heatsink_mesh

MESH_SIZES = [0.2, 0.1, 0.05]
MESH_FILE = BASE_DIR / "mesh_files" / "mms.msh"  

def u_ex(x,y):
    """
    Manufactured solution
    """
    return np.sin(x) * np.cos(y)

def s_ex(x,y):
    """ 
    Source Term s = - Laplace (u_ex)
    """
    return 2.0 * np.sin(x) * np.cos(y)

def g_ex(x, y, nx, ny):
    """Boundary data g = u_ex + 1/h partial_n u_ex"""
    dn_u = nx * np.cos(x) * np.cos(y) - ny * np.sin(x) * np.sin(y)
    return u_ex(x, y) + dn_u / H_AIR

def outward_normal(p1, p2, p3):
    """ 
    Unit normal of edge p1-p2 pointing away from p3
    together with the length
    """
    nx, ny = p2.y - p1.y, p1.x - p2.x
    if nx * (p3.x - p1.x) + ny * (p3.y - p1.y) > 0.0:
        nx, ny = -nx, -ny
    length = np.hypot(nx, ny)
    return nx / length, ny / length, length


def assemble_F(points, triangles, lines):
    """F_j = sum of 1/2 |e| h g(x_j, n_e) over all air edges e at vertex j"""
    # Edge -> third vertex of its triangle, tells us where the inside is
    third = {}
    for t in triangles:
        third[frozenset((t.i1, t.i2))] = t.i3
        third[frozenset((t.i2, t.i3))] = t.i1
        third[frozenset((t.i3, t.i1))] = t.i2

    F = np.zeros(len(points))
    for l in lines:
        if l.tag != "air":
            continue
        p3 = points[third[frozenset((l.i1, l.i2))]]
        nx, ny, length = outward_normal(points[l.i1], points[l.i2], p3)
        for j in (l.i1, l.i2):
            F[j] += length / 2 * H_AIR * g_ex(points[j].x, points[j].y, nx, ny)
    return F


def max_error(mesh_size):
    """Solve the steady state on one mesh, returns the maximum error"""
    heatsink_mesh(mesh_size=mesh_size, filename=str(MESH_FILE))
    points, triangles, lines = [], [], []
    read_mesh(MESH_FILE, points, triangles, lines)
    x = np.array([p.x for p in points])
    y = np.array([p.y for p in points])

    A = assemble_A(points, triangles)
    H = compute_H(points, triangles)
    R, _ = assemble_robin(points, lines)
    F = assemble_F(points, triangles, lines)

    U = np.linalg.solve(A - H_AIR * R, -(H * s_ex(x, y) / 3 + F))
    return np.abs(U - u_ex(x, y)).max()


def plot_convergence(errors, filename):
    """Plot the error against the mesh size together with a line of order 2"""
    order_2 = [errors[0] * (m / MESH_SIZES[0])**2 for m in MESH_SIZES]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.loglog(MESH_SIZES, errors, "o-", label="Maximum error")
    ax.loglog(MESH_SIZES, order_2, "k--", label="Order 2")
    ax.set_xlabel("Mesh size")
    ax.set_ylabel("Maximum error")
    ax.set_title("Method of manufactured solutions, heat sink")
    ax.legend()
    ax.grid(which="both")
    fig.savefig(PLOT_DIR / filename, dpi=300)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    errors = [max_error(mesh_size) for mesh_size in MESH_SIZES]

    for k, (mesh_size, error) in enumerate(zip(MESH_SIZES, errors)):
        order = f"{np.log2(errors[k - 1] / error):.2f}" if k > 0 else "-"
        print(f"mesh size = {mesh_size:.2f}, error = {error:.3e}, order = {order}")

    plot_convergence(errors, "mms_convergence.png")
    plt.show()