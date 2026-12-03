import numpy as np

from read_mesh import read_msh2

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import os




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


def read_mesh(filename, points, triangles, lines):
    # Read the gmsh file and fill the (initially empty) lists in place.
    names, nodes, edges, tris = read_msh2(filename)

    # gmsh node ids are 1-based (and may have gaps) -> map them to 0-based
    # indices into the points list
    index = {}
    for k, nid in enumerate(sorted(nodes)):
        index[nid] = k
        x, y = nodes[nid]
        points.append(point(x, y))

    for a, b, c in tris:
        triangles.append(triangle(index[a], index[b], index[c]))

    for a, b, tag in edges:
        lines.append(line(index[a], index[b]))

    return names


def triangle_has_vertex(tr, i):
    if i == tr.i1 or i == tr.i2 or i == tr.i3:
        return True
    else:
        return False

def area_triangle(p1, p2, p3):
    """ 
    Area of a triangle with (x1,y1)(x2,y2),(x3,y3) is
    V = 1/2 [(x1 - x3)(y2 - y1) - (x1 - x2)(y3 - y1)]
    """
    factor_a = p1.x - p3.x
    factor_b = p2.y - p1.y
    factor_c = p1.x - p2.x
    factor_d = p3.y - p1.y
    return 1/2 * ((factor_a * factor_b) - (factor_c * factor_d))

def area_triangles(points, triangles):
    areas = []
    for t in triangles:
        p1 = points[t.i1]
        p2 = points[t.i2]
        p3 = points[t.i3]
        areas.append(area_triangle(p1, p2, p3))
    return areas

def compute_bc(i, t, points):
    if i == t.i1:
        p1 = points[t.i1]
        p2 = points[t.i2]
        p3 = points[t.i3]
    elif i == t.i2:
        p1 = points[t.i2]
        p2 = points[t.i1]
        p3 = points[t.i3]
    elif i == t.i3:
        p1 = points[t.i3]
        p2 = points[t.i1]
        p3 = points[t.i2]
    else:
        print("Error: vertex i is not part of triangle t")
        exit(1)


    eta_0 = np.array([1, 1, 1])
    eta_1 = np.array([p1.x, p2.x, p3.x])
    eta_2 = np.array([p1.y, p2.y, p3.y])
    det = np.dot(eta_0, np.cross(eta_1, eta_2))

    # only b and c are needed in the end
    b = (p2.y - p3.y) / det
    c = (p3.x - p2.x) / det
    return b, c


def on_boundary(i, lines):
    for l in lines:
        if i == l.i1 or i == l.i2:
            return True
    else:
        return False


def assemble_matrix(points, triangles, lines):
    n_v = len(points)
    n_T = len(triangles)

    B = np.zeros((n_v, n_v), dtype=float)
    # Iterate over all the vertices
    for i in range(n_v):
        H = 0.0
        for k in range(n_T):
            # Check if triangle k has vertex i
            if triangle_has_vertex(triangles[k], i):
                H += abs(area_triangle(points[triangles[k].i1], points[triangles[k].i2], points[triangles[k].i3]))

        # If the vertex is not on the boundary
        if on_boundary(i, lines) == False:
            # loop again over all vertices
            for j in range(n_v):
                for k in range(n_T):
                    # if triangle k includes vertices i and j
                    t = triangles[k]
                    if triangle_has_vertex(t, i) and triangle_has_vertex(t, j):
                        area_k = abs(area_triangle(points[t.i1], points[t.i2], points[t.i3]))
                        b_ik, c_ik = compute_bc(i, t, points)
                        b_jk, c_jk = compute_bc(j, t, points)
                        B[i, j] -= area_k * (b_ik * b_jk + c_ik * c_jk)
                B[i, j] /= H
      

    return B

def write_vtk(filename, points, triangles, values):
    n_v = len(points)
    n_T = len(triangles)
    with open(filename, "w") as f:
        f.write("# vtk DataFile Version 2.0\n")
        f.write("mesh with triangles\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        # vertices : x y z
        f.write(f"POINTS {n_v} double\n")
        for p in points:
            f.write(f"{p.x} {p.y} 0.0\n")

        # triangles 3 id1 id2 id3
        f.write(f"POLYGONS {n_T} {4 * n_T}\n")
        for t in triangles:
            f.write(f"3 {t.i1} {t.i2} {t.i3}\n")

        # one value per vertex
        f.write(f"POINT_DATA {n_v}\n")
        f.write("SCALARS value double 1\n")
        f.write("LOOKUP_TABLE default\n")
        for v in values:
            f.write(f"{v}\n")

def write_vtk_series(prefix, points, triangles, U_hist, every=1):
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    for k in range(0, len(U_hist), every):
        write_vtk(f"{prefix}_{k:04d}.vtk", points, triangles, U_hist[k])



if __name__ == "__main__":
    points = []
    triangles = []
    lines = []
    read_mesh("simple.msh", points, triangles, lines)

    print(f"{len(points)} points, {len(triangles)} triangles, {len(lines)} boundary lines")

    # Build the matrix B and print it
    B = assemble_matrix(points, triangles, lines)

    # The plate is 200 x 100, so diffusion takes ~1000s of time units.
    # Explicit Euler is stable for dt < 2/|lambda_max| ~ 72 on this mesh.
    dt = 0.0002
    n_steps = 2500

    tri = mtri.Triangulation([p.x for p in points], [p.y for p in points],
                             [[t.i1, t.i2, t.i3] for t in triangles])

    def u_0_const(x, y):
        return 1.0

    def u_0_quad(x,y):
        return  x**2  + y**2 

    def u_0_sin(x, y):
        return np.sin(np.pi * x) * np.sin(np.pi * y)

    def simulate(u_0):
        U = np.array([u_0(p.x, p.y) for p in points], dtype=float)
        for i in range(len(points)):
            if on_boundary(i, lines):
                U[i] = 0.0

        U_hist = [U.copy()]
        for step in range(n_steps):
            U += dt * B @ U
            U_hist.append(U.copy())
        return U_hist

    def plot_decay(U_hist, title):
        vmax = U_hist[0].max()
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, k in zip(axes, [0, n_steps // 2, n_steps]):
            tp = ax.tripcolor(tri, U_hist[k], shading="gouraud", cmap="inferno",
                              vmin=0.0, vmax=vmax)
            ax.set_title(f"t = {k * dt:.0f},  max u = {U_hist[k].max():.3f}")
            ax.set_aspect("equal")
        fig.colorbar(tp, ax=axes, label="u")
        fig.suptitle(title)

    def plot_decay_rate(U_hist, title):
        # Compute decay rate as maximum value of u at each time step
        decay_rate = [np.max(U) for U in U_hist]
        plt.figure()
        plt.plot(np.arange(len(decay_rate)) * dt, decay_rate)
        plt.xlabel("Time")
        plt.ylabel("Max u")
        plt.title(title)
        plt.grid()
        plt.savefig(f"decay_rate_{title.replace(' ', '_')}.png")
        plt.show()

    ##############
    # First run: constant value inside the domain, 0 on the boundary
    ##############
    U_hist_const = simulate(u_0_const)
    write_vtk_series("solution_const/solution", points, triangles, U_hist_const, every=10)
    plot_decay(U_hist_const, "u_0 = 1 inside, 0 on the boundary")
    plot_decay_rate(U_hist_const, "u_0 = 1 inside, 0 on the boundary")
    ##############
    # Second run: Quadratic
    ##############
    U_hist_quad = simulate(u_0_quad)
    write_vtk_series("solution_quad/solution", points, triangles, U_hist_quad, every=10)
    plot_decay(U_hist_quad, "u_0 = Quadratic")
    plot_decay_rate(U_hist_quad, "u_0 = Quadratic")


    ###############
    # Third run: Sinusoidal
    ###############
    U_hist_sin = simulate(u_0_sin)
    write_vtk_series("vtk_solution_sin/solution", points, triangles, U_hist_sin, every=10)
    plot_decay(U_hist_sin, "u_0 = Sinusoidal")
    plot_decay_rate(U_hist_sin, "u_0 = Sinusoidal")

    plt.show()




     

    



     
